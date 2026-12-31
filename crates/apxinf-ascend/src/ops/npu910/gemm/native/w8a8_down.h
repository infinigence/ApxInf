#pragma once

#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {

template <int M, int K, int N, int Blocks, bool OptimizeL1Loads = false, int Stripe = 32,
          bool StaggerWeightColumns = false>
struct W8a8Down {
    static constexpr int TN = 128;
    static constexpr int TM = 192, Panel = 512;
    static constexpr int SlotSize = TM * TN;
    static constexpr int Ready = 4, Reuse = 6;
    using A = MatmulType<TPosition::GM, CubeFormat::ND, int8_t>;
    using B = MatmulType<TPosition::GM, CubeFormat::NZ, int8_t>;
    using C = MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

    __aicore__ static constexpr auto MakeTiling() {
        auto cfg = GetMDLConfig();
        cfg.enUnitFlag = true;
        cfg.enableL1BankConflictOptimise = OptimizeL1Loads;
        cfg.enableKdimReorderLoad = OptimizeL1Loads;
        cfg.singleCoreM = TM;
        cfg.singleCoreN = TN;
        cfg.singleCoreK = K;
        cfg.basicM = TM;
        cfg.basicN = TN;
        cfg.basicK = 128;
        using TileM = Std::integral_constant<int, TM>;
        using TileN = Std::integral_constant<int, TN>;
        using Base = Std::tuple<TileM, TileN, Std::integral_constant<int, 128>>;
        using Single = Std::tuple<TileM, TileN, Std::integral_constant<int, K>>;
        // Double-buffer the 192-row and 128-column INT8 panels in L1.
        using Depth = Std::integral_constant<int, Panel>;
        using L1 = Std::tuple<TileM, TileN, Depth, Depth>;
        return GetMatmulApiTiling<A, B, C, C, Single, L1, Base>(cfg);
    }

    static constexpr auto Tiling = MakeTiling();

    struct Tile {
        static constexpr int RowTiles = (M + TM - 1) / TM;
        static constexpr int Count = RowTiles * (N / TN);
        static_assert(Count % Blocks == 0 && Count / Blocks >= 2);
        static_assert(M - (RowTiles - 1) * TM > TM / 2);
        int row, col, rows;
        __aicore__ explicit Tile(int id)
            : row(id % RowTiles * TM), col(id / RowTiles * TN),
              rows(M - row < TM ? M - row : TM) {
            if constexpr (StaggerWeightColumns) {
                // Rotate the weight-column order by row tile to spread
                // neighboring Cube blocks across weight panels.
                col = ((id / RowTiles + id % RowTiles) % (N / TN)) * TN;
            }
        }
    };

    __aicore__ static inline void Produce(GM_ADDR input, GM_ADDR weight,
                                  const GlobalTensor<int32_t>& slots, int block) {
        GlobalTensor<int8_t> a, b;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(input));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(weight));
        TPipe pipe;
        MatmulImpl<A, B, C, C, Tiling> mm;
        mm.SetSubBlockIdx(0);
        mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
        mm.SetOrgShape(M, TN, K);
        int count = 0;
        for (int id = block; id < Tile::Count; id += Blocks, ++count) {
            const Tile tile(id);
            const int slot = count % 2;
            // Both Vector sub-blocks must finish reading a slot before reuse.
            if (count >= 2) CrossCoreWaitFlag(Reuse + slot);
            mm.SetSingleShape(tile.rows, TN, K);
            mm.SetTensorA(a[tile.row * K]);
            mm.SetTensorB(b[tile.col * K]);
            mm.Iterate();
            mm.GetTensorC(slots[slot * SlotSize], 0, true);
            NotifyEvent<PIPE_FIX>(Ready + slot);
        }
        CrossCoreWaitFlag(Reuse);
        CrossCoreWaitFlag(Reuse + 1);
        mm.End();
    }

    __aicore__ static inline void Consume(GM_ADDR rowScale, GM_ADDR channel, GM_ADDR output,
                                  const GlobalTensor<int32_t>& slots, int block, int lane) {
        constexpr int E = Stripe * TN;
        GlobalTensor<float> rows, channels;
        GlobalTensor<bfloat16_t> dst;
        rows.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rowScale));
        channels.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(channel));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
        TPipe pipe;
        TQue<QuePosition::VECIN, 2> accQ;
        TQue<QuePosition::VECIN, 1> scaleQ;
        TQue<QuePosition::VECOUT, 2> outQ;
        TBuf<TPosition::VECCALC> values, broadcast;
        pipe.InitBuffer(accQ, 2, E * sizeof(int32_t));
        pipe.InitBuffer(scaleQ, 1, (TN + TM / 2) * sizeof(float));
        pipe.InitBuffer(outQ, 2, E * sizeof(bfloat16_t));
        pipe.InitBuffer(values, E * sizeof(float));
        pipe.InitBuffer(broadcast, Stripe * 8 * sizeof(float));
        auto value = values.Get<float>();
        auto scales = broadcast.Get<float>();
        int count = 0;
        for (int id = block; id < Tile::Count; id += Blocks, ++count) {
            const Tile tile(id);
            const int rowStart = lane * (TM / 2);
            const int rowCount = lane == 0 ? TM / 2 : tile.rows - TM / 2;
            auto s = scaleQ.AllocTensor<float>();
            DataCopy(s, channels[tile.col], TN);
            DataCopyPad(s[TN], rows[tile.row + rowStart],
                        DataCopyExtParams{1, uint32_t(rowCount * sizeof(float)), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            scaleQ.EnQue(s);
            s = scaleQ.DeQue<float>();
            auto src = slots[((count % 2) * TM + rowStart) * TN];
            CrossCoreWaitFlag(Ready + count % 2);
            for (int row = 0; row < rowCount; row += Stripe) {
                const int len = rowCount - row < Stripe ? rowCount - row : Stripe;
                const int elements = len * TN;
                auto acc = accQ.AllocTensor<int32_t>();
                DataCopy(acc, src[row * TN], elements);
                if (row + len == rowCount) NotifyEvent<PIPE_MTE2>(Reuse + count % 2);
                accQ.EnQue(acc);
                acc = accQ.DeQue<int32_t>();
                Cast(value, acc, RoundMode::CAST_NONE, elements);
                accQ.FreeTensor(acc);
                // Match QuantMatmulV4: channel scale, row scale, BF16 rounding.
                Mul(value, value, s, 64, len, {1, 1, 1, TN / 8, TN / 8, 0});
                Mul(value[64], value[64], s[64], 64, len, {1, 1, 1, TN / 8, TN / 8, 0});
                Brcb(scales, s[TN + row], (len + 7) / 8, {1, 8});
                Mul(value, value, scales, 64, len, {1, 1, 0, TN / 8, TN / 8, 1});
                Mul(value[64], value[64], scales, 64, len, {1, 1, 0, TN / 8, TN / 8, 1});
                auto out = outQ.AllocTensor<bfloat16_t>();
                Cast(out, value, RoundMode::CAST_RINT, elements);
                outQ.EnQue(out);
                out = outQ.DeQue<bfloat16_t>();
                const DataCopyParams store{uint16_t(len), TN / 16, 0, (N - TN) / 16};
                DataCopy(dst[(tile.row + rowStart + row) * N + tile.col], out, store);
                outQ.FreeTensor(out);
            }
            scaleQ.FreeTensor(s);
        }
    }
};

} // namespace
