#pragma once

// Native W8A8 projections for the 384-row Nano short-prefill path.
//
// Each MIX kernel runs an INT8 x INT8 -> INT32 Cube projection on AIC into
// per-core GM slots and a Vector epilogue on the two AIV lanes that applies
// the per-output-channel and per-token scales, rounds to BF16 with RINT and
// writes the row-major result. With SwiGLU enabled the tile pairs the gate
// projection (weight columns [0, Width)) with the up projection (columns
// [Width, 2*Width)) and applies the rounded BF16 SwiGLU before storing.
//
// Weights are FRACTAL_NZ [N/32, K/16, 16, 32] INT8, matching the aclnn
// FRACTAL_NZ descriptor for the same logical [K, N] matrix.

#include "kernel_operator.h"
#if defined(__DAV_C220_CUBE__)
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"
#endif

namespace {
using namespace AscendC;

constexpr int W8a8Blocks = 20;
constexpr int W8a8Slots = 2;
constexpr int W8a8Ready = 4;
constexpr int W8a8Released = W8a8Ready + W8a8Slots;
constexpr uint8_t W8a8IntraCore = 2;
constexpr int W8a8CubeK = 128;
constexpr int W8a8Panel = 512;

template <int M, int K, int OutWidth, int WeightCols, int TM, int TN, bool SwiGLU>
struct W8a8Tile {
    static constexpr int RowTiles = M / TM;
    static constexpr int ColTiles = OutWidth / TN;
    static constexpr int Tiles = RowTiles * ColTiles;
    static constexpr int TileElements = TM * TN;
    static constexpr int SlotStride = 2 * TileElements;
    static_assert(M % TM == 0 && OutWidth % TN == 0 && TN % 64 == 0);
    static_assert(WeightCols == (SwiGLU ? 2 * OutWidth : OutWidth));

#if defined(__DAV_C220_CUBE__)
    using A = MatmulType<TPosition::GM, CubeFormat::ND, int8_t>;
    using B = MatmulType<TPosition::GM, CubeFormat::NZ, int8_t>;
    using C = MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

    __aicore__ static constexpr auto MakeTiling()
    {
        auto cfg = GetMDLConfig();
        cfg.enUnitFlag = true;
        cfg.singleCoreM = TM;
        cfg.singleCoreN = TN;
        cfg.singleCoreK = K;
        cfg.basicM = TM;
        cfg.basicN = TN;
        cfg.basicK = W8a8CubeK;
        using TileM = Std::integral_constant<int, TM>;
        using TileN = Std::integral_constant<int, TN>;
        using Base = Std::tuple<TileM, TileN, Std::integral_constant<int, W8a8CubeK>>;
        using Single = Std::tuple<TileM, TileN, Std::integral_constant<int, K>>;
        using Depth = Std::integral_constant<int, W8a8Panel>;
        using L1 = Std::tuple<TileM, TileN, Depth, Depth>;
        return GetMatmulApiTiling<A, B, C, C, Single, L1, Base>(cfg);
    }

    static constexpr auto Tiling = MakeTiling();
#endif

    __aicore__ static inline void Cube(GM_ADDR input, GM_ADDR weight, GM_ADDR staging)
    {
#if defined(__DAV_C220_CUBE__)
        GlobalTensor<int8_t> a, b;
        GlobalTensor<int32_t> slots;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(input));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(weight));
        const int core = GetBlockIdx();
        slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(staging)
                              + core * W8a8Slots * SlotStride);
        TPipe pipe;
        MatmulImpl<A, B, C, C, Tiling> mm;
        mm.SetSubBlockIdx(0);
        mm.Init(static_cast<const TCubeTiling *>(nullptr), &pipe);
        mm.SetOrgShape(M, TN, K);
        int wave = 0;
        for (int tile = core; tile < Tiles; tile += W8a8Blocks, ++wave) {
            const int slot = wave % W8a8Slots;
            if (wave >= W8a8Slots) {
                CrossCoreWaitFlag(W8a8Released + slot);
            }
            const int row = (tile % RowTiles) * TM;
            const int col = (tile / RowTiles) * TN;
            mm.SetSingleShape(TM, TN, K);
            mm.SetTensorA(a[row * K]);
            mm.SetTensorB(b[col * K]);
            mm.Iterate();
            mm.GetTensorC(slots[slot * SlotStride], 0, true);
            if constexpr (SwiGLU) {
                mm.SetSingleShape(TM, TN, K);
                mm.SetTensorA(a[row * K]);
                mm.SetTensorB(b[(OutWidth + col) * K]);
                mm.Iterate();
                mm.GetTensorC(slots[slot * SlotStride + TileElements], 0, true);
            }
            CrossCoreSetFlag<W8a8IntraCore, PIPE_FIX>(W8a8Ready + slot);
        }
        mm.End();
#endif
    }

    __aicore__ static inline void Vec(
        GM_ADDR rowScales, GM_ADDR channelScales, GM_ADDR staging, GM_ADDR output)
    {
#if defined(__DAV_C220_VEC__)
        constexpr int LaneRows = TM / 2;
        // Process each lane's rows in stripes so the dequantization and
        // activation chain shares its dependent vector barriers across more
        // rows while staying inside the 192 KiB UB budget. 384-row tiles
        // (LaneRows=96) keep 32 (SwiGLU) / 48 (non-SwiGLU); 320-row tiles
        // (LaneRows=80) pick the largest divisor that fits (40).
        constexpr int Stripe = SwiGLU ? (LaneRows % 32 == 0 ? 32
                                          : LaneRows % 40 == 0 ? 40
                                          : LaneRows % 20 == 0 ? 20 : LaneRows)
                                      : (LaneRows % 48 == 0 ? 48
                                         : LaneRows % 40 == 0 ? 40
                                         : LaneRows % 24 == 0 ? 24 : LaneRows);
        constexpr int Elements = Stripe * TN;
        constexpr int Quarters = TN / 64;
        static_assert(LaneRows % Stripe == 0 && LaneRows % 8 == 0);
        const int core = GetBlockIdx() / GetTaskRation();
        const int lane = GetSubBlockIdx();
        const int rowBase = lane * LaneRows;
        GlobalTensor<int32_t> slots;
        slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(staging)
                              + core * W8a8Slots * SlotStride);
        GlobalTensor<float> rows, channels;
        rows.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rowScales));
        channels.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(channelScales));
        GlobalTensor<bfloat16_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));

        TPipe pipe;
        TQue<QuePosition::VECIN, 2> accQ;
        TQue<QuePosition::VECIN, 1> scaleQ;
        TQue<QuePosition::VECOUT, 2> outQ;
        TBuf<TPosition::VECCALC> gateBuffer, upBuffer, workBuffer, gateBfBuffer, upBfBuffer;
        TBuf<TPosition::VECCALC> scalesBuffer;
        pipe.InitBuffer(accQ, 2, (SwiGLU ? 2 : 1) * Elements * sizeof(int32_t));
        pipe.InitBuffer(scaleQ, 1, ((SwiGLU ? 2 : 1) * TN + LaneRows) * sizeof(float));
        pipe.InitBuffer(outQ, 2, Elements * sizeof(bfloat16_t));
        pipe.InitBuffer(gateBuffer, Elements * sizeof(float));
        pipe.InitBuffer(workBuffer, Elements * sizeof(float));
        if constexpr (SwiGLU) {
            pipe.InitBuffer(upBuffer, Elements * sizeof(float));
            pipe.InitBuffer(gateBfBuffer, Elements * sizeof(bfloat16_t));
            pipe.InitBuffer(upBfBuffer, Elements * sizeof(bfloat16_t));
        }
        pipe.InitBuffer(scalesBuffer, Stripe * 8 * sizeof(float));
        auto gate = gateBuffer.Get<float>();
        auto work = workBuffer.Get<float>();
        LocalTensor<float> up;
        LocalTensor<bfloat16_t> gateBf, upBf;
        if constexpr (SwiGLU) {
            up = upBuffer.Get<float>();
            gateBf = gateBfBuffer.Get<bfloat16_t>();
            upBf = upBfBuffer.Get<bfloat16_t>();
        }
        (void)up;
        (void)gateBf;
        (void)upBf;
        auto scales = scalesBuffer.Get<float>();

        int wave = 0;
        for (int tile = core; tile < Tiles; tile += W8a8Blocks, ++wave) {
            const int slot = wave % W8a8Slots;
            const int row = (tile % RowTiles) * TM;
            const int col = (tile / RowTiles) * TN;
            auto s = scaleQ.AllocTensor<float>();
            DataCopy(s, channels[col], TN);
            if constexpr (SwiGLU) {
                DataCopy(s[TN], channels[OutWidth + col], TN);
            }
            DataCopyPad(s[(SwiGLU ? 2 : 1) * TN], rows[row + rowBase],
                        DataCopyExtParams{1, uint32_t(LaneRows * sizeof(float)), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            scaleQ.EnQue(s);
            CrossCoreWaitFlag(W8a8Ready + slot);
            s = scaleQ.DeQue<float>();
            const int slotOffset = slot * SlotStride;
            const int rowScaleBase = (SwiGLU ? 2 : 1) * TN;
            for (int r = 0; r < LaneRows; r += Stripe) {
                const int globalRow = row + rowBase + r;
                auto acc = accQ.AllocTensor<int32_t>();
                DataCopy(acc, slots[slotOffset + (rowBase + r) * TN], Elements);
                if constexpr (SwiGLU) {
                    DataCopy(acc[Elements],
                             slots[slotOffset + TileElements + (rowBase + r) * TN], Elements);
                }
                accQ.EnQue(acc);
                acc = accQ.DeQue<int32_t>();
                Cast(gate, acc, RoundMode::CAST_NONE, Elements);
                if constexpr (SwiGLU) {
                    Cast(up, acc[Elements], RoundMode::CAST_NONE, Elements);
                }
                accQ.FreeTensor(acc);
                PipeBarrier<PIPE_V>();
                for (int q = 0; q < Quarters; ++q) {
                    Mul(gate[q * 64], gate[q * 64], s[q * 64], 64, Stripe,
                        {1, 1, 1, TN / 8, TN / 8, 0});
                    if constexpr (SwiGLU) {
                        Mul(up[q * 64], up[q * 64], s[TN + q * 64], 64, Stripe,
                            {1, 1, 1, TN / 8, TN / 8, 0});
                    }
                }
                Brcb(scales, s[rowScaleBase + r], Stripe / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                for (int q = 0; q < Quarters; ++q) {
                    Mul(gate[q * 64], gate[q * 64], scales, 64, Stripe,
                        {1, 1, 0, TN / 8, TN / 8, 1});
                    if constexpr (SwiGLU) {
                        Mul(up[q * 64], up[q * 64], scales, 64, Stripe,
                            {1, 1, 0, TN / 8, TN / 8, 1});
                    }
                }
                PipeBarrier<PIPE_V>();
                auto out = outQ.AllocTensor<bfloat16_t>();
                if constexpr (SwiGLU) {
                    // QuantMatmulV4 rounds each projection to BF16 before SwiGLU.
                    Cast(gateBf, gate, RoundMode::CAST_RINT, Elements);
                    Cast(upBf, up, RoundMode::CAST_RINT, Elements);
                    PipeBarrier<PIPE_V>();
                    Cast(gate, gateBf, RoundMode::CAST_NONE, Elements);
                    Cast(up, upBf, RoundMode::CAST_NONE, Elements);
                    PipeBarrier<PIPE_V>();
                    Muls(work, gate, -1.0f, Elements);
                    PipeBarrier<PIPE_V>();
                    Exp(work, work, Elements);
                    PipeBarrier<PIPE_V>();
                    Adds(work, work, 1.0f, Elements);
                    PipeBarrier<PIPE_V>();
                    Div(gate, gate, work, Elements);
                    PipeBarrier<PIPE_V>();
                    Cast(gateBf, gate, RoundMode::CAST_RINT, Elements);
                    PipeBarrier<PIPE_V>();
                    Cast(gate, gateBf, RoundMode::CAST_NONE, Elements);
                    PipeBarrier<PIPE_V>();
                    Mul(gate, gate, up, Elements);
                    PipeBarrier<PIPE_V>();
                }
                Cast(out, gate, RoundMode::CAST_RINT, Elements);
                outQ.EnQue(out);
                out = outQ.DeQue<bfloat16_t>();
                const DataCopyParams store{uint16_t(Stripe), uint16_t(TN / 16), 0,
                                           uint16_t((OutWidth - TN) / 16)};
                DataCopy(dst[globalRow * OutWidth + col], out, store);
                outQ.FreeTensor(out);
                PipeBarrier<PIPE_V>();
            }
            scaleQ.FreeTensor(s);
            if (tile + W8a8Slots * W8a8Blocks < Tiles) {
                CrossCoreSetFlag<W8a8IntraCore, PIPE_MTE2>(W8a8Released + slot);
            }
        }
#endif
    }
};
} // namespace
