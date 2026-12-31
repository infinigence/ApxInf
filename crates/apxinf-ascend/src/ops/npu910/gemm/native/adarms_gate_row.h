#pragma once

constexpr uint32_t kAdaGateCols = 1024;
struct AdaRmsGateRow {
    TBuf<TPosition::VECCALC> styleBuf, vectorsBuf;
    // The style segments are invariant across rows. Reuse their BF16 staging for casts.
    LocalTensor<float> f, r, g, scale, shift, square, reduced;
    LocalTensor<bfloat16_t> scratch;

    __aicore__ inline void Init(TPipe &pipe, GlobalTensor<bfloat16_t> gate,
                                GlobalTensor<bfloat16_t> style) {
        pipe.InitBuffer(styleBuf, 3 * kAdaGateCols * sizeof(bfloat16_t));
        pipe.InitBuffer(vectorsBuf, 7 * kAdaGateCols * sizeof(float));
        auto staging = styleBuf.Get<bfloat16_t>();
        auto vectors = vectorsBuf.Get<float>();
        f = vectors;
        r = vectors[kAdaGateCols];
        g = vectors[2 * kAdaGateCols];
        scale = vectors[3 * kAdaGateCols];
        shift = vectors[4 * kAdaGateCols];
        square = vectors[5 * kAdaGateCols];
        reduced = vectors[6 * kAdaGateCols];
        scratch = staging;
        DataCopy(staging, gate[2 * kAdaGateCols], kAdaGateCols);
        DataCopy(staging[kAdaGateCols], style, 2 * kAdaGateCols);
        PipeBarrier<PIPE_ALL>();
        Cast(g, staging, RoundMode::CAST_NONE, kAdaGateCols);
        Cast(scale, staging[kAdaGateCols], RoundMode::CAST_NONE, kAdaGateCols);
        Cast(shift, staging[2 * kAdaGateCols], RoundMode::CAST_NONE, kAdaGateCols);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RunSplit(LocalTensor<float> partials, LocalTensor<bfloat16_t> residual,
                                    LocalTensor<bfloat16_t> hidden,
                                    LocalTensor<bfloat16_t> normalized, float eps) {
        Add(f, partials, partials[kAdaGateCols], kAdaGateCols);
        PipeBarrier<PIPE_V>();
        // Preserve the BF16 projection rounding before multiplying by the gate.
        Cast(scratch, f, RoundMode::CAST_RINT, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Run(scratch, residual, hidden, normalized, eps);
    }

    __aicore__ inline void Run(LocalTensor<bfloat16_t> input, LocalTensor<bfloat16_t> residual,
                               LocalTensor<bfloat16_t> hidden,
                               LocalTensor<bfloat16_t> normalized, float eps) {
        Cast(f, input, RoundMode::CAST_NONE, kAdaGateCols);
        Cast(r, residual, RoundMode::CAST_NONE, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Mul(f, f, g, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(scratch, f, RoundMode::CAST_RINT, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(f, scratch, RoundMode::CAST_NONE, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Add(f, f, r, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        // The norm consumes the same rounded hidden values that the caller receives.
        Cast(hidden, f, RoundMode::CAST_RINT, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(f, hidden, RoundMode::CAST_NONE, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Mul(square, f, f, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduced, square, square, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        float inv = 1.0f / sqrt(reduced.GetValue(0) / kAdaGateCols + eps);
        Muls(f, f, inv, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(scratch, f, RoundMode::CAST_RINT, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(f, scratch, RoundMode::CAST_NONE, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Mul(square, f, scale, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(scratch, square, RoundMode::CAST_RINT, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(square, scratch, RoundMode::CAST_NONE, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Add(square, square, f, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(scratch, square, RoundMode::CAST_RINT, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(square, scratch, RoundMode::CAST_NONE, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Add(f, square, shift, kAdaGateCols);
        PipeBarrier<PIPE_V>();
        Cast(normalized, f, RoundMode::CAST_RINT, kAdaGateCols);
    }
};
