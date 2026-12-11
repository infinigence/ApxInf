# MiniCPM5 on CUDA

This CUDA-specific module owns the MiniCPM5-2B architecture, packed QKV /
gate-up weights, an eager prefill workspace, and a fixed-profile decode CUDA
Graph. It lives in `cuda_minicpm5/` and must not import another family
directory. Load through `AutoModel` with `model_name` `minicpm5`,
`cuda_minicpm5`, or `minicpm5-cuda` and `Device::Cuda(0)`. The official
checkpoint identifies itself as `llama`; explicit family selection prevents
another Llama checkpoint from being admitted accidentally.

## Module owners

| File | Responsibility |
| --- | --- |
| `config.rs` | Official 2B geometry, nested RoPE θ, admission |
| `weights.rs` | Checkpoint key map, packed QKV / gate_up, fused SwiGLU interleave |
| `model.rs` | `LlmTrait`: forward order, `prefill` last-row logits, decode Graph vs prefill workspace |
| `prefill.rs` | Grow-to-fit activations, fused RoPE+KV append, FA2/FMHA, fused SwiGLU |
| `decode_graph.rs` | One-token workspace, capture, replay |
| `backend.rs` | cuda-new seam |
| `golden.rs` | Ignored C2 golden (`APXINF_MINICPM5_CHECKPOINT` / `APXINF_MINICPM5_GOLDEN`) |

## Checkpoint and geometry

Supported checkpoint: official `openbmb/MiniCPM5-2B` BF16 export. Config
validation requires 42 layers, hidden 2048, FFN 6144, GQA 16/2, `head_dim` 128,
vocab 130560, unscaled NeoX RoPE θ=5e6, untied head, EOS `[1, 130073]`.
Transformers 5.6.2 stores θ on `rope_scaling` / `rope_parameters` rather than a
top-level `rope_theta`; `config.rs` reads that nested field.

Admitted precision is `auto` / `bf16` only. Rejected: Metal/DSpark variants,
VLA/calibration overrides, auxiliary assets, images, HIP/Metal/CPU devices.

Total context capacity is 65792 tokens (65536 prompt + 256 reserved output),
capped by `max_position_embeddings`. KV is head-major
`[kv_heads, capacity, head_dim]` per layer.

## Runtime contract

`LlmTrait::forward` returns `[input_tokens, vocabulary]` logits. Generation
`prefill` consumes the prompt from position 0 and returns only the last row
`[1, vocabulary]`, applying `lm_head` to that row. `seq_len == 1` uses the
family CUDA Graph; longer sequences use the eager prefill workspace.

Decode pads packed QKV and `wo` activations to 8 rows so cuBLAS uses Ampere
tensor GEMM instead of `gemvNSP`; RMS / RoPE / residual / lm_head still consume
row 0. Decode attention uses `runtime::attention::flash_split_into`: the KV
range is split across blocks, and one block serves a whole GQA group. Partials
live in the zero-initialized decode workspace. Set `APXINF_NO_GRAPH=1` to replay
the same decode kernels eagerly. `prewarm_decode` captures the graph for the
requested prefix plus reserved output.

Prefill reuses a grow-to-fit activation workspace. Packed QKV is split with
fused RoPE and head-major K/V append. Attention is
`runtime::attention::sdpa_prefill_into`:

- Orin (`sm_87`): BF16 FA2 reads the head-major cache by stride (no gather).
- Thor (`sm_110`), `head_dim == 128`, full causal prefill (`Tq == Tk`): CUTLASS
  FMHA `apxinf_attention_d128_causal_head_major_sm110`. Partial prefills and
  other head sizes keep FA2. `APXINF_PREFILL_FMHA_SM110=0` forces FA2.

MLP gate/up uses L3 `ops::gemm_swiglu` with `GemmWeightLayout::GateUpPairs`
(pair width 256) when `seq` is a multiple of 256. The SM110 CUTLASS candidate
covers MiniCPM5 `K=2048`, logical `N=6144`, tile-aligned `M`. On Orin the
interleaved layout has no CUTLASS candidate; cublasLt may accept short `M` and
otherwise the family sticky-falls back to packed `gate_up` + `silu_mul`
(`APXINF_MINICPM5_FUSED_SWIGLU=0` forces the packed path). Residual+RMSNorm is
fused across layers on BF16.

The model layer does not branch on `sm_110`. GPU selection stays in
`apxinf-cuda-new`.

## Verification

Ignored C2 golden `golden_eager_graph_prefill_match_c2`: eager vs Graph token
ids identical; last-row logits cosine ≥ 0.999 and relative L2 ≤ 0.05 against
the private golden npy. Wall-clock evidence for Orin and Thor stays in the
private port workspace, not this tree.

```sh
apxinf generate --model /path/to/MiniCPM5-2B --model-name minicpm5 \
  --device cuda --dtype bf16 --greedy --max-tokens 256 \
  --chat-options '{"enable_thinking":false}' --prompt 'Explain binary search.'

cargo run -p apxinf-model --features cuda --release --example minicpm5_profile -- \
  /path/to/MiniCPM5-2B --phase prefill --prompt-len 2048
```

`minicpm5_profile` brackets prefill or decode with `cudaProfilerStart/Stop` for
nsys/ncu. Tool XML `<function>` / `<param>` tags are preserved by the shared
CLI; do not strip them.
