# MiniCPM5 on CUDA

This CUDA-specific module owns the MiniCPM5-2B architecture, packed QKV /
gate-up weights, and a fixed-profile decode CUDA Graph. It loads through
`AutoModel` with `model_name` `minicpm5`, `cuda_minicpm5`, or `minicpm5-cuda`
and `Device::Cuda(0)`. The official checkpoint identifies itself as `llama`;
explicit family selection prevents another Llama checkpoint from being
admitted accidentally.

The supported checkpoint is the official `openbmb/MiniCPM5-2B` BF16 export
(42 layers, hidden 2048, FFN 6144, GQA 16/2, `head_dim` 128, vocab 130560,
unscaled NeoX RoPE θ=5e6, untied head, EOS `[1, 130073]`). Transformers 5.6.2
stores θ on `rope_scaling` / `rope_parameters` rather than a top-level
`rope_theta`; `config.rs` reads that nested field.

`LlmTrait::forward` returns `[input_tokens, vocabulary]` logits. Generation
`prefill` consumes the prompt and returns only the last row `[1, vocabulary]`,
applying `lm_head` to that row. Prefill reuses a grow-to-fit activation
workspace with packed QKV / gate_up GEMMs and fused SiLU×up. Decode
(`seq_len == 1`) uses the family CUDA Graph workspace. Packed QKV and `wo`
activations are padded to 8 rows so cuBLAS uses Ampere tensor GEMM instead of
`gemvNSP`; RMS / RoPE / residual / lm_head still consume row 0. Decode
attention uses `runtime::attention::flash_split_into`: the KV range is split
across blocks by the device position, and one block serves a whole GQA group,
so each K/V row is read once per group. Its partials/counters live in the
zero-initialized decode workspace. Set `APXINF_NO_GRAPH=1` to replay the same
decode kernels eagerly.

```sh
apxinf generate --model /path/to/MiniCPM5-2B --model-name minicpm5 \
  --device cuda --dtype bf16 --greedy --max-tokens 256 \
  --chat-options '{"enable_thinking":false}' --prompt 'Explain binary search.'
```
