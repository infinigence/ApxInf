# Experimental Qualcomm HTP backend

`apxinf-htp` executes a bounded graph on Android arm64 with Hexagon v79
(cDSP, e.g. Snapdragon 8 Elite). The device library contains ApxInf's own
operators and graph executor. The host uses Qualcomm FastRPC, not GGML,
llama.cpp, QNN, or a CPU model fallback.

## Build

On a Linux build host, install the Android Rust target `aarch64-linux-android`,
the Android NDK r28c, and Qualcomm Hexagon SDK 6.7.0.0 with Hexagon Tools
21.0.04. Use the vendor SDK only as a toolchain and FastRPC/QuRT ABI source.

```sh
export HEXAGON_SDK_ROOT=/path/to/6.7.0.0
export APXINF_ANDROID_NDK_BIN=/path/to/ndk/toolchains/llvm/prebuilt/linux-x86_64/bin
bash crates/apxinf-htp/build-android.sh
```

The script builds the Android `apxinf` CLI with the non-default `android-htp`
feature, compiles the in-tree IDL and v79 DSP skeleton, runs portable operator
checks, and audits ELF dependencies and symbols. It writes to
`devlocal/snapdragon-attention/android-build` unless `APXINF_HTP_OUT` is set.
Neither the Qualcomm SDK nor generated objects are vendored. The Android link
uses the SDK stub; at deployment it must load the compatible stock vendor
`libcdsprpc.so` from the phone.

## Run MiniCPM5-2B

Use the official OpenBMB `MiniCPM5-2B-Q4_K_M.gguf` and the matching official HF
`tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`. Place the
weight file (or a symlink to it) and these sidecars in the same directory on the
phone. Use a private deployment directory for `apxinf`, `libapxgraph_skel.so`
and a symlink `libcdsprpc.so` to the phone's `/vendor/lib64/libcdsprpc.so`.
Point `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` at the deployment directory,
not the whole vendor library directory. This shell deployment requires device
firmware that allows the SDK's unsigned cDSP application domain. If the domain
or module cannot open, the loader fails; no device policy changes are required
or performed by ApxInf.

On the phone, from the deployment directory:

```sh
LD_LIBRARY_PATH="$PWD" ADSP_LIBRARY_PATH="$PWD" ./apxinf generate \
  --device htp --model-name minicpm5 --model MiniCPM5-2B-Q4_K_M.gguf \
  --greedy --max-tokens 12 --chat-options '{"enable_thinking":false}' \
  --prompt 'What is 17 plus 25? Answer in one short sentence.'
```

The Rust entry is `AutoModel::load_model(Device::Htp, gguf_path, &options)`
with `options.model_name = Some("minicpm5".into())`. Do not pass a dtype
override: Q4_K/Q6_K/F32 tensor types are read from the checkpoint. The GGUF
architecture tag is `llama`, which is not used to select the implementation.

## On-device state contract test

Build the opt-in Android integration test with the same SDK/linker environment
as the CLI (the native RPC archive and SDK stub must already be built):

```sh
cargo test --locked --release --target aarch64-linux-android \
  -p apxinf-model --features android-htp --test htp_minicpm5_device --no-run
```

Deploy the resulting test executable beside the same `libapxgraph_skel.so` and
stock `libcdsprpc.so` symlink. Set `APXINF_MINICPM5_GGUF` to the checkpoint path,
then run `--ignored --test-threads=1 --nocapture --exact
minicpm5_native_htp_forward_reset_prefill` with the same `LD_LIBRARY_PATH` /
`ADSP_LIBRARY_PATH` as the CLI. Require **one passing test**, not merely exit
code zero: a non-Android build contains no device test.

The state test checks full forward versus incremental output, reset and output
ownership, a 65-token forward/prefill across the 64-token RPC boundary, complete
input rejection before KV mutation, and single-live-graph lifetime. Because the
batched and single-token projection paths intentionally differ in arithmetic
(see Scope), batched full-forward rows versus per-token decode rows use the
pre-registered Gate 2 tolerance (`rel_l2 <= 0.15`, `cosine >= 0.990`, logged as
`HTP_DECODE_TOLERANCE_PASS`), while the prefill suffix, 65-token chunked
forward/decode agreement and the 64+1 suffix remain bitwise. The
`minicpm5_native_htp_length_contracts` test covers lengths 27/33/64/128:
prefill last row equals the full-forward last row bitwise; a prefix prefill
followed by one decode step is bitwise at `len % 64 == 1` and Gate 2 tolerant
otherwise (`HTP_LENGTH_CONTRACT_PASS`, `HTP_BATCH_TOLERANCE_PASS`). To compare
its public four-row FP32 logits with serial execution, run `--ignored
--test-threads=1 --nocapture --exact minicpm5_native_htp_worker_fingerprint`
with `APXINF_HTP_HVX_WORKERS=1`; require one passing test and matching
`HTP_PUBLIC_LOGITS_FNV` markers (the current fingerprint is
`3e46e326f6954325` with the default HMX prefill path and `99f6b69a0e66a6af`
with `APXINF_HTP_HMX=0`; arithmetic-changing kernels or layouts replace it,
and the opt-in Q8 gate layout has a different value). Use `APXINF_HTP_TRACE=1` to
confirm which worker count was actually admitted. These are state and
same-kernel tests, not an independent model-accuracy or performance
qualification.

## Scope

- Text only, one live graph per process, one sequence, and 512 total tokens
  including generation. Full-logits requests are capped at 64 tokens
  (`MAX_BATCH`); cache-only and last-row requests allow 128 (`WIDE_BATCH`).
  MiniCPM5 prefill uses wide chunks for exact multiples of `WIDE_BATCH`.
  Otherwise the first and final chunks keep the narrow schedule and pairs of
  intermediate cache-only chunks share one wide projection pass.
- `htp_minicpm5` validates the checkpoint and chooses the graph. `apxinf-htp`
  owns mappings, dispatch, the FP16 KV cache, and all graph kernels. Only
  final logits return to host F32 tensors for the shared ApxInf sampler.
- Uses HVX QFloat for packed-weight projection and attention. MiniCPM5 splits
  the FFN gate/up/down, attention Q/O and vocabulary output projections across
  HVX workers; K/V use the row-parallel batch path during multi-token prefill.
  Multi-token prefill batches the prefix of a chunk over the same tape: each
  packed weight block is decoded once and reused for all tokens in the batch,
  while RoPE/KV, GQA, normalization, residual/SwiGLU and embedding gather
  still run per token. The requested vocabulary head suffix runs only for the
  requested output token of each chunk; non-final prefill chunks skip it with
  graph mode 3 (`APX_NO_LOGITS`).
- Prefill and decode fast paths are implemented in this crate (no GGML,
  llama.cpp, or QNN runtime dependency):
  * Multi-token layout4 prefill projections with `cols` 2048/6144, `rows` a
    multiple of 32, `tokens` 2–64 and Q4_K/Q6_K weights use the HMX fp16 path
    by default: UDMA double-buffers compact weight tiles into VTCM, the HVX
    pool dequantizes them to fp16 spatial-major, a dedicated HMX worker runs
    the fp16 tile matmuls (`hmx_kernels.S`), and the HVX pool converts the
    result back to FP32. Requests above 32 tokens allocate two 32-token
    activation and output halves in VTCM and reuse each dequantized weight
    chunk across both halves; <=32-token requests keep the single-half layout
    byte-for-byte. Buffers occupy the lower VTCM region above the six
    tile slots. Any HMX/VTCM/DMA failure falls back to the existing HVX tile
    path for that call; set `APXINF_HTP_HMX=0` to force the legacy path
    (`1` or unset enables HMX). HMX fp16 arithmetic changes logits within the
    Gate 2 tolerance and replaces the public-logits fingerprint.
  * `APXINF_HTP_FUSE_UP=1` opts into the FP16 HMX Up + SwiGLU writeback
    epilogue for a validated, adjacent 2048×6144 Q4_K layout4 Gate/Up/SwiGLU
    sequence. It consumes Up directly from VTCM using the same FP32 SwiGLU
    arithmetic, without a separate Up FP32 write or additional weight storage.
    It applies to multi-token batches only when the tape does not read Up
    again and FP16 HMX is available. Otherwise the original
    operations run.
  * `APXINF_HTP_FUSE_GATE_UP=1` tries the same sequence with both FP16
    outputs in VTCM. It reserves an additional 384 KiB per 32-token tile
    (up to 1.5 MiB) and replans the compact weight chunks within the remaining
    space. The shared DMA/dequant/HMX pipeline starts loading Up weights
    while Gate is still in flight, without changing the tile split or the two
    FP16 outputs. It writes only the final FP32 SwiGLU result. If the
    double-buffered plan or either projection cannot run, it retries the
    normal Gate path followed by single-Up fusion, then unfused Up/SwiGLU
    if needed. Neither toggle affects decode. Leave both unset or
    set both to `0` for the default unfused path.
  * GQA uses an HVX kernel over the grouped KV cache for prefill and decode.
  * SwiGLU uses a Cody-Waite ln2 split, a degree-6 exp polynomial and three
    Newton reciprocal iterations; `ops_test.c` enforces the element-wise
    tolerance against the FP32 reference.
  * Batched packed-weight projections use per-token, per-32-group symmetric
    int8-quantized activations with integer HVX dot products and FP32 group
    dequantization for Q4_K/Q6_K shapes whose columns are a multiple of 256
    (up to 6144). Other shapes keep the per-row FP32 kernels.
  * Single-token decode of Q4_K projections uses layout 3: weights are stored
    in the code-first C1 layout (same 144 bytes per 256-element block, no extra
    weight memory) and the per-row `apx_linear_q8_c1` HVX kernel quantizes
    activations per 32-element group and evaluates four output rows per tile
    with integer dot products. By default, all Q4_K q/k/o/gate/up projections
    and Q4_K down projections use layout 3; K is split across the HVX workers
    like the other projections, and the packed activation is reused by
    consecutive projections with the same input (`pack_cache`), invalidated by
    any intervening non-linear op or batch call. Multi-token prefill with
    layout 3 routes to the existing C1 q4int batch kernel, so its arithmetic
    and public-logits fingerprint are unchanged. Single-token decode arithmetic
    changes, so decode logits differ from layout 0 within the pre-registered
    Gate 2 tolerance (`ops_test.c` and host/device tests cover both the scalar
    reference and bitwise agreement with the converted-header path).
    projections with the same input (`pack_cache`), invalidated by any
    intervening non-linear op or batch call. Multi-token prefill with layout 3
    routes to the existing C1 q4int batch kernel, so its arithmetic and
    public-logits fingerprint are unchanged. Single-token decode arithmetic
    changes, so decode logits differ from layout 0 within the pre-registered
    Gate 2 tolerance (`ops_test.c` and host/device tests cover both the scalar
    reference and bitwise agreement with the converted-header path).
  * The Q4_K header layout (layout 2, enabled only with
    `APXINF_HTP_QUANT_GATE=1`) is an opt-in alternative for the gate
    projection; it has not passed all token-id/PPL qualification gates and is
    not the default.
  Batched activations use a bounded per-graph buffer and fall back to
  sequential tokens when the plan does not fit. Batch-only helpers have
  hidden visibility and are defined last in `ops.c` so existing kernel
  addresses and layout stay unchanged.
- The RPC thread counts as one worker. The per-request default is up to six
  HVX workers; if extra cDSP threads or HVX contexts cannot be acquired, the
  request runs on the available cDSP workers, never on the CPU. Set
  `APXINF_HTP_HVX_WORKERS=1` for a serial comparison (valid values 1–6).
  Set `APXINF_HTP_TRACE=1` to log the actual worker count and graph/RPC timing.
  Set `APXINF_HTP_HMX=0` to force the legacy HVX prefill path.
- This changes the versioned host/DSP ABI; always deploy the CLI and skeleton
  from the same build.
- The user-facing path is the Rust API and Android CLI, not Python or server
  device auto-selection.
