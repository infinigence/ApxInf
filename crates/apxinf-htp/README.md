# Experimental Qualcomm HTP backend

`apxinf-htp` executes a bounded, model-neutral graph on Android arm64 with
Hexagon v79 (cDSP, e.g. Snapdragon 8 Elite / SM8750). The device library
contains ApxInf's own operators and graph executor. The host uses Qualcomm
FastRPC, not GGML, llama.cpp, QNN, or a CPU model fallback.

## Build

On a Linux or macOS build host with the Android Rust target
`aarch64-linux-android`, Android NDK r28c, and Qualcomm Hexagon SDK 6.7.0.0
with Hexagon Tools 21.0.04 (used only as a toolchain and FastRPC/QuRT ABI
source):

```sh
export HEXAGON_SDK_ROOT=/path/to/6.7.0.0
export APXINF_ANDROID_NDK_BIN=/path/to/ndk/toolchains/llvm/prebuilt/linux-x86_64/bin
bash crates/apxinf-htp/build-android.sh
```

The script builds the Android `apxinf` CLI with the non-default `android-htp`
feature, compiles the in-tree IDL and v79 DSP skeleton, runs portable operator
checks (`ops-test`), and audits ELF dependencies and symbols. It writes to
`devlocal/snapdragon-attention/android-build` unless `APXINF_HTP_OUT` is set.
Neither the Qualcomm SDK nor generated objects are vendored. At deployment the
binary loads the compatible stock vendor `libcdsprpc.so` from the phone.

## Run MiniCPM5-2B

Use the official OpenBMB `MiniCPM5-2B-Q4_K_M.gguf` and the matching official HF
`tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja`. Place the
weight file (or a symlink to it) and these sidecars in the same directory on the
phone. Use a private deployment directory for `apxinf`, `libapxgraph_skel.so`,
and a symlink `libcdsprpc.so` pointing to `/vendor/lib64/libcdsprpc.so`. Point
`LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` at the deployment directory, not the
whole vendor library directory.

```sh
LD_LIBRARY_PATH="$PWD" ADSP_LIBRARY_PATH="$PWD" ./apxinf generate \
  --device htp --model-name minicpm5 --model MiniCPM5-2B-Q4_K_M.gguf \
  --max-context 512 --greedy --max-tokens 16 \
  --chat-options '{"enable_thinking":false}' \
  --prompt 'What is 17 plus 25? Answer in one short sentence.'
```

Use `--prompt-file <path>` for long prompts (up to `--max-context 131072`) to
avoid shell/ARG_MAX limits. Do not pass `--dtype`: Q4_K/Q6_K/F32 tensor types
are read directly from the checkpoint. The Rust entry is
`AutoModel::load_model(Device::Htp, gguf_path, &options)` with
`options.model_name = Some("minicpm5".into())`. `LoadOptions::max_context` is
supported on `Device::Htp` (`1..=131072`) and rejected on other devices.

## On-device contract tests

Build the opt-in Android integration test with the same SDK/linker environment:

```sh
cargo test --locked --release --target aarch64-linux-android \
  -p apxinf-model --features android-htp --test htp_minicpm5_device --no-run
```

Deploy the test executable beside `libapxgraph_skel.so` and the `libcdsprpc.so`
symlink, set `APXINF_MINICPM5_GGUF` (and `APXINF_MINICPM5_TOKENIZER` /
`APXINF_MINICPM5_PPL_TEXT` for PPL and prefix-cache tests), and run with
`--ignored --test-threads=1 --nocapture`. Require passing test counts, not
merely exit status zero (non-Android builds contain no device test):

- `minicpm5_native_htp_worker_fingerprint`: confirms deterministic 4-row
  public FP32 logits (`HTP_PUBLIC_LOGITS_FNV=8c46afde9111be6f` with the default
  layout 5 / W8A8 INT-HMX path).
- `minicpm5_native_htp_length_contracts`: checks lengths 27/33/64/128 full
  forward vs last-row prefill and prefix+decode contracts.
- `minicpm5_native_htp_forward_reset_prefill`: checks reset, output ownership,
  input rejection before KV mutation, 65-token and 257-token boundaries, 513
  rejection, and single-live-graph lifetime.
- `minicpm5_native_htp_ppl_512` and `minicpm5_native_htp_ppl_corpus`: evaluate
  per-token NLL/PPL over UTF-8 corpora (use `APXINF_MINICPM5_PPL_MAX_LEN=2048`
  for 2K context checks).
- `minicpm5_native_htp_prefix_cache_equivalence`: verifies O(1) shared-prefix
  KV reuse and multi-turn conversation continuity against cold prefill.

## Scope and architecture

- Text only, one live graph per process, one sequence, runtime context
  `1..=131072` (`--max-context`, default `512`).
- `MAX_BATCH = 64` for full-logits `forward`; `WIDE_BATCH = 512` for last-row
  `prefill`, cache-only `forward_prefix`, and greedy `forward_argmax_batch`.
- **Weight layout and disk cache**: default layout 5 zero-bloat 32-row tiles
  with pre-transposed Q6 `qh` and offline W8A8 metadata (`sc`, `dw`, 4-bank
  bias). Repacked shards are optionally cached on disk in `.apxhtp` format v3
  (validated by magic, version, GGUF size, head/mid/tail sample hash, full
  graph layout hash, and shard sizes; written atomically via a PID-scoped temp
  file). Override with `APXINF_HTP_CACHE=<path>` or disable with `=0`.
- **KV cache and long context**: full FP16 KV cache. Contexts above 512 use
  external DMA-BUF shards; contexts above 32K default to progressive allocation
  (32K initial, growing to 64K/128K on demand with `DMA_BUF_SYNC_READ` +
  `DMA_BUF_SYNC_WRITE` bracketing and checked slice copies; set
  `APXINF_HTP_KV_EAGER=1` to allocate full capacity upfront). Contexts exceeding
  the static cDSP VA budget use partial pinning plus an async ping-pong
  double-buffered swapper (`APXINF_HTP_ASYNC_SWAP=1`, `APXINF_HTP_PIN_LAYERS`
  optional override).
- **Prefill fast paths**: W8A8 INT-HMX paired 64x64 matmuls over layout 5
  tiles (`hmx_w8a8.c` + `hmx_kernels.S`) with VTCM `lt_hf` Down projection,
  half-streamed Gate+Up (`og=16`, fused `w8_pack_pass2_hf_split`), QKV epilogue
  fusion, and split-256 Q with Half-VTCM/Half-DDR handoff. FlashAttention-2 uses
  4-slot ring prefetch, causal vectorization, and `vlut16` `exp2`.
- **Decode fast paths**: HVX layout 5 integer-dot kernels with activation pack
  reuse, fused decode glue (`RMS + QKV`, `GU + SwiGLU + Down pack`), split-KV
  GQA, and direct 4-byte device argmax (`ARGMAX_LOGITS`) for greedy decoding.
- **Diagnostics and toggles**:
  - `APXINF_HTP_HVX_WORKERS=1..6` (default 6; RPC thread counts as 1 worker).
  - `APXINF_HTP_TRACE=1` logs load/cache/KV mode, worker counts, and RPC times.
  - `APXINF_HTP_PROF=1` enables cDSP qtimer stage counters (`PROF_READ`).
  - `APXINF_HTP_HMX=0`, `APXINF_HTP_HMX_GQA=0`, `APXINF_HTP_W8A8=0`,
    `APXINF_HTP_FUSE_GATE_UP=0`, `APXINF_HTP_PREFIX_CACHE=0` disable individual
    fast paths for paired debugging.
- Always deploy `apxinf` and `libapxgraph_skel.so` from the same build (ABI 2).
- The user-facing path is the Rust API and Android CLI, not Python or server
  device auto-selection.
