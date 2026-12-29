# MiniMax-H3 video and audio on Metal

Use the `mlx` feature on an Apple M5 Ultra (`applegpu_g17d`, Metal device 0).
This path loads the original `MiniMaxAI/MiniMax-H3` FL2VA checkpoint,
not the [CUDA ConvRot package](minimax-h3.md). It generates RGB video and
stereo audio from a prompt, optionally with a first frame and a last frame.
It does not run a Python model or an external inference engine.

## Run a clip

Set up the [native MLX SDK](mlx-backend.md#native-dependency-and-abi). Point
`H3_ROOT` at a local checkpoint directory that contains `FL2VA/`, or at
`FL2VA/` itself. Obtain the weights under the publisher's license. No weights
or reference media ship with the runtime.

```sh
export MLX_ROOT=/path/to/mlx-0.32.3
export DYLD_LIBRARY_PATH="$MLX_ROOT/lib"
export H3_ROOT=/path/to/MiniMax-H3
cargo run --release --locked -p apxinf-model --features mlx \
  --example minimax_h3_generate -- --metal --package "$H3_ROOT" \
  --prompt 'A paper boat drifts across a pond as rain begins to fall.' \
  --width 896 --height 512 --frames 22 --steps 20 --seed 42 --output pond
```

The example writes `pond.rgb` (row-major RGB8), `pond.pcm` (interleaved
little-endian `f32` stereo), and `pond.json` (actual dimensions and rates).
To make a playable MP4, use the dimensions from the JSON file:

```sh
ffmpeg -f rawvideo -pixel_format rgb24 -video_size 896x512 -framerate 24 -i pond.rgb \
  -f f32le -ar 32000 -ac 2 -i pond.pcm -map 0:v:0 -map 1:a:0 \
  -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k pond.mp4
```

To condition on an image, convert it to a single frame and append
`--first-rgb first.rgb` to the generation command. An optional `--last-rgb`
also requires a first frame. Each input is exactly `width * height * 3` bytes.

```sh
ffmpeg -i first.png -vf scale=896:512:flags=lanczos -frames:v 1 \
  -f rawvideo -pix_fmt rgb24 first.rgb
```

## Apply a style LoRA

Pass a local safetensors file with `--lora FILE`. The optional
`--lora-scale` defaults to 1. A scale of 0 validates the file and omits
the style update. Use the trigger words specified by the adapter author.

```sh
cargo run --release --locked -p apxinf-model --features mlx \
  --example minimax_h3_generate -- --metal --package "$H3_ROOT" \
  --lora "$H3_LORA" --lora-scale 0.8 \
  --prompt 'vh5tape, a red toy steam train on a wooden track beside a miniature pine tree.' \
  --width 512 --height 384 --frames 22 --steps 20 --seed 42 --output train
```

The default `--lora-layout comfyui` accepts fused adapters such as
[vh5tape](https://huggingface.co/KennethFal/vh5tape-vhs-lora-minimax-h3).
[ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733/comfy/ldm/minimax/model.py#L187)
stores all Q rows first, followed by all K rows and then all V rows.
The raw FL2VA shards group Q, K and V within each head. The loader reorders
the B factor to match the shards. For an adapter **already in raw shard
order**, pass `--lora-layout native` to skip this conversion. Both layouts
have the same dimensions. Earlier versions of this example assumed native
order for every style file.

A style can cover any subset of these projections.

| Module prefix | Block indices | Projections |
| --- | --- | --- |
| `diffusion_model.blocks.N` | 0–49 | `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2` |
| `diffusion_model.token_refiner.blocks.N` | 0–1 | Same four projections |

Each projection requires `.lora_A.weight` of shape `[rank, in]` and
`.lora_B.weight` of shape `[out, rank]`. The optional scalar `.alpha`
defaults to rank. Both style layouts use gate then value in `mlp.fc1`.
Supported dtypes are BF16, F16 and F32. Unknown tensors, incomplete pairs,
incompatible shapes and nonfinite values fail loading. The style slot is for
regular FL2VA updates. It cannot select a distilled sampler or adapt the text
encoder or VAEs.

## Use four-step Turbo

Set `H3_TURBO` to the local
[LightX2V FL2V Turbo 4-step v1.3 768p BF16 file](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/main/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors)
or its [ComfyUI export](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/main/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors).
The loader checks the published SHA-256 because adapter shapes alone cannot
identify the trained step count or distinguish FL2V and REF2V. Other versions,
repacked copies and eight-step files are unsupported. Follow the publisher's
[license](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/main/LICENSE).

```sh
cargo run --release --locked -p apxinf-model --features mlx \
  --example minimax_h3_generate -- --metal --package "$H3_ROOT" \
  --turbo-lora "$H3_TURBO" \
  --prompt 'A red sailboat glides past misty mountains at sunrise. Gentle waves lap against the hull.' \
  --width 1344 --height 768 --frames 124 --seed 731 --output sailboat
```

The example selects four Euler steps for `--turbo-lora` and 20 otherwise.
An explicit `--steps` must match. The four-step profile uses the
[recommended video shift of 6](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/57),
an audio shift of 3 and the [shared, evenly spaced grid](https://github.com/ModelTC/Minimax-H3-Turbo#note-on-shift)
with a terminal zero. The base profile keeps shifts 12 and 3. Changing the
sampler can change the composition, motion and sound even with a fixed seed.

The Diffusers export has 312 rank-128 pairs with alpha 8. The loader
interleaves the separate Q/K/V updates by head and swaps the value and
gate halves of `ff.net.0.proj` to recover the checkpoint's `mlp.fc1`.
Turbo always runs at strength 1. Add `--lora "$H3_LORA" --lora-scale 0.5`
to apply a style in the same request. Only the style uses `--lora-scale`.

For each target, MLX computes `strength * (alpha / rank) * (B @ A)` in
FP32, adds Turbo then style to the original FP32-expanded weight, and rounds
once to BF16. The DiT packs those rows into signed INT8. The token refiner
uses the merged BF16 matrices directly. The loader never rewrites the checkpoint.

## Switch adapters between requests

For Rust, pass the corresponding path in `LoadOptions.assets`. Use either
`"lora"` (ComfyUI) or `"lora_native"` (raw shard order) for one style, plus
an optional `"turbo_lora"` for acceleration. The style strength comes from
`model_variant`, for example `Some("lora:0.8".into())`. An omitted variant or
`auto` selects strength 1. Set `VideoRequest.steps` explicitly in Rust.

An existing model can replace or clear a slot through `video_mut()`.
The two style names address the same slot. A failed replacement keeps the
previous configuration. Each successful change drops the old packed layers.

```rust,ignore
let runtime = model.video_mut()?;
runtime.set_lora("turbo_lora", Some((turbo_path, 1.0)))?;
runtime.set_lora("lora", Some((style_path, 0.5)))?;
let styled = runtime.generate(&VideoRequest { steps: 4, ..request })?;
runtime.set_lora("lora", None)?;
let fast = runtime.generate(&VideoRequest { steps: 4, ..request })?;
runtime.set_lora("turbo_lora", None)?;
let original = runtime.generate(&VideoRequest { steps: 20, ..request })?;
```

Use `--cache-dit --repeat 3` for several requests in one process when memory
permits. The Rust equivalent is `weight_layout_budget_bytes: Some(18 << 30)`.
One set of 50 packed layers, scales and normalization vectors occupies
19,280,870,400 bytes (about 17.96 GiB) before allocator overhead. A smaller
budget than the actual tensor payload or the default `None` releases the
layers before decoding. The budget only covers retained DiT weights. Text
encoding, denoising workspaces, frame conditioning and decoding still need
additional memory. The cache is local to one loaded model.

## Request contract

- `AutoModel::load_model(Device::Metal(0), path, &LoadOptions::default())`
  detects `metal_minimax_h3` from `model_index.json`. The partition must
  identify `MiniMaxH3Pipeline` and `_minimax_h3.partition = fl2va`.
- Keep `tokenizer/`, `text_encoder/`, `transformer/`, `video_vae/` (including
  `source/model.safetensors`) and `audio_vae/` together. The loader opens
  metadata first; model stages load their weights when needed.
- Use `generate_video(&request)` or `generate_conditioned_video(&conditioned)`
  with `request.with_first_frame(rgb)` and optionally `with_last_frame(rgb)`.
  The caller decodes and resizes the input frames.
- Supply a nonempty prompt. The assembled prompt and vision spans must fit
  4,096 tokens. Use 4 steps with Turbo and 20 otherwise. Width and height must be multiples of
  32 between 256 and 1,920, with at most `1344 * 768` pixels.
- Requests from 5 to 362 frames round up to the next `5 + 17 * n` frame
  count. Five-frame requests require a 256-square canvas. Frame count and
  geometry checks do not guarantee that every size fits in memory.
- The caller owns the result. Read `GeneratedVideo.frames` for the actual
  frame count. The video rate is 24 fps. The audio rate is 32 kHz, with
  800 samples per channel for each 40 Hz audio latent. Audio and video
  durations can differ slightly because the latent count is rounded.

## Execution

The [model directory](../crates/apxinf-model/src/metal_minimax_h3/) keeps
weight preparation, scheduling and inference together. Image conditioning
uses both a tiled VAE encoder and a 27-layer vision encoder. The language
encoder streams 50 layers. Two refinement layers project its output for the
joint transformer.

The transformer prepares signed INT8 row weights and timestep modulation
tables from the checkpoint. It updates video and audio separately with the
same seed and distinct sigma schedules. Projection chunks do not restrict
attention: every attention operation sees the full joint sequence. The
50 blocks run at each denoising step. Compilation covers repeated blocks,
not a captured whole-request graph.

The runtime reads the projections and normalization weights together for each
block. It retains the most recent timestep modulation table across requests.
Changing between text and frame conditioning changes the time grid and rebuilds
the table. The optional DiT cache can reuse packed layers across both types of
request. The FP32 audio decoder folds the stereo channels into the batch. The video decoder blends
spatial tiles and five overlapping frames between temporal chunks. File
encoding is outside the model.

## Replay reference cases

On M5 Ultra with the MLX SDK configured, set `APXINF_MINIMAX_H3_MODEL` to
the checkpoint directory and `APXINF_MINIMAX_H3_FIXTURES` to a local directory
with `cases.json`. Supply a JSON array of at least two independent reference
cases. Each specifies `prompt`, `width`, `height`, `frames` (an exact supported
count), `rgb_sha256` (all RGB24 frames in order) and `pcm_sha256` (interleaved
little-endian float32 samples). Optional `first_rgb` names a raw RGB24 file
relative to that directory. Use seed 42 and 20 steps for the references.
Include a text request followed by two different conditioned requests to
exercise both table replacement and reuse on the same model.

```sh
cargo test --locked -p apxinf-model --features mlx --test metal_minimax_h3 \
  repeated_requests_match_reference_media -- --ignored --exact
```

To test LoRA replacement with the cache enabled, also set
`APXINF_MINIMAX_H3_LORA` and `APXINF_MINIMAX_H3_TURBO_LORA` to the style and
Turbo files. Set `APXINF_MINIMAX_H3_LORA_CASE` to a JSON object containing
`prompt`, `width`, `height`, `frames`, `seed` and four objects with the SHA-256
strings `rgb` and `pcm`. Obtain these hashes from separate offline merges,
applying the same precision and sampling rules as above. Keep the raw media
and hashes outside the repository.

| Field | Steps | Turbo strength | Style strength |
| --- | ---: | ---: | ---: |
| `base` | 20 | Off | Off |
| `style` | 20 | Off | 1 |
| `turbo` | 4 | 1 | Off |
| `mixed` | 4 | 1 | 0.5 |

```sh
cargo test --release --locked -p apxinf-model --features mlx --test metal_minimax_h3 \
  lora_switching_matches_reference_media -- --ignored --exact
```

The test reuses the same model and checks both output streams after
replacement, failed loads, zero style strength and removal. It also checks
that the first clip remains valid and that the wrong step count is rejected.
