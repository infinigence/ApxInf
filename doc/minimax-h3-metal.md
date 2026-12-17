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
  4,096 tokens. Use 20 denoising steps. Width and height must be multiples of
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
50 blocks run at each of the 20 steps. Compilation covers repeated blocks,
not a captured whole-request graph.

The runtime reads the projections and normalization weights together for each
block. It retains only the most recent timestep modulation table across requests.
Changing between text and frame conditioning changes the time grid and rebuilds
the table. Packed block weights are released before decoding to bound memory.
The FP32 audio
decoder folds the stereo channels into the batch. The video decoder blends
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
