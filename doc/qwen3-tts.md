# Qwen3-TTS 1.7B-Base

On CUDA, the Base model takes target text, a 24 kHz mono reference waveform,
and the reference transcription. It returns 24 kHz mono PCM. Reference
encoding and synthesis run in the native BF16 backend; no precomputed
speaker embeddings or codec codes are required.

Pass the published `Qwen3-TTS-12Hz-1.7B-Base` directory as-is, including its
configuration, text tokenizer files, `model.safetensors`, and the
`speech_tokenizer/` subdirectory. This path is distinct from Metal CustomVoice.

## Public API

In Rust, load through `AutoModel`, match `LoadedModel::Tts`, and call
`TtsTrait::synthesize` with `TtsExtension::Qwen3TtsBase`. Greedy generation
is the default. `top_k`, `temperature`, and `top_p` can also be set explicitly
to `1`. The repetition penalty defaults to `1.05`. A codec frame is 80 ms. `complete` means the model emitted
EOS, not merely that the call returned PCM.

In Python, pass a reference audio path or a normalized mono array at 24 kHz:

```python
from apxinf import Qwen3TtsBasePolicy

model = Qwen3TtsBasePolicy.from_pretrained(checkpoint_dir, precision="bf16")
audio = model.synthesize(target_text, reference_audio, reference_text,
                         language="auto", max_seconds=4.0)
```

On CUDA 13 or later, the Rust `prepare_request` and Python `prepare` methods
take a fixed profile and an explicit workspace size. Reuse it with the same
token counts, reference sample count, requested frame budget, and repetition
penalty. Inputs may change within that profile. The prepared request captures
and replays one CUDA Graph for reference encoding (speaker and Mimi encoders),
prompt construction, Talker prefill, and the device-controlled Talker and code
predictor autoregressive loop (stopping on EOS or budget on the device). After
graph replay, the host reads the exact valid frame count and completion status,
and `code2wav` decodes the exact valid codec tail eagerly on the GPU in chunks
(with left context) before returning 24 kHz mono PCM to the host. Separate
preparation cost from steady-state replay cost when benchmarking. Python
`clear_prepared()` switches back to eager execution.

## Regression tests

The CUDA model tests exercise real-input replay through `AutoModel`, including
bitwise equality with native eager execution on the same device, and exact codec
tails across chunk boundaries. The official fixture checks speaker embedding
cosine similarity and validates the shape and range of Mimi reference codes.
The Mimi test reports code mismatches for diagnosis. Voice-clone quality is
assessed on complete audio with same-machine official generation, using
character error rate and speaker similarity to the reference audio.

The model tests marked `ignored` require a CUDA device and external weights.
The official-reference tests additionally require a fixture with the original
waveform and matching reference outputs.

The tools in [`benchmarks/qwen3_tts_base`](../benchmarks/qwen3_tts_base) use a
safetensors fixture with a normalized `waveform` tensor and `text`, `language`,
and `reference_text` metadata. Run `generate.py` with `official-greedy` and
`native-prepared` on the same device. For each row in `cases.tsv`, pass its
text via `--text`, request two runs with `--require-eos`, and save each arm's
log and first PCM to `<case>-<arm>.log` and `<case>-<arm>.npy`. The native arm
requires a `--workspace-bytes` value. Run the official arm again with
`--speaker-input` for each saved PCM to produce `speaker.log`. This scores
both arms against the reference using the official model's speaker encoder.
Save the case list as `quality-cases.tsv` alongside the PCM, use `score_cer.py`
with a local OpenAI Whisper checkpoint to produce `cer.log`, and pass the
output directory to `summarize.py quality`. The smoke check requires EOS
on every run, aggregate CER at or below the official arm, and identical
native PCM on both runs of each case. It reports per-case speaker cosine,
its mean, and the paired mean difference. Three utterances from one reference
speaker provide a diagnostic for this encoder. A speaker-similarity claim
requires a multi-speaker evaluation set and an independent scorer, as in
[Seed-TTS-Eval](https://github.com/BytedanceSpeech/seed-tts-eval).
