# Offline inference on Apple silicon

Use `scripts/apxinf-m4` for one request at a time.
The command reads local checkpoints under `/Volumes/T7`.
Use `--root PATH` before the command to select another copy of that directory tree.
This tool leaves serving protocols and default providers unchanged.

```sh
scripts/apxinf-m4 list
scripts/apxinf-m4 lco 'What is 17 + 25?' --tokens 32
scripts/apxinf-m4 qwen38 'Give only the result of 13 + 29.' --precision q4 --tokens 4
scripts/apxinf-m4 inkling 'Give only the result of 13 + 29.' --precision original --tokens 4
scripts/apxinf-m4 muse 'Give only the result of 13 + 29.' --tokens 4
scripts/apxinf-m4 d3-mini 'A green apple' 'What color is the apple?' red green
scripts/apxinf-m4 vision label.png 'Read the label.'
scripts/apxinf-m4 jev label.png render.png 'BLUE 452'
scripts/apxinf-m4 asr sample.wav
scripts/apxinf-m4 archive qwen3-8b 'What is 13 + 29?' --precision q4 --tokens 24
scripts/apxinf-m4 archive verigen 'module test(input wire a, output wire b);' --precision fp16 --tokens 32
```

## Commands

| Command and arguments | Model | Provider and scope |
| --- | --- | --- |
| `list` | Local profiles | Check paths without loading a model. |
| `lco PROMPT` | MiniCPM5-15B-A2.5B | llama.cpp-omni, Metal, Q4_K_M, streamed experts |
| `vision IMAGE PROMPT` | MiniCPM-V-4.7-1B | MLX-VLM, BF16, one image |
| `jev IMAGE RENDER TEXT` | MiniCPM-OCR-Jev | MLX-VLM, BF16, candidate verification |
| `asr AUDIO` | Qwen3-ASR-1.7B | Qwen ASR, PyTorch MPS, BF16 |
| `d3-mini STATE QUESTION OPTION OPTION ...` | Decision 3.0 mini | MLX, BF16, one text choice |
| `d3-lite STATE QUESTION OPTION OPTION ...` | Decision 3.0 lite | MLX, BF16, one text choice |
| `qwen38 PROMPT --precision q4` | Qwen3.8-27B | MLX, streamed text layers |
| `inkling PROMPT --precision original` | Inkling-2-Mini | oMLX, text, NVFP4 and MXFP8 experts |
| `inkling PROMPT --precision oq4e` | Inkling-2-Mini-oQ4e-mtp | oMLX, text, mixed precision |
| `muse PROMPT` | Muse-Glimmer-1.5-30B | MLX-VLM, affine Q4, text only |
| `archive NAME PROMPT --precision q4` | Archived Qwen and Llama checkpoints | MLX-LM, affine Q4, text only |
| `archive verigen PROMPT --precision fp16` | VeriGen | Transformers CodeGen, MPS, raw completion |

The list command checks path existence only.
The vision command checks the manifest and all eight file digests.
It reconstructs the snapshot with temporary links on the host.
Jev compares a source image with candidate text and its rendered image.
Supply local files for all media.
The decision commands return probabilities in option order for 2 to 255 distinct options.
They use noncausal full attention and the last hidden state.
They accept up to 2048 tokens after formatting.

The Qwen3.8 command requires the original checkpoint for the tokenizer, embeddings and final normalization.
Select `q4`, `q8` or `bf16` explicitly.
Q4 and Q8 require the corresponding `qwen38-q4-256k` or `qwen38-q8-256k` directory.
Only the Q8 pack retains offsets for the two block norms.
Both packs store absolute weights for the query and key norms.
The BF16 checkpoint stores offsets for all four norms.
The full attention gate uses sigmoid. Gated DeltaNet uses Swish.

Inkling uses the direct text prefix and greedy decoding.
It keeps 16 of 128 experts per layer in memory.
It reads selected expert rows from disk and excludes the draft model.
The original file uses NVFP4 experts in layers 0 through 19 and MXFP8 experts in layers 20 through 23.
The adapter checks their dimensions before it exposes rows to the oMLX cache.

Muse requires all shards that contain language tensors.
It uses a direct reply prefix and excludes all vision modules.

## ZIP checkpoints

Select a name with `scripts/apxinf-m4 archive --help`.
The loader reads indexed safetensors in sequence and stages only metadata and tokenizer files on the host.
It skips optimizer state, adapters and Python files.
The Q4 profile converts matrices to BF16 and uses affine groups of 64.
VeriGen converts FP32 weights to FP16.
Both conversions can change results. Each invocation repeats the conversion.

| Name | ZIP file | Checkpoint |
| --- | --- | --- |
| `qwen3-4b` | GRPO-RV | QWEN3-4B |
| `qwen3-8b` | LLM | QWEN3-8B/BASE-MODEL |
| `qwen3-3600` | LLM | qwen_fine_tuned/checkpoint-3600 |
| `merged-8b` | LLM | Merged-8.2B-F16.gguf |
| `llama-verilog` | LLM | model_llama3.2_3B_verilog |
| `coder-665` | LLM | Coder-3B/checkpoint-665 |
| `qwen2-1330` | LLM | 3B-checkpoint-1330 |
| `qwen2-6650` | LLM | 3B/checkpoint-6650 |
| `verigen` | LLM | verigen/VeriGen |

The `merged-8b` profile reads the F16 GGUF in `LLM.zip`.
It uses the archived Qwen3-8B configuration and tokenizer with the same vocabulary.
The reader checks the GGUF header and the companion files against recorded digests.
It reads all weights from the merged file.

## Limits

Qwen3.8 and Muse each allow 2048 tokens for the prompt and output together.
Each output token requires another pass through the weights on disk.
Qwen3.8 repeats the entire prefix. Muse keeps the attention cache.
Inkling accepts 512 prompt tokens. These three commands default to eight output tokens.
LCO uses a 2048-token context, 32 expert slots and a 24-slot decode window.
Vision and LCO default to 128 output tokens.
Use `--tokens N` to select a limit from 1 to 512 for text output.
ASR uses a separate limit of 512 output tokens.

Archive commands default to 64 output tokens.
VeriGen allows 2048 tokens in total. The other archive profiles allow 2048 prompt tokens.
The archive loader decompresses up to eight MiB per read and holds one source tensor during conversion.
Run only one command at a time on a 16 GiB host.

## Local dependencies

The launcher selects separate Python environments under the parent of the repository.
Set `APXINF_M4_ENVS` to change that directory.
Alternatively, run `scripts/apxinf_m4.py` with the matching interpreter.
Keep the oMLX source directory on `PYTHONPATH` for Inkling.

| Environment or package | Tested versions | API and role |
| --- | --- | --- |
| `omlx-env` | MLX 0.32.4, MLX-LM 0.32.3.dev0+g0d4d3d04, Transformers 5.20.2 | MLX arrays and MLX-LM decoder layers execute D3 and Qwen3.8. Transformers supplies tokenizers. |
| `omlx-env` | NumPy 2.3.5, MLX-LM as above | NumPy reads tensor bytes. The archive adapter calls MLX-LM generation for Qwen and Llama. |
| `omlx-deepseek-dca25f1d` | oMLX dca25f1d6b5a893ea03c25af6f0dd971508b0a38 | The Inkling adapter uses model registration and expert offload with MLX-LM lazy loading. |
| D3 checkpoint package | `d3_format.py` with SHA-256 `3badfbc70561bb3f5b8ec16a11d2c455b96ddb32caace0a8a54ca102eae1f3fa` | The decision adapter checks the digest before it calls `render` for the prompt. |
| `enginetailor-lfm3-mlx-venv` | MLX 0.32.5, MLX-VLM 0.8.1, Transformers 5.24.1 | MLX-VLM supplies vision generation, Jev scoring and the Muse language model. |
| `qwen3-asr-env` | qwen-asr 0.0.6, PyTorch 2.12.1, Transformers 4.57.6 | `Qwen3ASRModel.transcribe` runs speech recognition on MPS. |
| `qwen3-asr-env` | Accelerate 1.12.0, PyTorch and Transformers as above | `init_empty_weights` avoids duplicate parameters during CodeGen initialization. |
| llama.cpp-omni | 81368f5598677eeb870d5e22241ae8ed1879d5c4 | The LCO adapter calls the Metal CLI to read packed experts. |

These dependencies apply only to the selected offline command.
The serving workers retain their own version requirements.
Use Python 3.11 or later for the snapshot digest check.

## Build the LCO dependency on a new host

Use a separate build directory. The command accepts an alternate executable through `lco --omni PATH`.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
work=devlocal/t7-coverage
git clone https://github.com/tc-mb/llama.cpp-omni.git "$work/omni"
git -C "$work/omni" checkout --detach 81368f5598677eeb870d5e22241ae8ed1879d5c4
cmake -S "$work/omni" -B "$work/metal" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" -DGGML_METAL=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$work/metal" --target llama-cli -j 6
```

## Reference

The [OpenBMB model card](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF) describes the LCO file layout and the required loader.
