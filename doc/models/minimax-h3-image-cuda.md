---
family: MiniMax-H3-Image
contract: ImageRuntime
backend: CUDA
crate: apxinf-models-cuda
module: cuda_minimax_h3_image
doc: ../minimax-h3-image.md
---

`cuda_minimax_h3_image/`; `model/blocks/{int8,text,vae,refiner}`, `weights/{host,bf16,text,vae}`, and `model_runner/{runner,prepare}`; INT8 ConvRot DiT with graph-captured six-step PDD denoise, Qwen3-VL text encoder streamed by DMA from the page-locked checkpoint, and tiled ViT VAE decode.
