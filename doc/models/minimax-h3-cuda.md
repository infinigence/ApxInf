---
family: MiniMax-H3
contract: VideoRuntime
backend: CUDA
crate: apxinf-models-cuda
module: cuda_minimax_h3
doc: ../minimax-h3.md
---

`cuda_minimax_h3/`; `model/blocks/{int8,text,vae,audio_vae,refiner}`, `weights/{host,bf16,text,vae,audio_vae}`, and `model_runner/{runner,prepare,video,audio}`; INT8 ConvRot DiT over a packed text/audio/video sequence with a graph-captured denoise, the Qwen3-VL text encoder streamed by DMA from the page-locked checkpoint, a ViT video VAE decoder streamed block by block and a BigVGAN audio decoder on the cuda-new FP32 `conv1d` vocoder operators; text-to-video-and-audio only.
