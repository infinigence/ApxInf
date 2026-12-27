# UltraFast SM89 kernel sources

The original implementation is [UltraFast Embodied, GR00T N1.7 on RTX 4090](https://github.com/ultrafast-embodied/ultrafast-embodied/tree/582229304b28c576f6187780c3dbcff95a3f6b34/VLA/GR00T-N1.7/RTX-4090),
revision `582229304b28c576f6187780c3dbcff95a3f6b34`, variant `4090_best`.
Original VLA code is distributed under [Apache-2.0](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/LICENSE).
See the [upstream notices](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/NOTICE)
and the ApxInf root LICENSE and NOTICE.

`UPSTREAM.sha256` inventories the original kernel directory and the source of the
image and state transforms. Paths are relative to the upstream `RTX-4090`
directory. The checksums refer to the original files before adaptation.
The inventory includes host wrappers and unused candidate sources for provenance.

## Changes in ApxInf

* The native adapter owns C ABI validation, cuBLASLt plans, module loading,
  stream launches and destruction. CUDA kernels are namespaced under `uf`.
  Preparation checks the signature version, implementation revision, build
  fingerprint and available scratch before creating an execution. The input
  kernels bound device-resident resize indices. Decoding clamps the
  first 16 × 7 action coordinates and uses FP64 bounds before FP32 output.
* The `triton/uf_*.py` files keep device functions for the selected variant.
  They omit upstream model construction, host launches, calibration and timing
  code. Step and index accesses have explicit bounds. The dense operations,
  affine normalization and adapter complete the Torch boundaries. Shared
  cuda-new operations replace the vision and text residual adds, exact GELU
  lookup and first language down projection. The specialized bias operations
  remain because of their measured small-vector launch cost and rounding.
  The SM89 step affine contracts a BF16 multiply and add. Its independent
  CPU reference rounds the normalized value and the fused result.
* `triton/catalog.py` describes argument order, element types, access, shapes,
  row strides, scratch size and launch parameters. `triton/aot.py` generates matching Rust
  and C++ tables and compiles the selected kernels for SM89. The binary images
  are Cargo build outputs. ApxInf embeds them in the native library.
* Model order, memory planning, CUDA Graph capture and replay live in Rust.
  The offline converter implements the checkpoint transforms, including the
  two different rotation widths, INT8 packing, FP8 projection scales and
  the category-specific affine folds.

The model weights, tokenizer, calibration assets, images, simulator, third-party
libraries and compiled binaries are external resources. The checked-in test
fixture contains synthetic typed inputs and independently generated CPU Torch
references. See [the port guide](../../../../../doc/ultrafast-cuda-gr00t.md).
