#!/usr/bin/env bash
set -euo pipefail
# Run under the board's shared lease. Build outputs belong to the caller's work directory.
: "${AOT_OUTPUT_DIR:?Set AOT_OUTPUT_DIR to the task output directory}"
edge_root=${EDGE_LLM_ROOT:-/opt/data/dev/TensorRT-Edge-LLM-main}
venv_root=${CUTE_DSL_VENV:-$edge_root/.venv-cutedsl-sm101}
export CUTE_DSL_ARCH=sm_101a CUDA_MODULE_LOADING=LAZY OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$edge_root/kernelSrcs${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$AOT_OUTPUT_DIR/fc2" "$AOT_OUTPUT_DIR/grouped"
"$venv_root/bin/python" "$edge_root/kernelSrcs/nvfp4_moe_cutedsl/export_fc2_kernel.py" \
 --mma_tiler_n 128 --output_dtype fp16 --export_only --output_dir "$AOT_OUTPUT_DIR/fc2" \
 --file_name apxinf_f16_sm101_fc2 --function_prefix apxinf_f16_sm101_fc2
"$venv_root/bin/python" "$edge_root/kernelSrcs/f16_moe_cutedsl/export_grouped_gemm.py" \
 --family blackwell --output_dir "$AOT_OUTPUT_DIR/grouped" \
 --file_name apxinf_f16_sm101_grouped --function_prefix apxinf_f16_sm101_grouped
ar rcs "$AOT_OUTPUT_DIR/libapxinf_edge_fp16_sm101_cuda12.a" \
 "$AOT_OUTPUT_DIR/fc2/apxinf_f16_sm101_fc2.o" "$AOT_OUTPUT_DIR/grouped/apxinf_f16_sm101_grouped.o"
sha256sum "$AOT_OUTPUT_DIR/libapxinf_edge_fp16_sm101_cuda12.a"
