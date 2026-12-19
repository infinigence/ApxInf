#!/usr/bin/env bash
# Exercise Cargo's cache without a device or a real SDK.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p devlocal/maca-pi05
work=$(mktemp -d "$PWD/devlocal/maca-pi05/sdk.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export MACA_PATH="$work/sdk" CARGO_TARGET_DIR="$work/target"

check() { cargo check --locked -p apxinf-maca; }
mkdir "$MACA_PATH"
check
mkdir -p "$MACA_PATH"/{mxgpu_llvm/bin,include/flash_attn,lib}
cat > "$MACA_PATH/mxgpu_llvm/bin/mxcc" <<'EOF'
#!/usr/bin/env bash
echo "$*" >> "$MACA_PATH/invocations"
while [[ $1 != -o ]]; do shift; done
cc -x c -c /dev/null -o "$2"
EOF
chmod +x "$MACA_PATH/mxgpu_llvm/bin/mxcc"
# Extracted SDK files can have timestamps older than the cached stub.
touch -t 200001010000 "$MACA_PATH/mxgpu_llvm/bin/mxcc"
check
grep -q 'kernels/pi05.maca' "$MACA_PATH/invocations"
if grep -q 'APXINF_MC_FLASH_ATTN' "$MACA_PATH/invocations"; then exit 1; fi

touch "$MACA_PATH/include/flash_attn/flash_attn.h"
check
if grep -q 'APXINF_MC_FLASH_ATTN' "$MACA_PATH/invocations"; then exit 1; fi
touch "$MACA_PATH/lib/libmcFlashAttn.so"
check
grep -q 'APXINF_MC_FLASH_ATTN' "$MACA_PATH/invocations"

# Build with no installation root, then move in a pre-extracted SDK.
mkdir "$work/opt"
export MACA_PATH="$work/opt/maca"
: > "$work/sdk/invocations"
find "$work/sdk" -exec touch -t 200001010000 {} +
check
mv "$work/sdk" "$MACA_PATH"
check
grep -q 'kernels/pi05.maca' "$MACA_PATH/invocations"

# An unchanged SDK must not recompile the kernels on the next build.
: > "$MACA_PATH/invocations"
check
test ! -s "$MACA_PATH/invocations"
