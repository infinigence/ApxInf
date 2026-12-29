#!/usr/bin/env bash
# Exercise Cargo's cache without a device or a real CoreX SDK.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p devlocal/iluvatar-pi05
work=$(mktemp -d "$PWD/devlocal/iluvatar-pi05/sdk.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export COREX_PATH="$work/sdk" CARGO_TARGET_DIR="$work/target"

check() { cargo check --locked -p apxinf-iluvatar; }
mkdir "$COREX_PATH"
check
mkdir -p "$COREX_PATH"/{bin,include,lib64}
cat > "$COREX_PATH/bin/clang++" <<'EOF'
#!/usr/bin/env bash
echo "$*" >> "$COREX_PATH/invocations"
while [[ $1 != -o ]]; do shift; done
cc -x c -c /dev/null -o "$2"
EOF
chmod +x "$COREX_PATH/bin/clang++"
# Extracted SDK files can have timestamps older than the cached stub.
touch -t 200001010000 "$COREX_PATH/bin/clang++"
check
grep -q 'kernels/pi05.cu' "$COREX_PATH/invocations"
if grep -q 'APXINF_ILUVATAR_CUINFER' "$COREX_PATH/invocations"; then exit 1; fi

touch "$COREX_PATH/include/ixinfer.h"
check
if grep -q 'APXINF_ILUVATAR_CUINFER' "$COREX_PATH/invocations"; then exit 1; fi
touch "$COREX_PATH/lib64/libcuinfer.so"
check
grep -q 'APXINF_ILUVATAR_CUINFER' "$COREX_PATH/invocations"

# Build with no installation root, then move in a pre-extracted SDK.
mkdir "$work/opt"
export COREX_PATH="$work/opt/corex"
: > "$work/sdk/invocations"
find "$work/sdk" -exec touch -t 200001010000 {} +
check
mv "$work/sdk" "$COREX_PATH"
check
grep -q 'kernels/pi05.cu' "$COREX_PATH/invocations"

# An unchanged SDK must not recompile the kernels on the next build.
: > "$COREX_PATH/invocations"
check
test ! -s "$COREX_PATH/invocations"
