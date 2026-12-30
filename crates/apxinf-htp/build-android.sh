#!/usr/bin/env bash
# Build own Android RPC client and v79 skeleton using the installed vendor SDK.
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$src/../.." && pwd)
: "${HEXAGON_SDK_ROOT:?set to Hexagon SDK 6.7.0.0}"
: "${APXINF_ANDROID_NDK_BIN:?set to the NDK r28c LLVM bin directory}"
sdk=$(cd "$HEXAGON_SDK_ROOT" && pwd)
ndk=$(cd "$APXINF_ANDROID_NDK_BIN" && pwd)
ht=${HEXAGON_TOOLS_ROOT:-$sdk/tools/HEXAGON_Tools/21.0.04}/Tools
rtos="$sdk/rtos/qurt/computev79/include"
out=${APXINF_HTP_OUT:-$repo/devlocal/snapdragon-attention/android-build}
mkdir -p "$out"
out=$(cd "$out" && pwd)
gen="$out/rpc-generated"
mkdir -p "$gen"
cd "$repo"
native="$src/native"
includes=(-I "$sdk/incs" -I "$sdk/incs/stddef" -I "$gen" -I "$native")
"${HOST_CC:-cc}" -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function "$native/"{ops,graph,hmx_prefill,hmx_w8a8,ops_test}.c -lm -o "$out/ops-test"
"$out/ops-test"
"$sdk/ipc/fastrpc/qaic/bin/qaic" "-I$sdk/incs" "-I$sdk/incs/stddef" -o "$gen" "$native/apxgraph.idl"
hex=("$ht/bin/hexagon-clang" -std=gnu11 -mv79 -fPIC -G0 -O3 -ffp-contract=off "${includes[@]}" -I "$rtos" -I "$rtos/qurt" -I "$rtos/posix")
"${hex[@]}" -mhvx -mhvx-length=128B -mhvx-qfloat=ieee -mno-hvx-ieee-fp -DAPX_HVX -Wall -Wextra -Werror -c "$native/ops.c" -o "$gen/ops.o"
"${hex[@]}" -mhvx -mhvx-length=128B -mhvx-qfloat=ieee -mno-hvx-ieee-fp -DAPX_HVX -Wall -Wextra -Werror -c "$native/gqa_decode_d3.c" -o "$gen/gqa_decode_d3.o"
"${hex[@]}" -mhvx -mhvx-length=128B -mhvx-qfloat=ieee -mno-hvx-ieee-fp -DAPX_HVX -fno-vectorize -fno-slp-vectorize -Wall -Wextra -Werror -c "$native/hmx_prefill.c" -o "$gen/hmx_prefill.o"
"${hex[@]}" -mhvx -mhvx-length=128B -mhvx-qfloat=ieee -mno-hvx-ieee-fp -DAPX_HVX -fno-vectorize -fno-slp-vectorize -Wall -Wextra -Werror -c "$native/hmx_w8a8.c" -o "$gen/hmx_w8a8.o"
"$ht/bin/hexagon-clang" -mv79 -mhmx -fPIC -G0 -c "$native/hmx_kernels.S" -o "$gen/hmx_kernels.o"
for source in "$native/service.c" "$native/graph.c" "$native/hvx_pool.c" "$native/platform.c"; do
    "${hex[@]}" -fno-vectorize -fno-slp-vectorize -Wall -Wextra -Werror -c "$source" -o "$gen/$(basename "${source%.c}").o"
done
"${hex[@]}" -fno-vectorize -fno-slp-vectorize -c "$gen/apxgraph_skel.c" -o "$gen/apxgraph_skel.o"
"${hex[@]}" -shared -nodefaultlibs -Wl,-Bsymbolic,-soname,libapxgraph_skel.so "$gen/"{ops,hmx_prefill,hmx_w8a8,hmx_kernels,service,graph,hvx_pool,platform,apxgraph_skel}.o "$gen/gqa_decode_d3.o" "$ht/target/hexagon/lib/v79/G0/pic/libgcc.a" -o "$out/libapxgraph_skel.so"
cc="$ndk/aarch64-linux-android34-clang"
"$cc" -std=gnu11 -O2 -Wall -Wextra -Werror "${includes[@]}" -c "$native/client.c" -o "$gen/client.o"
"$cc" -std=gnu11 -O2 "${includes[@]}" -c "$gen/apxgraph_stub.c" -o "$gen/stub.o"
"$ndk/llvm-ar" crs "$gen/libapxgraph_rpc.a" "$gen/"{client,stub}.o
export APX_RPC_LIB_DIR="$gen" APX_VENDOR_LIB_DIR="$sdk/ipc/fastrpc/remote/ship/android_aarch64"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$cc" CC_aarch64_linux_android="$cc"
export CXX_aarch64_linux_android="$cc++" AR_aarch64_linux_android="$ndk/llvm-ar" CXXSTDLIB_aarch64_linux_android=c++_static
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$out/cargo}
# The Android tokenizer's static C++ code needs the NDK's C++ ABI library.
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="${CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS:-} -C link-arg=-lc++abi"
cargo build --locked --release --target aarch64-linux-android -p apxinf --features android-htp "$@"
cp "$CARGO_TARGET_DIR/aarch64-linux-android/release/apxinf" "$out/"
for f in apxinf libapxgraph_skel.so; do
    "$ndk/llvm-readelf" -h -d "$out/$f" > "$out/$f.elf.txt"
    "$ndk/llvm-nm" "$out/$f" > "$out/$f.symbols.txt"
    if grep -iE 'NEEDED.*(ggml|llama)|[[:space:]](ggml_|llama_)' "$out/$f.elf.txt" "$out/$f.symbols.txt"; then
        printf 'Unexpected inference library in %s\n' "$f" >&2
        exit 1
    fi
done
grep -qi 'Machine:.*Hexagon' "$out/libapxgraph_skel.so.elf.txt"
grep -q ' T apx_graph_eval$' "$out/libapxgraph_skel.so.symbols.txt"
if grep -q ' apx_graph_eval$' "$out/apxinf.symbols.txt"; then exit 1; fi
(cd "$out" && sha256sum apxinf libapxgraph_skel.so > sha256.txt)
printf 'Android CLI and DSP skeleton: %s\n' "$out"
