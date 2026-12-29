# SPDX-License-Identifier: Apache-2.0
"""Build SM89 cubins without a live GPU, PyTorch or runtime JIT compilation."""

import argparse
import hashlib
import importlib
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from catalog import TYPES, catalog


def compile_one(spec):
    if not spec.source:
        return None
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    module, symbol = spec.source.split(".")
    fn = getattr(importlib.import_module("uf_" + module), symbol)
    pointers = {b.name: "*" + TYPES[b.dtype] for b in spec.bindings}
    signature, constants, attributes = {}, {}, {}
    values = iter(spec.constants)
    # The launcher passes only pointers, in the kernel's original order. Missing
    # optional operands are specialized away, including unused bias and skip.
    for index, name in enumerate(fn.arg_names):
        if name in pointers:
            signature[name] = pointers[name]
            attributes[(index,)] = [["tt.divisibility", 16]]
        else:
            signature[name] = "constexpr"
            constants[name] = next(values) if index in fn.constexprs else None
    assert not list(values)
    assert [n for n in signature if n not in constants] == list(pointers), spec
    options = {
        "num_warps": spec.warps,
        "num_stages": spec.stages,
        "enable_fp_fusion": spec.fusion,
    }
    kernel = triton.compile(
        ASTSource(fn, signature, constants, attributes),
        target=GPUTarget("cuda", 89, 32),
        options=options,
    )
    meta = kernel.metadata
    # Triton 3.5 appends global and profiling scratch pointers. Refuse unknown
    # ABIs or scratch requirements instead of passing an incomplete argument list.
    params = kernel.asm["ptx"].split(".entry ", 1)[1].split(")", 1)[0]
    if (
        len(re.findall(r"\.param\s+\.u64", params)) != len(pointers) + 2
        or meta.global_scratch_size
        or meta.profile_scratch_size
    ):
        raise RuntimeError(f"unsupported Triton launch ABI for {spec.op}: {params}")
    return meta.name, meta.shared, kernel.asm["cubin"]


def implementation_id(op):
    # The ABI identifies a fixed implementation independently of catalog order.
    name = f"ultrafast.sm89/{op}".encode("ascii")
    return int.from_bytes(hashlib.sha256(name).digest()[:8], "big")


def generate(out, workers):
    import triton

    if triton.__version__ != "3.5.0":
        raise SystemExit(
            f"UltraFast requires triton==3.5.0 at build time, got {triton.__version__}"
        )
    out.mkdir(parents=True, exist_ok=True)
    specs = list(catalog())
    ops = sorted({s.op for s in specs})
    native = sorted({s.op for s in specs if not s.source})
    assert len({(s.op, s.rows) for s in specs}) == len(specs)
    assert all(0 < len(s.bindings) <= 10 for s in specs)
    assert len({implementation_id(op) for op in ops}) == len(ops)
    rust = [
        "#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]",
        "pub enum Op {" + ", ".join(ops) + "}",
        "pub(super) static SPECS: &[Spec] = &[",
    ]
    (out / "ultrafast_ops.h").write_text(
        "enum class Native { Cubin, " + ", ".join(native) + " };\n"
    )
    cpp = ["constexpr Implementation registry[] = {"]
    offsets, image = {}, bytearray()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s, binary in zip(specs, pool.map(compile_one, specs)):
            args = ", ".join(
                f'Binding {{ name: "{b.name}", element: Element::{b.dtype}, '
                f"shape: &{list(b.shape)}, stride: {b.stride}, access: Access::{b.access} }}"
                for b in s.bindings
            )
            identity = f"0x{implementation_id(s.op):016x}"
            rust.append(
                f"Spec {{ implementation: {identity}, op: Op::{s.op}, rows: {s.rows}, "
                f"workspace: {s.workspace}, args: &[{args}] }},"
            )
            key = f"{{{identity}ULL, {s.rows}, {len(s.bindings)}, {s.workspace}, "
            if binary:
                name, shared, data = binary
                if data not in offsets:
                    image.extend(bytes(-len(image) % 16))
                    offsets[data] = len(image)
                    image.extend(data)
                x, y = (s.grid + (1,))[:2]
                cpp.append(
                    key
                    + "Native::Cubin, "
                    + f'{x}, {y}, {s.warps * 32}, {shared}, "{name}", {offsets[data]}, {len(data)}'
                    + "},"
                )
            else:
                cpp.append(key + "Native::" + s.op + ", 0, 0, 0, 0, nullptr, 0, 0},")
    (out / "ultrafast.bin").write_bytes(image)
    rust += [
        "];",
        "fn resolve(op: Op, rows: usize) -> Option<&'static Spec> {",
        "    match (op, rows) {",
    ]
    rust.extend(
        f"        (Op::{s.op}, {s.rows}) => Some(&SPECS[{i}]),"
        for i, s in enumerate(specs)
    )
    rust += ["        _ => None,", "    }", "}"]
    (out / "ultrafast.rs").write_text("\n".join(rust) + "\n")
    (out / "ultrafast.inc").write_text("\n".join(cpp + ["};"]) + "\n")
    print(
        f"UltraFast: {len(ops)} bindings, {len(specs)} specializations, {len(offsets)} cubins"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    generate(args.output, max(1, args.workers))
