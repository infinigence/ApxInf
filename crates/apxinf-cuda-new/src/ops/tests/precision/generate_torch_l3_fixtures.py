#!/usr/bin/env python3
"""Regenerate the checked-in L3 operator precision fixtures with PyTorch.

The reference starts from the exact BF16/FP8 tensors consumed by the L3 API.
It therefore measures GEMM implementation error, not FP32-to-low-precision
quantization error.

Maintenance rule: every new L3 operator must extend this generator, regenerate
torch_l3_fixtures.rs, and add its all-candidates test to precision.rs.
"""

from pathlib import Path
import struct

import torch


M, K, N = 8, 16, 16
BF16_ALPHA, BF16_OUTPUT_SCALE = 0.75, 1.25
FP8_UNIT_ALPHA, FP8_UNIT_OUTPUT_SCALE = 1.0, 1.0
FP8_SCALED_ALPHA, FP8_SCALED_OUTPUT_SCALE = 0.75, 1.25
W8A8_ALPHA, W8A8_OUTPUT_SCALE = 0.5, 1.25


def words(tensor: torch.Tensor) -> list[int]:
    return tensor.contiguous().view(torch.uint16).flatten().tolist()


def bytes_(tensor: torch.Tensor) -> list[int]:
    return tensor.contiguous().view(torch.uint8).flatten().tolist()


def f32_bits(tensor: torch.Tensor) -> list[int]:
    return [struct.unpack("<I", struct.pack("<f", float(x)))[0] for x in tensor.flatten()]


def rust_array(name: str, ty: str, values: list[int], width: int) -> str:
    rows = []
    for offset in range(0, len(values), width):
        chunk = values[offset : offset + width]
        if ty == "u8":
            rendered = ", ".join(f"0x{x:02x}" for x in chunk)
        elif ty == "u16":
            rendered = ", ".join(f"0x{x:04x}" for x in chunk)
        else:
            rendered = ", ".join(f"f32::from_bits(0x{x:08x})" for x in chunk)
        rows.append(f"    {rendered},")
    return f"pub(crate) const {name}: &[{ty}] = &[\n" + "\n".join(rows) + "\n];\n"


def finish(projection: torch.Tensor, semantic: str, bias: torch.Tensor | None,
           alpha: float, output_scale: float) -> torch.Tensor:
    if semantic == "gemm":
        result = alpha * projection
    elif semantic == "gemm_bias":
        result = alpha * projection + bias
    elif semantic == "gemm_bias_gelu":
        result = torch.nn.functional.gelu(alpha * projection + bias, approximate="tanh")
    else:
        raise ValueError(f"unsupported L3 semantic: {semantic}")
    return (result / output_scale).to(torch.float32)


def geglu(a: torch.Tensor, b: torch.Tensor, alpha: float,
          output_scale: float) -> torch.Tensor:
    """Evaluate the public B=[B_gate, B_up] contract as two GEMMs."""
    width = b.shape[1] // 2
    gate = alpha * (a @ b[:, :width])
    up = alpha * (a @ b[:, width:])
    return (torch.nn.functional.gelu(gate, approximate="tanh") * up /
            output_scale).to(torch.float32)


def generate_split_geglu() -> None:
    split_values = torch.tensor([-2, -1, -0.5, 0, 0.5, 1, 2, 4], dtype=torch.float32)
    arrays = [rust_array("SPLIT_GEGLU_VALUES", "u8", bytes_(split_values.to(torch.float8_e4m3fn)), 8)]
    for name, alpha, output_scale in [("UNIT", 1.0, 1.0), ("SCALED", 0.75, 1.25)]:
        gate = split_values[:, None] * alpha
        up = split_values[None, :] * alpha
        expected = (torch.nn.functional.gelu(gate, approximate="tanh") * up / output_scale)
        expected = expected.to(torch.float8_e4m3fn).float()
        arrays.append(rust_array(f"SPLIT_GEGLU_{name}", "f32", f32_bits(expected), 8))
    Path(__file__).with_name("torch_split_geglu_fixtures.rs").write_text("\n".join(arrays))


def generate_video_precision() -> None:
    """Fixed single-implementation video primitives, separate from GEMM fixtures."""
    arrays = []
    def add(name, value):
        ty = "u16" if value.dtype == torch.bfloat16 else "f32"
        arrays.append(rust_array(name, ty, words(value) if ty == "u16" else f32_bits(value), 8))
    rgb = torch.arange(256).to(torch.bfloat16) / 127.5 - 1.0
    add("RGB_STAGED", rgb)
    values = ((torch.arange(192) % 7) - 3).reshape(2, 96).to(torch.bfloat16)
    values[0] = 0
    weight = (0.5 + (torch.arange(96) % 3) * 0.25).to(torch.bfloat16)
    add("L2_INPUT", values)
    add("L2_WEIGHT", weight)
    add("L2_OUTPUT", torch.nn.functional.normalize(values, dim=1) * 96**0.5 * weight)
    a = torch.tensor([0.333, -1.25, 3.5, 0.0001], dtype=torch.bfloat16)
    b = torch.tensor([1.75, -0.375, 0.125, 1.001], dtype=torch.bfloat16)
    add("MULTIPLY_A", a); add("MULTIPLY_B", b); add("MULTIPLY_OUTPUT", a * b)
    initial = torch.tensor([16777216., 1., -3., 1e-10], dtype=torch.float32)
    value = torch.tensor([1., 0.25, -0.5, 1e-11], dtype=torch.float32)
    state = initial.double(); previous = torch.zeros_like(state)
    for _ in range(9):
        state = state + (value.double() + 0.25 * previous)
        previous = value.double()
    add("RECURRENCE_INITIAL", initial); add("RECURRENCE_VALUE", value); add("RECURRENCE_OUTPUT", state.float())
    source = torch.arange(33, dtype=torch.float32) - 15
    add("INDEXED_MEAN", source[torch.tensor([[32, 0, 10], [31, 2, 15], [30, 4, 20], [29, 6, 25]])].mean(0))
    volume = torch.arange(36).reshape(3, 2, 3, 2).to(torch.bfloat16)
    add("UNFOLD_INPUT", volume[1:]); add("UNFOLD_HISTORY", volume[:1])
    padded = torch.nn.functional.pad(volume.permute(3, 0, 1, 2)[None], (0, 1, 1, 0, 0, 0))
    windows = padded.unfold(2, 3, 1).unfold(3, 2, 1).unfold(4, 2, 1)
    add("UNFOLD_OUTPUT", windows.permute(0, 2, 3, 4, 5, 6, 7, 1).contiguous())
    Path(__file__).with_name("torch_video_fixtures.rs").write_text(
        "// @generated by generate_torch_l3_fixtures.py:generate_video_precision\n"
        f"// PyTorch {torch.__version__}; exact low-precision operands, CPU reference.\n\n" + "\n".join(arrays))


def generate_channel_update() -> list[str]:
    """Public staged BF16 expression; no kernel packing or reduction layout."""
    generator = torch.Generator(device="cpu").manual_seed(0xC4A1_2026)
    arrays = []
    for cols in [3, 96, 192, 384]:
        prefix = f"CHANNEL_UPDATE_{cols}"
        x = (torch.randn((3, cols), generator=generator) * 0.75).bfloat16()
        residual = (torch.randn((3, cols), generator=generator) * 0.25).bfloat16()
        bias = (torch.randn(cols, generator=generator) * 0.125).bfloat16()
        weight = (torch.randn(cols, generator=generator) * 0.5 + 0.75).bfloat16()
        x[0] = 0
        residual[0] = 0
        x[1] *= 2**-20
        residual[1] *= 2**-20
        for name, value in [("INPUT", x), ("RESIDUAL", residual), ("BIAS", bias), ("WEIGHT", weight)]:
            arrays.append(rust_array(f"{prefix}_{name}", "u16", words(value), 8))
        for mode in range(4):
            hidden = x
            if mode & 1:
                hidden = (hidden.float() + bias.float()).bfloat16()
            if mode & 2:
                hidden = (hidden.float() + residual.float()).bfloat16()
            arrays.append(rust_array(f"{prefix}_HIDDEN_{mode}", "f32", f32_bits(hidden.float()), 4))
            for index, eps in enumerate([1e-12, 0.5]):
                norm = torch.linalg.vector_norm(hidden.float(), dim=1, keepdim=True).bfloat16()
                denominator = norm.float().clamp_min(eps).bfloat16()
                normalized = (hidden.float() / denominator.float()).bfloat16()
                normalized = (normalized.float() * cols**0.5).bfloat16()
                normalized = (normalized.float() * weight.float()).bfloat16()
                expected = torch.nn.functional.silu(normalized.float()).bfloat16().float()
                arrays.append(rust_array(f"{prefix}_OUTPUT_{mode}_{index}", "f32", f32_bits(expected), 4))
    return arrays


def generate_plain_rms():
    generator = torch.Generator().manual_seed(0x5eed_c0de)
    original = torch.randn((5, 128), generator=generator)
    original[0].zero_()
    original[1] *= 1e-3
    original[2] *= 8
    weight = torch.randn((128,), generator=generator) * 0.75
    arrays = []
    for name, dtype in [("F16", torch.float16), ("BF16", torch.bfloat16)]:
        x, w = original.to(dtype), weight.to(dtype)
        prefix = f"PLAIN_RMS_{name}"
        arrays.append(rust_array(prefix + "_INPUT", "u16", words(x), 8))
        arrays.append(rust_array(prefix + "_WEIGHT", "u16", words(w), 8))
        for index, eps in enumerate([1e-6, 0.125]):
            # Public RMS meaning, starting from exact stored typed inputs.
            xf, wf = x.float(), w.float()
            expected = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * wf
            arrays.append(rust_array(prefix + f"_OUTPUT_{index}", "f32", f32_bits(expected), 4))
    return arrays



SCALAR_ORDER_MARKER = "// Scalar-order KV attention fixture (independent Torch reference).\n"


def generate_scalar_order_attention() -> list[str]:
    """Small GQA/padded-prefix oracle; exact fast-profile bits have a separate gate."""
    def pattern(shape, multiplier, period):
        x = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.int64)
        return (((x * multiplier) % period - period // 2).float() / 16).to(torch.bfloat16).reshape(shape)
    q = pattern((1, 4, 4, 16), 3, 17)
    k = pattern((1, 9, 2, 16), 5, 19)
    v = pattern((1, 9, 2, 16), 7, 23)
    # Only seven keys participate. Padding must never enter any scalar prefix.
    k[:, 7:] = float("nan")
    v[:, 7:] = float("nan")
    qh = q[0].float().permute(1, 0, 2)
    kh = k[0, :7].float().repeat_interleave(2, dim=1).permute(1, 2, 0)
    vh = v[0, :7].float().repeat_interleave(2, dim=1).permute(1, 0, 2)
    scores = (qh @ kh) * 0.25
    mask = torch.arange(7)[None, :] > (torch.arange(4) + 3)[:, None]
    expected = (scores.masked_fill(mask, -float("inf")).softmax(-1) @ vh).permute(1, 0, 2).unsqueeze(0)
    assert torch.isfinite(expected).all()
    return [SCALAR_ORDER_MARKER + f"// PyTorch {torch.__version__}; CPU F32 reference from exact BF16 inputs.\n",
            rust_array("KV_SCALAR_ORDER_Q", "u16", words(q), 8),
            rust_array("KV_SCALAR_ORDER_K", "u16", words(k), 8),
            rust_array("KV_SCALAR_ORDER_V", "u16", words(v), 8),
            rust_array("KV_SCALAR_ORDER_EXPECTED", "f32", f32_bits(expected), 4)]

def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generate_split_geglu()
    generate_video_precision()
    generator = torch.Generator(device="cpu").manual_seed(0x5EED_C0DE)
    raw_a = torch.randn((M, K), generator=generator) * 0.75
    raw_b = torch.randn((K, N), generator=generator) * 0.50
    raw_geglu_b = torch.randn((K, 2 * N), generator=generator) * 0.50
    raw_bias = torch.randn((N,), generator=generator) * 0.25
    w8a8_a = torch.randint(-16, 16, (M, K), generator=generator, dtype=torch.int8)
    w8a8_b = torch.randint(-16, 16, (K, N), generator=generator, dtype=torch.int8)

    bf16_a = raw_a.to(torch.bfloat16)
    bf16_b = raw_b.to(torch.bfloat16)
    bf16_geglu_b = raw_geglu_b.to(torch.bfloat16)
    bf16_bias = raw_bias.to(torch.bfloat16)

    fp8_a = raw_a.to(torch.float8_e4m3fn)
    fp8_b = raw_b.to(torch.float8_e4m3fn)
    fp8_geglu_b = raw_geglu_b.to(torch.float8_e4m3fn)
    fp8_bias = raw_bias.to(torch.float32)
    row_scales = torch.linspace(0.25, 1.125, M, dtype=torch.float32)
    channel_scales = torch.linspace(0.50, 1.4375, N, dtype=torch.float32)

    bf16_projection = bf16_a.float() @ bf16_b.float()
    fp8_projection = fp8_a.float() @ fp8_b.float()
    scaled_projection = (
        fp8_a.float() * row_scales[:, None]
    ) @ (
        fp8_b.float() * channel_scales[None, :]
    )
    w8a8_projection = (
        w8a8_a.float() @ w8a8_b.float()
    ) * row_scales[:, None] * channel_scales[None, :]

    arrays: list[str] = []
    exact = torch.nn.functional.gelu(bf16_projection.to(torch.bfloat16).float(), approximate="none").to(torch.bfloat16).float()
    arrays.append(rust_array("BF16_GELU_EXACT", "f32", f32_bits(exact), 4))
    grid = 1.5 * torch.arange(-2, 3).float()[:, None] * (torch.arange(-2, 3).float()[None, :] / 4)
    grid = torch.nn.functional.gelu(grid.to(torch.bfloat16).float(), approximate="none").to(torch.bfloat16).float()
    arrays.append(rust_array("BF16_GELU_EXACT_GRID", "f32", f32_bits(grid), 5))
    arrays.append(rust_array("BF16_A", "u16", words(bf16_a), K))
    arrays.append(rust_array("BF16_B", "u16", words(bf16_b), N))
    arrays.append(rust_array("BF16_GEGLU_B", "u16", words(bf16_geglu_b), 2 * N))
    arrays.append(rust_array("BF16_BIAS", "u16", words(bf16_bias), N))
    arrays.append(rust_array("FP8_A", "u8", bytes_(fp8_a), K))
    arrays.append(rust_array("FP8_B", "u8", bytes_(fp8_b), N))
    arrays.append(rust_array("FP8_GEGLU_B", "u8", bytes_(fp8_geglu_b), 2 * N))
    arrays.append(rust_array("W8A8_A", "u8", bytes_(w8a8_a), K))
    arrays.append(rust_array("W8A8_B", "u8", bytes_(w8a8_b), N))
    arrays.append(rust_array("FP8_BIAS", "f32", f32_bits(fp8_bias), 4))
    arrays.append(rust_array("ROW_SCALES", "f32", f32_bits(row_scales), 4))
    arrays.append(rust_array("CHANNEL_SCALES", "f32", f32_bits(channel_scales), 4))

    for prefix, projection, bias, alpha, output_scale, semantics in [
        ("BF16", bf16_projection, bf16_bias.float(), BF16_ALPHA, BF16_OUTPUT_SCALE,
         ["gemm", "gemm_bias", "gemm_bias_gelu"]),
        ("FP8_UNIT", fp8_projection, fp8_bias, FP8_UNIT_ALPHA, FP8_UNIT_OUTPUT_SCALE,
         ["gemm"]),
        ("FP8_SCALED", scaled_projection, fp8_bias, FP8_SCALED_ALPHA,
         FP8_SCALED_OUTPUT_SCALE, ["gemm", "gemm_bias", "gemm_bias_gelu"]),
    ]:
        for semantic in semantics:
            expected = finish(projection, semantic, bias, alpha, output_scale)
            arrays.append(rust_array(f"{prefix}_{semantic.upper()}", "f32", f32_bits(expected), 4))

    for prefix, a, b, alpha, output_scale in [
        ("BF16", bf16_a.float(), bf16_geglu_b.float(), BF16_ALPHA, BF16_OUTPUT_SCALE),
        ("FP8_UNIT", fp8_a.float(), fp8_geglu_b.float(), FP8_UNIT_ALPHA,
         FP8_UNIT_OUTPUT_SCALE),
    ]:
        expected = geglu(a, b, alpha, output_scale)
        arrays.append(rust_array(f"{prefix}_GEMM_GEGLU", "f32", f32_bits(expected), 4))

    for semantic in ["gemm", "gemm_bias"]:
        expected = finish(
            w8a8_projection, semantic, bf16_bias.float(),
            W8A8_ALPHA, W8A8_OUTPUT_SCALE,
        )
        arrays.append(rust_array(f"W8A8_{semantic.upper()}", "f32", f32_bits(expected), 4))

    arrays.extend(generate_channel_update())
    arrays.extend(generate_plain_rms())
    arrays.extend(generate_scalar_order_attention())

    destination = Path(__file__).with_name("torch_l3_fixtures.rs")
    destination.write_text(
        "// @generated by generate_torch_l3_fixtures.py\n"
        "// Every new L3 operator must add its fixed inputs and final Torch outputs here\n"
        "// by extending and rerunning the generator; do not hand-edit numeric fixtures.\n"
        f"// PyTorch {torch.__version__}; seed=0x5eed_c0de.\n\n"
        f"pub(crate) const M: usize = {M};\n"
        f"pub(crate) const K: usize = {K};\n"
        f"pub(crate) const N: usize = {N};\n"
        f"pub(crate) const BF16_ALPHA: f32 = {BF16_ALPHA};\n"
        f"pub(crate) const BF16_OUTPUT_SCALE: f32 = {BF16_OUTPUT_SCALE};\n"
        f"pub(crate) const FP8_UNIT_ALPHA: f32 = {FP8_UNIT_ALPHA};\n"
        f"pub(crate) const FP8_UNIT_OUTPUT_SCALE: f32 = {FP8_UNIT_OUTPUT_SCALE};\n"
        f"pub(crate) const FP8_SCALED_ALPHA: f32 = {FP8_SCALED_ALPHA};\n"
        f"pub(crate) const FP8_SCALED_OUTPUT_SCALE: f32 = {FP8_SCALED_OUTPUT_SCALE};\n\n"
        f"pub(crate) const W8A8_ALPHA: f32 = {W8A8_ALPHA};\n"
        f"pub(crate) const W8A8_OUTPUT_SCALE: f32 = {W8A8_OUTPUT_SCALE};\n\n"
        + "\n".join(arrays)
    )


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--scalar-order-only"]:
        # Preserve all previously frozen arrays when adding this independent
        # fixture on another CPU/Torch build; do not regenerate unrelated gold.
        destination = Path(__file__).with_name("torch_l3_fixtures.rs")
        original = destination.read_text().split(SCALAR_ORDER_MARKER, 1)[0]
        destination.write_text(original + "\n".join(generate_scalar_order_attention()))
    else:
        assert not sys.argv[1:], "only --scalar-order-only is supported"
        main()
