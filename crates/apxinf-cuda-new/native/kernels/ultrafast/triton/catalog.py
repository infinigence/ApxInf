# SPDX-License-Identifier: Apache-2.0
"""SM89 specializations shared by the AOT compiler and both sides of the ABI.

Bindings in kernel order: name:[> write | + in-place]type shape[@row_stride].
Row strides are in elements. All non-pointer parameters are compile-time constants.
"""

from dataclasses import dataclass

# Keys double as the spelling of Rust's Element variants.
TYPES = {
    "U8": "u8",
    "I8": "i8",
    "I32": "i32",
    "I64": "i64",
    "F32": "fp32",
    "F64": "fp64",
    "Bf16": "bf16",
    "E4M3": "fp8e4nv",
}
SHORT = dict(zip("uqilfdbe", TYPES))
# Two image spans plus nine chat control tokens and 1..23 instruction
# tokens. Text-only cross attention fits one 16- or 32-column tile.
LENGTHS = range(138, 161)


@dataclass(frozen=True)
class Binding:
    name: str
    dtype: str
    shape: tuple
    stride: int
    access: str


def binding(arg):
    name, spec = arg.split(":")
    access = {">": "Write", "+": "ReadWrite"}.get(spec[0], "Read")
    body, _, stride = spec.lstrip(">+").partition("@")
    shape = tuple(map(int, body[1:].split("x")))
    assert not stride or (len(shape) == 2 and int(stride) >= shape[-1])
    return Binding(name, SHORT[body[0]], shape, int(stride or shape[-1]), access)


@dataclass(frozen=True)
class Kernel:
    op: str
    rows: int
    args: str
    source: str = ""
    grid: tuple = ()
    constants: tuple = ()
    warps: int = 4
    stages: int = 3
    fusion: bool = True

    @property
    def bindings(self):
        return [binding(arg) for arg in self.args.split()]


def vision():
    yield Kernel("Image", 0, "x:u2x256x256x3 xy:i256x2 lut:b256 y:>b512x1536")
    yield Kernel("State", 0, "x:f8 bounds:d16 y:>b132")
    yield Kernel("Decode", 0, "x:b40x132 bounds:d14 y:>f16x7")
    yield Kernel("Pad", 0, "X:b512x1536 Y:>b512x4096", "patch._pad", (2048,))
    yield Kernel(
        "Patch",
        0,
        "X:b512x4096 W:b1024x4096 B:b1024 P:b512x1024 Y:>b512x1024",
        "patch._proj",
        (128,),
        (64, 64, 64),
        stages=5,
    )
    yield Kernel("VisionNorm", 0, "x:b512x1024 g:b1024 b:b1024 y:>b512x1024")
    skip = "x:b512x1024 skip:b512x1024 g:b1024 b:b1024 sum:>b512x1024 y:>b512x1024"
    yield Kernel("VisionResidual", 0, skip)
    yield Kernel("VisionWarm", 0, skip + " w:b3072x1024")
    yield Kernel(
        "VisionQkv",
        0,
        "X:b512x1024 W:b3072x1024 B:b3072 C:f512x64 S:f512x64 U:>b512x3072",
        "backbone._vision_qkv",
        (384,),
        (64, 64, 64, True, 4, 8, 1),
        fusion=False,
    )
    yield Kernel(
        "VisionAttention",
        0,
        "X:b512x3072 Y:>b512x1024",
        "attention._fa",
        (4, 32),
        (64, 4),
        stages=2,
    )
    yield Kernel(
        "VisionOut",
        0,
        "X:b512x1024 W:b1024x1024 B:b1024 U:>b512x1024",
        "backbone._out",
        (128,),
        (1024, 1024, 64, 64, 32, True),
        fusion=False,
    )
    yield Kernel(
        "VisionUp",
        0,
        "X:b512x1024 W:b4096x1024 B:b4096 T:b65536 U:>b512x4096",
        "mlp._fc1",
        (256,),
        (128, 64, 32, False),
        stages=2,
    )


# The group width and depth tile also define the on-disk INT8 weight permutation.
# name -> (N, BM, BN, BK, swizzle, group, stages, bias, residual)
INT8 = {
    "TextQkv": (4096, 64, 128, 64, 1, 4096, 5, False, False),
    "TextOut": (2048, 32, 128, 64, 0, 2048, 5, False, True),
    "TextUp": (12288, 32, 256, 64, 1, 128, 4, False, False),
    "ConditionQkv": (6144, 32, 256, 64, 1, 128, 4, True, False),
    "ConditionOut": (2048, 32, 128, 128, 0, 128, 5, True, True),
    "ConditionUp": (8192, 64, 128, 64, 0, 128, 5, True, False),
    "ImageKv": (24576, 64, 128, 128, 1, 128, 3, True, False),
    "TextKv": (24576, 32, 256, 128, 1, 256, 3, True, False),
}


def projection(name, m):
    n, bm, bn, bk, sw, group, stages, bias, res = INT8[name]
    args = f"X:q{m}x2048 W:q{n}x2048 A:f{m} B:f{n}"
    if bias:
        args += f" Bias:b{n}"
    if res:
        args += f" Res:b{m}x{n}"
    args += f" Y:>b{m}x{n}"
    return Kernel(
        name,
        m,
        args,
        "int8._mm",
        (((m + bm - 1) // bm) * (n // bn),),
        (m, n, 2048, bm, bn, bk, sw, group),
        stages=stages,
    )


def backbone(m):
    for op in list(INT8)[:6]:
        yield projection(op, m)
    rms = f"x:b{m}x2048 n:b2048 inv:f2048 q:>q{m}x2048 a:>f{m}"
    plain = f"x:b{m}x2048 inv:f2048 q:>q{m}x2048 a:>f{m}"
    yield Kernel("QuantQkv", m, rms + " w:q4096x2048")
    yield Kernel("QuantUp", m, rms + " w:q12288x2048")
    yield Kernel("QuantOut", m, plain + " w:q2048x2048")
    yield Kernel(
        "QuantGate", m, f"x:b{m}x12288 inv:f6144 q:>q{m}x6144 a:>f{m} w:q2048x6144"
    )
    yield Kernel("QuantLayerNorm", m, rms + " b:b2048")
    yield Kernel("QuantPlain", m, plain)
    yield Kernel(
        "QuantGelu", m, f"x:b{m}x8192 inv:f8192 q:>q{m}x8192 a:>f{m} lut:b65536"
    )
    yield Kernel(
        "QkNorm",
        m,
        f"X:+b{m}x4096 Q:b128 K:b128 C:b{m}x128 S:b{m}x128",
        "backbone._qknorm",
        (m * 3,),
        fusion=False,
    )
    yield Kernel(
        "Causal",
        m,
        f"X:b{m}x4096 Y:>b{m}x2048",
        "attention._causal",
        ((m + 15) // 16, 16),
        (m, 16, 0.127517431974411),
        stages=2,
    )
    yield Kernel("Gate", m, f"X:b{m}x12288 Y:>b{m}x6144", "backbone._gate", (6 * m,))
    yield Kernel(
        "Inject",
        m,
        f"X:+b{m}x2048 Deep:b128x2048 I:l128",
        "backbone._inject",
        (256,),
        (m,),
    )
    yield Kernel(
        "Condition",
        m,
        f"X:b{m}x6144 Y:>b{m}x2048",
        "attention._condition",
        ((m + 63) // 64, 32),
        (m, 64),
        stages=2,
    )
    for name, k, group in (("Text", 6144, 2048), ("Condition", 8192, 128)):
        yield Kernel(
            name + "Pieces",
            m,
            f"X:q{m}x{k} W:q2048x{k} Y:>i2x{m}x2048",
            "int8._pieces",
            (((m + 63) // 64) * 32,),
            (m, 2048, k, 64, 128, 128, 2, group, 1),
        )
        bias = " Bias:b2048" if name == "Condition" else ""
        yield Kernel(
            name + "Fold",
            m,
            f"P:i2x{m}x2048 A:f{m} B:f2048 R:b{m}x2048{bias} Y:>b{m}x2048",
            "int8._fold",
            (m * 4,),
            (m, 2048, 2, 512),
        )


def cross(m):
    yield Kernel("Rotate", m, f"x:b{m}x2048 inv:f2048 q:>q{m}x2048 a:>f{m}")
    yield projection("ImageKv" if m == 128 else "TextKv", m)
    yield Kernel(
        "Cross",
        m,
        "X:e41x1536 W:e1536x1536 B:b1536 SW:f1 "
        f"K:b{m}x1536@24576 V:b{m}x1536@24576 Out:>e41x1536 PREFETCH:e1536x1536",
        "cross._cross",
        (32, 3),
        (m, 24576, 16, 1 << (m - 1).bit_length(), 128, 384, 1),
        stages=4,
    )


def diffusion():
    yield Kernel(
        "Encode",
        0,
        "X:b40x132 W:b1536x132 T:b4x40x1536 Step:i1 Y:>b40x1536",
        "io._encode",
        (144,),
        (16, 32, 64),
        stages=2,
    )
    yield Kernel(
        "Join",
        0,
        "X:b40x1536 W:b1536x1536 B:b1536 Y:>b41x1536 Pos:b40x1536 State:b1536",
        "io._fc",
        (84,),
        (40, 1536, 1536, 16, 64, 64, 1, True),
        stages=4,
    )
    yield Kernel(
        "Ada",
        0,
        "X:b41x1536 A:b4x3072 Step:i1 Out:>e41x1536 W:e1536x1536",
        "dit._ada8",
        (53,),
        (1536, 2048, 1),
    )
    yield Kernel(
        "AttentionOut",
        0,
        "X:e41x1536 W:e1536x1536 P:>b41x1536 R:b41x1536 B:b1536 SW:f1",
        "split._project",
        (72,),
        (1536, 1536, 16, 64, 128, True, 512),
        stages=5,
    )
    yield Kernel(
        "PreFf",
        0,
        "X:b41x1536 Y:>e41x1536 W:e6144x1536",
        "dit._preff",
        (137,),
        (1536, 2048, 2),
        warps=8,
    )
    yield Kernel(
        "FfUp",
        0,
        "X:e41x1536 W:e6144x1536 P:>e41x6144 B:b6144 SW:f1",
        "split._up",
        (384,),
        (32, 32, 128, 256),
    )
    for name, warps in (("Partial", 4), ("FinalPartial", 2)):
        yield Kernel(
            name,
            0,
            "X:e41x6144 W:e1536x6144 P:>f3x41x1536",
            "split._partial",
            (288,),
            (1536, 6144, 3, 32, 32, 128, 32),
            warps=warps,
        )
    for name, grid, c, n in (("MergeSelf", 113, 2, 4608), ("MergeCross", 77, 3, 1536)):
        yield Kernel(
            name,
            0,
            "P:f3x41x1536 R:b41x1536 Bias:b1536 SW:f1 Y:>b41x1536 "
            f"A:b4x3072 Step:i1 Out:>e41x1536 W:e{n}x1536",
            "dit._merge_norm",
            (grid,),
            (c, 3),
            warps=16,
        )
    yield Kernel(
        "SelfQkv",
        0,
        "X:e41x1536 W:e4608x1536 P:>b41x4608 B:b4608 SW:f1",
        "split._project",
        (216,),
        (4608, 1536, 16, 64, 128, False, 32),
        stages=4,
    )
    yield Kernel(
        "SelfAttention",
        0,
        "Q:b41x1536@4608 K:b41x1536@4608 V:b41x1536@4608 Out:>e41x1536 W:e1536x1536",
        "dit._sdpa8",
        (32, 5),
        (41, 4608, 4608, 16, 64, 3),
    )
    yield Kernel(
        "Sum",
        0,
        "P:f3x41x1536 R:b41x1536 B:b1536 SW:f1 Y:>b41x1536",
        "split._sum",
        (123,),
        (1536, 3, 512),
        warps=2,
    )
    yield Kernel(
        "Adaptive",
        0,
        "X:b41x1536 A:b4x3072 Step:i1 Out:>b41x1536",
        "candidate._adaptive",
        (41,),
        (1536, 2048),
    )
    yield Kernel(
        "DecoderUp",
        0,
        "X:b40x1536 W:b1024x1536 B:b1024 Y:>b40x1024",
        "io._fc",
        (96,),
        (40, 1024, 1536, 16, 32, 128, 2, False),
        stages=4,
    )
    yield Kernel(
        "DecoderDown",
        0,
        "X:b40x1024 W:b132x1024 B:b132 Y:>b40x132",
        "io._fc",
        (27,),
        (40, 132, 1024, 16, 16, 64, 3, False),
        warps=2,
        stages=4,
    )
    yield Kernel(
        "Euler", 0, "X:b40x132 V:b40x132 Y:>b40x132", "io._euler", (42,), warps=1
    )


def remaining():
    for op, m, n in (
        ("VisionDown", 512, 1024),
        ("MergeUp", 128, 4096),
        ("MergeDown", 128, 2048),
    ):
        yield Kernel(op, 0, f"X:b{m}x4096 W:b{n}x4096 B:b{n} Y:>b{m}x{n}")
    yield Kernel("DeepNorm", 0, "X:b128x4096 W:b4096 B:b4096 Y:>b128x4096")
    yield Kernel(
        "MergeGelu", 0, "X:b128x4096 T:b65536 Y:>b128x4096", "dense._lookup", (512,)
    )
    yield Kernel(
        "VisionAdd", 0, "X:b512x1024 R:b512x1024 Y:>b512x1024", "dense._add", (512,)
    )
    for op, n in (("StateBiasRelu", 1024), ("StateBias", 1536)):
        yield Kernel(
            op,
            0,
            f"X:b{n} B:b{n} Y:>b{n}",
            "dense._state_bias",
            (n // 512,),
            (n == 1024,),
        )
    for m in LENGTHS:
        yield Kernel(
            "Embed",
            m,
            f"Ids:i{m} Table:b151936x2048 Image:b128x2048 Y:>b{m}x2048",
            "dense._embed",
            (m,),
        )
        yield Kernel("FirstDown", m, f"X:b{m}x6144 W:b2048x6144 Y:>b{m}x2048")
        yield Kernel(
            "TextAdd",
            m,
            f"X:b{m}x2048 R:b{m}x2048 Y:>b{m}x2048",
            "dense._add",
            (2 * m,),
        )
        yield Kernel("VlNorm", m, f"X:b{m}x2048 W:b2048 B:b2048 Y:>b{m}x2048")
        yield Kernel(
            "Separate",
            m,
            f"X:b{m}x2048 Image:>b128x2048 Text:>b{m - 128}x2048",
            "dense._separate",
            (m,),
        )


def catalog():
    yield from remaining()
    yield from vision()
    yield from diffusion()
    yield from cross(128)
    for m in LENGTHS:
        yield from backbone(m)
        yield from cross(m - 128)
