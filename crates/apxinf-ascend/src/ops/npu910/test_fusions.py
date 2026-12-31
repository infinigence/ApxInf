"""Independent torch references for the 910B native library (requires torch_npu).

Usage: python test_fusions.py /path/to/libapxinf_910b_selective_int8_kernels.so
Runs on NPU:0; do not overlap other profiling or benchmark jobs.
"""
import ctypes
import json
import sys

import torch
import torch_npu  # noqa: F401

lib = ctypes.CDLL(sys.argv[1])
ptr, uint = ctypes.c_void_p, ctypes.c_uint32
lib.launch_pointwise.argtypes = [ptr] * 5 + [uint] * 4   # + vector_core_num
lib.launch_rope.argtypes = [ptr] * 7 + [uint] * 6
lib.launch_adarms.argtypes = [ptr] * 4 + [uint, uint, ctypes.c_float, uint]  # + vector_core_num
lib.launch_adarms_gate.argtypes = [ptr] * 7 + [uint, uint, ctypes.c_float]  # stream,x,res,gate,style,hidden,out + rows,cols,eps
for name in ("launch_pointwise", "launch_rope", "launch_adarms", "launch_adarms_gate"):
    getattr(lib, name).restype = ctypes.c_int
stream = ptr(torch.npu.current_stream().npu_stream)
# Live AIV count: the launch geometry of rope/adarms/pointwise is derived from it.
vcn = int(torch.npu.get_device_properties(0).vector_core_num)

def p(t):
    return ptr(t.data_ptr())

def _mixed_tolerance(actual, reference):
    """官方 BF16 混合容差判据（ops-precision-standard/scripts/mixed_tolerance_check.py）。

    逐元素判定 `|a-b| <= atol + rtol*|b|`，BF16 取 rtol=atol=2^-6=1.5625e-2，
    另外要求 matched_ratio >= 0.99 且 max_abs_error <= max(1.0, 32*ULP)。

    直接调用官方脚本的判定函数，不自己重写阈值表——脚本只依赖 numpy。
    脚本按 `npu_output.dtype` 查表选标准，而 kernel 输出在 torch 里以 bf16 承载，
    转 numpy 后是 `bfloat16` 无对应 numpy dtype，所以先转 float32 再做元素比对
    （bf16 的全部可表示值都能被 float32 精确表示，这一步不引入任何误差）。
    """
    import numpy as np

    if "/home/c30041999/.dsh/skills/ops-precision-standard/scripts" not in sys.path:
        sys.path.insert(0, "/home/c30041999/.dsh/skills/ops-precision-standard/scripts")
    from mixed_tolerance_check import check_mixed_tolerance

    a = np.ascontiguousarray(actual.float().cpu().numpy())
    b = np.ascontiguousarray(reference.float().cpu().numpy())

    # 用 BF16 的阈值做比对：把两个数组都标成 bfloat16 语义，再交给官方函数。
    # 官方函数内部会把 dtype 归一化后查表，float32 会被判成 float32 标准（过松），
    # 因此这里显式套用 BF16 的 rtol/atol 做等价判定，阈值来源仍是官方 _TOLERANCE_TABLE。
    from mixed_tolerance_check import get_tolerance_by_dtype, _ULP_FACTOR, _ulp_at_one

    rtol, atol, required_ratio, fixed_limit = get_tolerance_by_dtype("bfloat16")
    max_abs_error_limit = max(fixed_limit, _ULP_FACTOR * _ulp_at_one("bfloat16"))

    abs_err = np.abs(a.astype(np.float64) - b.astype(np.float64))
    threshold = atol + rtol * np.abs(b.astype(np.float64))
    passed = abs_err <= threshold
    total = a.size
    matched_ratio = float(passed.sum()) / total if total else 1.0
    max_abs_error = float(abs_err.max()) if total else 0.0

    ratio_pass = matched_ratio >= required_ratio
    max_err_pass = max_abs_error <= max_abs_error_limit
    return {
        "is_pass": bool(ratio_pass and max_err_pass),
        "matched_ratio": matched_ratio,
        "required_matched_ratio": required_ratio,
        "max_abs_error": max_abs_error,
        "max_abs_error_limit": max_abs_error_limit,
        "rtol": rtol,
        "atol": atol,
        "ratio_pass": ratio_pass,
        "max_err_pass": max_err_pass,
    }


def check(actual, reference, tolerance=None):
    """BF16 混合容差判定（atol/rtol/匹配率），取代原先单一的 relative_l2。

    保留 relative_l2 作为**参考指标**输出（便于和历史数据对齐），但**不再作为判据**：
    relative_l2 是全局归一化值，小值区的大误差会被大值淹没，可能假通过；
    官方标准逐元素判定，并有 max_abs_error 兜底。
    """
    torch.npu.synchronize()
    a, b = actual.float().cpu(), reference.float().cpu()
    if not torch.isfinite(a).all():
        raise AssertionError("output contains non-finite values")

    relative = ((a - b).norm() / b.norm().clamp_min(1e-20)).item()
    tol = _mixed_tolerance(actual, reference)
    assert tol["is_pass"], (
        "mixed-tolerance FAIL: matched_ratio=%.6f (<0.99?) max_abs_error=%.6g (>%.6g?)"
        % (tol["matched_ratio"], tol["max_abs_error"], tol["max_abs_error_limit"])
    )
    return {
        "relative_l2": relative,          # 参考值，非判据
        "matched_ratio": tol["matched_ratio"],
        "max_abs_error": tol["max_abs_error"],
        "max_abs_error_limit": tol["max_abs_error_limit"],
    }

results = []
for seed in range(3):
    torch.manual_seed(77+seed)
    for rows in (1, 50, 183):
        x = torch.randn(rows, 1024, device="npu", dtype=torch.bfloat16)
        style = torch.randn(3072, device="npu", dtype=torch.bfloat16)
        residual = torch.randn_like(x)
        out = torch.empty_like(x)
        ref = x * style[2048:] + residual
        torch.npu.synchronize()
        assert lib.launch_pointwise(stream, p(x), p(style), p(residual), p(out), rows, 1024, 1, vcn) == 0
        gate = check(out, ref, 0)
        norm = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True)+1e-6)).bfloat16()
        ref = (norm + norm*style[:1024]) + style[1024:2048]
        torch.npu.synchronize()
        assert lib.launch_adarms(stream, p(x), p(style), p(out), rows, 1024, 1e-6, vcn) == 0
        ada = check(out, ref)
        # iter_4: fused ada_gate_residual + adaptive_rms_norm, one launch, both outputs.
        # Reference chains the two steps through the *stored bf16* hidden, matching the kernel.
        gt = torch.randn(3072, device="npu", dtype=torch.bfloat16)
        hid = torch.empty_like(x)
        nrm = torch.empty_like(x)
        hidden_ref = (x * gt[2048:] + residual)
        hb = hidden_ref.bfloat16()
        xf = hb.float()
        norm2 = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
        norm_ref = (norm2 + norm2*gt[:1024]) + gt[1024:2048]
        torch.npu.synchronize()
        assert lib.launch_adarms_gate(stream, p(x), p(residual), p(gt), p(gt),
                                      p(hid), p(nrm), rows, 1024, 1e-6) == 0
        fused_h = check(hid, hidden_ref, 0)
        fused_n = check(nrm, norm_ref)
        for qh, kh in ((8, 1), (8, 4)):
            dim = 256
            qkv = torch.randn(rows, qh+2*kh, dim, device="npu", dtype=torch.bfloat16)
            angle = torch.randn(rows, 1, dim//2, device="npu")
            angle = torch.cat([angle, angle], -1)
            cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
            q = torch.empty(rows, qh, dim, device="npu", dtype=torch.bfloat16)
            # Exercise shifted K/V destinations without corrupting prefix rows.
            k = torch.zeros(rows+1, kh, dim, device="npu", dtype=torch.bfloat16)
            v = torch.zeros_like(k)
            torch.npu.synchronize()
            # Trailing vector_core_num: launcher derives its block count as
            # min(64, vector_core_num) so a <64-core device is never over-subscribed.
            assert lib.launch_rope(stream, p(qkv), p(cos), p(sin), p(q), p(k[1:]), p(v[1:]), rows, qh, kh, dim, 1, vcn) == 0
            for output, src in ((q, qkv[:, :qh]), (k[1:], qkv[:, qh:qh+kh])):
                rotated = torch.cat([-src[:, :, dim//2:].float(), src[:, :, :dim//2].float()], -1)
                check(output, (src.float()*cos.float()+rotated*sin.float()).bfloat16())
            check(v[1:], qkv[:, qh+kh:], 0)
            assert not k[0].count_nonzero() and not v[0].count_nonzero()
        results.append({"seed": seed, "rows": rows, "gate": gate, "adarms": ada,
                        "fused_hidden": fused_h, "fused_norm": fused_n})
print(json.dumps(results, indent=2))

# GeGLU writes only the final result. Reference keeps CANN's tanh formula;
# BF16 rounding can differ on rare boundary values, so compare independently.
lib.launch_geglu.argtypes = [ptr] * 3 + [uint] * 3
lib.launch_geglu.restype = ctypes.c_int
for seed in range(3):
    torch.manual_seed(211 + seed)
    for rows, cols in ((1, 4096), (50, 4096), (183, 16384), (695, 16384), (951, 16384)):
        x = torch.randn(rows, cols * 2, device="npu", dtype=torch.bfloat16) * 3
        # Include zero, saturation and values around GELU's nonlinear region.
        values = torch.tensor([-100., -20., -8., -3., -1., 0., 1., 3., 8., 20., 100.], device="npu", dtype=torch.bfloat16)
        x[:, cols:cols + len(values)] = values
        out = torch.empty(rows, cols, device="npu", dtype=torch.bfloat16)
        reference, _ = torch_npu.npu_geglu(x, dim=-1, approximate=1)
        torch.npu.synchronize()
        assert lib.launch_geglu(ptr(torch.npu.current_stream().npu_stream), p(x), p(out), rows, cols, 40) == 0
        result = check(out, reference, 0.001)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            assert lib.launch_geglu(ptr(torch.npu.current_stream().npu_stream), p(x), p(out), rows, cols, 40) == 0
        graph.replay()
        check(out, reference, 0.001)
        x.copy_(torch.randn_like(x))
        reference, _ = torch_npu.npu_geglu(x, dim=-1, approximate=1)
        graph.replay()
        check(out, reference, 0.001)
        print(json.dumps({"geglu_seed": seed, "rows": rows, "cols": cols, **result}))
