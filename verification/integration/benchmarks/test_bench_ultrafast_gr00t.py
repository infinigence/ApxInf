# SPDX-License-Identifier: Apache-2.0
"""The public benchmark separates verification from timing and reports real modes."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def bench():
    path = Path(__file__).resolve().parents[3] / "scripts/bench_ultrafast_gr00t.py"
    spec = importlib.util.spec_from_file_location("bench_ultrafast", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_limits_and_quantiles(bench):
    ref = np.ones((16, 7))
    assert bench.compare(ref, ref)["passed"]
    # Independently exceed the maximum, RMSE and relative error gates.
    spike = ref.copy()
    spike[0, 0] += 0.125
    assert not bench.compare(spike, ref)["passed"]
    assert not bench.compare(ref + 0.03, ref)["passed"]
    assert not bench.compare(0.11 * ref, 0.1 * ref)["passed"]
    data = bench.summarize(np.arange(100, 0, -1))
    assert data == {"count": 100, "p50": 50, "p95": 95, "mean": 50.5}


@pytest.mark.parametrize("failure", [None, "fallback", "drift"])
def test_graph_controls_and_close(bench, tmp_path, monkeypatch, failure):
    calls = []

    class FakePolicy:
        def __init__(self):
            self.metadata = {"model_type": "ultrafast_cuda_gr00t"}
            self.model_runner = SimpleNamespace(execution_mode="cuda-graph")

        def infer(self, obs, *, noise=None):
            calls.append("fixed" if noise is not None else "stream")
            if failure == "fallback" and len(calls) == 5:
                self.model_runner.execution_mode = "eager-fallback"
            return {
                "actions": np.full((16, 7), len(calls) if failure == "drift" else 0),
                "timing": {"model_ms": 1.0},
            }

        def close(self):
            calls.append("close")

    def load(*a, **kw):
        assert kw["tactics"] == tmp_path / "recipes" and kw["autotune"]
        return FakePolicy()

    monkeypatch.setattr(bench.AutoPolicy, "from_pretrained", load)
    monkeypatch.setattr(bench, "observation", lambda path: {})
    for task in range(10):
        for query in (0, 8):
            (tmp_path / f"t{task:02d}_i07_q{query:02d}.npz").write_bytes(b"frame")
    args = SimpleNamespace(
        model_dir=tmp_path,
        tactics=tmp_path / "recipes",
        autotune=True,
        frames=tmp_path,
        reference=None,
        seed=5,
        device="cuda:0",
        execution="require-graph",
        out=tmp_path / "perf.json",
        warmup=1,
        rounds=2,
    )
    if failure:
        with pytest.raises(RuntimeError, match="execution mode|unstable replay"):
            bench.run(args)
        assert not args.out.exists()
    else:
        bench.run(args)
        assert calls[:-1] == ["stream", "fixed", "fixed", "stream", "stream"] * 20
        rep = json.loads(args.out.read_text())
        assert rep["summary"]["total_ms"]["count"] == 40
        assert all(row["mode"] == "cuda-graph" for row in rep["frames"])
    assert calls[-1] == "close"
