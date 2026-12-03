"""Tests for the L1 analysis, on synthetic captures.

Every case here is arithmetic with a hand-checked answer: the point is that a
number the report shows can be reproduced on paper from the fixture, so a wrong
formula fails a test instead of quietly ranking operators.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_analyze.analyze import (  # noqa: E402
    AT_FLOOR,
    EXHAUSTED,
    SIDE_CONTENTION,
    STREAMING_DEFICIT,
    UNRESOLVED,
    WAVE_DEFICIT,
    Board,
    CheckFailed,
    analyse,
    critical_path,
)
from flow_analyze.flowio import Capture, Node, Timing, Weight, load_capture  # noqa: E402
from flow_analyze.report import guidance, report  # noqa: E402

BOARD = Board(bandwidth_gbs=250.0, sm_count=20, launch_floor_us=0.5)
# 250 GB/s is 250e3 bytes per microsecond.
BYTES_PER_US = 250_000.0


def node(idx, deps=(), w_bytes=0, grid=(20, 1, 1), block=(256, 1, 1), kernel="k", tensors=(), params=4):
    return Node(
        idx=idx,
        kind=0,
        kernel=kernel,
        grid=grid,
        block=block,
        smem=0,
        param_words=params,
        pointer_words=2,
        w_bytes=w_bytes,
        tensors=list(tensors),
        deps=list(deps),
    )


def capture(nodes, weights=None, ckpt_bytes=None, attributed=None):
    weights = weights or []
    registered = sum(weight.bytes for weight in weights)
    meta = {
        "ckpt_bytes": registered if ckpt_bytes is None else ckpt_bytes,
        "weight_bytes_registered": registered,
        "weight_bytes_attributed": registered if attributed is None else attributed,
        "untouched": [],
    }
    return Capture(nodes=nodes, weights=weights, meta=meta)


def weight(index, name, size=4_000_000):
    return Weight(id=index, ptr=0x10000 * (index + 1), bytes=size, name=name, touched=True)


def test_critical_path_picks_the_long_chain_not_the_longest_leaf():
    nodes = [
        node(0, deps=()),
        node(1, deps=(0,)),
        node(2, deps=(0,)),
        node(3, deps=(1, 2)),
    ]
    total, on_chain = critical_path(capture(nodes), [1.0, 5.0, 2.0, 1.0])
    # 0 → 1 → 3 is 7 us; 0 → 2 → 3 is 4 us.
    assert total == pytest.approx(7.0)
    assert on_chain == [True, True, False, True]


def test_a_node_at_its_streaming_floor_is_reported_as_done():
    # 5 MB at 250 GB/s is 20 us. Running in 20 us means nothing to gain.
    weights = [weight(0, "paligemma_with_expert.paligemma.model.layers.0.mlp.up_proj.weight")]
    nodes = [node(0, w_bytes=5_000_000, tensors=[0], grid=(20, 1, 1))]
    analysis = analyse(
        capture(nodes, weights), Timing(e2e_us=20.0, dur_us=[20.0], source="test"), BOARD
    )
    metric = analysis.metrics[0]
    assert metric.floor_us == pytest.approx(20.0)
    assert metric.state == AT_FLOOR
    assert metric.upper_us == 0.0


def test_streaming_deficit_when_the_grid_fills_the_machine_but_the_bandwidth_does_not():
    # 5 MB of weights in 40 us is 125 GB/s against a 250 GB/s roof: the SMs are
    # busy (20 blocks on 20 SMs) so the shortfall is streaming, not occupancy.
    weights = [weight(0, "paligemma_with_expert.paligemma.model.layers.0.mlp.up_proj.weight")]
    nodes = [node(0, w_bytes=5_000_000, tensors=[0], grid=(20, 1, 1))]
    analysis = analyse(
        capture(nodes, weights), Timing(e2e_us=40.0, dur_us=[40.0], source="test"), BOARD
    )
    metric = analysis.metrics[0]
    assert metric.state == STREAMING_DEFICIT
    # A full machine running at half bandwidth still has 20 us of headroom; the
    # wave term must not be folded into the bound or this would read as zero.
    assert metric.wave_fill == pytest.approx(1.0)
    assert metric.upper_us == pytest.approx(20.0)


def test_wave_deficit_when_the_grid_leaves_sms_idle():
    # 4 blocks on 20 SMs: at best 20% of the machine runs, so the ceiling is the
    # wave term even though the node is also far from its streaming floor.
    weights = [weight(0, "paligemma_with_expert.paligemma.model.layers.0.mlp.up_proj.weight")]
    nodes = [node(0, w_bytes=1_000_000, tensors=[0], grid=(4, 1, 1))]
    analysis = analyse(
        capture(nodes, weights), Timing(e2e_us=40.0, dur_us=[40.0], source="test"), BOARD
    )
    metric = analysis.metrics[0]
    assert metric.wave_fill == pytest.approx(0.2)
    assert metric.state == WAVE_DEFICIT
    # 1 MB at 250 GB/s is 4 us, so the space is the other 36.
    assert metric.upper_us == pytest.approx(36.0)


def test_off_chain_nodes_are_not_ranked_even_when_they_look_slow():
    weights = [
        weight(0, "paligemma_with_expert.paligemma.model.layers.0.mlp.up_proj.weight"),
        weight(1, "paligemma_with_expert.paligemma.model.layers.0.mlp.down_proj.weight"),
    ]
    nodes = [
        node(0, w_bytes=1_000_000, tensors=[0], grid=(20, 1, 1)),
        # Independent branch: shorter, so it never appears on the critical path.
        node(1, w_bytes=1_000_000, tensors=[1], grid=(4, 1, 1)),
    ]
    timing = Timing(e2e_us=100.0, dur_us=[90.0, 30.0], source="test")
    analysis = analyse(capture(nodes, weights), timing, BOARD)
    assert analysis.metrics[0].on_chain
    assert not analysis.metrics[1].on_chain
    assert analysis.metrics[1].state == SIDE_CONTENTION
    assert analysis.metrics[1].upper_us == 0.0


def test_unresolved_when_the_argument_pack_could_not_be_read():
    nodes = [node(0, grid=(20, 1, 1), params=0)]
    nodes[0].pointer_words = 0
    analysis = analyse(
        capture(nodes), Timing(e2e_us=50.0, dur_us=[50.0], source="test"), BOARD
    )
    assert analysis.metrics[0].state == UNRESOLVED
    assert analysis.metrics[0].upper_us == 0.0


def test_budget_check_fails_when_the_parts_exceed_the_whole():
    # A chain of 90 us in a graph that measures 10 us end to end: the capture and
    # the timing source disagree, and every per-node number is then suspect.
    weights = [
        weight(0, "paligemma_with_expert.paligemma.model.layers.0.mlp.up_proj.weight"),
        weight(1, "paligemma_with_expert.paligemma.model.layers.0.mlp.down_proj.weight"),
    ]
    nodes = [
        node(0, w_bytes=1_000_000, tensors=[0], grid=(20, 1, 1)),
        node(1, deps=(0,), w_bytes=1_000_000, tensors=[1], grid=(20, 1, 1)),
    ]
    timing = Timing(e2e_us=10.0, dur_us=[50.0, 40.0], source="test")
    analysis = analyse(capture(nodes, weights), timing, BOARD)
    budget = dict((name, ok) for name, ok, _ in analysis.checks)["budget_bounds"]
    chain = dict((name, ok) for name, ok, _ in analysis.checks)["chain_explains_e2e"]
    assert not budget
    assert not chain


def test_duplicate_weight_ids_on_one_node_fail_the_check():
    weights = [weight(0, "a.weight")]
    nodes = [node(0, w_bytes=4_000_000, tensors=[0, 0])]
    analysis = analyse(
        capture(nodes, weights), Timing(e2e_us=16.0, dur_us=[16.0], source="test"), BOARD
    )
    checks = dict((name, ok) for name, ok, _ in analysis.checks)
    assert not checks["no_duplicate_weights"]


def test_checkpoint_totals_fail_when_most_of_the_checkpoint_is_unaccounted():
    weights = [weight(0, "a.weight", size=1_000_000)]
    nodes = [node(0, w_bytes=1_000_000, tensors=[0], grid=(20, 1, 1))]
    analysis = analyse(
        capture(nodes, weights, ckpt_bytes=2_000_000),
        Timing(e2e_us=16.0, dur_us=[16.0], source="test"),
        BOARD,
    )
    checks = dict((name, ok) for name, ok, _ in analysis.checks)
    assert not checks["checkpoint_totals"]


def test_attribution_coverage_fails_when_weights_never_appear():
    weights = [weight(0, "a.weight", size=1_000_000)]
    nodes = [node(0, w_bytes=0, tensors=[], grid=(20, 1, 1))]
    analysis = analyse(
        capture(nodes, weights, attributed=0),
        Timing(e2e_us=16.0, dur_us=[16.0], source="test"),
        BOARD,
    )
    checks = dict((name, ok) for name, ok, _ in analysis.checks)
    assert not checks["weight_attribution_coverage"]


def test_timing_length_mismatch_refuses_rather_than_guessing():
    nodes = [node(0), node(1, deps=(0,))]
    with pytest.raises(CheckFailed):
        analyse(capture(nodes), Timing(e2e_us=10.0, dur_us=[1.0], source="test"), BOARD)


def test_same_shaped_calls_group_into_one_item():
    weights = [
        weight(index, f"paligemma_with_expert.paligemma.model.language_model.layers.{index}.mlp.up_proj.weight")
        for index in range(17)
    ]
    nodes = [
        node(index, w_bytes=4_000_000, tensors=[index], grid=(20, 1, 1), kernel="nvjet")
        for index in range(17)
    ]
    timing = Timing(e2e_us=170.0, dur_us=[10.0] * 17, source="test")
    analysis = analyse(capture(nodes, weights), timing, BOARD)
    actionable = [group for group in analysis.groups if group.calls == 17]
    assert len(actionable) == 1
    assert actionable[0].stage == "paligemma_with_expert"
    assert actionable[0].dur_us == pytest.approx(170.0)


def test_guidance_and_report_carry_the_join_key(tmp_path):
    weights = [weight(0, "paligemma_with_expert.paligemma.model.language_model.layers.0.mlp.up_proj.weight")]
    nodes = [node(0, w_bytes=1_000_000, tensors=[0], grid=(4, 1, 1), kernel="nvjet_ffn")]
    analysis = analyse(
        capture(nodes, weights), Timing(e2e_us=40.0, dur_us=[40.0], source="test"), BOARD
    )
    text = guidance(analysis, capture(nodes, weights))
    assert "upper" in text
    assert "nodes 0" in text
    table = report(analysis, capture(nodes, weights))
    assert "| `nvjet_ffn`" in table
    assert "Provenance" in table
    assert "| `checkpoint_totals` | pass |" in table


def test_capture_reader_round_trips_a_written_fixture(tmp_path):
    (tmp_path / "flow.csv").write_text(
        "idx,kind,kernel,grid_x,grid_y,grid_z,block_x,block_y,block_z,smem,param_words,"
        "pointer_words,w_bytes,tensors,deps\n"
        "0,0,kernel_a,20,1,1,256,1,1,0,4,3,4000000,0|,\n"
        "1,0,kernel_b,20,1,1,256,1,1,0,4,2,0,,0\n"
    )
    (tmp_path / "weights.csv").write_text(
        "id,ptr,bytes,name,touched\n0,0x7f00,4000000,stage.mod.w,1\n"
    )
    (tmp_path / "flow-meta.json").write_text(json.dumps({"ckpt_bytes": 4000000}))
    capture_ = load_capture(tmp_path)
    assert [n.idx for n in capture_.nodes] == [0, 1]
    assert capture_.nodes[1].deps == [0]
    assert capture_.nodes[0].tensors == [0]
    assert capture_.weight(0).stage == "stage"


def test_missing_capture_names_the_environment_variable(tmp_path):
    with pytest.raises(FileNotFoundError) as failure:
        load_capture(tmp_path)
    assert "APXINF_FLOW_OUT" in str(failure.value)
