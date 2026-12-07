"""Exercise the staged coordinator through its real CLI and checked flow evidence."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/apxoptimize.py"


def put(path, data):
    path.write_text(json.dumps(data))
    return path


def ref(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


HOOK = '''
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

def get(path):
    return json.loads(path.read_text())

def put(path, data):
    path.write_text(json.dumps(data))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

step, folder, other = sys.argv[1:]
folder, other = Path(folder), Path(other)
if step == "capture":
    snapshot = get(other)
    selector = snapshot["variant"]["env"]["VARIANT"]
    if (folder.parent / "reuse-trace").exists():
        import shutil
        previous = next(folder.parent.glob("capture-000-*/trace.sqlite"))
        shutil.copyfile(previous, folder / "trace.sqlite")
    else:
        name = {"base":"original_kernel", "fused":"fused_kernel", "optimized":"final_kernel"}[selector]
        with sqlite3.connect(folder / "trace.sqlite") as db:
            db.executescript("""
                CREATE TABLE StringIds(id INTEGER, value TEXT);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                    start INTEGER, end INTEGER, demangledName INTEGER, shortName INTEGER,
                    gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                    blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                    staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
                    graphId INTEGER, graphNodeId INTEGER, streamId INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (100,1000100,1,1,1,1,1,32,1,1,0,0,2,31,7);
            """)
            db.execute("INSERT INTO StringIds VALUES (1, ?),(2, ?)", (name, folder.name))
    put(folder / "window.json", {"graph_id": 2, "start_ns": 100, "end_ns": 1000100})
elif step == "map":
    timing_path = folder / "timing.json"
    timing = get(timing_path)
    baseline = get(other)["variant"]["env"]["VARIANT"]
    operator = {"base":"old", "fused":"fusion", "optimized":"final"}[baseline]
    group = timing["groups"][0]
    entries = [{"id": operator, "label": operator, "target": "fixture source",
                "provider": "fixture", "timing_ids": [group["id"]], "kernel_calls": 1,
                "work": [{"kind":"traffic","calls":1,"params":{
                    "read_bytes":64,"write_bytes":64,"flops":0,"precision":"bf16"}}],
                "evidence": {"method":"reviewed", "reason":"fixture has exactly one call",
                  "sources":[{"file":str(other),"sha256":sha(other),"locator":"selected variant"}]}}]
    if (folder.parent / "reuse-mapping").exists():
        previous = next(folder.parent.glob("capture-000-*/mapping.json"))
        (folder / "mapping.json").write_bytes(previous.read_bytes())
    else:
        put(folder / "mapping.json", {"schema_version":1, "run":timing["run"],
                                     "timing_sha256":sha(timing_path),"entries":entries})
    anchor = {"old":"original();","fusion":"fused();","final":"optimized();"}[operator]
    put(folder / "source-map.json", {"schema_version":1,"model":"fixture","calls":{
        operator:[{"path":"model.rs","function":"decode","anchor":anchor}]}})
elif step == "profile":
    launch = get(folder / "target.json")["launch"]
    (folder / "baseline.csv").write_text(
        "ID,Kernel Name,Block Size,Grid Size,gpu__time_duration.sum\\n"
        ",,,,ns\\n"
        f'0,{launch["kernel"]},"(32, 1, 1)","(1, 1, 1)",9000\\n')
elif step == "draft":
    file = other / "model.rs"
    file.write_text(file.read_text().replace("fused();", "optimized();") + "// attempt\\n")
    put(folder / "draft.json", {"approach":"exercise routing","expected_ms":1,
                                 "technique":"fixture","precondition":"fixture"})
elif step == "build":
    current = get(folder / "baseline.json")["variant"]
    candidate = dict(current)
    if current["id"] == "fused":
        candidate.update(id="optimized", env={"VARIANT":"optimized"})
    else:
        candidate["id"] = "aa"
    put(folder / "recipe.json", {"baseline":current,"candidate":candidate,
                                 "frozen_files":{candidate["executable"]:sha(Path(candidate["executable"]))}})
'''


@pytest.fixture
def workflow(tmp_path, monkeypatch, request):
    monkeypatch.setenv("APXOPTIMIZE_LOCK_DIR", str(tmp_path))
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", repo]
    subprocess.run([*git, "init", "-q"], check=True)

    def commit(contents):
        (repo / "model.rs").write_text(f"fn decode() {{\n    {contents}();\n}}\n")
        subprocess.run([*git, "add", "model.rs"], check=True)
        subprocess.run([*git, "-c", "user.name=Fixture", "-c", "user.email=fixture@localhost",
                        "commit", "-qm", contents], check=True)
        return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()

    base = commit("original")
    fused = commit("fused")
    subprocess.run([*git, "checkout", "-q", "--detach", base], check=True)

    bench = tmp_path / "bench.py"
    bench.write_text("""import json, os
from pathlib import Path
p50 = {"base": 10, "fused": 8, "optimized": 7}[os.environ["VARIANT"]]
if os.environ["VARIANT"] == "optimized" and (Path(__file__).parent / "run/full-gap").exists():
    p50 = 6
print(json.dumps({"correct": True, "p50": p50, "p95": p50 + 1, "phase": "decode"}))
""")
    hook = tmp_path / "hook.py"
    hook.write_text(HOOK)
    run = tmp_path / "run"
    baseline = {"id": "base", "executable": sys.executable, "env": {"VARIANT": "base"}}
    candidate = put(tmp_path / "candidate.json", {
        **baseline, "id": "fused", "env": {"VARIANT": "fused"}})
    commands = {step: [sys.executable, str(hook), step] for step in
                ("capture", "map", "profile", "draft", "build", "self_test")}
    settings = {
        "schema_version": 1, "model": "fixture", "arch": "sm110", "board": "thor",
        "repo": str(repo), "revision": base, "wall_budget_s": 60, "max_attempts": 4,
        "workload": "decode", "cwd": str(tmp_path), "benchmark_args": [str(bench)],
        "numerical_requirement": "fixture equality", "reference": str(bench), "inputs": [],
        "fields": {"p50": "p50", "p95": "p95", "correctness": "correct"},
        "identity": {"phase": "decode"}, "baseline": baseline,
        "evaluation": {"timeout_s": 5, "budget_s": 10, "pairs": 6,
                       "min_improvement_ms": 0.5, "max_p95_regression_ms": 0},
        "workflow": {"precision": "bf16", "catalog": str(tmp_path / "catalog"),
                     "capture": commands.pop("capture"), "map": commands.pop("map"), "hooks": commands,
                     "hardware": str(ROOT / "skills/flow-analyze/references/thor-nominal.json")},
    }
    mode = getattr(request, "param", None)
    if mode is not None:
        settings.pop("wall_budget_s")
        settings.pop("max_attempts")
        if mode in ("parallel", "capped", "bounded", "interrupt", "superseded"):
            settings["target_p50_ms"] = 7.5
        if mode == "capped":
            settings["max_concurrency"] = 1
        if mode == "bounded":
            settings["max_attempts"] = 2
        hook.write_text(PARALLEL_HOOK)
    config = put(tmp_path / "workload.json", settings)

    command = [sys.executable, CLI]
    if mode == "no-evidence":
        command = [sys.executable, "-c",
                   "import sys; sys.path.insert(0, sys.argv.pop(1)); import apxoptimize as app; "
                   "app.SEARCH_RETRY_DELAY_S = 0.1; app.SEARCH_MAX_RETRY_DELAY_S = 0.2; "
                   "sys.exit(app.main())", str(CLI.parent)]

    def call(action, *args, code=0):
        result = subprocess.run([*command, action, "--run", run, *map(str, args)],
                                capture_output=True, text=True, timeout=22)
        assert result.returncode == code, (result.stdout, result.stderr)
        return result

    call("init", "--config", config)
    if mode is None:
        # A saved schema 1 contract from before parallel operator search.
        frozen = run / "run.json"
        document = json.loads(frozen.read_text())
        document.pop("max_concurrency")
        put(frozen, document)
        saved = run / "state.json"
        state = json.loads(saved.read_text())
        state["contract_sha256"] = ref(frozen)["sha256"]
        put(saved, state)
    call("baseline")
    call("advance")
    state = json.loads(call("status").stdout)
    sha = state["baseline"]["sha256"]
    probe_data = {"correct": True, "case_count": 1, "baseline_id": "base", "candidate_id": "fused",
                  "baseline_env": {"VARIANT": "base"}, "candidate_env": {"VARIANT": "fused"},
                  "baseline_sha256": sha, "candidate_sha256": sha}
    probe = put(tmp_path / "probe.json", probe_data)
    proposal = put(tmp_path / "fusion.json", {
        **probe_data, "baseline_revision": base, "schema_version": 1, "pattern": "producer_consumer",
        "replaced_calls": ["first", "second"], "trace": ref(Path(state["capture"]["directory"]) / "trace.sqlite"),
        "probe": ref(probe), **dict.fromkeys(("phase", "boundary", "external_uses", "numerics", "state",
                                             "capture", "expected_savings", "added_costs"), "fixture"),
    })
    def promote(code=0):
        call("evaluate", "--candidate", candidate, "--revision", fused,
             "--fusion", proposal, "--approach", "known positive", "--expected-ms", 2, code=code)

    return call, run, promote, command


def test_graph_promotion_then_kernel_promotion_and_aa_rejection(workflow):
    call, run, promote, _ = workflow
    call("advance")
    before = json.loads(call("status").stdout)
    assert before["phase"] == "graph" and not before["attempts"]
    promote()
    assert json.loads(call("status").stdout)["capture"]["generation"] == 1
    call("advance", "--graph-complete")
    state = json.loads(call("status").stdout)
    assert state["phase"] == "done"
    assert state["reason"] == "no further dispatchable candidates"
    assert state["baseline"]["variant"]["id"] == "optimized"
    assert state["generation"] == state["capture"]["generation"] == 2
    assert [row["status"] for row in state["attempts"]] == ["promoted", "promoted", "rejected"]
    assert [row["candidate"] for row in state["attempts"]] == ["fused", "fusion", "final"]
    assert len(list(run.glob("capture-*"))) == 3
    assert list((run.parent / "catalog").glob("sm110/*.results.yaml"))
    assert json.loads((run / "attempt-002/kda/wiki.json").read_text())["status"] == "no_verified_page"


@pytest.mark.parametrize("stale", ["trace", "mapping"])
def test_retry_blocks_stale_evidence_and_keeps_confirmed_fusion(workflow, stale):
    call, run, promote, _ = workflow
    blocker = run / f"reuse-{stale}"
    blocker.touch()
    promote(code=2)
    state = json.loads(call("status").stdout)
    assert state["status"] == "blocked"
    assert state["generation"] == 1
    assert len(state["attempts"]) == 1
    blocker.unlink()
    call("advance", "--graph-complete")
    assert json.loads(call("status").stdout)["generation"] == 2


def test_changed_guidance_triggers_recapture_before_dispatch(workflow):
    call, run, promote, _ = workflow
    promote()
    state = json.loads(call("status").stdout)
    directory = Path(state["capture"]["directory"])
    (directory / "guidance.json").write_text("{}")
    call("advance", "--graph-complete")
    done = json.loads(call("status").stdout)
    assert [row["status"] for row in done["attempts"]] == ["promoted", "promoted", "rejected"]
    assert len(list(run.glob("capture-001-*"))) == 2


def test_preparation_failure_does_not_spend_evaluation_slot(workflow):
    call, run, promote, _ = workflow
    promote()
    adapter = run.parent / "hook.py"
    original = adapter.read_text()
    adapter.write_text(original + '\nif step == "self_test": sys.exit(1)\n')
    call("advance", "--graph-complete", code=2)
    blocked = json.loads(call("status").stdout)
    assert blocked["attempts"][-1]["status"] == "blocked"
    assert blocked["remaining_attempts"] == 3
    adapter.write_text(original)
    # Upgrade a run that was prematurely stopped by the earlier accounting.
    path = run / "state.json"
    stopped = json.loads(path.read_text())
    stopped.update(phase="done", status="attempt_limit", reason="candidate attempt limit reached")
    put(path, stopped)
    call("advance")
    resumed = json.loads(call("status").stdout)
    assert [row["status"] for row in resumed["attempts"]] == ["promoted", "blocked", "promoted", "rejected"]
    assert resumed["remaining_attempts"] == 1


PARALLEL_HOOK = HOOK.replace(
    'name = {"base":"original_kernel", "fused":"fused_kernel", "optimized":"final_kernel"}[selector]',
    'name = "first_kernel"'
).replace(
    'db.execute("INSERT INTO StringIds VALUES (1, ?),(2, ?)", (name, folder.name))',
    '''db.execute("INSERT INTO StringIds VALUES (1, ?),(2, ?),(3, 'second_kernel')", (name, folder.name))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1000100,2000100,3,3,1,1,1,32,1,1,0,0,2,32,7)")'''
).replace(
    '"end_ns": 1000100', '"end_ns": 2000100'
).replace(
    '    if (folder.parent / "reuse-mapping").exists():',
    '''    entries[0].update(id="first", label="first")
    entries.append({**entries[0], "id":"second", "label":"second",
                    "timing_ids":[timing["groups"][1]["id"]]})
    if (folder.parent / "reuse-mapping").exists():'''
).replace(
    'operator:[{"path":"model.rs","function":"decode","anchor":anchor}]',
    '''name:[{"path":"model.rs","function":"decode","anchor":anchor}]
        for name in ("first", "second")'''
).replace(
    '    file = other / "model.rs"',
    '''    import time
    data = get(folder / "search.json")
    root = folder.parents[1]
    (root / ("draft-" + data["id"])).touch()
    if data["id"] == "first" and not data["history"] and (root / "check-overlap").exists():
        until = time.monotonic() + 5
        while not (root / "draft-second").exists() and time.monotonic() < until:
            time.sleep(.02)
        assert (root / "draft-second").exists()
    if (root / "slow-draft").exists():
        time.sleep(60)
    if data["id"] == "second" and (root / "supersede").exists():
        time.sleep(2)
    elif data["id"] == "second" or (root / "no-candidate").exists():
        put(folder / "no-candidate.json", {"reason": "fixture requested more evidence"})
        sys.exit(0)
    file = other / "model.rs"'''
).replace(
    '.replace("fused();", "optimized();") + "// attempt\\n"',
    '+ "// " + str(len(data["history"])) + "\\n"'
).replace(
    '    if current["id"] == "fused":',
    '''    if (get(folder / "search.json")["history"] or
            (folder.parents[1] / "supersede").exists()) and current["id"] == "fused":'''
)


@pytest.mark.parametrize("workflow", ["parallel", "capped", "bounded"], indirect=True)
def test_operator_search_retries_with_isolated_drafts(workflow, request):
    call, run, promote, _ = workflow
    mode = request.node.callspec.params["workflow"]
    promote()
    if mode == "parallel":
        (run / "check-overlap").touch()
    call("advance", "--graph-complete", code=3 if mode == "bounded" else 0)
    state = json.loads(call("status").stdout)
    plan = state["kernel_plan"]
    assert [row["id"] for row in plan["operators"]] == ["first", "second"]
    assert all(row["target_gpu_ms"] > 0.7 for row in plan["operators"])
    assert state["remaining_s"] is None
    tried = [item for item in state["attempts"] if item.get("search") and item.get("evaluation_started")]
    assert [item["candidate"] for item in tried] == ["first"] * (1 if mode == "bounded" else 2)
    if mode == "bounded":
        assert state["status"] == "attempt_limit"
        assert state["remaining_attempts"] == 0
    else:
        assert state["status"] == "target_reached"
        assert state["baseline"]["p50"] == 7
        assert state["remaining_attempts"] is None
        assert [item["status"] for item in tried] == ["rejected", "promoted"]
        assert (run / "draft-second").exists()


@pytest.mark.parametrize("workflow", ["no-evidence"], indirect=True)
def test_default_targets_survive_no_candidate_and_resume(workflow):
    import time

    call, run, promote, command = workflow
    promote()
    blocker = run / "no-candidate"
    blocker.touch()
    (run / "full-gap").touch()
    with subprocess.Popen([*command, "advance", "--run", run, "--graph-complete"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        deadline = time.monotonic() + 12
        waiting = None
        try:
            while process.poll() is None and time.monotonic() < deadline:
                waiting = json.loads((run / "state.json").read_text())
                if waiting["status"] == "needs_evidence":
                    break
                time.sleep(0.02)
            if process.poll() is not None:
                pytest.fail(str(process.communicate()))
            assert waiting is not None and waiting["status"] == "needs_evidence"
            assert waiting["phase"] == "kernel"
            plan = waiting["kernel_plan"]
            assert plan["target_is_estimate"]
            assert plan["target_p50_ms"] == pytest.approx(6, abs=0.01)
            assert all(row["target_gpu_ms"] < 0.01 for row in plan["operators"])
            blocker.unlink()
            assert process.wait(timeout=12) == 0
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
    after = json.loads(call("status").stdout)
    assert after["status"] == "target_reached"
    assert after["search_epoch"] >= 1
    assert after["kernel_plan"] == plan
    assert after["remaining_attempts"] is None


@pytest.mark.parametrize("workflow", ["interrupt"], indirect=True)
def test_interrupt_can_be_observed_and_resumed(workflow):
    import time

    call, run, promote, _ = workflow
    promote()
    slow = run / "slow-draft"
    slow.touch()
    with subprocess.Popen([sys.executable, CLI, "advance", "--run", run, "--graph-complete"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
        deadline = time.monotonic() + 10
        while not (run / "draft-first").exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        try:
            assert (run / "draft-first").exists()
            active = json.loads(call("status").stdout)
            assert any(item["status"] == "preparing" for item in active["attempts"])
        finally:
            process.terminate()
            assert process.wait(timeout=5) == 2
    state = json.loads(call("status").stdout)
    assert state["status"] == "interrupted"
    assert state["baseline"]["variant"]["id"] == "fused"
    assert all(item["status"] != "preparing" for item in state["attempts"])
    slow.unlink()
    call("advance")
    assert json.loads(call("status").stdout)["status"] == "target_reached"


@pytest.mark.parametrize("workflow", ["superseded"], indirect=True)
def test_promotion_cancels_unfinished_old_revision(workflow):
    call, run, promote, _ = workflow
    promote()
    (run / "supersede").touch()
    (run / "check-overlap").touch()
    call("advance", "--graph-complete")
    state = json.loads(call("status").stdout)
    assert state["status"] == "target_reached"
    first, second = state["attempts"][1:]
    assert first["status"] == "promoted"
    assert second["status"] in ("cancelled", "superseded")
    assert "evaluation_started" not in second
