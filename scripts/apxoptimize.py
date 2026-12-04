#!/usr/bin/env python3
"""Freeze a model optimization run and evaluate candidates against its confirmed baseline."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import apxeval
import apxfusion
import apxworkflow


class BudgetExpired(TimeoutError):
    pass


class BoardBusy(TimeoutError):
    pass


def evaluated_attempts(state):
    # A recorded kernel preparation failure has not started apxeval.
    # Interrupted preparations and legacy attempts keep their existing accounting.
    return sum(not (attempt.get("stage") == "kernel" and attempt["status"] == "blocked"
                    and not attempt.get("interrupted") and not attempt.get("evaluation_started")
                    and not attempt.get("decision"))
               for attempt in state["attempts"])


def remaining(contract):
    seconds = contract["deadline"] - time.time()
    if seconds <= 0:
        raise BudgetExpired("run wall-clock budget exhausted")
    return seconds


def revision(repo, ref):
    apxeval.line(ref, "revision")
    return subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
        text=True, timeout=10,
    ).strip()


def absolute_file(path):
    return str(Path(apxeval.line(path, "file")).resolve(strict=True))


def variant(document):
    return {
        "id": apxeval.line(document["id"], "variant id"),
        "executable": absolute_file(document["executable"]),
        "env": document.get("env", {}),
    }


def merge_evidence(files, additional):
    for path, expected in additional.items():
        if path in files and files[path] != expected:
            raise ValueError(f"conflicting frozen evidence for {path}")
        files[path] = expected


def verify_files(files):
    for path, expected in files.items():
        if apxeval.digest(path) != expected:
            raise ValueError(f"frozen input changed: {path}")


def recipe(contract, baseline, candidate, candidate_digest):
    return {
        **contract["benchmark"],
        "baseline": baseline["variant"],
        "candidate": candidate,
        "frozen_files": {
            **contract["inputs"],
            baseline["variant"]["executable"]: baseline["sha256"],
            candidate["executable"]: candidate_digest,
        },
        "policy": {**contract["evaluation"], "baseline_p50_ms": baseline["p50"]},
    }


def init(args):
    started = time.time()
    config = apxeval.read(args.config)
    if config.get("schema_version") != 1:
        raise ValueError("expected workload configuration schema_version 1")
    board = apxeval.line(config["board"], "board")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", board):
        raise ValueError("board must be a stable lowercase identifier for the physical device")
    repo = str(Path(config["repo"]).resolve(strict=True))
    budget = apxeval.number(config["wall_budget_s"], "wall_budget_s", minimum=1)
    initial = variant(config["baseline"])
    reference = absolute_file(config["reference"])
    if not isinstance(config["inputs"], list):
        raise ValueError("inputs must be a list of file paths")
    inputs = {path: apxeval.digest(path) for path in
              {reference, *(absolute_file(path) for path in config["inputs"])}}
    baseline = {
        "revision": revision(repo, config["revision"]),
        "variant": initial,
        "sha256": apxeval.digest(initial["executable"]),
    }
    benchmark = {key: config[key] for key in (
        "workload", "numerical_requirement", "cwd", "benchmark_args", "fields", "identity",
    )}
    benchmark.update(schema_version=1, max_errors=config.get("max_errors", {}), env=config.get("env", {}))
    evaluation = {key: config["evaluation"][key] for key in (
        "min_improvement_ms", "max_p95_regression_ms", "timeout_s", "budget_s", "pairs",
    )}
    evaluation["extra_pairs"] = config["evaluation"].get("extra_pairs", 0)
    contract = {
        "schema_version": 1, "repo": repo, "board": board, "reference": reference,
        "model": apxeval.line(config["model"], "model"),
        "arch": apxeval.line(config["arch"], "arch"),
        "started": started, "wall_budget_s": budget, "deadline": started + budget,
        "max_attempts": apxeval.integer(config["max_attempts"], "max_attempts", 1),
        "benchmark": benchmark, "inputs": inputs, "evaluation": evaluation,
        "initial": baseline,
    }
    if "workflow" in config:
        contract["workflow"] = apxworkflow.configure(config["workflow"], contract["arch"])
    apxeval.validate_recipe(recipe(contract, {**baseline, "p50": 1}, initial, baseline["sha256"]))
    remaining(contract)
    args.run.mkdir(parents=True)
    apxeval.write(args.run / "run.json", contract)
    save(args.run, {
        "contract_sha256": apxeval.digest(args.run / "run.json"),
        "baseline": None, "initial_measurement": None, "attempts": [],
        "status": "needs_baseline", "reason": None, "active": None,
        **({"phase": "graph", "generation": 0, "capture": None} if "workflow" in contract else {}),
    })


def save(run, state):
    with tempfile.NamedTemporaryFile(mode="w", dir=run, delete=False) as output:
        staged = Path(output.name)
        try:
            json.dump(state, output, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
            staged.replace(run / "state.json")
        finally:
            staged.unlink(missing_ok=True)


def load(run):
    state = apxeval.read(run / "state.json")
    path = run / "run.json"
    if apxeval.digest(path) != state["contract_sha256"]:
        raise ValueError("run contract changed")
    return apxeval.read(path), state


@contextmanager
def lock(path, contract=None):
    descriptor = os.open(path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o664)
    with os.fdopen(descriptor, "rb") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if contract is None:
                    raise BoardBusy("run is active in another process") from None
                time.sleep(min(0.1, remaining(contract)))
        yield handle.fileno()


def board_lock(contract):
    folder = Path(os.environ.get("APXOPTIMIZE_LOCK_DIR", "/tmp"))
    return lock(folder / f"apxoptimize-{contract['board']}.lock", contract)


def run_command(command, timeout, lock_fd, *, cwd=None, env=None, stdout=None, stderr=None):
    with subprocess.Popen(
        command, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
        start_new_session=True, pass_fds=(lock_fd,),
    ) as process:
        try:
            return process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def recover_interrupted(run, state):
    if state["active"]:
        state["status"] = "blocked"
        state["reason"] = "previous operation interrupted; retained last confirmed baseline"
        for attempt in state["attempts"]:
            if attempt["status"] == "running":
                attempt.update(status="blocked", reason=state["reason"], interrupted=True)
        state["active"] = None
        save(run, state)


@contextmanager
def operation(run, contract, state, name, directory):
    try:
        remaining(contract)
        with board_lock(contract) as board_fd:
            remaining(contract)
            state.update(active={"operation": name, "directory": str(directory)}, status="running", reason=None)
            save(run, state)
            yield board_fd
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        if isinstance(error, BudgetExpired) or time.time() >= contract["deadline"]:
            status, reason = "budget_exhausted", "run wall-clock budget exhausted"
        else:
            status, reason = "blocked", str(error) or "operation interrupted"
        state.update(status=status, reason=reason, active=None)
        for attempt in state["attempts"]:
            if attempt["status"] == "running":
                attempt.update(status=status, reason=reason)
        save(run, state)
        if status == "budget_exhausted":
            raise BudgetExpired(reason) from error
        raise
    else:
        state["active"] = None
        save(run, state)


def baseline(args, contract, state):
    if state["baseline"] is not None:
        raise ValueError("run already has a confirmed baseline")
    directory = args.run / f"baseline-{time.time_ns()}"
    original = contract["initial"]
    benchmark = recipe(contract, {**original, "p50": 1}, original["variant"], original["sha256"])
    with operation(args.run, contract, state, "baseline", directory) as board_fd:
        verify_files(benchmark["frozen_files"])
        result = apxeval.measure(
            benchmark, "baseline", directory,
            min(remaining(contract), contract["evaluation"]["timeout_s"]),
            runner=lambda command, **kwargs: subprocess.CompletedProcess(
                command, run_command(command, lock_fd=board_fd, **kwargs)),
        )
        if not result["correctness"]:
            raise ValueError("initial baseline failed correctness")
        verify_files(benchmark["frozen_files"])
        remaining(contract)
        state.update(
            baseline={**original, "p50": result["p50"]},
            initial_measurement={"path": str(directory), **result},
            status="ready",
        )


def evaluate(args, contract, state):
    if "workflow" in contract:
        if state["phase"] != "graph" or args.fusion is None:
            raise ValueError("submit graph fusions with --fusion and use advance for kernel tuning")
        if not apxworkflow.is_current(state):
            raise ValueError("refresh the promoted baseline with advance before evaluating a fusion")
    current = state["baseline"]
    if current is None:
        raise ValueError("measure the initial baseline before evaluating candidates")
    remaining(contract)
    if evaluated_attempts(state) >= contract["max_attempts"]:
        state.update(status="attempt_limit", reason="candidate attempt limit reached")
        save(args.run, state)
        raise BudgetExpired(state["reason"])
    candidate = variant(apxeval.read(args.candidate))
    candidate_revision = revision(contract["repo"], args.revision)
    candidate_digest = apxeval.digest(candidate["executable"])
    benchmark = recipe(contract, current, candidate, candidate_digest)
    directory = args.run / f"attempt-{len(state['attempts']) + 1:03d}"
    with operation(args.run, contract, state, "evaluate", directory) as board_fd:
        verify_files({**contract["inputs"], current["variant"]["executable"]: current["sha256"]})
        if args.fusion is not None:
            fusion_files = apxfusion.check(args.fusion.resolve(), current, candidate, candidate_digest)
            if "workflow" in contract:
                capture = state["capture"]
                verify_files(capture["files"])
                trace = str(Path(capture["directory"]) / "trace.sqlite")
                if fusion_files.get(trace) != apxworkflow.trace_digest(capture):
                    raise ValueError("fusion proposal must cite the current workflow trace")
            merge_evidence(benchmark["frozen_files"], fusion_files)
        verify_files(benchmark["frozen_files"])
        benchmark["policy"]["budget_s"] = min(benchmark["policy"]["budget_s"], remaining(contract))
        apxeval.validate_recipe(benchmark)
        attempt = {
            "candidate": candidate["id"], "revision": candidate_revision,
            "directory": str(directory), "status": "running",
        }
        if "workflow" in contract:
            attempt.update(stage="graph", generation=state["generation"])
        if args.fusion is not None:
            attempt["fusion"] = str(args.fusion.resolve())
        state["attempts"].append(attempt)
        save(args.run, state)
        directory.mkdir()
        batch, frozen_recipe, task = (directory / name for name in ("batch.json", "recipe.json", "task"))
        apxeval.write(batch, {"schema_version": 1, "candidate": {
            "id": candidate["id"], "label": candidate["id"],
        }})
        apxeval.write(frozen_recipe, benchmark)
        apxeval.contract(SimpleNamespace(
            batch=batch, recipe=frozen_recipe, approach=args.approach, expected_ms=args.expected_ms, out=task,
        ))
        code = confirm(contract, state, attempt, task, candidate_digest, board_fd)
    if code == 0 and "workflow" in contract:
        refresh(args.run, contract, state)
    return code


def confirm(contract, state, attempt, task, candidate_digest, board_fd):
    evaluation = task / "evaluation"
    command = [
        sys.executable, str(Path(apxeval.__file__).resolve()), "confirm",
        "--contract", str(task / "contract.json"), "--out", str(evaluation),
    ]
    code = run_command(command, remaining(contract), board_fd)
    decision_path = evaluation / "decision.json"
    decision = apxeval.read(decision_path)
    attempt["decision"] = str(decision_path)
    if code not in (0, 1):
        raise ValueError(decision["reason"])
    remaining(contract)
    attempt.update(status=decision["status"], reason=decision["reason"])
    if code == 0:
        if "workflow" in contract:
            state["generation"] += 1
        state["baseline"] = {
            "revision": attempt["revision"], "variant": decision["next_baseline"],
            "sha256": candidate_digest, "p50": decision["looks"][-1]["candidate_p50_ms"],
        }
    state.update(status="ready", reason=None)
    return code


def execute_step(directory, contract, board_fd, label, command):
    with (directory / f"{label}.log").open("xb") as log:
        code = run_command(command, remaining(contract), board_fd, stdout=log, stderr=subprocess.STDOUT)
    if code:
        raise ValueError(f"{label} failed ({code}); see {log.name} in {directory}")


def refresh(run, contract, state):
    current = state["baseline"]
    directory = run / f"capture-{state['generation']:03d}-{time.time_ns()}"
    with operation(run, contract, state, "refresh", directory) as board_fd:
        frozen = {**contract["inputs"], current["variant"]["executable"]: current["sha256"]}
        verify_files(frozen)
        capture = apxworkflow.refresh(
            directory, contract, current, state["generation"],
            lambda label, command: execute_step(directory, contract, board_fd, label, command),
        )
        verify_files(frozen)
        trace = apxworkflow.trace_digest(capture)
        history = state.setdefault("trace_history", [])
        if trace in history:
            raise ValueError("refresh reused a previous baseline's trace")
        remaining(contract)
        verify_files(capture["files"])
        history.append(trace)
        state.update(capture=capture, status="ready", reason=None)


def dispatch(run, contract, state, operator, launch):
    current = state["baseline"]
    capture = state["capture"]
    generation = state["generation"]
    directory = run / f"attempt-{len(state['attempts']) + 1:03d}"
    with operation(run, contract, state, "kernel", directory) as board_fd:
        frozen = {**contract["inputs"], current["variant"]["executable"]: current["sha256"], **capture["files"]}
        verify_files(frozen)
        directory.mkdir()
        attempt = {"candidate": operator, "directory": str(directory), "status": "running",
                   "generation": generation, "stage": "kernel"}
        state["attempts"].append(attempt)
        save(run, state)
        prepared = apxworkflow.prepare(
            directory, contract, current, capture, operator, launch,
            lambda label, command: execute_step(directory, contract, board_fd, label, command),
        )
        verify_files(frozen)
        verify_files(prepared["files"])
        candidate = prepared["candidate"]
        candidate_sha = prepared["files"][candidate["executable"]]
        benchmark = recipe(contract, current, candidate, candidate_sha)
        merge_evidence(benchmark["frozen_files"], prepared["files"])
        merge_evidence(benchmark["frozen_files"], capture["files"])
        benchmark["policy"]["budget_s"] = min(benchmark["policy"]["budget_s"], remaining(contract))
        verify_files(benchmark["frozen_files"])
        recipe_path = directory / "recipe.json"
        apxeval.write(recipe_path, benchmark)
        draft = prepared["draft"]
        task = directory / "task"
        apxeval.contract(SimpleNamespace(batch=prepared["batch"], recipe=recipe_path, out=task,
                                         approach=draft["approach"], expected_ms=draft["expected_ms"]))
        attempt.update(revision=prepared["revision"], evaluation_started=True)
        save(run, state)
        code = confirm(contract, state, attempt, task, candidate_sha, board_fd)
        attempt["catalog_pending"] = True
        return code


def advance(args, contract, state):
    run = args.run
    workflow = contract.get("workflow")
    if not workflow or state["baseline"] is None:
        raise ValueError("advance requires a configured workflow with a measured baseline")
    if state["phase"] == "done":
        if state["status"] != "attempt_limit":
            return 0
        if evaluated_attempts(state) >= contract["max_attempts"]:
            return 3
        # Runs stopped by a previous version may have counted a failed
        # preparation. Resume them under the frozen evaluation limit.
        state.update(phase="kernel", status="ready", reason=None)
        save(run, state)
    if args.graph_complete and state["phase"] == "graph":
        remaining(contract)
        state["phase"] = "kernel"
        save(run, state)
    while True:
        remaining(contract)
        for attempt in state["attempts"]:
            if attempt.get("catalog_pending"):
                apxworkflow.record(Path(attempt["directory"]), workflow["catalog"], remaining(contract))
                attempt["catalog_pending"] = False
                save(run, state)
        if apxworkflow.is_current(state):
            try:
                verify_files(state["capture"]["files"])
            except (OSError, ValueError):
                state["capture"] = None
                save(run, state)
        if not apxworkflow.is_current(state):
            refresh(run, contract, state)
        if state["phase"] == "graph":
            return 0
        if evaluated_attempts(state) >= contract["max_attempts"]:
            state.update(phase="done", status="attempt_limit", reason="candidate attempt limit reached")
            save(run, state)
            return 3
        excluded = {item["candidate"] for item in state["attempts"]
                    if item.get("stage") == "kernel" and item["generation"] == state["generation"]
                    and item["status"] == "rejected"}
        selected = apxworkflow.next_candidate(contract, state["capture"], state["baseline"], excluded)
        if selected is None:
            state.update(phase="done", status="complete", reason="no further dispatchable candidates")
            save(run, state)
            return 0
        dispatch(run, contract, state, *selected)


def board_exec(args, contract, state):
    command = args.argv
    if command and command[0] == "--":
        command = command[1:]
    apxeval.argv(command, "board command")
    terminal = (state["status"], state["reason"]) if state.get("phase") == "done" else None
    with operation(args.run, contract, state, "board-exec", args.run) as board_fd:
        code = run_command(command, remaining(contract), board_fd)
        if code:
            raise ValueError(f"board command exited with status {code}")
        remaining(contract)
        state["status"], state["reason"] = terminal or (
            "ready" if state["baseline"] else "needs_baseline", None)


def status(run, contract, state):
    if time.time() >= contract["deadline"]:
        state.update(status="budget_exhausted", reason="run wall-clock budget exhausted")
    elif state["status"] == "ready" and evaluated_attempts(state) >= contract["max_attempts"] and state.get("phase") != "done":
        state.update(status="attempt_limit", reason="candidate attempt limit reached")
    print(json.dumps({
        **state, "remaining_s": max(0, contract["deadline"] - time.time()),
        "remaining_attempts": contract["max_attempts"] - evaluated_attempts(state),
        "run": str(run),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "baseline", "status", "evaluate", "board-exec", "advance"):
        command = commands.add_parser(name)
        command.add_argument("--run", required=True, type=Path)
        if name == "init":
            command.add_argument("--config", required=True, type=Path)
        elif name == "evaluate":
            command.add_argument("--candidate", required=True, type=Path)
            command.add_argument("--revision", required=True)
            command.add_argument("--fusion", type=Path, help="fusion proposal and subgraph probe evidence")
            command.add_argument("--approach", required=True)
            command.add_argument("--expected-ms", required=True, type=float)
        elif name == "advance":
            command.add_argument("--graph-complete", action="store_true")
        elif name == "board-exec":
            command.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.run = args.run.resolve()
    try:
        if args.command == "init":
            init(args)
            return 0
        with lock(args.run / ".lock"):
            contract, state = load(args.run)
            recover_interrupted(args.run, state)
            if args.command == "status":
                status(args.run, contract, state)
                return 0
            action = {"baseline": baseline, "evaluate": evaluate, "board-exec": board_exec, "advance": advance}[args.command]
            try:
                return action(args, contract, state)
            except BudgetExpired:
                if state["status"] != "attempt_limit":
                    state.update(status="budget_exhausted", reason="run wall-clock budget exhausted")
                    save(args.run, state)
                raise
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                if args.command == "advance":
                    state.update(status="blocked", reason=str(error))
                    save(args.run, state)
                raise
    except BudgetExpired as error:
        print(error, file=sys.stderr)
        return 3
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        print(str(error) or "operation interrupted", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
