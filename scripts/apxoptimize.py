#!/usr/bin/env python3
"""Freeze a model optimization run and evaluate candidates against its confirmed baseline."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from threading import Event
import time
from types import SimpleNamespace

import apxeval
import apxfusion
import apxworkflow


SEARCH_RETRY_DELAY_S = 30
SEARCH_MAX_RETRY_DELAY_S = 600


class BudgetExpired(TimeoutError):
    pass


class BoardBusy(TimeoutError):
    pass


class Cancelled(Exception):
    pass


def evaluated_attempts(state):
    # A recorded kernel preparation failure has not started apxeval.
    # Interrupted preparations and legacy attempts keep their existing accounting.
    return sum(
        bool(attempt.get("evaluation_started")) if attempt.get("search") else
        not (attempt.get("stage") == "kernel" and attempt["status"] == "blocked"
             and not attempt.get("interrupted") and not attempt.get("evaluation_started")
             and not attempt.get("decision"))
        for attempt in state["attempts"]
    )


def at_attempt_limit(contract, state):
    maximum = contract["max_attempts"]
    return maximum is not None and evaluated_attempts(state) >= maximum


def deadline_reached(contract):
    return contract["deadline"] is not None and time.time() >= contract["deadline"]


def remaining(contract):
    if contract["deadline"] is None:
        return math.inf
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
    budget = config.get("wall_budget_s")
    if budget is not None:
        budget = apxeval.number(budget, "wall_budget_s", minimum=1)
    attempts = config.get("max_attempts")
    if attempts is not None:
        attempts = apxeval.integer(attempts, "max_attempts", 1)
    concurrency = config.get("max_concurrency")
    if concurrency is not None:
        concurrency = apxeval.integer(concurrency, "max_concurrency", 1)
    target = config.get("target_p50_ms")
    if target is not None:
        target = apxeval.number(target, "target_p50_ms", minimum=0)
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
        "started": started, "wall_budget_s": budget, "deadline": None if budget is None else started + budget,
        "max_attempts": attempts, "max_concurrency": concurrency, "target_p50_ms": target,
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
def lock(path, contract=None, cancel=None):
    descriptor = os.open(path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o664)
    with os.fdopen(descriptor, "rb") as handle:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if contract is None:
                    raise BoardBusy("run is active in another process") from None
                time.sleep(min(0.1, remaining(contract)))
        yield handle.fileno()


def board_lock(contract, cancel=None):
    folder = Path(os.environ.get("APXOPTIMIZE_LOCK_DIR", "/tmp"))
    return lock(folder / f"apxoptimize-{contract['board']}.lock", contract, cancel)


def run_command(command, timeout, lock_fd, *, cwd=None, env=None, stdout=None, stderr=None, cancel=None):
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    with subprocess.Popen(
        command, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
        start_new_session=True, pass_fds=() if lock_fd is None else (lock_fd,),
    ) as process:
        try:
            if cancel is None:
                return process.wait(timeout=None if math.isinf(timeout) else timeout)
            expires = time.monotonic() + timeout
            while not cancel.is_set():
                wait = expires - time.monotonic()
                if wait <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    return process.wait(timeout=min(wait, 0.2))
                except subprocess.TimeoutExpired:
                    continue
            raise Cancelled()
        except (subprocess.TimeoutExpired, KeyboardInterrupt, Cancelled):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def has_active_work(state):
    return state["active"] or any(attempt["status"] == "preparing" for attempt in state["attempts"])


def recover_interrupted(run, state):
    if has_active_work(state):
        state["status"] = "blocked"
        state["reason"] = "previous operation interrupted; retained last confirmed baseline"
        for attempt in state["attempts"]:
            if attempt["status"] in ("running", "preparing"):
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
        if isinstance(error, BudgetExpired) or deadline_reached(contract):
            status, reason = "budget_exhausted", "run wall-clock budget exhausted"
        else:
            status, reason = "blocked", str(error) or "operation interrupted"
        state.update(status=status, reason=reason, active=None)
        for attempt in state["attempts"]:
            if attempt["status"] == "running" and attempt["directory"] == str(directory):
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
    finish_if_target_reached(args.run, contract, state)


def evaluate(args, contract, state):
    if goal_reached(contract, state):
        raise ValueError("confirmed end-to-end p50 reached the goal")
    if "workflow" in contract:
        if state["phase"] != "graph" or args.fusion is None:
            raise ValueError("submit graph changes with --fusion and use advance for kernel tuning")
        if not apxworkflow.is_current(state):
            raise ValueError("refresh the promoted baseline with advance before evaluating a graph candidate")
    current = state["baseline"]
    if current is None:
        raise ValueError("measure the initial baseline before evaluating candidates")
    remaining(contract)
    if at_attempt_limit(contract, state):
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
                    raise ValueError("graph proposal must cite the current workflow trace")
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
    if code == 0 and not finish_if_target_reached(args.run, contract, state) and "workflow" in contract:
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
    if attempt.get("stage") == "kernel":
        attempt["catalog_pending"] = True
    state.update(status="ready", reason=None)
    return code


def execute_step(directory, contract, board_fd, label, command, *, cancel=None):
    overrides = contract["workflow"].get("step_timeouts_s", {})
    timeout = min(remaining(contract), overrides.get(label, apxworkflow.STEP_TIMEOUTS.get(label, 600)))
    with (directory / f"{label}.log").open("xb") as log:
        code = run_command(command, timeout, board_fd, stdout=log, stderr=subprocess.STDOUT, cancel=cancel)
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


def ensure_capture(run, contract, state):
    if apxworkflow.is_current(state):
        try:
            verify_files(state["capture"]["files"])
            return
        except (OSError, ValueError):
            state["capture"] = None
            save(run, state)
    refresh(run, contract, state)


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
        return confirm_prepared(run, contract, state, attempt, prepared, board_fd)


def prepare_search(contract, baseline, capture, search, directory, cancel):
    def execute(label, command):
        logs = directory if label == "commit" else directory / "kda"
        if label in ("profile", "self-test") or (
                label == "build" and not contract["workflow"]["isolated_build"]):
            with board_lock(contract, cancel) as board_fd:
                execute_step(logs, contract, board_fd, label, command, cancel=cancel)
        else:
            execute_step(logs, contract, None, label, command, cancel=cancel)

    frozen = {**contract["inputs"], baseline["variant"]["executable"]: baseline["sha256"],
              **capture["files"]}
    verify_files(frozen)
    result = apxworkflow.prepare(directory, contract, baseline, capture, search["id"], search["launch"],
                                 execute, search=search, timeout=min(remaining(contract), 60))
    verify_files(frozen)
    return result


def confirm_prepared(run, contract, state, attempt, prepared, board_fd):
    current, capture = state["baseline"], state["capture"]
    directory = Path(attempt["directory"])
    candidate = prepared["candidate"]
    digest = prepared["files"][candidate["executable"]]
    benchmark = recipe(contract, current, candidate, digest)
    merge_evidence(benchmark["frozen_files"], prepared["files"])
    merge_evidence(benchmark["frozen_files"], capture["files"])
    verify_files(benchmark["frozen_files"])
    benchmark["policy"]["budget_s"] = min(benchmark["policy"]["budget_s"], remaining(contract))
    recipe_path = directory / "recipe.json"
    apxeval.write(recipe_path, benchmark)
    draft = prepared["draft"]
    task = directory / "task"
    apxeval.contract(SimpleNamespace(
        batch=prepared["batch"], recipe=recipe_path, out=task, approach=draft["approach"],
        expected_ms=draft["expected_ms"], operator_target=attempt.get("target"),
    ))
    attempt.update(revision=prepared["revision"], status="running", evaluation_started=True)
    save(run, state)
    code = confirm(contract, state, attempt, task, digest, board_fd)
    return code


def finish(run, state, status, reason):
    state.update(status=status, reason=reason)
    if status in ("target_reached", "attempt_limit", "budget_exhausted"):
        state["phase"] = "done"
    save(run, state)


def goal_reached(contract, state):
    target = state.get("kernel_plan", {}).get("target_p50_ms", contract.get("target_p50_ms"))
    return state["baseline"] is not None and target is not None and state["baseline"]["p50"] <= target


def search_queue(contract, state):
    baseline, capture = state["baseline"], state["capture"]
    document = apxworkflow.guidance(capture, baseline)
    timings = {item["id"]: item for group in ("candidates", "at_or_below_nominal")
               for item in document[group]}
    generation = state["generation"]
    epoch = state.get("search_epoch", 0)
    histories = {}
    for attempt in state["attempts"]:
        if attempt.get("search"):
            histories.setdefault(attempt["candidate"], []).append(attempt)
    queue, progress = [], []
    for item in state["kernel_plan"]["operators"]:
        operator = item["id"]
        history = histories.get(operator, [])
        current = [attempt for attempt in history if attempt["generation"] == generation]
        timing = timings.get(operator)
        observed = timing["gpu_ms"] if timing else None
        entry = {**item, "current_gpu_ms": observed, "attempt_count": len(history)}
        if observed is None:
            entry.update(status="needs_attribution", reason="operator is absent from current mapped timing")
        elif observed <= item["target_gpu_ms"]:
            entry.update(status="target_reached")
        elif timing["gap_ms"] <= 0:
            entry.update(status="needs_attribution", reason="current nominal estimate differs from the frozen target")
        elif current and current[-1]["epoch"] == epoch and current[-1]["status"] in (
                "blocked", "invalid", "no_candidate"):
            entry.update(status=current[-1]["status"], reason=current[-1]["reason"])
        else:
            try:
                launch = apxworkflow.launch_for(contract, capture, baseline, operator)
                reason = "operator has no exclusive attributed launch"
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                launch, reason = None, str(error)
            if launch is None:
                entry.update(status="needs_attribution", reason=reason)
            else:
                entry.update(status="ready")
                queue.append({**item, "current_gpu_ms": observed, "launch": launch,
                              "target_p50_ms": state["kernel_plan"]["target_p50_ms"],
                              "history": history, "current_attempts": len(current)})
        progress.append(entry)
    state["operators"] = progress
    return sorted(queue, key=lambda item: (item["current_attempts"], len(item["history"])))


def search_wave(run, contract, state, queue):
    baseline, capture = state["baseline"], state["capture"]
    cancel = Event()
    workers = min(len(queue), contract["max_concurrency"] or len(queue))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        pending = deque(queue)
        try:
            while True:
                remaining(contract)
                if baseline == state["baseline"]:
                    while pending and len(active) < workers:
                        search = pending.popleft()
                        attempt = start_search(run, state, search)
                        future = pool.submit(prepare_search, contract, baseline, capture, search,
                                             Path(attempt["directory"]), cancel)
                        active[future] = (attempt, search)
                if not active:
                    return
                done, _ = wait(active, timeout=0.2, return_when=FIRST_COMPLETED)
                for future in done:
                    remaining(contract)
                    attempt, search = active[future]
                    try:
                        prepared = future.result()
                    except BudgetExpired:
                        raise
                    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                        attempt.update(status="blocked", reason=str(error))
                    else:
                        accept_prepared(run, contract, state, baseline, attempt, prepared)
                    active.pop(future)
                    save(run, state)
                    if goal_reached(contract, state) or at_attempt_limit(contract, state):
                        return
                    if attempt.get("catalog_pending"):
                        record_pending(run, contract, state)
                    if attempt["status"] == "rejected":
                        pending.append({**search, "history": [*search["history"], attempt]})
        finally:
            cancel.set()
            for attempt, _ in active.values():
                if attempt["status"] == "preparing":
                    attempt.update(status="cancelled", reason="search wave stopped")
            save(run, state)


def start_search(run, state, search):
    directory = run / f"attempt-{len(state['attempts']) + 1:03d}"
    directory.mkdir()
    attempt = {
        "candidate": search["id"], "directory": str(directory), "status": "preparing",
        "generation": state["generation"], "stage": "kernel", "search": True,
        "epoch": state.get("search_epoch", 0),
        "target": {key: search[key] for key in ("id", "current_gpu_ms", "target_gpu_ms", "gap_ms")},
    }
    state["attempts"].append(attempt)
    save(run, state)
    return attempt


def accept_prepared(run, contract, state, baseline, attempt, prepared):
    if "no_candidate" in prepared:
        attempt.update(status="no_candidate", reason=prepared["no_candidate"])
        return
    attempt.update(patch_id=prepared["patch_id"], revision=prepared["revision"])
    if baseline != state["baseline"]:
        attempt.update(status="superseded", reason="another candidate advanced the baseline")
        return
    duplicate = any(
        previous.get("patch_id") == prepared["patch_id"]
        and previous["candidate"] == attempt["candidate"]
        and previous["generation"] == attempt["generation"]
        and previous.get("decision")
        for previous in state["attempts"])
    if duplicate:
        attempt.update(status="no_candidate", reason="draft repeated an evaluated patch")
        return
    try:
        with operation(run, contract, state, "kernel", Path(attempt["directory"])) as board_fd:
            confirm_prepared(run, contract, state, attempt, prepared, board_fd)
    except BudgetExpired:
        raise
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        decision_path = attempt.get("decision")
        decision = apxeval.read(decision_path) if decision_path else {}
        attempt.update(status="invalid" if attempt.get("evaluation_started") else "blocked", reason=str(error))
        if decision.get("reason") == "baseline_correctness":
            # The shared reference must be requalified before evaluating other candidates.
            raise


def advance_search(args, contract, state):
    run = args.run
    if args.retry_search:
        reopen_search(run, state)
    retry_delay = SEARCH_RETRY_DELAY_S
    while True:
        if finish_if_target_reached(run, contract, state):
            return 0
        remaining(contract)
        record_pending(run, contract, state)
        if at_attempt_limit(contract, state):
            finish(run, state, "attempt_limit", "candidate attempt limit reached")
            return 3
        ensure_capture(run, contract, state)
        if not state.get("kernel_plan", {}).get("operators"):
            plan = apxworkflow.plan(state["capture"], state["baseline"], contract.get("target_p50_ms"))
            state["kernel_plan"] = plan
            save(run, state)
            if plan["target_p50_ms"] is not None:
                print(f"End-to-end p50 goal {plan['target_p50_ms']:.6g} ms. "
                      f"Frozen {len(plan['operators'])} operator targets.", flush=True)
                for item in plan["operators"]:
                    print(f"  {item['id']} GPU {item['initial_gpu_ms']:.6g} → "
                          f"{item['target_gpu_ms']:.6g} ms per replay", flush=True)
        if finish_if_target_reached(run, contract, state):
            return 0
        queue = search_queue(contract, state)
        if not queue:
            reason = f"target remains open; retrying candidate search in {retry_delay:g} s"
            finish(run, state, "needs_evidence", reason)
            print(reason, file=sys.stderr, flush=True)
            time.sleep(min(retry_delay, remaining(contract)))
            remaining(contract)
            retry_delay = min(retry_delay * 2, SEARCH_MAX_RETRY_DELAY_S)
            reopen_search(run, state)
            continue
        generation = state["generation"]
        search_wave(run, contract, state, queue)
        if state["generation"] != generation:
            retry_delay = SEARCH_RETRY_DELAY_S


def reopen_search(run, state):
    state["search_epoch"] = state.get("search_epoch", 0) + 1
    state["capture"] = None
    save(run, state)


def record_pending(run, contract, state):
    for attempt in state["attempts"]:
        if attempt.get("catalog_pending"):
            apxworkflow.record(Path(attempt["directory"]), contract["workflow"]["catalog"],
                               min(remaining(contract), 600))
            attempt["catalog_pending"] = False
            save(run, state)


def finish_if_target_reached(run, contract, state):
    if not goal_reached(contract, state):
        return False
    finish(run, state, "target_reached", "confirmed end-to-end p50 reached the goal")
    if not deadline_reached(contract):
        record_pending(run, contract, state)
    return True


def advance(args, contract, state):
    run = args.run
    workflow = contract.get("workflow")
    if not workflow or state["baseline"] is None:
        raise ValueError("advance requires a configured workflow with a measured baseline")
    if state["phase"] == "done":
        if state["status"] != "attempt_limit":
            if state["status"] == "target_reached" and not deadline_reached(contract):
                record_pending(run, contract, state)
            return 3 if state["status"] == "budget_exhausted" else 0
        if at_attempt_limit(contract, state):
            return 3
        # Runs stopped by a previous version may have counted a failed
        # preparation. Resume them under the frozen evaluation limit.
        state.update(phase="kernel", status="ready", reason=None)
        save(run, state)
    if contract.get("target_p50_ms") is not None and finish_if_target_reached(run, contract, state):
        return 0
    if args.graph_complete and state["phase"] == "graph":
        remaining(contract)
        state["phase"] = "kernel"
        save(run, state)
    if "max_concurrency" in contract and state["phase"] == "kernel":
        return advance_search(args, contract, state)
    while True:
        remaining(contract)
        record_pending(run, contract, state)
        ensure_capture(run, contract, state)
        if state["phase"] == "graph":
            return 0
        if at_attempt_limit(contract, state):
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
    if state["status"] != "target_reached" and deadline_reached(contract):
        state.update(status="budget_exhausted", reason="run wall-clock budget exhausted")
    elif state["status"] == "ready" and at_attempt_limit(contract, state) and state.get("phase") != "done":
        state.update(status="attempt_limit", reason="candidate attempt limit reached")
    elif any(attempt["status"] == "preparing" for attempt in state["attempts"]):
        state.update(status="running", reason=None)
    print(json.dumps({
        **state,
        "remaining_s": None if contract["deadline"] is None else max(0, contract["deadline"] - time.time()),
        "remaining_attempts": (None if contract["max_attempts"] is None
                               else contract["max_attempts"] - evaluated_attempts(state)),
        "max_concurrency": contract.get("max_concurrency"),
        "target_p50_ms": state.get("kernel_plan", {}).get("target_p50_ms", contract.get("target_p50_ms")),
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
            command.add_argument("--fusion", type=Path, help="graph proposal and probe evidence")
            command.add_argument("--approach", required=True)
            command.add_argument("--expected-ms", required=True, type=float)
        elif name == "advance":
            command.add_argument("--graph-complete", action="store_true")
            command.add_argument("--retry-search", action="store_true", help="refresh evidence and reopen blocked approaches")
        elif name == "board-exec":
            command.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.run = args.run.resolve()

    def interrupt(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupt)
    try:
        if args.command == "init":
            init(args)
            return 0
        if args.command == "status":
            contract, state = load(args.run)
            if has_active_work(state):
                try:
                    with lock(args.run / ".lock"):
                        contract, state = load(args.run)
                        recover_interrupted(args.run, state)
                except BoardBusy:
                    pass
            status(args.run, contract, state)
            return 0
        with lock(args.run / ".lock"):
            contract, state = load(args.run)
            recover_interrupted(args.run, state)
            action = {"baseline": baseline, "evaluate": evaluate, "board-exec": board_exec, "advance": advance}[args.command]
            try:
                return action(args, contract, state)
            except BudgetExpired:
                if state["status"] == "target_reached":
                    return 0
                if state["status"] != "attempt_limit":
                    finish(args.run, state, "budget_exhausted", "run wall-clock budget exhausted")
                raise
            except KeyboardInterrupt:
                if state["status"] != "target_reached":
                    finish(args.run, state, "interrupted", "operator interrupted the run")
                raise
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                if args.command == "advance" and state["status"] != "target_reached":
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
