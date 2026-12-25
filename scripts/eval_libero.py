#!/usr/bin/env python3
"""Resumable LIBERO evaluation — dual transport and multi-suite.

One evaluator for every way of reaching the model and every LIBERO suite:

* ``--backend websocket`` reaches a running OpenPI-compatible server through the
  unmodified ``openpi_client`` (the previous evaluator's behaviour).
* ``--backend in-process`` builds the policy in this process via
  :func:`apxinf.AutoPolicy.from_pretrained` and calls ``policy.infer`` directly —
  no socket, no server, no subprocess.

Both transports drive the *same* rollout loop through a small :class:`Backend`
abstraction, so the LIBERO harness (rollout constants, the resumable fsync'd
JSONL ledger, timing split) is shared verbatim. Native observation conversion
lives in ``scripts/libero_observation.py`` so evaluation and calibration cannot
silently diverge on camera orientation or robot-state layout. Model-specific
resize remains inside the selected policy.

``--suite`` selects one LIBERO task suite (``libero_10`` / ``libero_90`` /
``libero_spatial`` / ``libero_object`` / ``libero_goal``) or ``all``. The ledger
key is ``(suite, task_id, trial_id)`` so multiple suites share one resumable
account without ``task_id=0`` colliding across suites.

Model loading remains registry-driven. Dataset/model-specific state or action
conventions are explicit adapters in ``scripts/libero_observation.py`` rather
than being hidden in the shared rollout loop.

This script exists so a kernel change, an FP8 recalibration or a tactic bump can
be regressed end-to-end against ApxInf's own published LIBERO numbers. The
observation conversion it uses is mirrored elsewhere; see
``scripts/libero_observation.py`` on keeping the two in step.

    # websocket (server already running)
    python scripts/eval_libero.py --backend websocket --precision bf16 \
        --suite libero_10 --results-jsonl r.jsonl --summary-json s.json

    # in-process GR00T (no server)
    python scripts/eval_libero.py --backend in-process --model-dir /path/ckpt \
        --precision bf16 --action-dim 7 --suite libero_10 \
        --results-jsonl r.jsonl --summary-json s.json
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import gc
import json
import os
import pathlib
import sys
import time
import traceback
from typing import Any, NamedTuple, Optional, Protocol, Tuple

import numpy as np

if __package__:
    from . import libero_video
    from .libero_observation import (
        libero_gr00t_action,
        libero_gr00t_state,
        libero_images,
        libero_state,
        load_libero_init_states,
        make_env,
    )
else:
    import libero_video
    from libero_observation import (
        libero_gr00t_action,
        libero_gr00t_state,
        libero_images,
        libero_state,
        load_libero_init_states,
        make_env,
    )

# --- rollout protocol constants (OpenPI's public PI0.5 LIBERO configuration) ---
LIBERO_ACTION_DIM = 7

#: LIBERO's wire dialect, mirroring openpi's ``LiberoInputs``. Stated here rather
#: than looked up: this file *is* the LIBERO evaluator, and LIBERO's keys are
#: fixed by the published benchmark, so naming them is not a second source of
#: truth for anything that varies. ``--image-keys`` / ``--state-key`` override
#: them so a checkpoint trained under other keys can still be scored on the suite.
LIBERO_IMAGE_KEYS = ("observation/image", "observation/wrist_image")
LIBERO_STATE_KEY = "observation/state"
LIBERO_PROMPT_KEY = "prompt"

MAX_STEPS = 520
WAIT_STEPS = 10
REPLAN_STEPS = 5

#: The five LIBERO task suites ``--suite all`` expands to, in a stable order.
ALL_SUITES = (
    "libero_10",
    "libero_90",
    "libero_spatial",
    "libero_object",
    "libero_goal",
)

LedgerKey = Tuple[str, int, int]  # (suite, task_id, trial_id)


class WireKeys(NamedTuple):
    """What this evaluator puts on the wire, resolved once from the arguments."""

    image_keys: Tuple[str, str]
    state_key: str
    prompt_key: str


def _two_image_keys(value: str) -> Tuple[str, str]:
    """Parse ``--image-keys base,wrist``.

    Rejects any other count here rather than in the policy: LIBERO renders exactly
    two cameras, and a third name would silently address a view the simulator
    never fills.
    """
    keys = tuple(part.strip() for part in value.split(",") if part.strip())
    if len(keys) != 2:
        raise argparse.ArgumentTypeError(
            f"expected two comma-separated keys (base,wrist), got {len(keys)}: {value!r}"
        )
    return keys


def resolve_wire_keys(args: argparse.Namespace) -> WireKeys:
    image_keys = getattr(args, "image_keys", None) or LIBERO_IMAGE_KEYS
    return WireKeys(
        image_keys=(image_keys[0], image_keys[1]),
        state_key=getattr(args, "state_key", None) or LIBERO_STATE_KEY,
        prompt_key=getattr(args, "prompt_key", None) or LIBERO_PROMPT_KEY,
    )


def _add_apxinf_to_path() -> None:
    """Make ``import apxinf`` work from a source checkout, idempotently."""
    package_dir = pathlib.Path(__file__).resolve().parents[1] / "python" / "apxinf"
    if package_dir.is_dir() and str(package_dir) not in sys.path:
        sys.path.insert(0, str(package_dir))


# --- LIBERO harness (inlined; was scripts/libero_harness.py) ------------------


def completed_runs(
    path: pathlib.Path,
    precision: str,
    *,
    max_steps: Optional[int] = None,
    replan_steps: Optional[int] = None,
    mode: Optional[str] = None,
    rtc_signature: Optional[str] = None,
) -> dict[LedgerKey, dict]:
    """Load the ``status == "completed"`` rows from a resumable ledger.

    Keyed by ``(suite, task_id, trial_id)`` so one ledger can hold several suites
    without ``task_id=0`` colliding across them. The precision guard rejects a
    ledger written at a different precision than the one requested now.
    """
    result: dict[LedgerKey, dict] = {}
    if not path.exists():
        return result
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        item_precision = item.get("precision", "fp8")
        if item_precision != precision:
            raise ValueError(
                f"ledger precision is {item_precision!r}, requested {precision!r} "
                f"at line {line_number}"
            )
        if item.get("status") == "completed":
            # Rows written before rollout-protocol fields were added used the
            # evaluator's historical OpenPI defaults (520/5). Preserve their
            # resumability while still rejecting an attempt to reuse them for
            # an explicitly different protocol such as GR00T's 720/8.
            item_max_steps = item.get("max_steps", MAX_STEPS)
            item_replan_steps = item.get("replan_steps", REPLAN_STEPS)
            if max_steps is not None and item_max_steps != max_steps:
                raise ValueError(
                    f"ledger max_steps is {item_max_steps!r}, requested "
                    f"{max_steps!r} at line {line_number}"
                )
            if replan_steps is not None and item_replan_steps != replan_steps:
                raise ValueError(
                    f"ledger replan_steps is {item_replan_steps!r}, requested "
                    f"{replan_steps!r} at line {line_number}"
                )
            if mode is not None and item.get("mode", "sync") != mode:
                raise ValueError(
                    f"ledger mode is {item.get('mode', 'sync')!r}, requested "
                    f"{mode!r} at line {line_number}"
                )
            if rtc_signature is not None and item.get("rtc_signature") != rtc_signature:
                raise ValueError(
                    f"ledger RTC settings are {item.get('rtc_signature')!r}, requested "
                    f"{rtc_signature!r} at line {line_number}"
                )
            key: LedgerKey = (
                str(item["suite"]),
                int(item["task_id"]),
                int(item["trial_id"]),
            )
            if key in result:
                raise ValueError(f"duplicate completed run {key} at line {line_number}")
            result[key] = item
    return result


def append_record(path: pathlib.Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_summary(
    path: pathlib.Path,
    ledger: dict[LedgerKey, dict],
    expected_keys: set[LedgerKey],
    precision: str,
    transport: str,
    *,
    max_steps: int = MAX_STEPS,
    replan_steps: int = REPLAN_STEPS,
    mode: str = "sync",
    rtc: Optional[dict] = None,
) -> None:
    """Write the aggregate summary, grouped per-suite then per-task."""
    per_suite: dict[str, dict] = {}
    for suite in sorted({key[0] for key in expected_keys}):
        per_task = {}
        for task_id in sorted({t for (s, t, _) in expected_keys if s == suite}):
            rows = [
                row
                for (s, t, _), row in ledger.items()
                if s == suite and t == task_id
            ]
            successes = sum(bool(row["success"]) for row in rows)
            per_task[str(task_id)] = {
                "completed": len(rows),
                "successes": successes,
                "success_rate": (successes / len(rows) if rows else None),
            }
        suite_rows = [row for (s, _, _), row in ledger.items() if s == suite]
        suite_successes = sum(bool(row["success"]) for row in suite_rows)
        per_suite[suite] = {
            "completed": len(suite_rows),
            "successes": suite_successes,
            "success_rate": (
                suite_successes / len(suite_rows) if suite_rows else None
            ),
            "per_task": per_task,
        }
    rollout_protocol = {
        "max_steps": max_steps,
        "replan_steps": replan_steps,
        "wait_steps": WAIT_STEPS,
    }
    if mode != "sync" or rtc is not None:
        rollout_protocol["mode"] = mode
        rollout_protocol["rtc"] = rtc
    rows = list(ledger.values())
    document = {
        "schema": "apxinf.libero-eval.v2",
        "suites": sorted({key[0] for key in expected_keys}),
        "transport": transport,
        "precision": precision,
        "rollout_protocol": rollout_protocol,
        "expected_runs": len(expected_keys),
        "completed_runs": len(rows),
        "missing_runs": [
            {"suite": suite, "task_id": task, "trial_id": trial}
            for suite, task, trial in sorted(expected_keys - set(ledger))
        ],
        "successes": sum(bool(row["success"]) for row in rows),
        "success_rate": (
            sum(bool(row["success"]) for row in rows) / len(rows) if rows else None
        ),
        "per_suite": per_suite,
        "timing": _aggregate_timing(rows),
        "updated_unix_seconds": time.time(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _aggregate_timing(rows: list[dict]) -> dict:
    """Roll the per-episode latency split up to totals + per-inference means.

    Each ``replan`` is one inference call, so per-call means divide a segment's
    summed seconds by the total replan count. Segments are the four
    non-overlapping parts recorded by :func:`run_episode`: ``preprocess``
    (client), ``model`` (pure bare-model), ``server_processor`` (server/policy
    pre/post pipeline) and ``websocket_transport`` (send/recv/serialize; ~0 for
    the in-process backend). ``inference`` is the client's full round-trip wall
    clock, reported for cross-check, not summed into the split. Rows missing a
    segment contribute 0 to it.
    """
    completed = [row for row in rows if row.get("status") == "completed"]
    total_replans = sum(int(row.get("replans", 0)) for row in completed)
    segments = (
        "preprocess_seconds",
        "model_seconds",
        "server_processor_seconds",
        "websocket_transport_seconds",
        "inference_seconds",
    )
    totals = {
        name: sum(float(row.get(name, 0.0)) for row in completed) for name in segments
    }
    per_call_ms = {
        name.replace("_seconds", "_ms"): (
            (value / total_replans * 1000.0) if total_replans else None
        )
        for name, value in totals.items()
    }
    episode_keys = (
        "episode_time",
        "step_total_time",
        "wait_inference_time",
        "env_reset_time",
        "rtc_bootstrap_time",
        "final_drain_time",
        "residual",
    )
    episode_means = {
        name: (
            round(sum(float(row.get(name, 0.0)) for row in completed) / len(completed), 6)
            if completed
            else None
        )
        for name in episode_keys
    }
    return {
        "episodes": len(completed),
        "total_inference_calls": total_replans,
        "total_seconds": {name: round(value, 6) for name, value in totals.items()},
        "per_call_ms": {
            name: (round(value, 4) if value is not None else None)
            for name, value in per_call_ms.items()
        },
        "episode_timing": episode_means,
    }


# --- transport backends -------------------------------------------------------


class Backend(Protocol):
    """A transport that maps one observation to an action chunk + timing.

    The rollout is transport-agnostic: it only calls :meth:`infer` and reads the
    two internal timing segments (model vs server/policy processor). Everything
    transport-specific (a socket vs an in-process policy handle) lives behind
    this contract.
    """

    #: Static description sent by / read from the underlying policy.
    metadata: dict

    # Backends may also expose ``reset() -> None``, called at the start of
    # every episode. A streaming policy carries a buffer of half-denoised
    # action chunks across inferences, which must not survive into the next
    # episode. It is optional: a backend whose policy keeps no such state has
    # nothing to reset, and the websocket transport has no message for it.

    def state_from_observation(self, observation) -> Any:
        """Return the state representation expected by the selected policy."""
        ...

    def infer(
        self,
        base: np.ndarray,
        wrist: np.ndarray,
        state: Any,
        prompt: str,
        noise: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
        """Return ``(actions, normalized_actions, timing)``."""
        ...

    def close(self) -> None:
        ...


def state_finger_joints(metadata: Mapping) -> int:
    """How many of LIBERO's mirrored finger joints the checkpoint's state carries.

    LIBERO reports two mirrored finger joints and LeRobot's own env keeps both
    (8-dim state), while this harness collapsed them into one gripper coordinate
    (7-dim) for PI0.5. The width is a checkpoint property — it is the width of
    its normalization statistics — so a policy publishes it as
    ``metadata["state_dim"]`` and the harness builds exactly that vector instead
    of guessing. ``None`` (a policy that publishes no width) keeps the
    historical collapsed vector.
    """
    width = metadata.get("state_dim")
    if width is None:
        return 1
    if int(width) == 7:
        return 1
    if int(width) == 8:
        return 2
    raise ValueError(
        f"the loaded policy declares state_dim={width}, but this harness can only "
        "build LIBERO's 7-dim (collapsed gripper) or 8-dim (both finger joints) state"
    )


def _observation(base, wrist, state: Any, prompt, keys: WireKeys) -> dict:
    """The OpenPI LIBERO observation both backends consume, identical on the wire
    and in-process. The keys are resolved once per run, so what the evaluator
    sends and what the policy is built to read cannot drift apart mid-rollout."""
    return {
        keys.image_keys[0]: base,
        keys.image_keys[1]: wrist,
        keys.state_key: state,
        keys.prompt_key: prompt,
    }


class WebsocketBackend:
    """Reach an OpenPI-compatible server through the unmodified ``openpi_client``."""

    def __init__(
        self, host: str, port: int, expected_precision: str, keys: WireKeys
    ) -> None:
        from openpi_client import websocket_client_policy

        # WebsocketClientPolicy honours the ambient proxy; exempt the target host
        # so a loopback / LAN server is reached directly (the old evaluator did
        # the same).
        for variable in ("NO_PROXY", "no_proxy"):
            entries = [item for item in os.environ.get(variable, "").split(",") if item]
            if host not in entries:
                entries.append(host)
            os.environ[variable] = ",".join(entries)
        self._client = websocket_client_policy.WebsocketClientPolicy(host, port)
        self.metadata = self._client.get_server_metadata()
        self._keys = keys
        actual_precision = self.metadata.get("precision")
        if "model_variant" in self.metadata:
            actual_precision = {"bf16": "bf16", "fp8_static": "fp8", "int8_dynamic": "int8"}.get(self.metadata["model_variant"])

        if actual_precision != expected_precision:
            self.close()
            raise RuntimeError(
                f"server precision is {actual_precision!r}, expected {expected_precision!r}"
            )
        self._assert_server_speaks_the_same_dialect()

    def _assert_server_speaks_the_same_dialect(self) -> None:
        """Fail at connect rather than score a run on ignored observations.

        The server publishes the keys it will actually read. Sending different
        ones does not raise for the *state* key — it is simply absent, the policy
        proceeds without proprioception, and the run finishes with a plausible,
        wrong success rate. Compare what the metadata reports, when it reports it.
        """
        served_images = self.metadata.get("image_keys")
        if served_images is not None and tuple(served_images) != self._keys.image_keys:
            self.close()
            raise RuntimeError(
                f"server serves image_keys={list(served_images)} but this run sends "
                f"{list(self._keys.image_keys)}; pass --image-keys to match it"
            )
        if "state_key" in self.metadata:
            served_state = self.metadata["state_key"]
            if served_state is not None and served_state != self._keys.state_key:
                self.close()
                raise RuntimeError(
                    f"server serves state_key={served_state!r} but this run sends "
                    f"{self._keys.state_key!r}; pass --state-key to match it"
                )

    def infer(
        self, base, wrist, state, prompt, noise=None
    ) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
        if noise is not None:
            raise RuntimeError("warm-start noise requires --backend in-process")
        response = self._client.infer(
            _observation(base, wrist, state, prompt, self._keys)
        )
        actions = np.asarray(response["actions"], dtype=np.float32)
        # Only OpenPI-contract keys ride the wire; ``policy_timing`` /
        # ``server_timing`` are the server's tolerated diagnostic namespaces.
        #   policy_timing.infer_ms  = pure model (bare-model infer_rgb)
        #   policy_timing.policy_ms = whole policy (pre + model + post)
        #   server_timing.infer_ms  = event-loop wall clock of policy.infer
        # Missing keys degrade gracefully to zero / to the coarser field.
        policy_timing = response.get("policy_timing", {}) or {}
        server_timing = response.get("server_timing", {}) or {}
        model_ms = float(policy_timing.get("infer_ms", 0.0))
        server_total_ms = float(policy_timing.get("policy_ms", model_ms))
        server_compute_ms = float(server_timing.get("infer_ms", server_total_ms))
        return actions, None, {
            "model_seconds": model_ms / 1000.0,
            # Server compute the client can see beyond the pure model = the
            # server-side processor pipeline (event-loop wall clock minus model).
            "server_processor_seconds": max(0.0, server_compute_ms - model_ms) / 1000.0,
        }

    def state_from_observation(self, observation) -> np.ndarray:
        # Preserve the established OpenPI wire contract. A GR00T websocket
        # server can expose its own adapter without changing this evaluator.
        return libero_state(observation, finger_joints=state_finger_joints(self.metadata))

    def close(self) -> None:
        connection = getattr(self._client, "_ws", None)
        if connection is not None:
            connection.close()


class InProcessBackend:
    """Build the policy in this process and call ``policy.infer`` directly."""

    def __init__(
        self, args: argparse.Namespace, keys: WireKeys, *, threaded: bool = False
    ) -> None:
        _add_apxinf_to_path()
        from apxinf import AutoPolicy

        self._keys = keys
        self._executor = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="apxinf-policy"
            )
            if threaded
            else None
        )
        self._policy, self.metadata, self._is_gr00t = self._call(
            self._build, args, keys, AutoPolicy
        )

    def _call(self, function, *arguments):
        if self._executor is None:
            return function(*arguments)
        return self._executor.submit(function, *arguments).result()

    def _build(self, args: argparse.Namespace, keys: WireKeys, auto_policy):
        options = {
            "checkpoint": args.checkpoint,
            "calibration": args.calibration,
            "tactics": args.tactics,
            "tokenizer_path": args.tokenizer,
            "norm_stats": args.norm_stats,
            "norm_key": args.norm_key,
            "action_horizon": args.action_horizon,
            "num_views": args.num_views,
            "num_flow_steps": args.num_flow_steps,
            "flow_start_time": args.flow_start_time,
            "discrete_state": args.discrete_state,
            "seed": args.model_seed if args.model_seed is not None else args.seed,
        }
        from apxinf.policies.auto import _read_model_type
        model_type = args.model_type or _read_model_type(pathlib.Path(args.model_dir))
        selector = (
            {"model_variant": (
                "fp8_dynamic" if model_type in ("walloss", "wall_oss_05", "wall-oss") and args.precision == "fp8"
                else {"bf16": "bf16", "fp8": "fp8_static", "int8": "int8_dynamic"}[args.precision]
            )}
        )
        policy = auto_policy.from_pretrained(
            args.model_dir,
            model_type=args.model_type,
            device=args.device,
            **selector,
            action_dim=(args.action_dim or None),
            image_keys=keys.image_keys,
            state_key=keys.state_key,
            prompt_key=keys.prompt_key,
            metadata={"precision": args.precision, "policy": "libero"},
            **{name: value for name, value in options.items() if value is not None},
        )
        metadata = dict(getattr(policy, "metadata", {}))
        is_gr00t = metadata.get("model_type") == "gr00t"
        return policy, metadata, is_gr00t

    def state_from_observation(self, observation):
        if self._is_gr00t:
            return libero_gr00t_state(observation)
        return libero_state(observation, finger_joints=state_finger_joints(self.metadata))

    def infer(
        self, base, wrist, state, prompt, noise=None, rtc=None
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        return self._call(self._infer_impl, base, wrist, state, prompt, noise, rtc)

    def infer_async(self, base, wrist, state, prompt, noise=None, rtc=None):
        if self._executor is None:
            raise RuntimeError("async inference requires threaded InProcessBackend")
        return self._executor.submit(self._infer_impl, base, wrist, state, prompt, noise, rtc)

    def _infer_impl(self, base, wrist, state, prompt, noise, rtc):
        observation = _observation(base, wrist, state, prompt, self._keys)
        if rtc is None:
            result = self._policy.infer(observation, noise=noise)
        else:
            result = self._policy.infer(observation, noise=noise, rtc=rtc)
        actions = np.asarray(result["actions"], dtype=np.float32)
        if self._is_gr00t:
            actions = libero_gr00t_action(actions)
        normalized = np.asarray(result["normalized_actions"], dtype=np.float32)
        timing = result.get("timing", {}) or {}
        model_ms = float(timing.get("model_ms", 0.0))
        total_ms = float(timing.get("total_ms", model_ms))
        return actions, normalized, {
            "model_seconds": model_ms / 1000.0,
            "server_processor_seconds": max(0.0, total_ms - model_ms) / 1000.0,
        }

    def _reset_impl(self) -> None:
        reset = getattr(self._policy, "reset", None)
        if callable(reset):
            reset()

    def reset(self) -> None:
        self._call(self._reset_impl)

    def _close_impl(self) -> None:
        policy, self._policy = self._policy, None
        close = getattr(policy, "close", None)
        if callable(close):
            close()
        del policy
        gc.collect()

    def close(self) -> None:
        self._call(self._close_impl)
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None


def build_backend(args: argparse.Namespace) -> Backend:
    keys = resolve_wire_keys(args)
    if args.backend == "websocket":
        if getattr(args, "rtc_mode", None):
            raise RuntimeError("RTC rollouts need --backend in-process")
        return WebsocketBackend(args.host, args.port, args.precision, keys)
    return InProcessBackend(args, keys, threaded=getattr(args, "rtc_mode", None) == "async")


# --- rollout ------------------------------------------------------------------


def run_episode(
    env,
    initial_state: np.ndarray,
    suite: str,
    task_id: int,
    trial_id: int,
    prompt: str,
    backend: Backend,
    transport: str,
    seed: int,
    warm_start: bool,
    warm_start_alpha: float,
    replan_steps: int = REPLAN_STEPS,
    settle_gripper: float = -1.0,
    max_steps: int = MAX_STEPS,
    video_path: Optional[pathlib.Path] = None,
    video_fps: float = 20.0,
    control_hz: Optional[float] = None,
) -> dict:
    episode_started = time.perf_counter()
    reset_started = time.perf_counter()
    env.reset()
    # A streaming policy's buffer of half-denoised chunks belongs to the
    # episode that produced it; a new episode starts from a cold one.
    reset_backend = getattr(backend, "reset", None)
    if callable(reset_backend):
        reset_backend()
    observation = env.set_init_state(initial_state)
    dummy_action = [0.0] * 6 + [settle_gripper]
    for _ in range(WAIT_STEPS):
        observation, _, _, _ = env.step(dummy_action)
    env_reset_time = time.perf_counter() - reset_started
    rtc_bootstrap_time = 0.0
    wait_inference_time = 0.0
    final_drain_time = 0.0
    step_total_time = 0.0

    video = libero_video.EpisodeVideoRecorder(video_path, fps=video_fps)
    video.add_observation(observation)

    action_plan: collections.deque[np.ndarray] = collections.deque()
    success = False
    action_steps = 0
    replans = 0
    # Timing is split into four non-overlapping segments so the delivery report
    # can attribute latency:
    #   preprocess  = client-side camera orientation + state assembly (this process)
    #   model       = pure bare-model infer_rgb (backend timing)
    #   server_proc = server/policy pre/post processor pipeline (backend timing)
    #   transport   = round_trip - server compute (~0 for in-process)
    # round_trip (== inference_seconds) is the wall clock around backend.infer and
    # equals transport + server_proc + model up to measurement noise.
    preprocess_seconds = 0.0
    inference_seconds = 0.0
    model_seconds = 0.0
    server_processor_seconds = 0.0
    transport_seconds = 0.0
    first_action_checksum = None
    previous_normalized_chunk = None
    warm_start_replans = 0
    warm_noise_checksum = None
    rng = np.random.default_rng(seed + 1_000_003 * task_id + 10_007 * trial_id)
    period = (1.0 / control_hz) if control_hz else None
    next_tick = time.perf_counter() if period is not None else None

    while action_steps < max_steps:
        if not action_plan:
            preprocess_started = time.perf_counter()
            images = libero_images(
                observation["agentview_image"],
                observation["robot0_eye_in_hand_image"],
            )
            state = backend.state_from_observation(observation)
            preprocess_seconds += time.perf_counter() - preprocess_started

            noise = None
            if warm_start and previous_normalized_chunk is not None:
                shift = np.empty_like(previous_normalized_chunk)
                replan = min(replan_steps, shift.shape[0])
                if replan < shift.shape[0]:
                    shift[: shift.shape[0] - replan] = previous_normalized_chunk[replan:]
                shift[shift.shape[0] - replan :] = previous_normalized_chunk[-1]
                epsilon = rng.standard_normal(previous_normalized_chunk.shape).astype(np.float32)
                noise = np.ascontiguousarray(
                    warm_start_alpha * shift + (1.0 - warm_start_alpha) * epsilon,
                    dtype=np.float32,
                )
                warm_start_replans += 1
                if warm_noise_checksum is None:
                    warm_noise_checksum = float(np.abs(noise).sum())

            request_started = time.perf_counter()
            actions, normalized_actions, timing = backend.infer(
                images[0], images[1], state, prompt, noise=noise
            )
            round_trip_seconds = time.perf_counter() - request_started
            inference_seconds += round_trip_seconds
            wait_inference_time += round_trip_seconds
            # The action horizon is a checkpoint property (metadata ``action_horizon``),
            # not a fixed 10: the public OpenPI pi0.5 LIBERO config emits H=10, but the
            # native ``pi05_libero_base`` checkpoints emit H=50. The rollout only
            # consumes ``REPLAN_STEPS`` actions per chunk, so any horizon >=
            # REPLAN_STEPS is valid; we only require the correct action width.
            if (
                actions.ndim != 2
                or actions.shape[1] != LIBERO_ACTION_DIM
                or actions.shape[0] < replan_steps
            ):
                raise ValueError(
                    f"expected actions (>= {replan_steps}, {LIBERO_ACTION_DIM}), "
                    f"got {actions.shape}"
                )
            if not np.isfinite(actions).all():
                raise FloatingPointError("backend returned non-finite actions")
            if warm_start:
                if normalized_actions is None:
                    raise RuntimeError("warm-start requires backend normalized_actions")
                if normalized_actions.ndim != 2:
                    raise ValueError(
                        f"expected normalized actions [H, D], got {normalized_actions.shape}"
                    )
                if not np.isfinite(normalized_actions).all():
                    raise FloatingPointError("backend returned non-finite normalized actions")
                previous_normalized_chunk = np.ascontiguousarray(
                    normalized_actions, dtype=np.float32
                )

            segment_model = float(timing.get("model_seconds", 0.0))
            segment_processor = float(timing.get("server_processor_seconds", 0.0))
            model_seconds += segment_model
            server_processor_seconds += segment_processor
            transport_seconds += max(
                0.0, round_trip_seconds - segment_model - segment_processor
            )
            if first_action_checksum is None:
                first_action_checksum = float(np.abs(actions).sum())
            action_plan.extend(actions[:replan_steps])
            replans += 1

        action = action_plan.popleft()
        step_started = time.perf_counter()
        observation, _, done, _ = env.step(action.tolist())
        video.add_observation(observation)
        action_steps += 1
        if period is not None and not done:
            next_tick += period
            remaining = next_tick - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                next_tick = time.perf_counter()
        step_total_time += time.perf_counter() - step_started
        if done:
            success = True
            break

    episode_time = time.perf_counter() - episode_started
    residual = max(
        0.0,
        episode_time
        - env_reset_time
        - rtc_bootstrap_time
        - wait_inference_time
        - step_total_time,
    )
    video.close()
    return {
        "status": "completed",
        "suite": suite,
        "task_id": task_id,
        "trial_id": trial_id,
        "prompt": prompt,
        "success": success,
        "action_steps": action_steps,
        "replans": replans,
        "preprocess_seconds": preprocess_seconds,
        "inference_seconds": inference_seconds,
        "model_seconds": model_seconds,
        "server_processor_seconds": server_processor_seconds,
        "websocket_transport_seconds": transport_seconds,
        "elapsed_seconds": episode_time,
        "episode_time": episode_time,
        "step_total_time": step_total_time,
        "wait_inference_time": wait_inference_time,
        "env_reset_time": env_reset_time,
        "rtc_bootstrap_time": rtc_bootstrap_time,
        "final_drain_time": final_drain_time,
        "residual": residual,
        "first_action_abs_checksum": first_action_checksum,
        "warm_start": warm_start,
        "warm_start_alpha": warm_start_alpha if warm_start else None,
        "warm_start_replans": warm_start_replans,
        "first_warm_noise_abs_checksum": warm_noise_checksum,
        "transport": transport,
        "image_input": "openpi_uint8_hwc",
        "seed": seed,
        "max_steps": max_steps,
        "replan_steps": replan_steps,
    }


# --- RLinf-style Real-Time Chunking (RTC) rollout ----------------------------


@dataclasses.dataclass(frozen=True)
class RtcConfig:
    """RLinf RTC rollout configuration.

    Mirrors RLinf's ``RTCEnvWorker`` + ``RTCMultiStepRolloutWorker``:
    - After executing ``min_exec_horizon`` steps of the current chunk, launch the
      next chunk inference asynchronously with ``prev_remaining = original[consumed:]``
      and ``delay_steps = max(delay_buffer)`` (sliding window of size ``delay_buffer_size``).
    - In ``emulated`` mode, the new chunk arrives after ``emulated_delay`` steps
      (deterministic schedule for reproducible ablation).
    - In ``async`` mode, inference runs on the policy's worker thread while the
      main thread steps the env at ``control_hz``; optional ``chunk_pause_seconds``
      or real wall-clock pacing measures real latency overlap.
    """

    mode: str
    emulated_delay: int
    control_hz: float
    min_exec_horizon: int
    initial_delay_steps: int
    delay_buffer_size: int
    guidance_clip: float
    replan_steps: int
    guidance_enabled: bool
    execution_horizon: int = 10

    @property
    def label(self) -> str:
        return f"rlinf-rtc-{self.mode}" if self.guidance_enabled else f"rlinf-async-{self.mode}"

    def signature(self) -> str:
        delay = (
            f"d={self.emulated_delay}"
            if self.mode == "emulated"
            else f"hz={self.control_hz:g}"
        )
        return (
            f"{self.label}:{delay},min_exec={self.min_exec_horizon},"
            f"init_d={self.initial_delay_steps},buf={self.delay_buffer_size},"
            f"clip={self.guidance_clip:g},replan={self.replan_steps},"
            f"horizon={self.execution_horizon},guided={int(self.guidance_enabled)}"
        )

    def describe(self) -> dict:
        return {
            "mode": self.mode,
            "emulated_delay": self.emulated_delay,
            "control_hz": self.control_hz,
            "min_exec_horizon": self.min_exec_horizon,
            "initial_delay_steps": self.initial_delay_steps,
            "delay_buffer_size": self.delay_buffer_size,
            "guidance_clip": self.guidance_clip,
            "execution_horizon": self.execution_horizon,
            "replan_steps": self.replan_steps,
            "guidance_enabled": self.guidance_enabled,
        }


def rtc_config_from_args(args: argparse.Namespace) -> Optional[RtcConfig]:
    if not getattr(args, "rtc_mode", None):
        return None
    return RtcConfig(
        mode=args.rtc_mode,
        emulated_delay=args.rtc_delay,
        control_hz=args.control_hz,
        min_exec_horizon=args.rtc_min_exec_horizon,
        initial_delay_steps=args.rtc_initial_delay_steps,
        delay_buffer_size=args.rtc_delay_buffer_size,
        guidance_clip=args.rtc_guidance_clip,
        replan_steps=args.replan_steps,
        guidance_enabled=not args.rtc_no_guidance,
        execution_horizon=args.rtc_execution_horizon,
    )


def run_episode_rtc(
    env,
    initial_state: np.ndarray,
    suite: str,
    task_id: int,
    trial_id: int,
    prompt: str,
    backend: Backend,
    transport: str,
    seed: int,
    cfg: RtcConfig,
    settle_gripper: float = -1.0,
    max_steps: int = MAX_STEPS,
    video_path: Optional[pathlib.Path] = None,
    video_fps: float = 20.0,
) -> dict:
    """One episode following RLinf's ``RTCEnvWorker.evaluate`` loop."""
    episode_started = time.perf_counter()
    reset_started = time.perf_counter()
    env.reset()
    reset_backend = getattr(backend, "reset", None)
    if callable(reset_backend):
        reset_backend()
    observation = env.set_init_state(initial_state)
    dummy_action = [0.0] * 6 + [settle_gripper]
    for _ in range(WAIT_STEPS):
        observation, _, _, _ = env.step(dummy_action)
    env_reset_time = time.perf_counter() - reset_started
    step_total_time = 0.0
    wait_inference_time = 0.0
    rtc_bootstrap_time = 0.0
    final_drain_time = 0.0

    success = False
    action_steps = 0
    replans = 0
    starved = 0
    latencies: list = []
    delays_predicted: list = []
    delays_real: list = []
    video = libero_video.EpisodeVideoRecorder(video_path, fps=video_fps)
    video.add_observation(observation)
    delay_buffer = collections.deque([cfg.initial_delay_steps], maxlen=cfg.delay_buffer_size)
    model_seconds = 0.0
    server_processor_seconds = 0.0
    preprocess_seconds = 0.0
    period = 1.0 / cfg.control_hz
    next_tick: Optional[float] = None

    def observe():
        nonlocal preprocess_seconds
        started = time.perf_counter()
        images = libero_images(
            observation["agentview_image"], observation["robot0_eye_in_hand_image"]
        )
        state = backend.state_from_observation(observation)
        preprocess_seconds += time.perf_counter() - started
        return images[0], images[1], state

    def pace():
        nonlocal next_tick
        next_tick += period
        remaining = next_tick - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        else:
            next_tick = time.perf_counter()

    def account(timing):
        nonlocal model_seconds, server_processor_seconds
        model_seconds += float(timing.get("model_seconds", 0.0))
        server_processor_seconds += float(timing.get("server_processor_seconds", 0.0))

    # Bootstrap first chunk synchronously (matches RLinf RTCEnvWorker bootstrap).
    bootstrap_started = time.perf_counter()
    b_base, b_wrist, b_state = observe()
    b_started = time.perf_counter()
    cur_actions, cur_norm, b_timing = backend.infer(b_base, b_wrist, b_state, prompt)
    rtc_bootstrap_time = time.perf_counter() - bootstrap_started
    latencies.append(time.perf_counter() - b_started)
    account(b_timing)
    replans += 1
    cur_idx = 0
    cur_len = int(cur_actions.shape[0])

    pending_emulated = None
    steps_until_ready = 0
    pending_future = None
    launch_started = 0.0
    request_start_step = 0

    if cfg.mode == "async":
        next_tick = time.perf_counter()

    while action_steps < max_steps:
        if cfg.mode == "emulated" and pending_emulated is not None and steps_until_ready <= 0:
            actions, normalized, timing = pending_emulated
            observed_delay = cfg.emulated_delay
            delay_buffer.append(observed_delay)
            delays_real.append(observed_delay)
            cur_actions = actions
            cur_norm = normalized
            cur_len = int(cur_actions.shape[0])
            cur_idx = observed_delay
            account(timing)
            pending_emulated = None
        elif cfg.mode == "async" and pending_future is not None and pending_future.done():
            result_started = time.perf_counter()
            actions, normalized, timing = pending_future.result()
            wait_inference_time += time.perf_counter() - result_started
            latencies.append(time.perf_counter() - launch_started)
            observed_delay = max(action_steps - request_start_step, 0)
            delay_buffer.append(observed_delay)
            delays_real.append(observed_delay)
            cur_actions = actions
            cur_norm = normalized
            cur_len = int(cur_actions.shape[0])
            cur_idx = observed_delay
            account(timing)
            pending_future = None

        has_pending = (
            pending_emulated is not None if cfg.mode == "emulated" else pending_future is not None
        )
        if not has_pending and cur_idx >= cfg.min_exec_horizon:
            predicted_delay = (
                cfg.emulated_delay if cfg.mode == "emulated" else int(max(delay_buffer))
            )
            delays_predicted.append(predicted_delay)
            prev_remaining = cur_norm[cur_idx:] if cur_idx < cur_norm.shape[0] else None
            rtc_kw = (
                {
                    "prev_remaining": np.ascontiguousarray(prev_remaining, dtype=np.float32),
                    "delay_steps": int(predicted_delay),
                    "guidance_clip": float(cfg.guidance_clip),
                    "execution_horizon": int(cfg.execution_horizon),
                }
                if (cfg.guidance_enabled and prev_remaining is not None and len(prev_remaining) > 0)
                else None
            )
            base, wrist, state = observe()
            request_start_step = action_steps
            if cfg.mode == "emulated":
                started = time.perf_counter()
                pending_emulated = backend.infer(base, wrist, state, prompt, rtc=rtc_kw)
                latencies.append(time.perf_counter() - started)
                steps_until_ready = cfg.emulated_delay
                replans += 1
                if steps_until_ready <= 0:
                    actions, normalized, timing = pending_emulated
                    delay_buffer.append(0)
                    delays_real.append(0)
                    cur_actions = actions
                    cur_norm = normalized
                    cur_len = int(cur_actions.shape[0])
                    cur_idx = 0
                    account(timing)
                    pending_emulated = None
            else:
                launch_started = time.perf_counter()
                pending_future = backend.infer_async(base, wrist, state, prompt, rtc=rtc_kw)
                replans += 1

        step_started = time.perf_counter()
        if cur_idx >= cur_len:
            # Chunk exhausted while next chunk is still in flight: hold robot (starved)
            # or clamp if no request (should not happen).
            starved += 1
            action = cur_actions[cur_len - 1]
            waiting_for_inference = True
        else:
            action = cur_actions[cur_idx]
            waiting_for_inference = False

        observation, _, done, _ = env.step(
            action.tolist() if hasattr(action, "tolist") else action
        )
        video.add_observation(observation)
        action_steps += 1
        cur_idx += 1
        if cfg.mode == "emulated" and pending_emulated is not None:
            steps_until_ready -= 1
        if cfg.mode == "async" and not done:
            pace()
        slot_elapsed = time.perf_counter() - step_started
        if waiting_for_inference:
            wait_inference_time += slot_elapsed
        else:
            step_total_time += slot_elapsed
        if done:
            success = True
            break

    if pending_future is not None:
        drain_started = time.perf_counter()
        pending_future.result()
        final_drain_time = time.perf_counter() - drain_started
        wait_inference_time += final_drain_time

    latency_ms = [value * 1000.0 for value in latencies]
    episode_time = time.perf_counter() - episode_started
    residual = max(
        0.0,
        episode_time
        - env_reset_time
        - rtc_bootstrap_time
        - wait_inference_time
        - step_total_time,
    )
    video.close()
    return {
        "status": "completed",
        "suite": suite,
        "task_id": task_id,
        "trial_id": trial_id,
        "prompt": prompt,
        "success": success,
        "action_steps": action_steps,
        "replans": replans,
        "preprocess_seconds": preprocess_seconds,
        "inference_seconds": float(sum(latencies)),
        "model_seconds": model_seconds,
        "server_processor_seconds": server_processor_seconds,
        "websocket_transport_seconds": 0.0,
        "elapsed_seconds": episode_time,
        "episode_time": episode_time,
        "step_total_time": step_total_time,
        "wait_inference_time": wait_inference_time,
        "env_reset_time": env_reset_time,
        "rtc_bootstrap_time": rtc_bootstrap_time,
        "final_drain_time": final_drain_time,
        "residual": residual,
        "first_action_abs_checksum": None,
        "warm_start": False,
        "warm_start_alpha": None,
        "warm_start_replans": 0,
        "first_warm_noise_abs_checksum": None,
        "transport": transport,
        "image_input": "openpi_uint8_hwc",
        "seed": seed,
        "max_steps": max_steps,
        "replan_steps": cfg.replan_steps,
        "mode": cfg.label,
        "rtc_signature": cfg.signature(),
        "rtc": {
            **cfg.describe(),
            "action_horizon": int(cur_len),
            "starved": starved,
            "latency_ms_mean": (float(np.mean(latency_ms)) if latency_ms else None),
            "latency_ms_max": (float(np.max(latency_ms)) if latency_ms else None),
            "delay_predicted_last": (delays_predicted[-1] if delays_predicted else None),
            "delay_real_mean": (float(np.mean(delays_real)) if delays_real else None),
            "delay_real_max": (int(np.max(delays_real)) if delays_real else None),
        },
    }


# --- argument parsing + suite/task resolution ---------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--backend", choices=("websocket", "in-process"), required=True,
        help="reach the model through a running server, or build it in-process",
    )
    parser.add_argument("--precision", choices=("fp8", "bf16", "int8"), required=True)
    parser.add_argument("--suite", default="libero_10", choices=(*ALL_SUITES, "all"))
    parser.add_argument(
        "--tasks", default="all",
        help="'all' (default) or a comma list of task ids, applied within each selected suite",
    )
    parser.add_argument("--trials-per-task", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--model-seed",
        type=int,
        help="in-process model sampling seed (default: reuse --seed)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS,
        help=f"maximum simulator action steps per episode (default: {MAX_STEPS})",
    )
    parser.add_argument(
        "--replan-steps",
        type=int,
        default=REPLAN_STEPS,
        help=f"actions executed from each predicted chunk (default: {REPLAN_STEPS})",
    )
    parser.add_argument(
        "--settle-gripper",
        type=float,
        default=-1.0,
        help="seventh action used during the initial settle steps (default: -1)",
    )
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--results-jsonl", required=True, type=pathlib.Path)
    parser.add_argument("--summary-json", required=True, type=pathlib.Path)

    wire = parser.add_argument_group(
        "wire keys",
        "Override the names this evaluator sends observations under. The defaults "
        "are LIBERO's own; change them only to score a checkpoint that was trained "
        "against a differently named recording of the same suite.",
    )
    wire.add_argument(
        "--image-keys",
        type=_two_image_keys,
        metavar="BASE,WRIST",
        help=f"default: {','.join(LIBERO_IMAGE_KEYS)}",
    )
    wire.add_argument("--state-key", help=f"default: {LIBERO_STATE_KEY}")
    wire.add_argument("--prompt-key", help=f"default: {LIBERO_PROMPT_KEY}")

    websocket = parser.add_argument_group("websocket backend")
    websocket.add_argument("--host", default="127.0.0.1")
    websocket.add_argument("--port", type=int, default=8000)

    in_process = parser.add_argument_group("in-process backend")
    in_process.add_argument("--model-dir", type=pathlib.Path)
    in_process.add_argument("--model-type", default=None, help="override config.json model type")
    in_process.add_argument("--checkpoint", type=pathlib.Path)
    in_process.add_argument("--device", default="cuda:0")
    in_process.add_argument("--calibration", type=pathlib.Path)
    in_process.add_argument("--tactics", type=pathlib.Path, help=argparse.SUPPRESS)
    in_process.add_argument("--tokenizer", type=pathlib.Path)
    in_process.add_argument(
        "--norm-stats", type=pathlib.Path,
        help="explicit OpenPI-style norm_stats.json; overrides checkpoint normalization",
    )
    in_process.add_argument("--norm-key")
    in_process.add_argument("--action-dim", type=int, default=7, help="0 keeps the full vector")
    in_process.add_argument(
        "--num-views",
        type=int,
        default=None,
        help="load fewer camera views than the checkpoint declares; LIBERO uses 2",
    )
    in_process.add_argument(
        "--num-flow-steps",
        type=int,
        default=None,
        help="override the checkpoint's diffusion/flow inference steps",
    )
    in_process.add_argument(
        "--flow-start-time",
        type=float,
        default=None,
        help=(
            "override reverse-flow start time; with --warm-start this defaults to "
            "1-alpha, and without --warm-start values below 1.0 run partial flow "
            "from pure noise"
        ),
    )
    in_process.add_argument(
        "--action-horizon",
        type=int,
        default=None,
        help="override the checkpoint's chunk length (default: its config.json "
        f"value; must be >= the {REPLAN_STEPS}-step replan stride)",
    )
    in_process.add_argument("--discrete-state", action="store_true", default=None)

    rtc = parser.add_argument_group("real-time chunking (RLinf)")
    rtc.add_argument(
        "--rtc-mode", choices=("emulated", "async"), default=None,
        help="run the RLinf-style RTC rollout; absent keeps the synchronous replan loop",
    )
    rtc.add_argument("--rtc-delay", type=int, default=3, help="emulated mode delay steps")
    rtc.add_argument("--control-hz", type=float, default=20.0, help="async mode control frequency")
    rtc.add_argument("--rtc-min-exec-horizon", type=int, default=2)
    rtc.add_argument("--rtc-initial-delay-steps", type=int, default=1)
    rtc.add_argument("--rtc-delay-buffer-size", type=int, default=8)
    rtc.add_argument("--rtc-guidance-clip", type=float, default=1.0)
    rtc.add_argument(
        "--rtc-execution-horizon", type=int, default=10,
        help="rows of the previous chunk guided by RTC; limits the overlap tail",
    )
    rtc.add_argument(
        "--rtc-no-guidance", action="store_true",
        help="run the same async/emulated loop without RTC guidance (ablation)",
    )

    parser.add_argument(
        "--video-dir",
        type=pathlib.Path,
        default=None,
        help="record one mp4 per finished episode (agentview | wrist) here",
    )
    parser.add_argument("--video-fps", type=float, default=20.0)

    warm = parser.add_argument_group("warm start")
    warm.add_argument(
        "--warm-start",
        action="store_true",
        help="enable shifted action cache + tail repeat + alpha noise blend + partial flow",
    )
    warm.add_argument(
        "--warm-start-alpha",
        type=float,
        default=0.5,
        help=(
            "cache/noise blend coefficient used only with --warm-start; partial "
            "flow starts at 1-alpha"
        ),
    )

    args = parser.parse_args()
    if args.backend == "in-process" and args.model_dir is None:
        parser.error("--backend in-process requires --model-dir")
    if args.norm_stats is not None:
        if args.backend == "websocket":
            parser.error(
                "--norm-stats applies to --backend in-process; for the websocket "
                "backend pass it to pi05_openpi_websocket_server.py instead"
            )
        if not args.norm_stats.is_file():
            parser.error("--norm-stats must name an existing file")
    if not (0.0 <= args.warm_start_alpha <= 1.0):
        parser.error("--warm-start-alpha must be in [0, 1]")
    if args.warm_start and args.warm_start_alpha >= 1.0:
        parser.error(
            "--warm-start-alpha must be < 1.0 when --warm-start is enabled "
            "(otherwise the default flow_start_time would be 0)"
        )
    if args.warm_start:
        if args.backend != "in-process":
            parser.error("--warm-start requires --backend in-process")
        if args.num_flow_steps is None:
            args.num_flow_steps = 1
        if args.flow_start_time is None:
            args.flow_start_time = 1.0 - args.warm_start_alpha
        if args.flow_start_time <= 0.0 or args.flow_start_time > 1.0:
            parser.error("--flow-start-time must be in (0, 1]")
    elif args.flow_start_time is not None and args.flow_start_time < 1.0:
        print(
            "warning: --flow-start-time < 1.0 without --warm-start runs partial "
            "flow from pure noise",
            file=sys.stderr,
            flush=True,
        )
    if args.action_horizon is not None:
        # The websocket backend gets its horizon from whatever the server loaded,
        # so accepting the flag here would silently do nothing.
        if args.backend == "websocket":
            parser.error(
                "--action-horizon applies to --backend in-process; for the websocket "
                "backend pass it to pi05_openpi_websocket_server.py instead"
            )
        if args.action_horizon < args.replan_steps:
            parser.error(
                f"--action-horizon must be >= {args.replan_steps} (the rollout consumes "
                f"{args.replan_steps} actions per chunk)"
            )
    if args.replan_steps <= 0:
        parser.error("--replan-steps must be positive")
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.trials_per_task <= 0 or args.trials_per_task > 50:
        parser.error("--trials-per-task must be in 1..=50")
    return args


def resolve_suites(name: str) -> list[str]:
    return list(ALL_SUITES) if name == "all" else [name]


def resolve_task_ids(spec: str, n_tasks: int, suite: str) -> list[int]:
    """Task ids for one suite: ``all`` -> ``0..n_tasks-1``; else a validated list."""
    if spec.strip() == "all":
        return list(range(n_tasks))
    task_ids = [int(value) for value in spec.split(",") if value.strip()]
    if sorted(set(task_ids)) != sorted(task_ids):
        raise ValueError(f"--tasks has duplicate ids: {task_ids}")
    out_of_range = [t for t in task_ids if not 0 <= t < n_tasks]
    if out_of_range:
        raise ValueError(
            f"--tasks {out_of_range} out of range for suite {suite!r} (0..{n_tasks - 1})"
        )
    return task_ids


# --- main ---------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    transport = "openpi_websocket" if args.backend == "websocket" else "in_process_api"

    from libero.libero import benchmark

    benchmark_dict = benchmark.get_benchmark_dict()
    # Resolve every (suite -> instance, task_ids) up front so the expected-key set
    # and the rollout iterate the exact same scope.
    suites: dict[str, object] = {}
    task_ids_by_suite: dict[str, list[int]] = {}
    for name in resolve_suites(args.suite):
        suite = benchmark_dict[name]()
        suites[name] = suite
        task_ids_by_suite[name] = resolve_task_ids(args.tasks, suite.n_tasks, name)

    expected_keys: set[LedgerKey] = {
        (name, task_id, trial_id)
        for name, task_ids in task_ids_by_suite.items()
        for task_id in task_ids
        for trial_id in range(args.trials_per_task)
    }
    rtc_cfg = rtc_config_from_args(args)
    ledger = completed_runs(
        args.results_jsonl,
        args.precision,
        max_steps=args.max_steps,
        replan_steps=args.replan_steps,
        mode=rtc_cfg.label if rtc_cfg is not None else "sync",
        rtc_signature=rtc_cfg.signature() if rtc_cfg is not None else None,
    )
    unexpected = set(ledger) - expected_keys
    if unexpected:
        raise ValueError(
            f"ledger contains runs outside requested scope: {sorted(unexpected)}"
        )
    def summarize() -> None:
        write_summary(
            args.summary_json,
            ledger,
            expected_keys,
            args.precision,
            transport,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            mode=rtc_cfg.label if rtc_cfg is not None else "sync",
            rtc=rtc_cfg.describe() if rtc_cfg is not None else None,
        )
    summarize()

    backend = build_backend(args)
    print(f"backend={args.backend} metadata={backend.metadata}", flush=True)
    try:
        for name, suite in suites.items():
            for task_id in task_ids_by_suite[name]:
                task = suite.get_task(task_id)
                prompt = str(task.language)
                pending = [
                    trial_id
                    for trial_id in range(args.trials_per_task)
                    if (name, task_id, trial_id) not in ledger
                ]
                if not pending:
                    print(f"{name} task {task_id}: already complete", flush=True)
                    continue
                print(f"{name} task {task_id}: pending trials {pending}", flush=True)
                initial_states = load_libero_init_states(suite, task_id)
                env = make_env(task, args.seed)
                try:
                    for trial_id in pending:
                        for attempt in range(1, args.max_attempts + 1):
                            try:
                                episode_video = (
                                    args.video_dir
                                    / f"{name}__task{task_id}__trial{trial_id}"
                                    f"__{'sync' if rtc_cfg is None else rtc_cfg.label}.mp4"
                                    if args.video_dir is not None
                                    else None
                                )
                                if rtc_cfg is None:
                                    record = run_episode(
                                        env,
                                        initial_states[trial_id],
                                        name,
                                        task_id,
                                        trial_id,
                                        prompt,
                                        backend,
                                        transport,
                                        args.seed,
                                        args.warm_start,
                                        args.warm_start_alpha,
                                        args.replan_steps,
                                        args.settle_gripper,
                                        args.max_steps,
                                        episode_video,
                                        args.video_fps,
                                        args.control_hz,
                                    )
                                else:
                                    record = run_episode_rtc(
                                        env,
                                        initial_states[trial_id],
                                        name,
                                        task_id,
                                        trial_id,
                                        prompt,
                                        backend,
                                        transport,
                                        args.seed,
                                        rtc_cfg,
                                        args.settle_gripper,
                                        args.max_steps,
                                        episode_video,
                                        args.video_fps,
                                    )
                                if episode_video is not None:
                                    record["video"] = str(episode_video)
                                record["attempt"] = attempt
                                record["precision"] = args.precision
                                append_record(args.results_jsonl, record)
                                ledger[(name, task_id, trial_id)] = record
                                summarize()
                                print(
                                    f"{name} task={task_id} trial={trial_id} "
                                    f"success={record['success']} steps={record['action_steps']} "
                                    f"replans={record['replans']} "
                                    f"completed={len(ledger)}/{len(expected_keys)}",
                                    flush=True,
                                )
                                break
                            except Exception as error:
                                libero_video.close_all()
                                failure = {
                                    "status": "technical_error",
                                    "suite": name,
                                    "task_id": task_id,
                                    "trial_id": trial_id,
                                    "attempt": attempt,
                                    "precision": args.precision,
                                    "transport": transport,
                                    "error": repr(error),
                                    "traceback": traceback.format_exc(),
                                    "time_unix_seconds": time.time(),
                                }
                                append_record(args.results_jsonl, failure)
                                print(
                                    f"{name} task={task_id} trial={trial_id} attempt={attempt} "
                                    f"ERROR: {error}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                if attempt == args.max_attempts:
                                    raise
                finally:
                    env.close()
    finally:
        backend.close()

    write_summary(
        args.summary_json,
        ledger,
        expected_keys,
        args.precision,
        transport,
        max_steps=args.max_steps,
        replan_steps=args.replan_steps,
    )
    missing = expected_keys - set(ledger)
    if missing:
        raise RuntimeError(f"evaluation incomplete; missing {sorted(missing)}")
    successes = sum(bool(record["success"]) for record in ledger.values())
    suites_label = ",".join(suites)
    print(
        f"LIBERO [{suites_label}] complete: {successes}/{len(expected_keys)} successes",
        flush=True,
    )


if __name__ == "__main__":
    main()
