"""Internal adapters for the narrowed ``apxinf_py.ActionRunner`` L1 surface.

Real native handles expose the 4-member ``ActionRunner`` surface (``load``,
``contract``, ``prepare``, ``infer``) alongside ``_Calibrator`` and
``_ActionDiagnostics``. Lightweight Python unit-test doubles may still provide
plain attributes or legacy method names; these helpers normalize both without
leaking compatibility branches into every policy implementation.
"""

from __future__ import annotations

from typing import Any


def runner_contract(runner: Any) -> Any:
    """Return the runner's ``ActionContract`` (or the runner itself for test stubs)."""
    contract_fn = getattr(runner, "contract", None)
    if callable(contract_fn):
        return contract_fn()
    return runner


def runner_infer(
    runner: Any,
    rgb_u8: Any,
    layout: str,
    token_ids: Any,
    *,
    noise: Any = None,
    action_mask: Any = None,
    state: Any = None,
    image_grid_thw: Any = None,
    embodiment_id: int | None = None,
    seed: int | None = None,
    sequence: int = 0,
    draw: int = 0,
    profile: bool = False,
    return_action_tokens: bool = False,
    stop_token: int | None = None,
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    """Invoke ``ActionRunner.infer`` (or adapt a legacy test double)."""
    infer_fn = getattr(runner, "infer", None)
    if callable(infer_fn):
        kwargs: dict[str, Any] = {}
        if noise is not None:
            kwargs["noise"] = noise
        if action_mask is not None:
            kwargs["action_mask"] = action_mask
        if state is not None:
            kwargs["state"] = state
        if image_grid_thw is not None:
            kwargs["image_grid_thw"] = image_grid_thw
        if embodiment_id is not None:
            kwargs["embodiment_id"] = embodiment_id
        if seed is not None:
            kwargs["seed"] = seed
            kwargs["sequence"] = sequence
            kwargs["draw"] = draw
        if profile:
            kwargs["profile"] = True
        if return_action_tokens:
            kwargs["return_action_tokens"] = True
            if stop_token is not None:
                kwargs["stop_token"] = stop_token
            if max_new_tokens is not None:
                kwargs["max_new_tokens"] = max_new_tokens
        return infer_fn(rgb_u8, layout, token_ids, **kwargs)

    # Fallback for lightweight unit-test doubles implementing legacy method names.
    if return_action_tokens:
        kwargs = {}
        if stop_token is not None:
            kwargs["stop_token"] = stop_token
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = max_new_tokens
        tokens = runner.infer_action_tokens_rgb(rgb_u8, layout, token_ids, **kwargs)
        return {"action_tokens": tokens}

    if embodiment_id is not None:
        kwargs = {"noise": noise} if noise is not None else {}
        actions = runner.infer_rgb_state(
            rgb_u8, layout, token_ids, state, embodiment_id, **kwargs
        )
        return {"actions": actions}

    if profile:
        kwargs = {}
        if action_mask is not None:
            kwargs["action_mask"] = action_mask
        if state is not None:
            kwargs["state"] = state
        if image_grid_thw is not None:
            kwargs["image_grid_thw"] = image_grid_thw
        actions, phases = runner.infer_rgb_profiled(
            rgb_u8, layout, token_ids, noise, **kwargs
        )
        return {"actions": actions, "profile": phases}

    if seed is not None:
        actions = runner.infer_rgb_seeded(rgb_u8, layout, token_ids, seed, sequence, draw)
        return {"actions": actions}

    kwargs = {}
    if action_mask is not None:
        kwargs["action_mask"] = action_mask
    if state is not None:
        kwargs["state"] = state
    if image_grid_thw is not None:
        kwargs["image_grid_thw"] = image_grid_thw
    actions = runner.infer_rgb(rgb_u8, layout, token_ids, noise, **kwargs)
    return {"actions": actions}


class _LegacyCalibratorProxy:
    def __init__(self, runner: Any) -> None:
        self._runner = runner

    def calibration_plan(self) -> list[str]:
        fn = getattr(self._runner, "_calibration_plan", None)
        if not callable(fn):
            raise RuntimeError("the loaded model does not expose an FP8 calibration plan")
        return fn()

    def calibrate_rgb(self, rgb_u8: Any, layout: str, token_ids: Any, noise: Any) -> dict[str, float]:
        fn = getattr(self._runner, "_calibrate_rgb", None)
        if not callable(fn):
            raise RuntimeError("the loaded model does not support RGB calibration")
        return fn(rgb_u8, layout, token_ids, noise)

    def calibrate_tokens_rgb(
        self, rgb_u8: Any, layout: str, token_ids: Any, stop_token: int | None = None
    ) -> dict[str, float]:
        fn = getattr(self._runner, "_calibrate_tokens_rgb", None)
        if not callable(fn):
            raise RuntimeError("the loaded model does not support token calibration")
        return fn(rgb_u8, layout, token_ids, stop_token=stop_token)

    def calibrate_preprocessed(
        self,
        pixel_values: Any,
        image_grid_thw: Any,
        token_ids: Any,
        attention_mask: Any,
        state: Any,
        embodiment_id: int,
        noise: Any,
    ) -> dict[str, float]:
        fn = getattr(self._runner, "_calibrate_preprocessed", None)
        if not callable(fn):
            raise RuntimeError("the loaded model does not support preprocessed calibration")
        return fn(
            pixel_values, image_grid_thw, token_ids, attention_mask, state, embodiment_id, noise
        )


def runner_calibrator(runner: Any) -> Any:
    """Return an ``apxinf_py._Calibrator`` (or legacy stub proxy) for ``runner``."""
    if any(
        callable(getattr(runner, name, None))
        for name in (
            "_calibration_plan",
            "_calibrate_rgb",
            "_calibrate_tokens_rgb",
            "_calibrate_preprocessed",
        )
    ):
        return _LegacyCalibratorProxy(runner)
    try:
        import apxinf_py

        cal_cls = getattr(apxinf_py, "_Calibrator", None)
        if cal_cls is not None:
            return cal_cls(runner)
    except Exception:
        pass
    return None


class _LegacyDiagnosticsProxy:
    def __init__(self, runner: Any) -> None:
        self._runner = runner

    def has_method(self, name: str) -> bool:
        return callable(getattr(self._runner, f"_{name}", None)) or callable(
            getattr(self._runner, name, None)
        )

    def reset_sampling(self, seed: int | None = None) -> None:
        fn = getattr(self._runner, "reset_sampling", None)
        if callable(fn):
            fn(seed)

    def pack_rgb_u8_frames(self, frames: Any) -> Any:
        return self._runner._pack_rgb_u8_frames(frames)

    def infer_patches(self, *args: Any, **kwargs: Any) -> Any:
        return self._runner._infer_patches(*args, **kwargs)

    def infer_preprocessed(self, *args: Any, **kwargs: Any) -> Any:
        return self._runner._infer_preprocessed(*args, **kwargs)

    def infer_resized_rgb(self, *args: Any, **kwargs: Any) -> Any:
        return self._runner._infer_resized_rgb(*args, **kwargs)

    def infer_resized_rgb_packed(self, *args: Any, **kwargs: Any) -> Any:
        return self._runner._infer_resized_rgb_packed(*args, **kwargs)


def runner_diagnostics(runner: Any) -> Any:
    """Return an ``apxinf_py._ActionDiagnostics`` (or legacy stub proxy) for ``runner``."""
    if any(
        callable(getattr(runner, name, None))
        for name in (
            "_infer_patches",
            "_infer_preprocessed",
            "_infer_resized_rgb",
            "_infer_resized_rgb_packed",
            "_pack_rgb_u8_frames",
            "reset_sampling",
        )
    ):
        return _LegacyDiagnosticsProxy(runner)
    try:
        import apxinf_py

        diag_cls = getattr(apxinf_py, "_ActionDiagnostics", None)
        if diag_cls is not None:
            return diag_cls(runner)
    except Exception:
        pass
    return None


def reset_runner_sampling(runner: Any, seed: int) -> None:
    """Reset the runner's implicit sampling stream when supported."""
    diag = runner_diagnostics(runner)
    if diag is not None:
        reset = getattr(diag, "reset_sampling", None)
        if callable(reset):
            reset(seed)
