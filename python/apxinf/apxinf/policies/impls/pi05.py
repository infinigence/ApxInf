"""pi05 L2 policy: raw observation dict + prompt -> unnormalized action chunk.

:class:`Pi05Policy` mirrors openpi's policy shape — ``input_pipeline`` (pre) →
``model_runner`` → ``output_pipeline`` (post) — where each pipeline is a
:class:`~apxinf.processors.Pipeline` whose flowing value is a **data dict** and
each step is a ``dict -> dict`` :class:`~apxinf.processors.ProcessorStep` (see
:mod:`apxinf.processors.transforms`). The model inference itself is *not* a
pipeline step: it is the policy's own middle step, called directly on the
``apxinf_py`` bare-model handle, exactly as openpi calls ``sample_actions``
between its input and output transforms.

This makes the whole pre/post chain reorderable, insertable, and replaceable
through the ordinary ``Pipeline`` machinery — a custom high-performance resize or
tokenizer drops in with ``input_pipeline.replace(...)`` / ``insert_after(...)``
without forking the framework. Those verbs address steps *by name*, so they are
for callers who know this chain. A caller who only needs to run steps **around**
it — a robot adapter — uses :meth:`Pi05Policy.with_adapter`
(:class:`~apxinf.policies.base.ComposablePolicy`) instead and stays ignorant of
what the chain contains.

Domain contract: the model returns a **normalized-domain** action; this policy
returns the **unnormalized-domain** chunk. The intermediate normalized action is
also returned (``normalized_actions``) so the layering invariant
``L2 minus unnormalize == L1`` can be checked directly.

**State injection (opt-in, off by default):** state is dropped by default.
Enable it with ``discrete_state=True``: the
raw state is first mapped to ``[-1, 1]`` by a ``state_normalizer`` (a
:class:`~apxinf.processors.Normalizer` over ``norm_stats["state"]`` by default),
then discretized into the prompt — matching openpi's "normalize then discretize"
order. This path does **not** assume the incoming state is already in ``[-1, 1]``.

**This module defines no dataset wire keys.** ``image_keys`` falls back to the
model's own :data:`~apxinf.policies.base.VIEW_SLOTS`, and ``state_key`` has no
fallback at all — it is required exactly when state is read and may stay ``None``
when state is dropped. Wire keys belong to the caller: pass ``image_keys=`` /
``state_key=`` / ``prompt_key=``, or let an outer adaptation layer supply them.

This module registers ``Pi05Policy`` under ``model_type="pi05"`` so
:class:`~apxinf.policies.auto.AutoPolicy` can dispatch to it.
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from ...calibration import CalibrationContext, CalibrationPlan
from ..._tactics import resolve_pi05_tactics
from ...checkpoints import (
    CheckpointError,
    OpenPINormalizationError,
    detect_checkpoint,
    has_layout_metadata,
    load_normalization_plan,
    resolve_tokenizer,
)
from ...checkpoints.descriptor import (
    IDENTITY,
    IDENTITY_MISSING_STATS,
    MEAN_STD,
    QUANTILE,
    NormalizationPlan,
    TransformSpec,
)
from ..base import CANONICAL_STATE_KEY, VIEW_SLOTS, ModelRunnerProtocol
from ...processors import (
    GaussianNoise,
    ImageStack,
    Normalizer,
    ParseImage,
    Pipeline,
    PromptTokenizer,
    ResizeWithPad,
    SampleNoise,
    SyntheticTokenizer,
    Tokenize,
    Trim,
    Unnormalizer,
)
from ...processors.base import StepSpec
from ...processors.transforms import (
    ACTIONS,
    NOISE,
    NORMALIZED,
    OBSERVATION,
    PROMPT,
    RGB,
    TOKEN_IDS,
    Unnormalize,
    has_key,
    lookup_key,
)
from ..registry import register_policy

__all__ = ["Pi05Policy", "Pi05FlashVlaPolicy"]

_LOGGER = logging.getLogger("apxinf.policies.pi05")

#: ``prompt`` is openpi's *protocol*-level name for the instruction field — every
#: dialect on this wire uses it — so unlike the camera and state keys it is not
#: any one dataset's convention and keeps a default here.
_PROMPT_KEY = "prompt"


def _normalizer_from_transform(spec: TransformSpec, *, dtype=None) -> Optional[Normalizer]:
    """Materialize a canonical checkpoint transform as an ApxInf processor."""
    if spec.mode == IDENTITY:
        return None
    if spec.mode == QUANTILE:
        return Normalizer(
            q01=spec.values["q01"],
            q99=spec.values["q99"],
            mode=QUANTILE,
            eps=spec.eps,
            dtype=dtype,
        )
    if spec.mode == MEAN_STD:
        std = np.asarray(spec.values["std"], dtype=np.float64) + spec.eps
        return Normalizer(
            mean=spec.values["mean"],
            std=std,
            mode=MEAN_STD,
            eps=0.0,
            dtype=dtype,
        )
    raise ValueError(f"unsupported state transform mode {spec.mode!r}")


def _unnormalizer_from_transform(
    spec: TransformSpec, *, dims: Optional[int] = None, dtype=None
) -> Unnormalizer:
    """Materialize action transform, preserving an explicit identity width."""
    width = spec.width if dims is None else int(dims)
    if width <= 0 or width > spec.width:
        raise ValueError(
            f"action_dim={width} is incompatible with checkpoint normalization width {spec.width}"
        )
    if spec.mode == IDENTITY:
        return Unnormalizer(
            q01=[-1.0] * width,
            q99=[1.0] * width,
            mode=QUANTILE,
            eps=0.0,
            dtype=dtype,
        )
    common = {"mode": spec.mode, "dims": width, "eps": spec.eps, "dtype": dtype}
    if spec.mode == QUANTILE:
        return Unnormalizer(
            q01=spec.values["q01"],
            q99=spec.values["q99"],
            mode=QUANTILE,
            dims=width,
            eps=spec.eps,
            dtype=dtype,
        )
    if spec.mode == MEAN_STD:
        return Unnormalizer(mean=spec.values["mean"], std=spec.values["std"], **common)
    raise ValueError(f"unsupported action transform mode {spec.mode!r}")


def _normalization_metadata(plan) -> Mapping[str, str]:
    def render(spec):
        return "absent" if spec is None else f"{spec.mode}/{spec.status}"

    return {"state": render(plan.state), "action": render(plan.action)}


@register_policy("pi05")
class Pi05Policy:
    """Compose a pre pipeline + a bare model + a post pipeline into one call."""

    #: What this policy reports as its model type. A subclass that changes the
    #: decoding schedule overrides it, so a run ledger keyed on
    #: ``metadata["model_type"]`` cannot conflate the two.
    model_type = "pi05"
    #: Whether to right-pad `token_ids` with an explicit `attention_mask`, in the
    #: shape of official `TokenizerProcessorStep(padding="max_length")`, so
    #: discretized-state prompts never change shape and rebuild the HIP graph.
    pad_tokens = False
    #: Lengths `pad_tokens` pads to, smallest first; `max_token_len` is appended
    #: so the ladder always ends at the tokenizer's own cap. The plan cache is
    #: keyed on the padded length, so a ladder with few rungs is what keeps the
    #: graph from being rebuilt: one rung per prompt-length class, not one per
    #: prompt.
    #:
    #: The official reference pads every prompt to `tokenizer_max_length` (200)
    #: because that is the only length its `torch.compile` + CUDA-graph capture
    #: sees. Padding shorter is numerically identical here and cheaper: the mask
    #: makes padding keys invisible to attention (`att_2d` is ANDed with
    #: `pad[q] & pad[k]` in `build_attention_mask_and_position_ids`) and
    #: `position_ids = cumsum(pad_masks) - 1` gives padding tokens no RoPE
    #: position, so a padded row contributes nothing but arithmetic. Every
    #: linear layer still runs on the padded rows, which is why the rung sits
    #: just above the longest real prompt rather than at the cap.
    pad_buckets: Sequence[int] = (64, 128)

    def __init__(
        self,
        model_runner: ModelRunnerProtocol,
        *,
        input_pipeline: Pipeline,
        output_pipeline: Pipeline,
        image_keys: Optional[Sequence[str]] = None,
        prompt_key: str = _PROMPT_KEY,
        state_key: Optional[str] = None,
        action_dim: Optional[int] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ):
        self.model_runner = model_runner
        self.input_pipeline = input_pipeline
        self.output_pipeline = output_pipeline
        self.image_keys = tuple(
            image_keys if image_keys is not None else _default_image_keys(model_runner.num_views)
        )
        self.prompt_key = prompt_key
        self.state_key = state_key
        self.action_dim_out = (
            int(action_dim) if action_dim is not None else self._derive_action_dim(output_pipeline)
        )

        # Introspect the optional tokenize step so ``_require_keys`` and metadata
        # know whether state is actually injected (a custom pipeline may omit it).
        tokenize = self._find_step(input_pipeline, "tokenize")
        tokenizer = getattr(tokenize, "tokenizer", None)
        self.discrete_state = bool(getattr(tokenizer, "discrete_state", False))
        state_normalized = getattr(tokenize, "state_normalizer", None) is not None
        if self.discrete_state and self.state_key is None:
            # The chain reads state but nothing says from where. Left alone this
            # would serve a policy whose published state_key is null while its
            # tokenizer quietly injects nothing — proprioception lost in silence.
            raise ValueError(
                "Pi05Policy: this chain discretizes state into the prompt but no "
                "state_key was given. Name the wire key your client sends via "
                "state_key=, or build the policy with discrete_state=False to "
                "drop state deliberately."
            )

        # Kept apart from the derived half so ``with_adapter`` can carry the
        # caller's description forward while the rewired policy recomputes what
        # it actually serves.
        self._extra_metadata = dict(metadata) if metadata else {}
        self.metadata = {
            **self._derived_metadata(model_runner, input_pipeline, output_pipeline, state_normalized),
            **self._extra_metadata,
        }
        # The loaded implementation is authoritative, including model_variant=auto.
        resolved_variant = getattr(model_runner, "model_variant", None)
        if resolved_variant is not None:
            self.metadata["model_variant"] = resolved_variant

    def _derived_metadata(
        self,
        model_runner: ModelRunnerProtocol,
        input_pipeline: Pipeline,
        output_pipeline: Pipeline,
        state_normalized: bool,
    ) -> dict:
        """Return metadata derived from the policy's active model and pipelines."""
        return {
            "model_type": self.model_type,
            "action_horizon": model_runner.action_horizon,
            "action_dim": self.action_dim_out,
            "model_action_dim": model_runner.action_dim,
            "num_flow_steps": getattr(model_runner, "num_flow_steps", None),
            "flow_start_time": getattr(model_runner, "flow_start_time", None),
            "num_views": model_runner.num_views,
            "image_size": [model_runner.image_size, model_runner.image_size],
            "image_keys": list(self.image_keys),
            "state_key": self.state_key,
            "prompt_key": self.prompt_key,
            "discrete_state": self.discrete_state,
            "state_normalized": state_normalized,
            "input_pipeline": input_pipeline.names,
            "output_pipeline": output_pipeline.names,
        }

    # --- construction ------------------------------------------------------

    @classmethod
    def default_pipelines(
        cls,
        model_runner: ModelRunnerProtocol,
        *,
        tokenizer: PromptTokenizer,
        unnormalizer: Unnormalizer,
        image_pipeline: Optional[Pipeline] = None,
        noise: Optional[GaussianNoise] = None,
        state_normalizer: Optional[Normalizer] = None,
        image_keys: Optional[Sequence[str]] = None,
        state_key: Optional[str] = None,
    ) -> Tuple[Pipeline, Pipeline]:
        """Assemble the default ``(input_pipeline, output_pipeline)`` from parts.

        pi05 runs the exact camera set the model was loaded for
        (``model_runner.num_views``, parsed from the config's ``input_features``). The
        task's ``image_keys`` must name precisely those cameras — no more, no
        fewer. Absent cameras are never sent, so there is no padding: the model
        runs the real view shape directly.

        Omitting ``image_keys`` names the cameras after the model's own
        :data:`~apxinf.policies.base.VIEW_SLOTS`, because this layer has no
        business guessing anyone's wire keys — see :func:`_default_image_keys`.
        A real deployment states them, usually through an outer adaptation layer.

        ``state_key`` has no such fallback and none is possible: there is no
        model-side vocabulary for a state key the way ``VIEW_SLOTS`` is one for
        cameras. It is therefore required exactly when it is read — i.e. when
        ``state_normalizer`` / the tokenizer put state into the prompt — and may
        stay ``None`` when state is dropped, in which case nothing looks it up.

        A deployment with *fewer* cameras than the checkpoint declares is served
        by loading with ``num_views=``, which drops the trailing view slots at
        load time rather than zero-filling them per request.
        """
        image_keys = tuple(
            image_keys if image_keys is not None else _default_image_keys(model_runner.num_views)
        )
        if len(image_keys) != model_runner.num_views:
            fix = (
                f"load with num_views={len(image_keys)} to serve fewer cameras "
                "than the checkpoint declares"
                if len(image_keys) < model_runner.num_views
                else "a checkpoint cannot serve more cameras than it was trained on"
            )
            raise ValueError(
                f"Pi05Policy: model expects {model_runner.num_views} camera views but "
                f"{len(image_keys)} image_keys were given: {image_keys}. Supply "
                f"exactly the loaded model's cameras (real views only, no "
                f"padding), or {fix}."
            )
        image_pipeline = image_pipeline or Pipeline(
            [("parse", ParseImage()), ("resize", ResizeWithPad(model_runner.image_size))]
        )
        input_steps = [
            ("image_stack", ImageStack(image_pipeline, image_keys, model_runner.image_size)),
            ("tokenize", Tokenize(tokenizer, state_normalizer, state_key)),
        ]
        # Without an explicit sampler, the binding uses its backend-native RNG.
        if noise is not None:
            input_steps.append(("sample_noise", SampleNoise(noise)))
        input_pipeline = Pipeline(input_steps)
        output_pipeline = Pipeline(
            [
                ("trim", Trim(unnormalizer.width)),
                ("unnormalize", Unnormalize(unnormalizer)),
            ]
        )
        return input_pipeline, output_pipeline

    @classmethod
    def from_pretrained(
        cls,
        model_dir,
        *,
        model_runner: Optional[ModelRunnerProtocol] = None,
        model_name: str = "pi05",
        checkpoint=None,
        device: str = "cuda:0",
        model_variant: str = "auto",
        calibration=None,
        tactics=None,
        autotune: bool = False,
        weight_layout_budget_bytes: Optional[int] = None,
        tokenizer_path=None,
        norm_key: str = "actions",
        unnormalizer: Optional[Unnormalizer] = None,
        action_dim: Optional[int] = None,
        action_horizon: Optional[int] = None,
        num_flow_steps: Optional[int] = None,
        flow_start_time: Optional[float] = None,
        seed: int = 0,
        discrete_state: bool = False,
        state_norm_key: str = "state",
        norm_dtype: Optional[str] = None,
        image_pipeline: Optional[Pipeline] = None,
        image_keys: Optional[Sequence[str]] = None,
        prompt_key: str = _PROMPT_KEY,
        state_key: Optional[str] = None,
        num_views: Optional[int] = None,
        checkpoint_format: Optional[str] = None,
        asset_id: Optional[str] = None,
        norm_stats=None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "Pi05Policy":
        """Build the **default** policy from a checkpoint directory.

        This is the from-disk convenience path: it loads the ``apxinf_py`` model
        (unless one is passed in), builds the native SentencePiece tokenizer and the
        declared normalization transforms from files under ``model_dir``, assembles the default
        pre/post chains via :meth:`default_pipelines`, and constructs the policy.
        Its many parameters are exactly the knobs for *building processors from
        disk* (``norm_key``/``action_dim``/``discrete_state``/``tokenizer_path``/
        ``state_norm_key``) — only this method knows ``model_dir``.

        ``action_dim`` trims the checkpoint's action transform to the deployable
        width; ``None`` uses the transform's full width. ``unnormalizer`` replaces
        that action transform and determines the width, so it cannot be combined
        with ``action_dim``.

        ``weight_layout_budget_bytes`` limits live extra GEMM weight layouts
        for BF16/FP8 language gate/up projections. ``None`` allows one extra
        representation per weight for concurrent consumers. Copies are released
        with their last execution/graph; after old readers retire, prepare can
        transition the base weight in place. With no live incompatible readers,
        changing shape does not retain historical layout copies;
        ``0`` keeps canonical weights. This excludes temporary preparation buffers
        and execution workspaces. Set it when constructing a supplied runner.

        ``action_horizon`` overrides
        the checkpoint's chunk length: ``None`` runs the native ``config.json``
        value, an explicit value outranks it (the horizon is a sequence length,
        not a weight dimension, so the same weights run at any horizon the config
        validator accepts). State injection is off by default; with
        ``discrete_state=True`` a state normalizer is built from the checkpoint's
        selected normalization source to map raw state before it is discretized
        into the prompt, and ``state_key`` becomes **required** —
        there is no dataset-neutral name to fall back to, and guessing one would
        drop proprioception silently.

        ``norm_dtype`` pins the dtype both normalizers compute in; the default
        follows the input, so a float32 observation is normalized in float32.
        ``"float64"`` reproduces openpi, which parses ``norm_stats.json`` into
        float64 and never demotes it. The difference is ~1e-7 either way and is
        invisible on the output side, but on the input side normalization feeds
        the state discretizer, whose bins are 1/128 apart: an element near a bin
        edge crosses it, and the prompt — hence the entire rollout — changes.
        A checkpoint whose statistics came from openpi wants ``"float64"``; the
        preset table sets it per embodiment.

        ``num_views`` loads the checkpoint for fewer cameras than it declares, for
        a deployment that has fewer. It must equal ``len(image_keys)``. This drops
        the trailing view slots at load time instead of zero-filling them per
        request, which is numerically equivalent to openpi's padding + masking
        (a masked view is excluded from attention, occupies no RoPE position, and
        the vision tower has no per-slot parameters) and skips their patch tokens.

        Unless ``tactics`` is explicitly supplied, CUDA deployments select the
        validated tactic database for their compute capability and model_variant.
        A checkpoint-local ``tactics.json`` takes precedence over source-tree
        defaults, so normal Python and serving callers share the same routing.

        ``checkpoint_format`` / ``asset_id`` / ``norm_stats`` control how the
        directory is read (see :mod:`apxinf.checkpoints`). By default the layout
        is detected: an openpi PyTorch export declares its architecture in
        ``metadata.pt`` and keeps its statistics under
        ``assets/<asset_id>/norm_stats.json``, and both are picked up without any
        flag. ``checkpoint_format`` pins the answer instead of sniffing it,
        ``asset_id`` overrides the one the checkpoint names (for assets moved
        after export), and ``norm_stats`` is an explicit path that outranks every
        convention. The first two make detection strict — an unreadable layout
        raises rather than falling back — because both assert that the directory
        *has* a layout. ``norm_stats`` does not: it names a single file, so it
        also works on a flat directory that declares nothing about itself.

        For a **fully custom** pre/post chain, do not funnel it through here:
        build the parts yourself and use :meth:`default_pipelines` +
        :meth:`__init__` (or mutate ``policy.input_pipeline`` after construction).
        """
        model_dir = Path(model_dir)
        if discrete_state and state_key is None:
            # Caught here rather than deeper in Tokenize so the message can name
            # the two flags the caller actually passed. discrete_state=True with
            # no key would inject nothing and publish state_key=null.
            raise ValueError(
                "Pi05Policy.from_pretrained: discrete_state=True needs a state_key — "
                "the wire key your client sends state under (e.g. "
                f"state_key={CANONICAL_STATE_KEY!r}). Pass discrete_state=False "
                "to drop state instead."
            )
        if unnormalizer is not None and action_dim is not None and int(action_dim) != unnormalizer.width:
            # Both name the deployable width; an injected map already fixes it, so
            # a disagreeing action_dim would silently lose to the injection.
            raise ValueError(
                f"Pi05Policy.from_pretrained: action_dim={action_dim} conflicts with the "
                f"supplied unnormalizer's width {unnormalizer.width}; the injected map "
                "already sets the deployable width, so pass only one"
            )

        # Declared layouts are validated before loading weights. Flat native
        # directories remain valid and may supply ``norm_stats`` directly.
        layout = None
        if checkpoint_format or asset_id or has_layout_metadata(model_dir):
            layout = detect_checkpoint(
                model_dir,
                checkpoint_format=checkpoint_format,
                asset_id=asset_id,
                norm_stats=norm_stats,
                norm_key=norm_key,
                state_norm_key=state_norm_key if discrete_state else None,
            )
            for note in layout.notes:
                _LOGGER.info("checkpoint %s: %s", model_dir, note)

        if model_runner is None:
            import apxinf_py  # lazy: processor-only users never import the binding

            ckpt = str(checkpoint) if checkpoint is not None else str(model_dir / "model.safetensors")
            tactics = resolve_pi05_tactics(
                device,
                model_variant,
                model_dir=model_dir,
                override=Path(tactics) if tactics is not None else None,
                allow_missing=bool(autotune),
            )
            config_json = layout.config_json_text() if layout is not None else None
            model_runner = apxinf_py.ModelRunner.load(
                model_name,
                ckpt,
                device=device,
                model_variant=model_variant,
                **({"calibration": str(calibration)} if calibration else {}),
                **({"tactics": str(tactics)} if tactics else {}),
                autotune=bool(autotune),
                **({"weight_layout_budget_bytes": int(weight_layout_budget_bytes)}
                   if weight_layout_budget_bytes is not None else {}),
                # An openpi export has no config.json, so without this the Rust
                # loader silently ran Pi05Config::default(). The constants come
                # from the checkpoint's own metadata.pt.
                **({"config_json": config_json} if config_json else {}),
                **({"action_horizon": int(action_horizon)} if action_horizon else {}),
                **({"num_views": int(num_views)} if num_views is not None else {}),
                **({"num_flow_steps": int(num_flow_steps)} if num_flow_steps is not None else {}),
                **({"flow_start_time": float(flow_start_time)} if flow_start_time is not None else {}),
                sampling_seed=int(seed),
            )
        elif weight_layout_budget_bytes is not None:
            raise ValueError(
                "weight_layout_budget_bytes must be set when constructing the supplied model_runner"
            )
        elif action_horizon is not None and int(action_horizon) != int(model_runner.action_horizon):
            # A pre-built model carries its own horizon; silently ignoring the
            # override here would hand back a policy that disagrees with the flag.
            raise ValueError(
                f"Pi05Policy.from_pretrained: action_horizon={action_horizon} conflicts "
                f"with the supplied model's horizon {model_runner.action_horizon}; pass the "
                f"override to the model constructor instead"
            )
        elif num_views is not None and num_views != model_runner.num_views:
            # An already-loaded handle has its view count baked in; silently
            # ignoring the argument would serve a different shape than requested.
            raise ValueError(
                f"Pi05Policy.from_pretrained: num_views={num_views} but the model "
                f"passed in was loaded with {model_runner.num_views}; pass num_views to "
                "the load call instead"
            )
        elif (
            num_flow_steps is not None
            and hasattr(model_runner, "num_flow_steps")
            and int(num_flow_steps) != int(model_runner.num_flow_steps)
        ):
            raise ValueError(
                f"Pi05Policy.from_pretrained: num_flow_steps={num_flow_steps} but "
                f"the model passed in was loaded with {model_runner.num_flow_steps}; pass "
                "num_flow_steps to the load call instead"
            )
        elif (
            flow_start_time is not None
            and hasattr(model_runner, "flow_start_time")
            and float(flow_start_time) != float(model_runner.flow_start_time)
        ):
            raise ValueError(
                f"Pi05Policy.from_pretrained: flow_start_time={flow_start_time} but "
                f"the model passed in was loaded with {model_runner.flow_start_time}; pass "
                "flow_start_time to the load call instead"
            )

        tokenizer = PromptTokenizer(
            _resolve_tokenizer(model_dir, tokenizer_path),
            max_token_len=model_runner.max_token_len if hasattr(model_runner, "max_token_len") else 200,
            discrete_state=discrete_state,
        )
        # Declared layouts carry canonical normalization facts. Flat native
        # directories may use a root or explicitly named norm_stats file.
        plan = layout.normalization if layout is not None else None
        injected_unnormalizer = unnormalizer is not None
        if plan is None:
            stats_path = (
                Path(norm_stats)
                if norm_stats is not None
                else model_dir / "norm_stats.json"
            )
            if stats_path.is_file():
                try:
                    plan = load_normalization_plan(
                        stats_path,
                        action_key=norm_key,
                        state_key=state_norm_key if discrete_state else None,
                    )
                except OpenPINormalizationError as exc:
                    raise CheckpointError(str(exc)) from exc
            elif norm_stats is not None:
                raise CheckpointError(f"norm_stats path {stats_path} does not exist")
        if plan is None:
            # Missing statistics are load-compatible. This mirrors LeRobot's
            # stateless base checkpoints: preserve normalized model actions and
            # raw state rather than guessing another embodiment's statistics.
            width = (
                unnormalizer.width
                if unnormalizer is not None
                else int(action_dim) if action_dim is not None else int(model_runner.action_dim)
            )
            plan = NormalizationPlan(
                state=None,
                action=TransformSpec.identity(
                    norm_key,
                    width,
                    source=str(layout.root if layout is not None else model_dir),
                    status=IDENTITY_MISSING_STATS,
                ),
            )
        if plan is not None:
            unnormalizer = (
                unnormalizer
                if unnormalizer is not None
                else _unnormalizer_from_transform(
                    plan.action, dims=action_dim, dtype=norm_dtype
                )
            )
            state_normalizer = (
                _normalizer_from_transform(plan.state, dtype=norm_dtype)
                if discrete_state and plan.state is not None
                else None
            )
            missing_state_stats = discrete_state and (
                plan.state is None or plan.state.status == IDENTITY_MISSING_STATS
            )
            missing_action_stats = (
                not injected_unnormalizer
                and plan.action.status == IDENTITY_MISSING_STATS
            )
            if missing_state_stats or missing_action_stats:
                _LOGGER.warning(
                    "checkpoint %s lacks statistics for one or more transforms; "
                    "using identity passthrough for those transforms. This is "
                    "load-compatible, not evidence of "
                    "embodiment-level parity.",
                    model_dir,
                )
        reset_sampling = getattr(model_runner, "reset_sampling", None)
        if callable(reset_sampling):
            reset_sampling(int(seed))

        input_pipeline, output_pipeline = cls.default_pipelines(
            model_runner,
            tokenizer=tokenizer,
            unnormalizer=unnormalizer,
            image_pipeline=image_pipeline,
            state_normalizer=state_normalizer,
            image_keys=image_keys,
            state_key=state_key,
        )

        normalization_metadata = dict(_normalization_metadata(plan))
        if injected_unnormalizer:
            normalization_metadata["action"] = "custom/injected"

        return cls(
            model_runner,
            input_pipeline=input_pipeline,
            output_pipeline=output_pipeline,
            image_keys=image_keys,
            prompt_key=prompt_key,
            state_key=state_key,
            action_dim=unnormalizer.width,
            metadata={
                "normalization": normalization_metadata,
                **({"state_dim": plan.state.width} if plan.state is not None else {}),
                **(dict(metadata) if metadata else {}),
            },
        )

    @classmethod
    def from_random(
        cls,
        model_runner: ModelRunnerProtocol,
        *,
        token_count: Optional[int] = None,
        action_dim: Optional[int] = None,
        seed: int = 0,
        image_keys: Optional[Sequence[str]] = None,
        prompt_key: str = _PROMPT_KEY,
        state_key: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        warn: bool = True,
    ) -> "Pi05Policy":
        """Wrap a **checkpoint-free** random-weight model in synthetic processors.

        The full L2 (and, when served, L3) latency of the engine can be measured
        with no data files on disk: the tokenizer is a fixed-length
        :class:`~apxinf.processors.SyntheticTokenizer` and the unnormalizer is the
        identity map (``q01=-1, q99=1, eps=0``). Pair with
        ``apxinf_py.ModelRunner.random(...)`` for a fully checkpoint-free L2/L3.

        The returned actions are **latency-only and numerically meaningless** (the
        weights, tokens, and unnormalization are all synthetic); a warning says so
        unless ``warn=False``. ``token_count`` sets the synthetic prompt length
        (defaults to ``min(10, max_token_len)``); ``action_dim`` trims the output
        width (``None`` keeps the model's full action vector).
        """
        if warn:
            warnings.warn(
                "Pi05Policy.from_random: synthetic tokenizer + identity unnormalizer; "
                "actions are latency-only and numerically meaningless.",
                stacklevel=2,
            )
        max_token_len = int(getattr(model_runner, "max_token_len", 200))
        if token_count is None:
            token_count = min(10, max_token_len)
        tokenizer = SyntheticTokenizer(token_count, max_token_len=max_token_len)

        width = int(action_dim) if action_dim is not None else int(model_runner.action_dim)
        # Identity quantile map: with eps=0, unnormalize is (x + 1) * 1 + (-1) == x.
        unnormalizer = Unnormalizer(q01=[-1.0] * width, q99=[1.0] * width, dims=width, eps=0.0)
        reset_sampling = getattr(model_runner, "reset_sampling", None)
        if callable(reset_sampling):
            reset_sampling(int(seed))

        if image_keys is None:
            # Resolved here rather than left to the two consumers below, so the
            # published metadata and the ImageStack step cannot drift apart.
            image_keys = _default_image_keys(model_runner.num_views)

        input_pipeline, output_pipeline = cls.default_pipelines(
            model_runner,
            tokenizer=tokenizer,
            unnormalizer=unnormalizer,
            image_keys=image_keys,
        )
        return cls(
            model_runner,
            input_pipeline=input_pipeline,
            output_pipeline=output_pipeline,
            image_keys=image_keys,
            prompt_key=prompt_key,
            state_key=state_key,
            action_dim=width,
            metadata={"weights": "synthetic", **(dict(metadata) if metadata else {})},
        )

    # --- composition -------------------------------------------------------

    def with_adapter(
        self,
        *,
        before: Sequence[StepSpec] = (),
        after: Sequence[StepSpec] = (),
        action_dim: Optional[int] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "Pi05Policy":
        """Return a copy running ``before`` ahead of, and ``after`` behind, this chain.

        Implements :class:`~apxinf.policies.base.ComposablePolicy`. This is how a
        robot adapter wires its body-specific steps without importing this class
        or naming any step inside it: ``before`` lands ahead of ``image_stack``
        (so it sees the raw client observation and can rewrite it before anything
        model-specific reads it) and ``after`` lands behind ``unnormalize`` (so it
        sees deployable-domain actions). That nesting is openpi's
        ``data_transforms`` outside ``model_transforms``, and it is the whole of
        what a robot needs from a model.

        ``after`` steps receive the post-input observation alongside the actions
        (see :meth:`infer`), so a delta→absolute step reads the same decoded
        state the ``before`` steps produced.

        ``action_dim`` declares the deployable width the appended steps leave
        behind — pass it whenever ``after`` changes the width, since the derived
        value would otherwise report this policy's pre-adapter width. The model
        handle is **shared**, not reloaded: this is a rewiring, not a second load,
        so only one of the two policies should be ``close()``d.
        """
        return type(self)(
            self.model_runner,
            input_pipeline=self.input_pipeline.prepend(*before),
            output_pipeline=self.output_pipeline.append(*after),
            image_keys=self.image_keys,
            prompt_key=self.prompt_key,
            state_key=self.state_key,
            action_dim=self.action_dim_out if action_dim is None else int(action_dim),
            metadata={**self._extra_metadata, **(dict(metadata) if metadata else {})},
        )

    # --- inference ---------------------------------------------------------

    def _model_inputs(
        self, observation: Mapping[str, Any], noise: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Mapping[str, Any]]:
        """Apply the one canonical Observation-to-model-input preprocessing path."""
        if not isinstance(observation, Mapping):
            raise TypeError(f"observation must be a mapping, got {type(observation)!r}")
        self._require_keys(observation)

        prompt = lookup_key(observation, self.prompt_key)
        if not isinstance(prompt, str):
            raise TypeError(f"{self.prompt_key} must be a string, got {type(prompt)!r}")

        data = self.input_pipeline({OBSERVATION: observation, PROMPT: prompt})
        selected_noise = noise
        if selected_noise is None:
            selected_noise = observation.get(NOISE)
        if selected_noise is None:
            selected_noise = data.get(NOISE)
        if selected_noise is not None:
            selected_noise = np.ascontiguousarray(selected_noise, dtype=np.float32)
            expected_noise = (self.model_runner.action_horizon, self.model_runner.action_dim)
            if selected_noise.shape != expected_noise:
                raise ValueError(
                    f"noise shape {selected_noise.shape}, expected {expected_noise}"
                )
            if not np.isfinite(selected_noise).all():
                raise ValueError("noise must contain only finite values")
        return data[RGB], data[TOKEN_IDS], selected_noise, data

    def prepare_rgb_inputs(self, observation: Mapping[str, Any], *, noise=None) -> dict:
        """Prepare the public RGB call using the normal policy preprocessing path."""
        rgb, token_ids, selected_noise, _ = self._model_inputs(observation, noise)
        return dict(rgb_u8=rgb, layout="nhwc", token_ids=token_ids, noise=selected_noise)

    def calibrate_observation(
        self, observation: Mapping[str, Any], *, noise: np.ndarray
    ) -> Mapping[str, float]:
        """Collect FP8 statistics from one normal business Observation.

        Calibration deliberately requires an explicit latent so a dataset and
        seed policy can be reproduced independently of the model handle's
        mutable inference RNG stream.
        """
        rgb, token_ids, selected_noise, _ = self._model_inputs(observation, noise)
        if selected_noise is None:
            raise ValueError("calibration requires an explicit deterministic noise tensor")
        calibrate = getattr(self.model_runner, "_calibrate_rgb", None)
        if not callable(calibrate):
            raise RuntimeError("the loaded model does not support PI0.5 calibration")
        return calibrate(rgb, "nhwc", token_ids, selected_noise)

    def calibration_plan(self) -> CalibrationPlan:
        """Return the stable sites selected by the native FP8 execution plan."""
        native_plan = getattr(self.model_runner, "_calibration_plan", None)
        if not callable(native_plan):
            raise RuntimeError("the loaded model does not expose an FP8 calibration plan")
        return CalibrationPlan.runtime_validated_sites(
            model_family="pi05",
            sites=native_plan(),
            schema="apxinf.pi05.fp8-calibration.v1",
            seed_algorithm="numpy-pcg64-seed-sequence-v1",
        )

    def collect_calibration(
        self, observation: Mapping[str, Any], context: CalibrationContext
    ) -> Mapping[str, float]:
        """Implement the common runner seam using normal PI0.5 preprocessing."""
        rng = np.random.default_rng(
            np.random.SeedSequence([context.seed, context.sample_index])
        )
        noise = np.ascontiguousarray(
            rng.standard_normal((self.model_runner.action_horizon, self.model_runner.action_dim)),
            dtype=np.float32,
        )
        return self.calibrate_observation(observation, noise=noise)

    def _pad_length(self, real_len: int, max_len: int) -> int:
        """The rung to pad `real_len` tokens to: the smallest one that fits.

        `max_len` is appended so a prompt longer than every declared rung still
        pads to the tokenizer's cap rather than being truncated. A prompt that
        already reaches its rung is returned unchanged, which is what makes the
        caller's `real_len < pad_len` test the only place padding happens.
        """
        rungs = sorted({int(b) for b in self.pad_buckets if 0 < int(b) < max_len})
        rungs.append(max_len)
        for rung in rungs:
            if real_len <= rung:
                return rung
        return max_len

    def infer(
        self,
        observation: Mapping[str, Any],
        *,
        noise: Optional[np.ndarray] = None,
        rtc: Optional[Mapping[str, Any]] = None,
    ) -> dict:
        """Run pre-pipeline -> model_runner -> post-pipeline on one raw observation dict.

        Returns ``actions`` (unnormalized ``float32`` ``[horizon, action_dim]``),
        ``normalized_actions`` (the model's raw output), ``token_ids``, the
        caller-provided ``noise`` (or ``None`` for internal sampling), and a
        ``timing`` dict distinguishing pure-model from end-to-end latency.

        ``noise`` is optional. An explicit keyword wins over ``observation["noise"]``
        and over a custom input-pipeline sampler. If all are absent, the bare model
        generates standard-normal noise directly in its device buffer.
        """
        started = time.perf_counter()
        rgb, token_ids, selected_noise, data = self._model_inputs(observation, noise)

        # model: the policy's own middle step (not a pipeline stage)
        attention_mask = None
        if self.pad_tokens:
            real_len = len(token_ids)
            max_len = int(getattr(self.model_runner, "max_token_len", real_len))
            pad_len = self._pad_length(real_len, max_len)
            if real_len < pad_len:
                padded_ids = np.zeros(pad_len, dtype=np.uint32)
                padded_ids[:real_len] = token_ids
                attention_mask = np.zeros(pad_len, dtype=np.uint8)
                attention_mask[:real_len] = 1
                token_ids = padded_ids
            else:
                attention_mask = np.ones(real_len, dtype=np.uint8)

        model_started = time.perf_counter()
        if rtc is not None:
            prev_remaining = np.ascontiguousarray(rtc["prev_remaining"], dtype=np.float32)
            normalized = np.asarray(
                self.model_runner.infer_rgb_rtc_approx(
                    rgb,
                    "nhwc",
                    token_ids,
                    prev_remaining,
                    int(rtc["delay_steps"]),
                    float(rtc.get("guidance_clip", 1.0)),
                    noise=selected_noise,
                    attention_mask=attention_mask,
                    execution_horizon=int(rtc.get("execution_horizon", 10)),
                ),
                dtype=np.float32,
            )
        elif attention_mask is not None:
            normalized = np.asarray(
                self.model_runner.infer_rgb(
                    rgb, "nhwc", token_ids, selected_noise, attention_mask=attention_mask
                ),
                dtype=np.float32,
            )
        else:
            normalized = np.asarray(
                self.model_runner.infer_rgb(rgb, "nhwc", token_ids, selected_noise),
                dtype=np.float32,
            )
        model_ms = (time.perf_counter() - model_started) * 1000.0
        normalized = self._streaming_cold_start(normalized)

        expected = (self.model_runner.action_horizon, self.model_runner.action_dim)
        if normalized.shape != expected:
            raise ValueError(f"model returned action shape {normalized.shape}, expected {expected}")
        if not np.isfinite(normalized).all():
            raise FloatingPointError("model returned non-finite normalized actions")

        # post: normalized action -> deployable unnormalized action. The
        # post-input-decode observation is threaded in so state-dependent output
        # steps (e.g. a robot adapter's delta->absolute) can read it; the default
        # ``trim`` / ``unnormalize`` steps ignore it. Mirrors openpi, whose output
        # transforms see the same ``state`` its input transforms produced.
        processed_obs = data.get(OBSERVATION, observation)
        out = self.output_pipeline({NORMALIZED: normalized, OBSERVATION: processed_obs})
        actions = out[ACTIONS]
        total_ms = (time.perf_counter() - started) * 1000.0

        return {
            "actions": actions,
            "normalized_actions": normalized,
            "token_ids": token_ids,
            "noise": selected_noise,
            "timing": {"model_ms": model_ms, "total_ms": total_ms},
            "metadata": self.metadata,
        }

    __call__ = infer

    @property
    def action_dim(self) -> int:
        """Width of one deployable action vector (after trim + unnormalize)."""
        return self.action_dim_out

    @property
    def action_horizon(self) -> int:
        """Number of actions in one predicted chunk."""
        return self.model_runner.action_horizon

    def reset(self) -> None:
        """Start a new episode: drop any state the model carries across calls.

        A streaming checkpoint keeps a buffer of half-denoised action chunks
        alive between inferences, so the first chunk of a new episode would
        otherwise be denoised out of the previous episode's leftovers. A model
        that carries nothing across calls has nothing to drop.
        """
        reset = getattr(self.model_runner, "reset_state", None)
        if callable(reset):
            reset()

    def _streaming_cold_start(self, normalized: np.ndarray) -> np.ndarray:
        """Substitute the cold-start chunk while a streaming buffer is filling.

        The engine emits zeros for the first ``slots - 1`` inferences of an
        episode, because no chunk has finished denoising yet. Ask the runtime
        which step just ran rather than counting here, so a plan rebuilt
        underneath the policy cannot leave the two out of step.
        """
        # `stream_state` is a PyO3 property, so this is the value itself — a
        # `(slots, step)` tuple, or None for a model that keeps no such state.
        current = getattr(self.model_runner, "stream_state", None)
        if current is None:
            return normalized
        slots, step = current
        if step >= slots:
            return normalized
        return self._cold_start_normalized(normalized)

    def _cold_start_normalized(self, normalized: np.ndarray) -> np.ndarray:
        """The normalized chunk whose unnormalized form is exactly zero.

        The reference implementation's ``zero_delta`` cold start sends a zero
        delta in the deployable domain. The unnormalizer is affine per
        dimension, so that value is ``-offset / slope`` in normalized space.
        Solving it by probing the real unnormalizer at 0 and 1 keeps this right
        for either normalization mode and for whatever ``eps`` the checkpoint
        declares, without reaching into the step's internals.
        """
        step = self._find_step(self.output_pipeline, "unnormalize")
        unnormalizer = getattr(step, "unnormalizer", None)
        if unnormalizer is None:
            raise ValueError(
                "a streaming checkpoint needs an 'unnormalize' step in its output "
                "pipeline: the cold-start chunk is defined in the deployable domain "
                "and has to be mapped back into the normalized one"
            )
        width = int(unnormalizer.width)
        if width > normalized.shape[-1]:
            raise ValueError(
                f"unnormalizer width {width} exceeds the model's action width "
                f"{normalized.shape[-1]}"
            )
        probe = np.zeros((2, width), dtype=np.float32)
        probe[1] = 1.0
        mapped = np.asarray(unnormalizer(probe), dtype=np.float64)
        offset, slope = mapped[0], mapped[1] - mapped[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            zero_delta = np.where(np.abs(slope) > 1e-12, -offset / slope, 0.0)
        cold = np.zeros_like(normalized)
        cold[:, :width] = zero_delta.astype(normalized.dtype, copy=False)
        return cold

    def close(self) -> None:
        close = getattr(self.model_runner, "close", None)
        if callable(close):
            close()

    # --- helpers -----------------------------------------------------------

    def _require_keys(self, observation: Mapping[str, Any]) -> None:
        """Reject an observation the configured pipeline cannot read.

        Only the *configured* keys are required; any extra key the client sends
        is ignored (openpi behaves the same). Each is resolved through
        :func:`~apxinf.processors.transforms.lookup_key`, so a nested
        ``{"images": {"cam_high": ...}}`` layout satisfies ``"images/cam_high"``.
        The error names the served keys, because a key mismatch is the single
        most common integration failure and the client cannot see our config
        except through ``metadata``.
        """
        required = list(self.image_keys) + [self.prompt_key]
        if self.discrete_state:
            # State is only mandatory when it is actually injected into the prompt.
            required.append(self.state_key)
        missing = [key for key in required if not has_key(observation, key)]
        if missing:
            raise KeyError(
                f"Pi05Policy.infer: missing observation keys: {missing}. "
                f"This policy serves image_keys={list(self.image_keys)}, "
                f"prompt_key={self.prompt_key!r}"
                + (f", state_key={self.state_key!r}" if self.discrete_state else "")
                + f"; the observation has {sorted(observation)}."
            )

    @staticmethod
    def _find_step(pipeline: Pipeline, name: str):
        try:
            return pipeline[name]
        except KeyError:
            return None

    @staticmethod
    def _derive_action_dim(output_pipeline: Pipeline) -> int:
        """Infer the deployable action width from the default post-chain steps.

        The default ``output_pipeline`` names its steps ``trim`` / ``unnormalize``;
        read the width from whichever is present. A custom post-chain that uses
        different names must pass ``action_dim=`` to the constructor.
        """
        trim = Pi05Policy._find_step(output_pipeline, "trim")
        if trim is not None and hasattr(trim, "action_dim"):
            return int(trim.action_dim)
        unnormalize = Pi05Policy._find_step(output_pipeline, "unnormalize")
        unnormalizer = getattr(unnormalize, "unnormalizer", None)
        if unnormalizer is not None and hasattr(unnormalizer, "width"):
            return int(unnormalizer.width)
        raise ValueError(
            "Pi05Policy: cannot infer action_dim from output_pipeline "
            f"{output_pipeline.names}; pass action_dim= explicitly"
        )


@register_policy("pi05-flashvla")
class Pi05FlashVlaPolicy(Pi05Policy):
    """π0.5 with FlashVLA streaming action decoding.

    The model keeps a buffer of ``num_buffer_slots`` staggered, half-denoised
    action chunks and advances all of them in one forward pass, emitting one
    finished chunk per inference instead of running the flow loop ten times.
    Everything else — the pre/post pipelines, the prompt, the normalization —
    is :class:`Pi05Policy`\'s.

    Two things differ from a plain π0.5 checkpoint:

    * ``discrete_state`` defaults to on, because the FlashVLA LIBERO checkpoint
      declares ``state_cond: false`` and feeds proprioception through the
      prompt. An explicit ``discrete_state=`` still wins.
    * The first ``num_buffer_slots - 1`` inferences of an episode return no
      chunk at all. :meth:`Pi05Policy.infer` substitutes a zero delta for
      them, and :meth:`Pi05Policy.reset` has to be called at every episode
      boundary or the buffer carries the previous episode\'s denoising state
      into the next one.
    """

    model_type = "pi05-flashvla"
    pad_tokens = True

    @classmethod
    def from_pretrained(cls, model_dir, **kwargs):
        # `model_name` is what AutoModel routes on, and `AutoPolicy` does not
        # pass it: without this the FlashVLA checkpoint would load as a plain
        # pi05 and run the ten-step loop under a FlashVLA name.
        kwargs.setdefault("model_name", "pi05-flashvla")
        kwargs.setdefault("discrete_state", True)
        return super().from_pretrained(model_dir, **kwargs)


def _default_image_keys(num_views: int) -> Tuple[str, ...]:
    """Name exactly ``num_views`` cameras when the caller names none.

    Returns the model's own :data:`~apxinf.policies.base.VIEW_SLOTS` vocabulary,
    truncated to the loaded view count. A client using different keys receives a
    ``KeyError`` that reports both contracts.

    Beyond the declared slots the names continue as ``view_3_rgb``, ... so the
    ``len(image_keys) == model.num_views`` contract holds for any view count.
    """
    if num_views <= len(VIEW_SLOTS):
        return tuple(VIEW_SLOTS[:num_views])
    extra = [f"view_{index}_rgb" for index in range(len(VIEW_SLOTS), num_views)]
    return tuple(VIEW_SLOTS) + tuple(extra)


def _resolve_tokenizer(model_dir: Path, tokenizer_path) -> Path:
    """Locate the SentencePiece model: explicit path, ``APXINF_TOKENIZER``, then the dir.

    Delegates to :func:`apxinf.checkpoints.resolve_tokenizer` so the "where do I
    get this file" message is written once. No pi05 checkpoint ships a tokenizer
    — openpi downloads it from GCS and LeRobot from a gated HF repo — so the
    error has to name both sources, and apxinf downloads neither.
    """
    return resolve_tokenizer(model_dir, tokenizer_path)
