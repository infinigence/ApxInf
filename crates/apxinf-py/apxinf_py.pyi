"""Type stubs for the ``apxinf_py`` PyO3 extension (L0/L1 bare-model infer)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__version__: str

class HfTokenizer:
    """Rust-backed Hugging Face ``tokenizer.json`` runtime."""

    @staticmethod
    def from_file(path: str) -> "HfTokenizer": ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, token_ids: list[int]) -> str: ...
    def add_tokens(self, tokens: list[str]) -> int: ...
    def token_to_id(self, token: str) -> int | None: ...
    @property
    def vocab_size(self) -> int: ...

class SentencePieceTokenizer:
    """Native SentencePiece ``.model`` runtime."""

    @staticmethod
    def from_file(path: str) -> "SentencePieceTokenizer": ...
    def encode(self, text: str, add_bos: bool = ...) -> list[int]: ...

class _PackedRgbU8:
    """Owned contiguous RGB storage consumed by one inference call."""
    ...

class ModelRunner:
    """A loaded VLA model handle exposing its bare-model inference contract."""

    @property
    def initial_latent_shape(self) -> list[int]:
        """Complete noise geometry declared by the runtime, including batch if required."""
        ...

    @staticmethod
    def load(
        model: str,
        path: str,
        device: str = ...,
        precision: str = ...,
        calibration: str | None = ...,
        tactics: str | None = ...,
        autotune: bool = ...,
        config_json: str | None = ...,
        action_horizon: int | None = ...,
        num_views: int | None = ...,
        num_flow_steps: int | None = ...,
        flow_start_time: float | None = ...,
        sampling_seed: int = ...,
        assets: dict[str, str] | None = ...,
        model_variant: str | None = ...,
        weight_layout_budget_bytes: int | None = ...,
    ) -> "ModelRunner":
        """Load a checkpoint through the unified ``AutoModel`` frontend.

        ``device`` is ``cuda:N`` (default) or ``cpu``.
        ``precision`` is ``auto`` (default), ``fp8``, ``bf16``, or ``int8``.
        PI0.5 uses ``model_variant``: CUDA accepts ``auto``, ``bf16``,
        ``fp8_static``, ``int8_dynamic``; CPU accepts ``auto``/``fp32_reference``.
        Leave legacy ``precision`` at ``auto`` for PI0.5.
        ``config_json`` supplies architecture JSON when it is stored outside the
        checkpoint's ``config.json``. ``None`` leaves loading to AutoModel.
        ``action_horizon`` overrides the checkpoint's chunk length (a sequence
        length, not a weight dimension).
        ``num_views`` serves fewer cameras than the checkpoint declares (1..=its
        own count), which is numerically equivalent to openpi padding + masking
        the absent views but skips their patch tokens.
        ``num_flow_steps`` and ``flow_start_time`` are PI0.5 deployment overrides.
        ``sampling_seed`` seeds the implicit device-side noise stream.
        ``weight_layout_budget_bytes`` limits live extra PI0.5 BF16/FP8
        language gate/up weight layouts. ``None`` permits one extra per weight
        for concurrent consumers, released with its last execution/graph;
        retired bases may change layout in place. ``0`` uses canonical layouts.
        Temporary buffers and execution
        workspaces are excluded.
        """
        ...

    def _infer_preprocessed(
        self,
        pixel_values: npt.NDArray[np.float32],
        image_grid_thw: npt.NDArray[np.uint32],
        token_ids: npt.NDArray[np.uint32],
        attention_mask: npt.NDArray[np.uint8],
        state: npt.NDArray[np.float32],
        embodiment_id: int | None,
        noise: npt.NDArray[np.float32],
        *,
        num_steps: int | None = None,
        max_new_tokens: int | None = None,
        min_new_tokens: int = 0,
        terminator_ids: list[int] | None = None,
        closing_ids: list[int] | None = None,
    ) -> npt.NDArray[np.float32]:
        """Private L0 path for processor-produced typed VLA inputs."""
        ...

    @staticmethod
    def _pack_rgb_u8_frames(frames: list[npt.NDArray[np.uint8]]) -> _PackedRgbU8: ...

    def _infer_resized_rgb(
        self,
        rgb_u8: npt.NDArray[np.uint8],
        image_grid_thw: npt.NDArray[np.uint32],
        token_ids: npt.NDArray[np.uint32],
        attention_mask: npt.NDArray[np.uint8],
        state: npt.NDArray[np.float32],
        embodiment_id: int | None,
        noise: npt.NDArray[np.float32],
        *,
        num_steps: int | None = None,
        max_new_tokens: int | None = None,
        min_new_tokens: int = 0,
        terminator_ids: list[int] | None = None,
        closing_ids: list[int] | None = None,
        raw_resize_frames: npt.NDArray[np.uint32] | None = None,
    ) -> npt.NDArray[np.float32]: ...

    def _infer_resized_rgb_packed(
        self,
        packed: _PackedRgbU8,
        image_grid_thw: npt.NDArray[np.uint32],
        token_ids: npt.NDArray[np.uint32],
        attention_mask: npt.NDArray[np.uint8],
        state: npt.NDArray[np.float32],
        embodiment_id: int | None,
        noise: npt.NDArray[np.float32],
        *,
        num_steps: int | None = None,
        max_new_tokens: int | None = None,
        min_new_tokens: int = 0,
        terminator_ids: list[int] | None = None,
        closing_ids: list[int] | None = None,
        raw_resize_frames: npt.NDArray[np.uint32] | None = None,
    ) -> npt.NDArray[np.float32]: ...

    def _calibrate_preprocessed(
        self,
        pixel_values: npt.NDArray[np.float32],
        image_grid_thw: npt.NDArray[np.uint32],
        token_ids: npt.NDArray[np.uint32],
        attention_mask: npt.NDArray[np.uint8],
        state: npt.NDArray[np.float32],
        embodiment_id: int,
        noise: npt.NDArray[np.float32],
    ) -> dict[str, float]:
        """Private activation probe used by the common calibration runner."""
        ...

    def _infer_patches(
        self,
        patches: npt.NDArray[np.float32],
        token_ids: npt.NDArray[np.uint32],
        noise: npt.NDArray[np.float32] | None = ...,
        action_mask: npt.NDArray[np.float32] | None = ...,
    ) -> npt.NDArray[np.float32]:
        """Private L0 path used by model-specific policies and parity tests."""
        ...

    def infer_rgb(
        self,
        rgb_u8: npt.NDArray[np.uint8],
        layout: str,
        token_ids: npt.NDArray[np.uint32],
        noise: npt.NDArray[np.float32] | None = ...,
        action_mask: npt.NDArray[np.float32] | None = ...,
        state: npt.NDArray[np.float32] | None = ...,
        image_grid_thw: npt.NDArray[np.uint32] | None = ...,
        attention_mask: npt.NDArray[np.uint8] | None = ...,
    ) -> npt.NDArray[np.float32]:
        """L1: RGB inference; supplied noise must match ``initial_latent_shape``."""
        ...

    def infer_rgb_rtc_approx(
        self,
        rgb_u8: npt.NDArray[np.uint8],
        layout: str,
        token_ids: npt.NDArray[np.uint32],
        prev_remaining: npt.NDArray[np.float32],
        delay_steps: int,
        guidance_clip: float = ...,
        noise: npt.NDArray[np.float32] | None = ...,
        action_mask: npt.NDArray[np.float32] | None = ...,
        state: npt.NDArray[np.float32] | None = ...,
        image_grid_thw: npt.NDArray[np.uint32] | None = ...,
        attention_mask: npt.NDArray[np.uint8] | None = ...,
        execution_horizon: int | None = ...,
    ) -> npt.NDArray[np.float32]:
        """L1: ``infer_rgb`` with RLinf-style approximate RTC guidance."""
        ...

    def _calibrate_rgb(
        self,
        rgb_u8: npt.NDArray[np.uint8],
        layout: str,
        token_ids: npt.NDArray[np.uint32],
        noise: npt.NDArray[np.float32],
    ) -> dict[str, float]: ...

    def _calibrate_tokens_rgb(
        self,
        rgb_u8: npt.NDArray[np.uint8],
        layout: str,
        token_ids: npt.NDArray[np.uint32],
        stop_token: int | None = ...,
    ) -> dict[str, float]: ...

    def _calibration_plan(self) -> list[str]: ...

    @property
    def device(self) -> str: ...
    @property
    def action_dim(self) -> int: ...
    @property
    def action_horizon(self) -> int: ...
    @property
    def num_views(self) -> int: ...
    @property
    def image_size(self) -> int: ...
    @property
    def patch_size(self) -> int: ...
    @property
    def patches_per_view(self) -> int: ...
    @property
    def max_token_len(self) -> int: ...
    @property
    def accepts_rgb_u8(self) -> bool: ...

class DecisionRunner:
    """A loaded decision model handle for encoded-prompt or schema requests."""

    @staticmethod
    def load(
        model_path: str,
        device: str = ...,
        autotune: bool = ...,
        tuning_dir: str | None = ...,
    ) -> "DecisionRunner":
        """Load a decision model checkpoint.

        ``model_path`` is the checkpoint directory detected by AutoModel.
        ``device`` defaults to ``cuda:0``. D3 requires CUDA; Clef requires
        ``metal:N`` and a build with the ``mlx`` feature.
        ``autotune`` — tune missing GEMM recipes from the first request.
        ``tuning_dir`` — directory to persist tuning recipes.
        """
        ...

    def decide(
        self,
        token_ids: npt.NDArray[np.uint32],
        candidate_count: int,
    ) -> dict:
        """Run a text decision and return scored codes. Encoded-prompt models
        (D3) only; a schema model (Clef) raises RuntimeError.

        Returns:
            dict with ``selected_index`` (int) and ``scores``
            (list of ``{"code": str, "token_id": int, "probability": float}``).
        """
        ...

    def decide_schema(self, request_json: str) -> dict:
        """Run a schema decision on the same loaded model.

        ``request_json`` contains ``{"state": ..., "questions": {id: question}}``.
        Each question has ``type`` and optional ``instructions`` and ``criteria``.
        Question IDs must be unique. The model family defines question semantics.

        Returns ``{"answers": [...]}`` in request order. Each answer has
        ``question_id``, ``selected_index`` and ``scores`` in option order.
        Each score has ``code``, ``token_id`` (int or None), and ``probability``.
        Probabilities remain grouped by question without renormalization.
        Invalid JSON or schema raises ValueError. A model that takes encoded
        prompts (D3) and other runtime errors raise RuntimeError.
        """
        ...

    @property
    def codes(self) -> list[str]:
        """Available code names in the package code table. Encoded-prompt
        models only; a schema model raises RuntimeError."""
        ...
    @property
    def num_codes(self) -> int:
        """Total number of codes."""
        ...
    @property
    def device(self) -> str: ...
    @property
    def model_path(self) -> str: ...

class AsrRunner:
    """A loaded ASR model handle exposing transcription and fixed-shape preparation.

    ``transcribe`` takes no ``prompt_token_ids`` parameter: the binding passes an
    empty slice and families such as Qwen3-ASR build their prompt internally.
    """

    @staticmethod
    def load(
        model_path: str,
        device: str = ...,
        autotune: bool = ...,
        tuning_dir: str | None = ...,
    ) -> "AsrRunner": ...

    def prepare(
        self,
        audio_samples: int,
        prompt_tokens: int,
        max_new_tokens: int = ...,
    ) -> None:
        """Capture fixed-shape CUDA graphs for the exact profile.

        ``audio_samples`` must equal the sample count of every ``transcribe``
        waveform while this plan is active; ``prompt_tokens`` must equal the
        internally built prompt length for that audio length. ``max_new_tokens``
        is an upper bound (EOS may stop earlier). Re-preparing replaces the
        active plan; to transcribe a different audio length, call ``prepare``
        again or ``clear_prepared()``.
        """

    def clear_prepared(self) -> None:
        """Drop any active prepared plan and revert ``transcribe`` to direct (non-prepared) mode."""

    @property
    def is_prepared(self) -> bool: ...

    def transcribe(
        self,
        waveform: npt.NDArray[np.float32],
        language: str,
        task: str = ...,
        max_new_tokens: int = ...,
    ) -> dict:
        """Run one transcription request.

        With an active prepared plan, ``waveform`` must contain exactly the
        prepared ``audio_samples`` samples and ``max_new_tokens`` must not
        exceed the prepared bound. ``max_new_tokens`` is an upper bound:
        generation may stop early on EOS or the decoder position limit.
        Returns ``{token_ids, stopped_reason, valid_tokens}``.
        """

    @property
    def sample_rate(self) -> int: ...
    @property
    def max_audio_samples(self) -> int: ...
    @property
    def max_decoder_positions(self) -> int: ...
    @property
    def languages(self) -> list[str]: ...
    @property
    def device(self) -> str: ...
    @property
    def model_path(self) -> str: ...

# Exported by CUDA builds; shared fixed-profile geometry.
QWEN_DRIVE_FIXED_SCENE_TOKENS: int
