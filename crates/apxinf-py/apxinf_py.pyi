"""Type stubs for the ``apxinf_py`` PyO3 extension (L0/L1 bare-model infer)."""

from __future__ import annotations

import os
from typing import TypeVar, overload

import numpy as np
import numpy.typing as npt

__version__: str

_PathT = TypeVar("_PathT", bound=str | os.PathLike[str])

class HfTokenizer:
    """Rust-backed Hugging Face ``tokenizer.json`` runtime."""

    @staticmethod
    def from_file(path: str | os.PathLike[str]) -> "HfTokenizer": ...
    def encode(self, text: str) -> list[int]: ...
    def encode_with_special_tokens(self, text: str, add_special_tokens: bool) -> list[int]: ...
    def decode(self, token_ids: list[int]) -> str: ...
    def add_tokens(self, tokens: list[str]) -> int: ...
    def token_to_id(self, token: str) -> int | None: ...
    @property
    def vocab_size(self) -> int: ...

class SentencePieceTokenizer:
    """Native SentencePiece ``.model`` runtime."""

    @staticmethod
    def from_file(path: str | os.PathLike[str]) -> "SentencePieceTokenizer": ...
    def encode(self, text: str, add_bos: bool = ...) -> list[int]: ...

class _PackedRgbU8:
    """Owned contiguous RGB storage consumed by one inference call."""
    ...

class SpeechRunner:
    """Loaded TTS runtime handle exposing fixed-shape preparation and synthesis."""

    @staticmethod
    def from_pretrained(
        model_path: str | os.PathLike[str],
        device: str = ...,
        precision: str = ...,
        model_name: str = ...,
        autotune: bool = ...,
        tuning_dir: str | os.PathLike[str] | None = ...,
    ) -> "SpeechRunner": ...

    def prepare(
        self,
        phone_count: int,
        bert_token_count: int,
        reference_phone_count: int,
        reference_bert_token_count: int,
        reference_audio_samples: int,
        reference_frames: int,
        reference_spec_frames: int,
        target_frames: int,
        sample_steps: int = ...,
    ) -> None: ...

    def clear_prepared(self) -> None: ...

    def configure_cache(
        self,
        *,
        prompt: bool = ...,
        text: bool = ...,
        max_text_entries: int = ...,
    ) -> None: ...

    def clear_cache(self, *, reset_stats: bool = ...) -> None: ...

    def cache_info(self) -> dict[str, int | bool]: ...

    @property
    def is_prepared(self) -> bool: ...

    def synthesize(
        self,
        phone_ids: npt.NDArray[np.uint32],
        bert_token_ids: npt.NDArray[np.uint32],
        word2ph: npt.NDArray[np.uint32],
        reference_phone_ids: npt.NDArray[np.uint32],
        reference_bert_token_ids: npt.NDArray[np.uint32],
        reference_word2ph: npt.NDArray[np.uint32],
        reference_audio_16k: npt.NDArray[np.float32],
        reference_mel: npt.NDArray[np.float32],
        reference_spec: npt.NDArray[np.float32],
        *,
        seed: int = ...,
        top_k: int = ...,
        top_p: float = ...,
        temperature: float = ...,
        repetition_penalty: float = ...,
        sample_steps: int = ...,
        cfg_rate: float = ...,
        max_seconds: float = ...,
        speed_factor: float = ...,
    ) -> dict[str, object]: ...

    def prepare_qwen3_base(
        self,
        text: str,
        reference_text: str,
        reference_audio_24k: npt.NDArray[np.float32],
        *,
        workspace_bytes: int,
        language: str = ...,
        max_seconds: float = ...,
        repetition_penalty: float = ...,
    ) -> None: ...

    def synthesize_qwen3_base(
        self,
        text: str,
        reference_text: str,
        reference_audio_24k: npt.NDArray[np.float32],
        *,
        language: str = ...,
        max_seconds: float = ...,
        repetition_penalty: float = ...,
    ) -> dict[str, object]: ...

    @property
    def sample_rate(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def model_path(self) -> str: ...
    def __repr__(self) -> str: ...

class ModelRunner:
    """A loaded VLA model handle exposing its bare-model inference contract."""

    @property
    def execution_mode(self) -> str:
        """Current implicit execution mode reported by the runtime."""
        ...

    @property
    def initial_latent_shape(self) -> list[int]:
        """Complete noise geometry declared by the runtime, including batch if required."""
        ...

    @overload
    @staticmethod
    def load(
        model: str,
        path: str | os.PathLike[str],
        device: str = ...,
        precision: str = ...,
        calibration: str | os.PathLike[str] | None = ...,
        tactics: str | os.PathLike[str] | None = ...,
        autotune: bool = ...,
        config_json: str | None = ...,
        action_horizon: int | None = ...,
        num_views: int | None = ...,
        num_flow_steps: int | None = ...,
        flow_start_time: float | None = ...,
        sampling_seed: int = ...,
        assets: dict[str, str | os.PathLike[str]] | None = ...,
        model_variant: str | None = ...,
        weight_layout_budget_bytes: int | None = ...,
        execution: str | None = ...,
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
        ``execution`` selects an implicit plan policy for supported CUDA VLA
        runtimes. Omit it for the model default; unsupported combinations raise
        an error rather than ignoring an explicit request.
        """
        ...

    @overload
    @staticmethod
    def load(
        model: str,
        path: str | os.PathLike[str],
        device: str = ...,
        precision: str = ...,
        calibration: str | os.PathLike[str] | None = ...,
        tactics: str | os.PathLike[str] | None = ...,
        autotune: bool = ...,
        config_json: str | None = ...,
        action_horizon: int | None = ...,
        num_views: int | None = ...,
        num_flow_steps: int | None = ...,
        flow_start_time: float | None = ...,
        sampling_seed: int = ...,
        assets: dict[str, _PathT] | None = ...,
        model_variant: str | None = ...,
        weight_layout_budget_bytes: int | None = ...,
        execution: str | None = ...,
    ) -> "ModelRunner": ...

    @staticmethod
    def random(
        model: str,
        device: str = ...,
        model_variant: str = ...,
        num_views: int = ...,
        image_size: int = ...,
        action_horizon: int = ...,
        action_dim: int = ...,
        num_flow_steps: int = ...,
        flow_start_time: float = ...,
        max_token_len: int = ...,
        calibration: str | None = ...,
        tactics: str | os.PathLike[str] | None = ...,
        autotune: bool = ...,
        seed: int = ...,
        sampling_seed: int = ...,
    ) -> "ModelRunner": ...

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
    ) -> npt.NDArray[np.float32]:
        """L1: RGB inference; supplied noise must match ``initial_latent_shape``."""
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

    def _infer_patches_seeded(
        self,
        patches: npt.NDArray[np.float32],
        token_ids: npt.NDArray[np.uint32],
        seed: int,
        sequence: int = ...,
        draw: int = ...,
    ) -> npt.NDArray[np.float32]: ...

    def infer_rgb_state(
        self,
        rgb_u8: npt.NDArray[np.uint8],
        layout: str,
        token_ids: npt.NDArray[np.uint32],
        state: npt.NDArray[np.float32],
        embodiment_id: int,
        noise: npt.NDArray[np.float32] | None = ...,
    ) -> npt.NDArray[np.float32]: ...

    def infer_rgb_profiled(
        self,
        rgb_u8: npt.NDArray[np.uint8],
        layout: str,
        token_ids: npt.NDArray[np.uint32],
        noise: npt.NDArray[np.float32] | None = ...,
        action_mask: npt.NDArray[np.float32] | None = ...,
        state: npt.NDArray[np.float32] | None = ...,
        image_grid_thw: npt.NDArray[np.uint32] | None = ...,
    ) -> tuple[npt.NDArray[np.float32], dict[str, float]]: ...

    def infer_action_tokens_rgb(
        self,
        rgb_u8: npt.NDArray[np.uint8],
        layout: str,
        token_ids: npt.NDArray[np.uint32],
        stop_token: int | None = ...,
        *,
        max_new_tokens: int | None = ...,
    ) -> npt.NDArray[np.uint32]: ...

    def infer_rgb_seeded(
        self,
        rgb_u8: npt.NDArray[np.uint8],
        layout: str,
        token_ids: npt.NDArray[np.uint32],
        seed: int,
        sequence: int = ...,
        draw: int = ...,
    ) -> npt.NDArray[np.float32]: ...

    def reset_sampling(self, seed: int | None = ...) -> None: ...

    def _calibration_plan(self) -> list[str]: ...

    @property
    def device(self) -> str: ...
    @property
    def model_variant(self) -> str | None: ...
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
    def __repr__(self) -> str: ...

class DecisionRunner:
    """A loaded decision model handle for encoded-prompt or schema requests."""

    @staticmethod
    def load(
        model_path: str | os.PathLike[str],
        device: str = ...,
        autotune: bool = ...,
        tuning_dir: str | os.PathLike[str] | None = ...,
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
    def __repr__(self) -> str: ...

class AsrRunner:
    """A loaded ASR model handle exposing transcription and fixed-shape preparation.

    ``transcribe`` takes no ``prompt_token_ids`` parameter: the binding passes an
    empty slice and families such as Qwen3-ASR and Whisper build their prompt
    internally from ``language`` and ``task``. Language codes are
    family-specific (bare checkpoint codes such as ``"zh"``/``"en"`` for
    Whisper; ``"Chinese"`` for Qwen3-ASR); inspect :attr:`languages`.

    Converted Whisper checkpoints carry weights and ``config.json`` only;
    tokenizer files are loaded by ``apxinf.WhisperPolicy`` (pass
    ``tokenizer_dir=`` when the checkpoint directory has none). ``AsrRunner``
    itself depends on neither ``transformers`` nor ``torch``.
    """

    @staticmethod
    def load(
        model_path: str | os.PathLike[str],
        device: str = ...,
        autotune: bool = ...,
        tuning_dir: str | os.PathLike[str] | None = ...,
    ) -> "AsrRunner": ...

    def prepare(
        self,
        audio_samples: int,
        prompt_tokens: int,
        max_new_tokens: int | None = None,
    ) -> None:
        """Capture fixed-shape CUDA graphs for the exact profile.

        ``audio_samples`` must equal the sample count of every ``transcribe``
        waveform while this plan is active (``1..=480000``). Whisper
        zero-pads each prepared replay into its canonical 480000-sample
        window; Qwen3-ASR pads non-empty input only up to
        ``max(audio_samples, 8000)`` and derives valid frames and prompt
        length from ``audio_samples``. ``prompt_tokens`` must equal the
        internally built prompt length for that audio length (Whisper builds a
        fixed 4-token prefix, so pass ``4``). ``max_new_tokens`` is an
        upper bound (EOS may stop earlier); when ``None``, the family default
        is used (``444`` for Whisper, ``512`` for Qwen3-ASR). Explicit values
        above the family limit (for example ``512`` or ``445`` for Whisper) are
        rejected. Re-preparing replaces the active plan; to transcribe a
        different audio length, call ``prepare`` again or ``clear_prepared()``.
        A plan is reused sequentially on one thread.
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
        max_new_tokens: int | None = None,
    ) -> dict:
        """Run one transcription request.

        ``waveform`` must be a finite 1-D float32 contiguous array. ``language``
        is an explicit family-specific code (Whisper bare codes such as
        ``"zh"``/``"en"``; Qwen3-ASR ``"Chinese"``); auto-detection is not
        supported. ``task`` must be ``"transcribe"`` (both Whisper
        large-v3-turbo and Qwen3-ASR reject ``"translate"``). Direct calls
        reject empty or oversized inputs; with an active prepared plan,
        ``waveform`` must contain exactly the prepared ``audio_samples``
        samples and an explicit ``max_new_tokens`` must not exceed the
        prepared bound. When ``max_new_tokens`` is ``None``, direct calls use
        ``default_max_new_tokens`` and prepared calls use
        ``min(default_max_new_tokens, prepared.max_new_tokens)``. Generation
        may stop early on EOS or the decoder position limit (Whisper: 448
        positions minus the 4-token prefix, i.e. at most 444 generated tokens).
        Returns ``{token_ids, stopped_reason, valid_tokens}`` with
        ``stopped_reason`` in ``{"eos", "max_tokens", "position_cap"}``.
        """

    @property
    def model_type(self) -> str: ...
    @property
    def vocab_size(self) -> int: ...
    @property
    def default_max_new_tokens(self) -> int: ...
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
    def __repr__(self) -> str: ...

# Exported by CUDA builds; shared fixed-profile geometry.
QWEN_DRIVE_FIXED_SCENE_TOKENS: int
