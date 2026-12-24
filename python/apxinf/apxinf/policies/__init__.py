"""The L2 policy layer: contracts, registry, dispatch, and model policies.

This package owns everything policy-related, mirroring how :mod:`apxinf.processors`
owns its own steps and :class:`~apxinf.processors.base.ProcessorStep`. It is split
into a **stable** outer layer and a **volatile** inner one:

* :mod:`~apxinf.policies.base` — the :class:`Policy` / :class:`ModelRunnerProtocol` contracts,
  plus :class:`ComposablePolicy` (the opt-in seam an outer adaptation layer wraps),
  :data:`VIEW_SLOTS` (the camera slot names the weights consume, in order), and the
  ``CANONICAL_*`` keys a policy falls back to when the caller names none.
* :mod:`~apxinf.policies.registry` — the ``model_type -> policy class`` registry.
* :mod:`~apxinf.policies.auto` — :class:`AutoPolicy`, dispatch by ``config.json`` type.
* :mod:`~apxinf.policies.impls` — the concrete per-model policies (``pi05``, ...),
  the only part that grows as models are added.

Importing this package imports :mod:`~apxinf.policies.impls`, whose modules
register themselves under a ``model_type`` via :func:`register_policy` so
:class:`AutoPolicy` can dispatch. **To add a new model:** create
``apxinf/policies/impls/<name>.py`` following ``pi05.py`` (decorate the class with
``@register_policy("<name>")``), then re-export it from
:mod:`apxinf.policies.impls`.

None of this imports ``apxinf_py`` - policy classes load the CUDA binding lazily,
inside ``from_pretrained`` - so importing the package stays offline-friendly.
"""

from __future__ import annotations

from .auto import AutoPolicy
from .base import (
    CANONICAL_IMAGE_KEYS,
    CANONICAL_PROMPT_KEY,
    CANONICAL_STATE_KEY,
    VIEW_SLOTS,
    ActionContractProtocol,
    ActionRunnerProtocol,
    ModelRunnerProtocol,
    StateConditionedModelRunnerProtocol,
    ComposablePolicy,
    Policy,
)
from .registry import available_policies, get_policy, register_policy

# Concrete model policies (importing registers them under their model_type).
from .impls import (
    CosmosPolicy,
    Cosmos3EdgePolicy,
    MolmoAct2Policy,
    Pi05Policy,
    Pi0FastPolicy,
    GptSovitsPolicy,
    Gr00tPolicy,
    Qwen3AsrPolicy,
    Qwen3TtsBasePolicy,
    QwenDrivePolicy,
    SmolVlaPolicy,
    WallossPolicy,
    XvlaPolicy,
)

__all__ = [
    "CosmosPolicy",
    "Cosmos3EdgePolicy",
    "Policy",
    "ActionRunnerProtocol",
    "ActionContractProtocol",
    "ModelRunnerProtocol",
    "StateConditionedModelRunnerProtocol",
    "ComposablePolicy",
    "VIEW_SLOTS",
    "CANONICAL_IMAGE_KEYS",
    "CANONICAL_STATE_KEY",
    "CANONICAL_PROMPT_KEY",
    "AutoPolicy",
    "register_policy",
    "get_policy",
    "available_policies",
    "GptSovitsPolicy",
    "Pi05Policy",
    "MolmoAct2Policy",
    "Pi0FastPolicy",
    "Gr00tPolicy",
    "Qwen3AsrPolicy",
    "Qwen3TtsBasePolicy",
    "QwenDrivePolicy",
    "SmolVlaPolicy",
    "WallossPolicy",
    "XvlaPolicy",
]
