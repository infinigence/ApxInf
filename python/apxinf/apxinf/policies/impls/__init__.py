"""Concrete per-model L2 policies - the volatile part of the policy layer.

One module per model family (:mod:`~apxinf.policies.impls.pi05`,
:mod:`~apxinf.policies.impls.pi0fast`, :mod:`~apxinf.policies.impls.qwen_drive`,
:mod:`~apxinf.policies.impls.smolvla`,
:mod:`~apxinf.policies.impls.walloss`, and future ``groot``, ...). The stable
machinery — contracts, registry, dispatch — lives one level up in
:mod:`apxinf.policies`; only this package grows as models are added.

Importing this package imports every model module for its side effect: each
registers its class under a ``model_type`` via
:func:`~apxinf.policies.registry.register_policy`, so
:class:`~apxinf.policies.auto.AutoPolicy` can dispatch. **To add a new model:**
create ``apxinf/policies/impls/<name>.py`` following ``pi05.py`` (decorate the
class with ``@register_policy("<name>")``), then add its import + re-export here.

Nothing here imports ``apxinf_py``; policy classes load the CUDA binding lazily
inside ``from_pretrained``, so importing the package stays offline-friendly.
"""

from __future__ import annotations

from .cosmos_policy import CosmosPolicy
from .cosmos3_edge import Cosmos3EdgePolicy
from .gpt_sovits import GptSovitsPolicy
from .gr00t import Gr00tPolicy
from .ultrafast_cuda_gr00t import UltraFastGr00tPolicy
from .molmoact2 import MolmoAct2Policy
from .pi05 import Pi05Policy
from .pi0fast import Pi0FastPolicy
from .qwen3_asr import Qwen3AsrPolicy
from .qwen3_tts import Qwen3TtsBasePolicy
from .qwen_drive import QwenDrivePolicy
from .smolvla import SmolVlaPolicy
from .walloss import WallossPolicy
from .xvla import XvlaPolicy

__all__ = [
    "CosmosPolicy",
    "Cosmos3EdgePolicy",
    "GptSovitsPolicy",
    "MolmoAct2Policy",
    "Pi05Policy",
    "Pi0FastPolicy",
    "Gr00tPolicy",
    "UltraFastGr00tPolicy",
    "Qwen3AsrPolicy",
    "Qwen3TtsBasePolicy",
    "QwenDrivePolicy",
    "SmolVlaPolicy",
    "WallossPolicy",
    "XvlaPolicy",
]
