"""Model-agnostic L1-CPU public entry contract tests for Python policies."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import apxinf.policies as policies_pkg
from apxinf.policies import AutoPolicy, available_policies, get_policy


REPO_ROOT = Path(__file__).resolve().parents[3]
PYI_PATH = REPO_ROOT / "crates/apxinf-py/apxinf_py.pyi"


def _action_runner_load_stub_from_pyi() -> types.ModuleType:
    """Build an `apxinf_py` stub whose `ActionRunner.load` matches `apxinf_py.pyi`."""
    tree = ast.parse(PYI_PATH.read_text(encoding="utf-8"))
    load_node = None
    for cls_node in tree.body:
        if isinstance(cls_node, ast.ClassDef) and cls_node.name == "ActionRunner":
            for item in cls_node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "load":
                    load_node = item
                    break
    assert load_node is not None, "ActionRunner.load must exist in apxinf_py.pyi"

    pos_args = [a.arg for a in load_node.args.posonlyargs + load_node.args.args]
    num_req = len(pos_args) - len(load_node.args.defaults)
    params_src = []
    for idx, name in enumerate(pos_args):
        params_src.append(name if idx < num_req else f"{name}=None")
    if load_node.args.kwonlyargs:
        params_src.append("*")
        for arg, default in zip(load_node.args.kwonlyargs, load_node.args.kw_defaults):
            params_src.append(arg.arg if default is None else f"{arg.arg}=None")

    ns: dict[str, object] = {}
    exec(
        f"def _stub_load({', '.join(params_src)}):\n"
        f"    raise RuntimeError('stub reached ActionRunner.load after arg validation')\n",
        ns,
    )

    class _StubActionRunner:
        load = staticmethod(ns["_stub_load"])

    mod = types.ModuleType("apxinf_py")
    mod.ActionRunner = _StubActionRunner
    return mod


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_cosmos3_edge_dir(root: Path) -> None:
    from apxinf.policies.impls.cosmos3_edge import _FIXED_CONFIG

    (root / "config.json").write_text(json.dumps(_FIXED_CONFIG))
    (root / "prompts.json").write_text(json.dumps({"prompts": ["pick up the cube"]}))
    for name in ("model.safetensors", "vae_encoder.safetensors", "text.safetensors"):
        (root / name).write_bytes(b"stub")
    hashes = {
        name: _sha256_file(root / name)
        for name in ("model.safetensors", "vae_encoder.safetensors", "text.safetensors", "prompts.json")
    }
    (root / "conversion.json").write_text(json.dumps({"output_sha256": hashes}))


def _write_cosmos_policy_dir(root: Path) -> None:
    (root / "config.json").write_text(
        json.dumps({"model_type": "cosmos-policy", "profile": "libero-2b-direct-v1", "num_tasks": 1})
    )
    (root / "tasks.json").write_text(json.dumps({"tasks": ["pick up the cube"]}))
    (root / "text.safetensors").write_bytes(b"stub")
    (root / "libero_dataset_statistics.json").write_text(
        json.dumps(
            {
                "proprio_min": [0.0] * 9,
                "proprio_max": [1.0] * 9,
                "actions_min": [0.0] * 7,
                "actions_max": [1.0] * 7,
            }
        )
    )
    hashes = {name: _sha256_file(root / name) for name in ("tasks.json", "text.safetensors")}
    (root / "conversion.json").write_text(json.dumps({"output_sha256": hashes}))


class PublicEntryContractsTest(unittest.TestCase):
    def test_registered_policies_are_exported_and_resolvable(self) -> None:
        registered = available_policies()
        self.assertTrue(registered, "available_policies() must not be empty")
        exported = set(policies_pkg.__all__)
        for model_type in registered:
            cls = get_policy(model_type)
            self.assertTrue(
                hasattr(cls, "from_pretrained") and callable(cls.from_pretrained),
                f"{model_type} -> {cls.__name__} missing callable from_pretrained",
            )
            self.assertTrue(
                hasattr(cls, "infer") and callable(cls.infer),
                f"{model_type} -> {cls.__name__} missing callable infer",
            )
            self.assertIn(
                cls.__name__,
                exported,
                f"{cls.__name__} (model_type={model_type!r}) missing from apxinf.policies.__all__",
            )
            self.assertIs(getattr(policies_pkg, cls.__name__), cls)

    def test_from_pretrained_contract_signatures(self) -> None:
        seen: set[type] = set()
        for model_type in available_policies():
            cls = get_policy(model_type)
            if cls in seen:
                continue
            seen.add(cls)
            sig = inspect.signature(cls.from_pretrained)
            params = list(sig.parameters.values())
            self.assertGreaterEqual(
                len(params),
                1,
                f"{cls.__name__}.from_pretrained must accept model_dir",
            )
            self.assertEqual(
                params[0].name,
                "model_dir",
                f"{cls.__name__}.from_pretrained first param should be `model_dir`, got {params[0].name}",
            )
            has_device = "device" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params
            )
            self.assertTrue(
                has_device,
                f"{cls.__name__}.from_pretrained must accept `device`",
            )

    def test_unknown_kwarg_not_silently_ignored(self) -> None:
        required_kwargs_by_cls = {
            "CosmosPolicy": {"state_key": "state"},
        }
        forwarding_builders = {
            "Cosmos3EdgePolicy": _write_cosmos3_edge_dir,
            "CosmosPolicy": _write_cosmos_policy_dir,
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub_apxinf_py = _action_runner_load_stub_from_pyi()
            seen: set[type] = set()
            for model_type in available_policies():
                cls = get_policy(model_type)
                if cls in seen:
                    continue
                seen.add(cls)
                extra_req = required_kwargs_by_cls.get(cls.__name__, {})

                if cls.__name__ in forwarding_builders:
                    model_dir = root / cls.__name__
                    model_dir.mkdir(parents=True, exist_ok=True)
                    forwarding_builders[cls.__name__](model_dir)
                    prev = sys.modules.get("apxinf_py")
                    sys.modules["apxinf_py"] = stub_apxinf_py
                    try:
                        with self.assertRaises(
                            TypeError,
                            msg=f"{cls.__name__} silently accepted unknown kwarg via ActionRunner.load",
                        ):
                            cls.from_pretrained(
                                model_dir,
                                **extra_req,
                                _unknown_contract_option=True,
                            )
                    finally:
                        if prev is None:
                            sys.modules.pop("apxinf_py", None)
                        else:
                            sys.modules["apxinf_py"] = prev
                    with self.assertRaises(
                        ValueError,
                        msg=f"{cls.__name__} silently accepted load_options with injected model_runner",
                    ):
                        cls.from_pretrained(
                            model_dir,
                            **extra_req,
                            model_runner=object(),
                            _unknown_contract_option=True,
                        )
                else:
                    with self.assertRaises(
                        TypeError,
                        msg=f"{cls.__name__}.from_pretrained silently accepted unknown kwarg",
                    ):
                        cls.from_pretrained(
                            root,
                            **extra_req,
                            _unknown_contract_option=True,
                        )

    def test_action_runner_surface_is_narrow_four_members(self) -> None:
        tree = ast.parse(PYI_PATH.read_text(encoding="utf-8"))
        classes = {
            node.name: {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for node in tree.body
            if isinstance(node, ast.ClassDef)
        }
        self.assertIn("ActionRunner", classes)
        self.assertNotIn("ModelRunner", classes)
        self.assertEqual(
            classes["ActionRunner"],
            {"load", "contract", "prepare", "infer", "__repr__"},
        )
        self.assertIn("ActionContract", classes)
        self.assertIn("_Calibrator", classes)
        self.assertIn("_ActionDiagnostics", classes)

    def test_auto_policy_rejects_unknown_model_type_and_forwards_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(KeyError):
                AutoPolicy.from_pretrained(tmp, model_type="definitely_nonexistent_model_xyz")
            with self.assertRaises(FileNotFoundError):
                AutoPolicy.from_pretrained(tmp)
            with self.assertRaises(TypeError):
                AutoPolicy.from_pretrained(
                    tmp,
                    model_type="pi05",
                    _unknown_contract_option=True,
                )


if __name__ == "__main__":
    unittest.main()
