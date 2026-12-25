"""Negative and positive regression tests for verification gates."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_GATE = REPO_ROOT / "verification/checks/repo_contracts.py"
PYI_GATE = REPO_ROOT / "verification/checks/pyo3_pyi_sync.py"
CUDA_ARCH_GATE = REPO_ROOT / "verification/checks/cuda_new_architecture.py"
FAMILY_BOUNDARY_GATE = REPO_ROOT / "verification/checks/model_family_boundaries.sh"
MODEL_COVERAGE_GATE = REPO_ROOT / "scripts/generate_model_coverage.py"


def _seed_minimal_repo(root: Path) -> None:
    """Create a valid minimal repo layout passing all repository verification gates."""
    model_src = root / "crates/apxinf-model/src"
    for family in ("alpha", "beta"):
        fam_dir = model_src / family
        fam_dir.mkdir(parents=True, exist_ok=True)
        (fam_dir / "mod.rs").write_text("pub fn ok() {}\n", encoding="utf-8")

    api_dir = root / "crates/apxinf-model-api"
    (api_dir / "src").mkdir(parents=True, exist_ok=True)
    (api_dir / "Cargo.toml").write_text(
        '[package]\nname = "apxinf-model-api"\nversion = "0.1.0"\nedition = "2021"\n'
        '[dependencies]\napxinf-core = { path = "../apxinf-core" }\n',
        encoding="utf-8",
    )
    (api_dir / "src/lib.rs").write_text("pub fn contract() {}\n", encoding="utf-8")

    cuda_models = root / "crates/apxinf-models-cuda"
    cuda_models.mkdir(parents=True, exist_ok=True)
    (cuda_models / "Cargo.toml").write_text(
        '[package]\nname = "apxinf-models-cuda"\nversion = "0.1.0"\nedition = "2021"\n'
        '[dependencies]\n'
        'apxinf-model-api = { path = "../apxinf-model-api" }\n'
        'apxinf-cuda-new = { path = "../apxinf-cuda-new", optional = true }\n'
        '[features]\ndefault = []\ncuda = ["dep:apxinf-cuda-new"]\n',
        encoding="utf-8",
    )
    for family in ("alpha", "beta"):
        fam_dir = cuda_models / "src" / family
        fam_dir.mkdir(parents=True, exist_ok=True)
        (fam_dir / "mod.rs").write_text("pub fn ok() {}\n", encoding="utf-8")

    hip_models = root / "crates/apxinf-models-hip"
    (hip_models / "src").mkdir(parents=True, exist_ok=True)
    (hip_models / "Cargo.toml").write_text(
        '[package]\nname = "apxinf-models-hip"\nversion = "0.1.0"\nedition = "2021"\n'
        '[dependencies]\n'
        'apxinf-model-api = { path = "../apxinf-model-api" }\n'
        'apxinf-hip = { path = "../apxinf-hip" }\n',
        encoding="utf-8",
    )
    (hip_models / "src/lib.rs").write_text("pub fn ok() {}\n", encoding="utf-8")

    py_dir = root / "crates/apxinf-py/src"
    py_dir.mkdir(parents=True, exist_ok=True)
    for src_file in sorted((REPO_ROOT / "crates/apxinf-py/src").glob("*.rs")):
        shutil.copy2(src_file, py_dir / src_file.name)
    shutil.copy2(
        REPO_ROOT / "crates/apxinf-py/apxinf_py.pyi",
        root / "crates/apxinf-py/apxinf_py.pyi",
    )


class VerificationContractsTest(unittest.TestCase):
    def test_real_repository_passes_all_gates(self) -> None:
        gates = [
            [sys.executable, str(PYI_GATE)],
            [sys.executable, str(REPO_GATE)],
            [sys.executable, str(CUDA_ARCH_GATE)],
            ["bash", str(FAMILY_BOUNDARY_GATE)],
            [sys.executable, str(MODEL_COVERAGE_GATE), "--check"],
        ]
        for cmd in gates:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"{' '.join(cmd)} failed on real repo:\nstdout={res.stdout}\nstderr={res.stderr}",
            )

    def test_negative_legacy_copy_from_host_is_rejected_everywhere(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/runner.rs").write_text(
                "pub fn upload(buf: &CudaBuffer, bytes: &[u8]) {\n"
                "    buf.copy_from_host(bytes).unwrap();\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "crates/apxinf-model/src/alpha/weights").mkdir(parents=True, exist_ok=True)
            (root / "crates/apxinf-model/src/alpha/weights/bf16.rs").write_text(
                "pub fn load_w(buf: &CudaBuffer, bytes: &[u8]) {\n"
                "    buf.copy_from_host(bytes).unwrap();\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "crates/apxinf-cuda-new/src").mkdir(parents=True, exist_ok=True)
            (root / "crates/apxinf-cuda-new/src/buffer.rs").write_text(
                "impl CudaBuffer {\n"
                "    pub fn copy_from_host(&self, src: &[u8]) -> Result<(), String> { Ok(()) }\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "crates/apxinf-cuda-new/tests").mkdir(parents=True, exist_ok=True)
            (root / "crates/apxinf-cuda-new/tests/smoke.rs").write_text(
                "#[test] fn t() { buf.copy_from_host(&[1]).unwrap(); }\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("alpha/runner.rs", res.stderr)
            self.assertIn("weights/bf16.rs", res.stderr)
            self.assertIn("apxinf-cuda-new/src/buffer.rs", res.stderr)
            self.assertIn("apxinf-cuda-new/tests/smoke.rs", res.stderr)

    def test_negative_pyo3_pyi_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            pyi_path = root / "crates/apxinf-py/apxinf_py.pyi"
            original = pyi_path.read_text(encoding="utf-8")
            mutated = original.replace("class SpeechRunner:", "class RenamedSpeechRunner:")
            pyi_path.write_text(mutated, encoding="utf-8")
            res_cls = subprocess.run(
                [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_cls.returncode, 0)
            self.assertIn("SpeechRunner", res_cls.stderr)

            mutated_param = original.replace("weight_layout_budget_bytes: int | None = ...,\n", "")
            pyi_path.write_text(mutated_param, encoding="utf-8")
            res_param = subprocess.run(
                [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_param.returncode, 0)
            self.assertIn("ActionRunner.load", res_param.stderr)

            for mutated, expected_msg in (
                (
                    original.replace(
                        "def encode(self, text: str) -> list[int]: ...",
                        "def encode(self, text: str, /) -> list[int]: ...",
                    ),
                    "signature drift",
                ),
                (
                    original.replace(
                        "def encode(self, text: str) -> list[int]: ...",
                        "def encode(self, text: str, *extra: object) -> list[int]: ...",
                    ),
                    "signature drift",
                ),
                (
                    original.replace(
                        "def encode(self, text: str) -> list[int]: ...",
                        "def encode(self, text: str, **extra: object) -> list[int]: ...",
                    ),
                    "signature drift",
                ),
                (
                    original.replace(
                        "def encode(self, text: str) -> list[int]: ...",
                        "def encode(self, text: int) -> list[int]: ...",
                    ),
                    "parameter `text` type drift",
                ),
                (
                    original.replace(
                        "def encode(self, text: str) -> list[int]: ...",
                        "def encode(self, text: str) -> str: ...",
                    ),
                    "return type drift",
                ),
            ):
                self.assertNotEqual(mutated, original)
                pyi_path.write_text(mutated, encoding="utf-8")
                res = subprocess.run(
                    [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0, f"expected failure for {expected_msg}")
                self.assertIn("HfTokenizer.encode", res.stderr)
                self.assertIn(expected_msg, res.stderr)

    def test_negative_model_layer_unsafe_and_ffi_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "pub fn bad() {\n"
                "    unsafe { std::ptr::null::<u8>().read(); }\n"
                "    crate::ffi::launch();\n"
                "}\n"
                "#[cfg(not(test))]\n"
                "pub unsafe fn bad_not_test() {}\n"
                "#[cfg(any(test, feature = \"cuda\"))]\n"
                "pub unsafe fn bad_any_cfg() {}\n"
                "#[cfg(not(test))]\n"
                "mod prod_mod { pub unsafe fn bad_in_mod() {} }\n"
                "#[cfg(all(test, feature = \"cuda\"))]\n"
                "mod cuda_tests {\n"
                '    const RAW: &str = r#""}"#;\n'
                "    fn ok_cfg_all_test() { unsafe {} }\n"
                "}\n"
                "use backend::{ffi, Context};\n"
                "use backend::{\n"
                "    Other,\n"
                "    ffi,\n"
                "};\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            for line_no in (2, 3, 6, 8, 10, 16, 19):
                self.assertIn(f"alpha/model.rs:{line_no}", res.stderr)
            self.assertNotIn("alpha/model.rs:14", res.stderr)
            self.assertIn("unsafe", res.stderr)
            self.assertIn("FFI", res.stderr)
            self.assertIn("#[cfg(test)] mod tests", res.stderr)

    def test_cfg_test_module_boundary_and_inline_unsafe_contract(self) -> None:
        # 1. Production violations after raw strings, weak keywords, brace macros, and
        #    `#[cfg(test)] mod tests` (with balanced raw-string/char braces) are all caught.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "#[cfg(test)]\n"
                'const FIXTURE: &str = r#"""#;\n'
                "pub unsafe fn production() {}\n"
                'const END: &str = "";\n'
                "struct Metrics {\n"
                "    #[cfg(test)]\n"
                "    pub union: usize,\n"
                "    live: usize,\n"
                "}\n"
                "pub unsafe fn prod_after_union() {}\n"
                "pub fn f(out: &mut i32) {\n"
                "    #[cfg(test)]\n"
                "    my_macro! {}\n"
                "    *out = unsafe { 42 };\n"
                "}\n"
                "#[cfg(test)]\n"
                "#[allow(dead_code)]\n"
                "mod tests {\n"
                '    const S1: &str = r#""{"#;\n'
                '    const S2: &str = r#""}"#;\n'
                "    const C1: char = '{';\n"
                "    const C2: char = '}';\n"
                "    fn t() { unsafe {} }\n"
                "}\n"
                "pub unsafe fn prod_after_mod() {}\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            for line_no in (3, 10, 14, 25):
                self.assertIn(f"alpha/model.rs:{line_no}", res.stderr)
            self.assertNotIn("alpha/model.rs:23", res.stderr)
            self.assertIn("unsafe", res.stderr)

        # 2. Inline `#[cfg(test)]` `unsafe` outside `mod` blocks is intentionally rejected
        #    with actionable guidance to move it into `#[cfg(test)] mod tests { ... }`.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "#[cfg(test)]\n"
                "fn inline_test() { unsafe {} }\n"
                "pub fn g(x: i32) -> i32 {\n"
                "    #[cfg(test)]\n"
                "    vec![1u8].push(unsafe { 0u8 });\n"
                "    match x {\n"
                "        #[cfg(test)]\n"
                "        pattern! {} => unsafe { 1 },\n"
                "        _ => 0,\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            for line_no in (2, 5, 8):
                self.assertIn(f"alpha/model.rs:{line_no}", res.stderr)
            self.assertIn("#[cfg(test)] mod tests", res.stderr)

    def test_pyo3_pathbuf_input_mapping_accepts_pathlike_and_rejects_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            pyi_path = root / "crates/apxinf-py/apxinf_py.pyi"
            original = pyi_path.read_text(encoding="utf-8")

            for mutated in (
                original,
                original.replace(
                    "    def from_pretrained(\n        model_path: str | os.PathLike[str],",
                    "    def from_pretrained(\n        model_path: os.PathLike[str] | str,",
                ),
                original.replace(
                    "import os\n",
                    "import os\nfrom typing import Union\n",
                    1,
                ).replace(
                    "    def from_pretrained(\n        model_path: str | os.PathLike[str],",
                    "    def from_pretrained(\n        model_path: Union[str, os.PathLike[str]],",
                ),
            ):
                pyi_path.write_text(mutated, encoding="utf-8")
                res = subprocess.run(
                    [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    res.returncode,
                    0,
                    f"expected valid PathBuf stub to pass:\nstdout={res.stdout}\nstderr={res.stderr}",
                )

            for bad_ann in (
                "str",
                "int",
                "str | int",
                "str | os.PathLike[int]",
                "os.PathLike[str]",
            ):
                mutated = original.replace(
                    "    def from_pretrained(\n        model_path: str | os.PathLike[str],",
                    f"    def from_pretrained(\n        model_path: {bad_ann},",
                )
                self.assertNotEqual(mutated, original)
                pyi_path.write_text(mutated, encoding="utf-8")
                res = subprocess.run(
                    [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0, f"expected rejection for {bad_ann}")
                self.assertIn("SpeechRunner.from_pretrained", res.stderr)
                self.assertIn("parameter `model_path` type drift", res.stderr)

            mutated_device = original.replace(
                "    def from_pretrained(\n"
                "        model_path: str | os.PathLike[str],\n"
                "        device: str = ...,",
                "    def from_pretrained(\n"
                "        model_path: str | os.PathLike[str],\n"
                "        device: str | os.PathLike[str] = ...,",
            )
            self.assertNotEqual(mutated_device, original)
            pyi_path.write_text(mutated_device, encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("SpeechRunner.from_pretrained", res.stderr)
            self.assertIn("parameter `device` type drift", res.stderr)

    def test_negative_pyo3_async_and_overload_drift_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            pyi_path = root / "crates/apxinf-py/apxinf_py.pyi"
            original = pyi_path.read_text(encoding="utf-8")

            encode_line = "    def encode(self, text: str) -> list[int]: ..."
            self.assertIn(encode_line, original)

            # 1. Sync -> async mismatch.
            pyi_path.write_text(
                original.replace(
                    encode_line,
                    "    async def encode(self, text: str) -> list[int]: ...",
                ),
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("HfTokenizer.encode", res.stderr)
            self.assertIn("async mismatch", res.stderr)

            # 2. Incompatible @overload variants must fail in BOTH orders.
            bad_variant = (
                "    @overload\n"
                "    def encode(self, text: bytes) -> list[int]: ..."
            )
            good_variant = (
                "    @overload\n"
                "    def encode(self, text: str) -> list[int]: ..."
            )
            for first, second in ((bad_variant, good_variant), (good_variant, bad_variant)):
                pyi_path.write_text(
                    original.replace(encode_line, f"{first}\n{second}"),
                    encoding="utf-8",
                )
                res = subprocess.run(
                    [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("HfTokenizer.encode", res.stderr)
                self.assertIn("parameter `text` type drift", res.stderr)

            # 3. Async mismatch inside @overload pair must fail in BOTH orders.
            async_variant = (
                "    @overload\n"
                "    async def encode(self, text: str) -> list[int]: ..."
            )
            for first, second in ((async_variant, good_variant), (good_variant, async_variant)):
                pyi_path.write_text(
                    original.replace(encode_line, f"{first}\n{second}"),
                    encoding="utf-8",
                )
                res = subprocess.run(
                    [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("HfTokenizer.encode", res.stderr)
                self.assertIn("async mismatch", res.stderr)

            # 4. Duplicate definitions without @overload must fail.
            pyi_path.write_text(
                original.replace(encode_line, f"{encode_line}\n{encode_line}"),
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("HfTokenizer.encode", res.stderr)
            self.assertIn("duplicate declarations", res.stderr)

            # 5. Single @overload without companion must fail.
            pyi_path.write_text(
                original.replace(encode_line, good_variant),
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("HfTokenizer.encode", res.stderr)
            self.assertIn("single @overload", res.stderr)

            # 6. Swapping valid ActionRunner.load @overload order must still pass pyo3_pyi_sync.py.
            marker = "    @overload\n    @staticmethod\n    def load(\n"
            first_idx = original.index(marker)
            second_idx = original.index(marker, first_idx + len(marker))
            end_marker = '    ) -> "ActionRunner": ...\n'
            end_idx = original.index(end_marker, second_idx) + len(end_marker)
            swapped = (
                original[:first_idx]
                + original[second_idx:end_idx]
                + "\n"
                + original[first_idx:second_idx]
                + original[end_idx:]
            )
            pyi_path.write_text(swapped, encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"swapped valid overloads should pass:\nstdout={res.stdout}\nstderr={res.stderr}",
            )

    def test_pyo3_model_runner_load_assets_dict_variance_and_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            pyi_path = root / "crates/apxinf-py/apxinf_py.pyi"
            original = pyi_path.read_text(encoding="utf-8")

            # Negative static-gate checks preserving concrete `dict` and `_PathT` bound.
            for mutated, expected in (
                (
                    original.replace(
                        "assets: dict[str, str | os.PathLike[str]] | None = ...,",
                        "assets: Mapping[str, str | os.PathLike[str]] | None = ...,",
                        1,
                    ),
                    "parameter `assets` type drift",
                ),
                (
                    original.replace(
                        '_PathT = TypeVar("_PathT", bound=str | os.PathLike[str])',
                        '_PathT = TypeVar("_PathT", bound=str)',
                    ),
                    "parameter `assets` type drift",
                ),
                (
                    original.replace(
                        '_PathT = TypeVar("_PathT", bound=str | os.PathLike[str])',
                        '_PathT = TypeVar("_PathT", bound=int)',
                    ),
                    "parameter `assets` type drift",
                ),
                (
                    original.replace(
                        '_PathT = TypeVar("_PathT", bound=str | os.PathLike[str])',
                        '_PathT = TypeVar("_PathT")',
                    ),
                    "parameter `assets` type drift",
                ),
                (
                    original.replace(
                        "assets: dict[str, _PathT] | None = ...,",
                        "assets: dict[str, int] | None = ...,",
                    ),
                    "parameter `assets` type drift",
                ),
            ):
                self.assertNotEqual(mutated, original)
                pyi_path.write_text(mutated, encoding="utf-8")
                res = subprocess.run(
                    [sys.executable, str(PYI_GATE), "--pyi", str(pyi_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0, f"expected rejection for {expected}")
                self.assertIn("ActionRunner.load", res.stderr)
                self.assertIn(expected, res.stderr)

            if importlib.util.find_spec("mypy") is not None:
                mypy_dir = root / "mypy_check"
                mypy_dir.mkdir(parents=True, exist_ok=True)
                cache_dir = root / "mypy_cache"
                (mypy_dir / "apxinf_py.pyi").write_text(original, encoding="utf-8")
                good_py = mypy_dir / "good.py"
                good_py.write_text(
                    "import os\n"
                    "from pathlib import Path\n"
                    "import apxinf_py\n\n"
                    'str_assets: dict[str, str] = {"norm": "/tmp/norm.json"}\n'
                    'path_assets: dict[str, Path] = {"norm": Path("/tmp/norm.json")}\n'
                    'pathlike_assets: dict[str, os.PathLike[str]] = {"norm": Path("/tmp/norm.json")}\n'
                    'mixed_assets: dict[str, str | Path] = {"a": "/tmp/a", "b": Path("/tmp/b")}\n'
                    'mixed_pathlike: dict[str, str | os.PathLike[str]] = {"a": "/tmp/a", "b": Path("/tmp/b")}\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=str_assets)\n'
                    'apxinf_py.ActionRunner.load("pi05", Path("/tmp/m"), assets=path_assets)\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=pathlike_assets)\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=mixed_assets)\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=mixed_pathlike)\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets={"a": "/tmp/a", "b": Path("/tmp/b")})\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=None)\n',
                    encoding="utf-8",
                )
                bad_py = mypy_dir / "bad.py"
                bad_py.write_text(
                    "from collections.abc import Mapping\n"
                    "from types import MappingProxyType\n"
                    "import apxinf_py\n\n"
                    'm: Mapping[str, str] = MappingProxyType({"k": "/tmp/a"})\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=m)\n'
                    'b1: dict[str, int] = {"k": 1}\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=b1)\n'
                    'b2: dict[int, str] = {1: "/tmp/a"}\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=b2)\n'
                    'b3: dict[str, bytes] = {"k": b"/tmp/a"}\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=b3)\n'
                    'b4: dict[str, str | int] = {"k": 1}\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets=b4)\n'
                    'apxinf_py.ActionRunner.load("pi05", "/tmp/m", assets={"k": 1})\n',
                    encoding="utf-8",
                )
                env = dict(os.environ)
                env["MYPYPATH"] = str(mypy_dir)
                res_good = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "mypy",
                        "--strict",
                        "--allow-any-generics",
                        "--no-incremental",
                        "--cache-dir",
                        str(cache_dir),
                        str(good_py),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertEqual(
                    res_good.returncode,
                    0,
                    f"mypy --strict rejected valid assets calls:\n{res_good.stdout}\n{res_good.stderr}",
                )
                res_bad = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "mypy",
                        "--strict",
                        "--allow-any-generics",
                        "--no-incremental",
                        "--cache-dir",
                        str(cache_dir),
                        str(bad_py),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertNotEqual(res_bad.returncode, 0)
                for line_no in (6, 8, 10, 12, 14, 15):
                    self.assertIn(f"bad.py:{line_no}: error:", res_bad.stdout)

    def test_negative_cross_family_import_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "use crate::beta::Helper;\n"
                "pub fn call() -> Helper { Helper }\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("cross-family", res.stderr)


    def test_negative_action_runner_surface_bloat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            rs_path = root / "crates/apxinf-py/src/action.rs"
            pyi_path = root / "crates/apxinf-py/apxinf_py.pyi"
            rs_path.write_text(
                rs_path.read_text(encoding="utf-8").replace(
                    "    fn __repr__(&self) -> String {\n        let [horizon, dim]",
                    "    fn debug_backdoor(&self) -> usize { 0 }\n\n    fn __repr__(&self) -> String {\n        let [horizon, dim]",
                ),
                encoding="utf-8",
            )
            pyi_path.write_text(
                pyi_path.read_text(encoding="utf-8").replace(
                    "    def __repr__(self) -> str: ...\n\nclass _Calibrator:",
                    "    def debug_backdoor(self) -> int: ...\n    def __repr__(self) -> str: ...\n\nclass _Calibrator:",
                ),
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("ActionRunner surface ratchet exceeded", res.stderr)
            self.assertIn("debug_backdoor", res.stderr)

    def test_negative_model_api_backend_dep_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            manifest = root / "crates/apxinf-model-api/Cargo.toml"
            manifest.write_text(
                manifest.read_text(encoding="utf-8")
                + 'gpu = { package = "apxinf-cuda-new", path = "../apxinf-cuda-new" }\n'
                + 'apxinf-cpu = { path = "../apxinf-cpu" }\n',
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("apxinf-model-api forbidden dependency `apxinf-cuda-new`", res.stderr)
            self.assertIn("apxinf-model-api forbidden dependency `apxinf-cpu`", res.stderr)

    def test_negative_backend_model_crate_isolation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            hip_manifest = root / "crates/apxinf-models-hip/Cargo.toml"
            hip_manifest.write_text(
                hip_manifest.read_text(encoding="utf-8")
                + 'apxinf-cuda-new = { path = "../apxinf-cuda-new" }\n'
                + 'apxinf-models-cuda = { path = "../apxinf-models-cuda" }\n'
                + 'apxinf-model = { path = "../apxinf-model" }\n',
                encoding="utf-8",
            )
            cuda_manifest = root / "crates/apxinf-models-cuda/Cargo.toml"
            cuda_manifest.write_text(
                cuda_manifest.read_text(encoding="utf-8").replace(
                    'apxinf-cuda-new = { path = "../apxinf-cuda-new", optional = true }',
                    'apxinf-cuda-new = { path = "../apxinf-cuda-new", optional = true }\n'
                    'apxinf-hip = { path = "../apxinf-hip" }',
                ),
                encoding="utf-8",
            )
            cpu_models = root / "crates/apxinf-models-cpu"
            cpu_models.mkdir(parents=True, exist_ok=True)
            (cpu_models / "Cargo.toml").write_text(
                '[package]\nname = "apxinf-models-cpu"\nversion = "0.1.0"\nedition = "2021"\n'
                '[dependencies]\n'
                'apxinf-cpu = { path = "../apxinf-cpu" }\n'
                'apxinf-cuda-new = { path = "../apxinf-cuda-new", optional = true }\n'
                '[features]\ndefault = ["cuda"]\ncuda = ["dep:apxinf-cuda-new"]\n',
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("apxinf-models-hip forbidden backend dependency `apxinf-cuda-new`", res.stderr)
            self.assertIn("apxinf-models-hip forbidden model-crate dependency `apxinf-models-cuda`", res.stderr)
            self.assertIn("apxinf-models-hip forbidden model-crate dependency `apxinf-model`", res.stderr)
            self.assertIn("apxinf-models-cuda forbidden backend dependency `apxinf-hip`", res.stderr)
            self.assertIn("apxinf-models-cpu `default` features must not enable", res.stderr)

    def test_negative_cross_family_import_in_split_cuda_crate_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-models-cuda/src/alpha/model.rs").write_text(
                "use crate::beta::Helper;\n"
                "pub fn call() -> Helper { Helper }\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("apxinf-models-cuda/src/alpha/model.rs", res.stderr)
            self.assertIn("cross-family", res.stderr)

    def test_negative_model_coverage_readme_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            (models_dir / "demo-cuda.md").write_text(
                "---\nfamily: Demo\ncontract: ActionRuntime\nbackend: CUDA\n"
                "crate: apxinf-models-cuda\nmodule: demo\n---\n\nDemo summary.\n",
                encoding="utf-8",
            )
            gen = subprocess.run(
                [sys.executable, str(MODEL_COVERAGE_GATE), "--models-dir", str(models_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            readme = models_dir / "README.md"
            readme.write_text(readme.read_text(encoding="utf-8") + "\n| Drift | X | Y |\n", encoding="utf-8")
            chk = subprocess.run(
                [
                    sys.executable,
                    str(MODEL_COVERAGE_GATE),
                    "--models-dir",
                    str(models_dir),
                    "--check",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(chk.returncode, 0)
            self.assertIn("out of date", chk.stderr)


if __name__ == "__main__":
    unittest.main()
