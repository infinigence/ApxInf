"""Negative and positive regression tests for verification gates."""

from __future__ import annotations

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


def _seed_minimal_repo(root: Path) -> None:
    """Create a valid minimal repo layout passing all repository verification gates."""
    model_src = root / "crates/apxinf-model/src"
    for family in ("alpha", "beta"):
        fam_dir = model_src / family
        fam_dir.mkdir(parents=True, exist_ok=True)
        (fam_dir / "mod.rs").write_text("pub fn ok() {}\n", encoding="utf-8")

    py_dir = root / "crates/apxinf-py/src"
    py_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "crates/apxinf-py/src/lib.rs", py_dir / "lib.rs")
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
            self.assertIn("ModelRunner.load", res_param.stderr)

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
                "#[cfg(all(test, feature = \"cuda\"))]\n"
                "fn ok_cfg_all_test() { unsafe {} }\n"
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
            self.assertIn("alpha/model.rs:2", res.stderr)
            self.assertIn("alpha/model.rs:3", res.stderr)
            self.assertIn("alpha/model.rs:6", res.stderr)
            self.assertIn("alpha/model.rs:8", res.stderr)
            self.assertNotIn("alpha/model.rs:10", res.stderr)
            self.assertIn("alpha/model.rs:11", res.stderr)
            self.assertIn("alpha/model.rs:14", res.stderr)
            self.assertIn("unsafe", res.stderr)
            self.assertIn("FFI", res.stderr)

    def test_negative_cfg_test_raw_string_and_lexical_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "#[cfg(test)]\n"
                'const FIXTURE: &str = r#"""#;\n'
                "pub unsafe fn production() {}\n"
                'const END: &str = "";\n',
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("alpha/model.rs:3", res.stderr)
            self.assertIn("unsafe", res.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "#[cfg(test)]\n"
                'const A: &[u8] = br#"""#;\n'
                "#[cfg(test)]\n"
                'const B: &str = r"\\";\n'
                "#[cfg(test)]\n"
                "const C: char = '\"';\n"
                "#[cfg(test)]\n"
                "const D: char = '{';\n"
                "#[cfg(test)]\n"
                "const E: u8 = b';';\n"
                "#[cfg(test)]\n"
                "mod tests {\n"
                '    const S1: &str = r#""{"#;\n'
                '    const S2: &str = r#""}"#;\n'
                "    fn t() { unsafe {} }\n"
                "}\n"
                "#[cfg(test)]\n"
                "fn helper() -> [u8; 4] { unsafe { [0; 4] } }\n"
                "#[cfg(test)]\n"
                "use backend::{ffi, Context};\n"
                "struct Plan {\n"
                "    live: usize,\n"
                "    #[cfg(test)]\n"
                "    pub(super) probe_bytes: usize,\n"
                "}\n"
                "impl Plan {\n"
                "    pub unsafe fn prod_in_impl() {}\n"
                "}\n"
                "pub unsafe fn prod_after_all() {}\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("alpha/model.rs:15", res.stderr)
            self.assertNotIn("alpha/model.rs:18", res.stderr)
            self.assertNotIn("alpha/model.rs:20", res.stderr)
            self.assertIn("alpha/model.rs:27", res.stderr)
            self.assertIn("alpha/model.rs:29", res.stderr)
            self.assertIn("unsafe", res.stderr)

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
                "from typing import Union\n"
                + original.replace(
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


if __name__ == "__main__":
    unittest.main()
