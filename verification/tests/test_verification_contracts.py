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

    def test_negative_cfg_test_weak_keywords_and_chained_macros(self) -> None:
        # Subcase A: weak keywords as struct field names must not swallow following production code.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "struct Metrics {\n"
                "    #[cfg(test)]\n"
                "    pub union: usize,\n"
                "    #[cfg(test)]\n"
                "    pub default: usize,\n"
                "    #[cfg(test)]\n"
                "    pub macro_rules: usize,\n"
                "    live: usize,\n"
                "}\n"
                "pub unsafe fn prod_after_weak_keyword_fields() {}\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("alpha/model.rs:10", res.stderr)
            self.assertIn("unsafe", res.stderr)

        # Subcase B: real `#[cfg(test)] union ...` item is still skipped without hiding production fn.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "#[cfg(test)]\n"
                "union TestUnion { a: u32, b: f32 }\n"
                "pub unsafe fn prod_after_test_union() {}\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("alpha/model.rs:2", res.stderr)
            self.assertIn("alpha/model.rs:3", res.stderr)
            self.assertIn("unsafe", res.stderr)

        # Subcase C: chained macro calls under #[cfg(test)] must not trigger false positives.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "pub fn ok() {\n"
                "    #[cfg(test)]\n"
                "    vec![1u8].push(unsafe { 0u8 });\n"
                "    #[cfg(test)]\n"
                '    format!("a").push_str(unsafe { "b" });\n'
                "    #[cfg(test)]\n"
                "    my_macro! { 1 }.consume(unsafe { 2 });\n"
                "}\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"unexpected false positive on chained #[cfg(test)] macro:\n{res.stderr}",
            )

        # Subcase D: production statement immediately after a chained #[cfg(test)] macro is still caught.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "pub fn mixed() {\n"
                "    #[cfg(test)]\n"
                "    vec![1u8].push(unsafe { 0u8 });\n"
                "    unsafe { let _ = 1; }\n"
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
            self.assertNotIn("alpha/model.rs:3", res.stderr)
            self.assertIn("alpha/model.rs:4", res.stderr)
            self.assertIn("unsafe", res.stderr)

    def test_negative_cfg_test_brace_macro_followed_by_deref_and_prefix_statements(self) -> None:
        # 1. Exact P2 reproducer: deref assignment after `#[cfg(test)] my_macro! {}`.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "pub fn prod_after_brace_macro(out: &mut i32) {\n"
                "    #[cfg(test)]\n"
                "    my_macro! {}\n"
                "    *out = unsafe { 42 };\n"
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
            self.assertIn("alpha/model.rs:4", res.stderr)
            self.assertIn("unsafe", res.stderr)

        # 2. Other valid Rust statement starters after `}` must not be swallowed.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "pub fn prefix_statements(cond: bool, out: &mut i32) {\n"
                "    #[cfg(test)]\n"
                "    if cond {}\n"
                "    *out = unsafe { 1 };\n"
                "    #[cfg(test)]\n"
                "    my_macro! {}\n"
                "    (unsafe { 2 }, 0);\n"
                "    #[cfg(test)]\n"
                "    my_macro! {}\n"
                "    [unsafe { 3 }];\n"
                "    #[cfg(test)]\n"
                "    my_macro! {}\n"
                "    &unsafe { 4 };\n"
                "    #[cfg(test)]\n"
                "    my_macro! {}\n"
                "    -unsafe { 5 };\n"
                "    #[cfg(test)]\n"
                "    my_macro! {}\n"
                "    || { unsafe {} };\n"
                "    #[cfg(test)]\n"
                "    my_macro! {}\n"
                "    |x: i32| { unsafe { x } };\n"
                "    #[cfg(test)]\n"
                "    my_macro! {}\n"
                "    ..unsafe { 6 };\n"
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
            for line_no in (4, 7, 10, 13, 16, 19, 22, 25):
                self.assertIn(f"alpha/model.rs:{line_no}", res.stderr)
            self.assertIn("unsafe", res.stderr)

        # 3. True postfix chains (`.` and `?`) under `#[cfg(test)]` still pass cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "pub fn ok_postfix_chains() {\n"
                "    #[cfg(test)]\n"
                "    my_macro! { 1 }.consume(unsafe { 2 });\n"
                "    #[cfg(test)]\n"
                "    my_macro! { Some(1) }?.consume(unsafe { 2 });\n"
                "    #[cfg(test)]\n"
                "    if true { 1 } else { 2 }.consume(unsafe { 3 });\n"
                "}\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(REPO_GATE), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"unexpected false positive on #[cfg(test)] postfix chain:\n{res.stderr}",
            )

    def test_cfg_test_match_arm_macro_patterns_and_boundaries(self) -> None:
        # 1. Positive: #[cfg(test)] match arms with brace-macro patterns pass cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "pub fn ok_match_arms(x: i32, cond: bool) -> i32 {\n"
                "    match x {\n"
                "        #[cfg(test)]\n"
                "        pattern! {} => unsafe { 1 },\n"
                "        #[cfg(test)]\n"
                "        pattern! {} | 3 => unsafe { 2 },\n"
                "        #[cfg(test)]\n"
                "        pattern! {} if cond => { unsafe { 3 } }\n"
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
            self.assertEqual(
                res.returncode,
                0,
                f"unexpected false positive on #[cfg(test)] match arms:\n{res.stderr}",
            )

        # 2. Negative: removing #[cfg(test)] reports both unsafe match arms.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "pub fn bad_match_arms(x: i32) -> i32 {\n"
                "    match x {\n"
                "        pattern! {} => unsafe { 1 },\n"
                "        pattern! {} | 3 => unsafe { 2 },\n"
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
            self.assertIn("alpha/model.rs:3", res.stderr)
            self.assertIn("alpha/model.rs:4", res.stderr)
            self.assertIn("unsafe", res.stderr)

        # 3. Mixed: test-only arm without comma does not hide next production arm,
        # and statement position inside an arm block still catches deref assignment.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_minimal_repo(root)
            (root / "crates/apxinf-model/src/alpha/model.rs").write_text(
                "pub fn mixed_arms(x: i32, out: &mut i32) -> i32 {\n"
                "    match x {\n"
                "        #[cfg(test)]\n"
                "        pattern! {} | 3 => { unsafe { 1 } }\n"
                "        _ => unsafe { 2 },\n"
                "    }\n"
                "}\n"
                "pub fn stmt_inside_arm_block(x: i32, out: &mut i32) {\n"
                "    match x {\n"
                "        _ => {\n"
                "            #[cfg(test)]\n"
                "            my_macro! {}\n"
                "            *out = unsafe { 42 };\n"
                "        }\n"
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
            self.assertNotIn("alpha/model.rs:4", res.stderr)
            self.assertIn("alpha/model.rs:5", res.stderr)
            self.assertIn("alpha/model.rs:13", res.stderr)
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

            # 6. Swapping valid ModelRunner.load @overload order must still pass pyo3_pyi_sync.py.
            marker = "    @overload\n    @staticmethod\n    def load(\n"
            first_idx = original.index(marker)
            second_idx = original.index(marker, first_idx + len(marker))
            end_marker = '    ) -> "ModelRunner": ...\n'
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
                self.assertIn("ModelRunner.load", res.stderr)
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
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=str_assets)\n'
                    'apxinf_py.ModelRunner.load("pi05", Path("/tmp/m"), assets=path_assets)\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=pathlike_assets)\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=mixed_assets)\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=mixed_pathlike)\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets={"a": "/tmp/a", "b": Path("/tmp/b")})\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=None)\n',
                    encoding="utf-8",
                )
                bad_py = mypy_dir / "bad.py"
                bad_py.write_text(
                    "from collections.abc import Mapping\n"
                    "from types import MappingProxyType\n"
                    "import apxinf_py\n\n"
                    'm: Mapping[str, str] = MappingProxyType({"k": "/tmp/a"})\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=m)\n'
                    'b1: dict[str, int] = {"k": 1}\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=b1)\n'
                    'b2: dict[int, str] = {1: "/tmp/a"}\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=b2)\n'
                    'b3: dict[str, bytes] = {"k": b"/tmp/a"}\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=b3)\n'
                    'b4: dict[str, str | int] = {"k": 1}\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets=b4)\n'
                    'apxinf_py.ModelRunner.load("pi05", "/tmp/m", assets={"k": 1})\n',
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


if __name__ == "__main__":
    unittest.main()
