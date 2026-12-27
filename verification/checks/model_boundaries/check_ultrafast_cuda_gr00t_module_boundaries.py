# SPDX-License-Identifier: Apache-2.0
"""Enforce the safe CUDA boundary and dependency direction of UltraFast GR00T."""

import re
import sys
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parents[3] / "crates/apxinf-model/src/ultrafast_cuda_gr00t"
)
FORBIDDEN = {
    "backend": r"\b(model_runner|model|weights|vla)\b",
    "weights": r"\b(model_runner|model|vla|ExecutionSession|CapturedGraph)\b",
    "model": (
        r"\b(model_runner|VlaRequest|VisionObservation|InferenceSpec|ExecutionPolicy|"
        r"ExecutionSession|CapturedGraph|capture)\b"
    ),
    "model_runner": r"\b(weights|Weights)\b",
}


def main():
    errors = []
    for required in ("backend.rs", "weights.rs", "model/mod.rs", "model_runner/mod.rs"):
        if not (ROOT / required).is_file():
            errors.append(f"missing {required}")
    for path in sorted(ROOT.rglob("*.rs")):
        relative = path.relative_to(ROOT)
        module = Path(relative.parts[0]).stem
        code = re.sub(
            r"/\*.*?\*/|//[^\n]*", "", path.read_text(encoding="utf-8"), flags=re.DOTALL
        )
        if relative.as_posix() != "backend.rs" and re.search(
            r"\b(apxinf_cuda_new|crate::accelerator)\b", code
        ):
            errors.append(f"{relative} must access CUDA through backend.rs")
        code = re.sub(r'"(?:[^"\\]|\\.)*"', '""', code)
        if module in FORBIDDEN and (match := re.search(FORBIDDEN[module], code)):
            errors.append(f"{relative} must not depend on {match[0]}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("UltraFast GR00T module dependency checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
