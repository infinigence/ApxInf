#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# These directories are documented top-level infrastructure rather than model
# families. Add a directory only after its shared ownership is reviewed.
shared_dirs=(profiling vla)

is_shared_dir() {
    local candidate="$1"
    local shared
    for shared in "${shared_dirs[@]}"; do
        if [[ "$candidate" == "$shared" ]]; then
            return 0
        fi
    done
    return 1
}

model_roots=()
for crate_dir in "$repo_root"/crates/apxinf-model "$repo_root"/crates/apxinf-models-*; do
    [[ -d "$crate_dir/src" ]] || continue
    model_roots+=("$crate_dir/src")
done

if ((${#model_roots[@]} == 0)); then
    echo 'model-family boundary violation: no crates/apxinf-model*/src directories found' >&2
    exit 1
fi

violations=0
total_families=0
# One scanner per crate for every family pair. `use` items are matched across
# newlines, so a braced multi-line import cannot hide a cross-family reference
# from a line-oriented regex.
for model_root in "${model_roots[@]}"; do
    families=()
    for directory in "$model_root"/*; do
        [[ -d "$directory" && -f "$directory/mod.rs" ]] || continue
        family="$(basename "$directory")"
        is_shared_dir "$family" && continue
        families+=("$family")
    done
    total_families=$((total_families + ${#families[@]}))
    if ((${#families[@]} == 0)); then
        continue
    fi
    if ! python3 - "$model_root" "${families[@]}" <<'PY'
import pathlib, re, sys

root = pathlib.Path(sys.argv[1])
families = sys.argv[2:]


def flatten_use_items(text):
    """Join `use ..;` items across line breaks so multi-line imports scan as
    one line; everything else keeps its original positions."""
    return re.sub(r"\buse\b[^;]*;", lambda m: m.group(0).replace("\n", " "), text)


failed = False
for family in families:
    others = [other for other in families if other != family]
    if not others:
        continue
    for path in sorted((root / family).rglob("*.rs")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        flattened = flatten_use_items(raw)
        for other in others:
            # Direct path reference, e.g. `crate::<family>::Foo`.
            for match in re.finditer(re.escape(f"crate::{other}") + r"\b", flattened):
                print(
                    f"{path}:{flattened[: match.start()].count(chr(10)) + 1}: "
                    f"reference to `crate::{other}`",
                    file=sys.stderr,
                )
                failed = True
            # Braced or relative import naming the family anywhere in its path,
            # e.g. `use crate::{ <family>::Foo }` or `use super::super::<family>`.
            for match in re.finditer(r"\buse\b[^;]*;", flattened):
                item = match.group(0)
                if not re.match(r"\s*use\s+(?:crate|super|self)\b", item):
                    continue
                if re.search(rf"\b{re.escape(other)}\b", item):
                    print(
                        f"{path}:{flattened[: match.start()].count(chr(10)) + 1}: "
                        f"import of `{other}`: {item.strip()}",
                        file=sys.stderr,
                    )
                    failed = True
sys.exit(1 if failed else 0)
PY
    then
        violations=1
    fi
done

if ((total_families == 0)); then
    echo 'model-family boundary violation: 0 model families discovered across crates/apxinf-model*/src' >&2
    exit 1
fi

if ((violations)); then
    echo 'model-family boundary violation: a family references another family directory' >&2
    echo 'copy architecture code locally or extract an explicitly reviewed shared module' >&2
    exit 1
fi

python3 "$repo_root/verification/checks/model_boundaries/check_pi05_module_boundaries.py"
python3 "$repo_root/verification/checks/model_boundaries/check_qwen_drive_module_boundaries.py"
python3 "$repo_root/verification/checks/model_boundaries/check_walloss_module_boundaries.py"
python3 "$repo_root/verification/checks/model_boundaries/check_hip_gr00t_module_boundaries.py"

python3 "$repo_root/verification/checks/model_boundaries/check_cosmos_policy_module_boundaries.py"
python3 "$repo_root/verification/checks/model_boundaries/check_minimax_h3_image_module_boundaries.py"
python3 "$repo_root/verification/checks/model_boundaries/check_molmoact2_module_boundaries.py"
python3 "$repo_root/verification/checks/model_boundaries/check_minimax_h3_module_boundaries.py"

echo "model-family boundary checks passed ($total_families families across ${#model_roots[@]} crates)"

python3 "$repo_root/verification/checks/model_boundaries/check_cosmos3_edge_module_boundaries.py"
