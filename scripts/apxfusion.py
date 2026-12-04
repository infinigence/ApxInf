"""Validate the evidence attached to one graph-fusion candidate."""

from __future__ import annotations

from pathlib import Path

import apxeval


PATTERNS = ("shared_input_projections", "producer_consumer", "stateful_subgraph")


def check(path, baseline, candidate, candidate_sha256):
    """Check provenance and recorded probe results before an end-to-end comparison."""
    proposal_sha256 = apxeval.digest(path)
    document = apxeval.read(path)
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("unsupported fusion proposal schema version")
    if document["pattern"] not in PATTERNS:
        raise ValueError("unsupported fusion pattern")
    if (document["baseline_revision"] != baseline["revision"]
            or document["baseline_sha256"] != baseline["sha256"]
            or document["baseline_id"] != baseline["variant"]["id"]):
        raise ValueError("fusion proposal refers to a different confirmed baseline")
    if document["baseline_env"] != baseline["variant"]["env"]:
        raise ValueError("fusion proposal refers to a different baseline variant environment")
    if (document["candidate_sha256"] != candidate_sha256
            or document["candidate_id"] != candidate["id"]
            or document["candidate_env"] != candidate["env"]):
        raise ValueError("fusion proposal refers to a different candidate variant")
    for key in ("phase", "boundary", "external_uses", "numerics", "state",
                "capture", "expected_savings", "added_costs"):
        apxeval.line(document[key], key)
    replaced = document["replaced_calls"]
    if not isinstance(replaced, list) or len(replaced) < 2:
        raise ValueError("fusion must identify at least two replaced calls")
    for call in replaced:
        apxeval.line(call, "replaced call")
    if len(set(replaced)) != len(replaced):
        raise ValueError("replaced calls must be distinct")
    files = {str(path): proposal_sha256}
    for key in ("trace", "probe"):
        entry = document[key]
        evidence = Path(entry["path"])
        if not evidence.is_absolute() or apxeval.digest(evidence) != entry["sha256"]:
            raise ValueError(f"fusion {key} evidence is missing or has changed")
        files[str(evidence)] = entry["sha256"]
    probe_path = document["probe"]["path"]
    probe = apxeval.read(probe_path)
    if apxeval.digest(probe_path) != files[probe_path]:
        raise ValueError("fusion probe changed while being checked")
    if probe["correct"] is not True or probe["baseline_id"] != document["baseline_id"]:
        raise ValueError("fusion subgraph probe did not pass for the confirmed baseline")
    if (probe["baseline_sha256"] != baseline["sha256"]
            or probe["candidate_sha256"] != candidate_sha256
            or probe["baseline_env"] != document["baseline_env"]
            or probe["candidate_id"] != document["candidate_id"]
            or probe["candidate_env"] != document["candidate_env"]
            or type(probe["case_count"]) is not int or probe["case_count"] < 1):
        raise ValueError("fusion subgraph probe did not cover the selected variants")
    return files
