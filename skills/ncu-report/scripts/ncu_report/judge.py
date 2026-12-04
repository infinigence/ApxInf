"""Turn measured slots into ranked causes.

The rules below are hardware-independent: they read semantic slots only, so
the same numbers on Thor, Orin or B200 produce the same verdict. When a rule's
slots are unavailable it reports the cause as *unassessable* with the reason,
rather than falling through to a different answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .csvparse import Measurements
from .profile import Profile
from .vocab import (
    BANK_CONFLICT_PER_WAVEFRONT,
    CAUSE_FIX,
    CAUSE_ORDER,
    DOMINANT_STALL,
    DRAM_UTIL_TERMINAL_PCT,
    OCCUPANCY_MIN_PCT,
    SECTORS_PER_REQUEST_MAX,
    STALL_SHARE_DOMINANT,
    TAIL_LOSS_MAX,
    TAIL_STRUCTURAL,
    THROTTLE_STALLS,
    STALL_REASONS,
)


@dataclass
class Cause:
    id: str
    score: float
    evidence: dict[str, float] = field(default_factory=dict)

    @property
    def fix(self) -> str:
        return CAUSE_FIX[self.id]


@dataclass
class Unassessable:
    id: str
    reason: str


@dataclass
class Verdict:
    causes: list[Cause]
    unassessable: list[Unassessable]

    @property
    def primary(self) -> Cause | None:
        return self.causes[0] if self.causes else None


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def _need(ids: list[str], m: Measurements, *slots: str) -> list[Unassessable]:
    out = []
    for slot in slots:
        if m.get(slot) is None:
            # Report once per rule, naming the first missing slot.
            out.append(Unassessable(ids[0], m.why_missing(slot)))
            break
    return out


def _dram_bound(m: Measurements) -> Cause | Unassessable | None:
    # The direct dram__ utilisation counter is not trustworthy on the Jetson
    # SoCs — it reads 0 for kernels that demonstrably stream from DRAM. Prefer
    # the figure derived from L2 miss sectors whenever it exists.
    util = m.get("dram.util_pct.derived")
    if util is None:
        util = m.get("dram.util_pct")
        if util == 0:
            util = None
    if util is None:
        return Unassessable("dram_bound_no_window", m.why_missing("dram.util_pct"))
    if util < DRAM_UTIL_TERMINAL_PCT:
        return None
    span = max(100.0 - DRAM_UTIL_TERMINAL_PCT, 1.0)
    return Cause("dram_bound_no_window", _clamp(0.6 + 0.4 * (util - DRAM_UTIL_TERMINAL_PCT) / span),
                 {"dram.util_pct": util})


def _uncoalesced(m: Measurements) -> Cause | Unassessable | None:
    spr = m.get("l1.sectors_per_request")
    if spr is None:
        return Unassessable("uncoalesced", m.why_missing("l1.sectors_per_request"))
    if spr <= SECTORS_PER_REQUEST_MAX:
        return None
    # 4.5 -> 0.2, 12.5 -> 1.0; a warp reading 4x the sectors it needs is
    # unambiguously the problem.
    return Cause("uncoalesced", _clamp(0.2 + 0.8 * (spr - SECTORS_PER_REQUEST_MAX) / 8.0),
                 {"l1.sectors_per_request": spr})


def _bank_conflict(m: Measurements) -> Cause | Unassessable | None:
    # Preferred: the n-way conflict figure the sections already derive. nway=1
    # means every access hit a distinct bank.
    nway = m.get("smem.conflict_nway")
    if nway is not None:
        ratio = max(0.0, nway - 1.0)
        if ratio <= BANK_CONFLICT_PER_WAVEFRONT:
            return None
        return Cause("smem_bank_conflict", _clamp(0.3 + 0.7 * (ratio - BANK_CONFLICT_PER_WAVEFRONT) / 0.75),
                     {"smem.conflict_nway": nway})

    conflicts = m.get("smem.bank_conflicts")
    wavefronts = m.get("smem.wavefronts")
    if conflicts is None or not wavefronts:
        return Unassessable("smem_bank_conflict", m.why_missing("smem.conflict_nway"))
    ratio = conflicts / wavefronts
    if ratio <= BANK_CONFLICT_PER_WAVEFRONT:
        return None
    return Cause("smem_bank_conflict", _clamp(0.3 + 0.7 * (ratio - BANK_CONFLICT_PER_WAVEFRONT) / 0.75),
                 {"smem.bank_conflicts/smem.wavefronts": ratio})


def _occupancy(m: Measurements) -> Cause | Unassessable | None:
    occ = m.get("occ.achieved_pct")
    if occ is None:
        return Unassessable("insufficient_occupancy", m.why_missing("occ.achieved_pct"))
    if occ >= OCCUPANCY_MIN_PCT:
        return None
    return Cause("insufficient_occupancy", _clamp(0.3 + 0.7 * (OCCUPANCY_MIN_PCT - occ) / OCCUPANCY_MIN_PCT),
                 {"occ.achieved_pct": occ})


def _wave_tail(m: Measurements) -> Cause | Unassessable | None:
    tail = m.get("launch.tail_loss")
    if tail is None:
        return Unassessable("wave_tail", m.why_missing("launch.tail_loss"))
    if tail <= TAIL_LOSS_MAX:
        return None
    return Cause("wave_tail", _clamp(0.3 + 0.7 * (tail - TAIL_LOSS_MAX) / 0.9),
                 {"launch.tail_loss": tail})


def _stall_shares(m: Measurements) -> dict[str, float]:
    shares = {}
    for reason in STALL_REASONS:
        value = m.get(f"stall.{reason}.share")
        if value is not None and value > 0:
            shares[reason] = value
    return shares


def _stall_reason(m: Measurements) -> str:
    """Explain why there is no stall share, preferring the parser's reason."""
    for reason in STALL_REASONS:
        why = m.missing.get(f"stall.{reason}")
        if why:
            return why
    return m.why_missing("stall.long_scoreboard")


def _stall_evidence(m: Measurements, reason: str, share: float) -> dict[str, float]:
    evidence = {f"stall.{reason}.share": share}
    raw = m.get(f"stall.{reason}")
    if raw is not None:
        evidence[f"stall.{reason}"] = raw
    return evidence


def _scoreboard(m: Measurements) -> Cause | Unassessable | None:
    shares = _stall_shares(m)
    if not shares:
        return Unassessable("scoreboard_stall", _stall_reason(m))
    scoreboard = {r: v for r, v in shares.items() if r in {"long_scoreboard", "short_scoreboard"}}
    if not scoreboard:
        return None
    reason, share = max(scoreboard.items(), key=lambda kv: kv[1])
    if share < STALL_SHARE_DOMINANT or share < max(shares.values()):
        return None
    return Cause(
        "scoreboard_stall",
        _clamp(0.3 + 0.7 * (share - STALL_SHARE_DOMINANT) / 0.6),
        _stall_evidence(m, reason, share),
    )


def _issue_throttle(m: Measurements) -> Cause | Unassessable | None:
    shares = _stall_shares(m)
    if not shares:
        return Unassessable("issue_throttle", _stall_reason(m))
    throttled = {r: v for r, v in shares.items() if r in THROTTLE_STALLS}
    if not throttled:
        return None
    reason, share = max(throttled.items(), key=lambda kv: kv[1])
    if share < STALL_SHARE_DOMINANT or share < max(shares.values()):
        return None
    return Cause(
        "issue_throttle",
        _clamp(0.3 + 0.7 * (share - STALL_SHARE_DOMINANT) / 0.6),
        _stall_evidence(m, reason, share),
    )


_RULES = (
    _dram_bound,
    _uncoalesced,
    _bank_conflict,
    _occupancy,
    _wave_tail,
    _scoreboard,
    _issue_throttle,
)


def assess(m: Measurements, profile: Profile) -> Verdict:
    causes: list[Cause] = []
    unassessable: list[Unassessable] = []
    for rule in _RULES:
        result = rule(m)
        if isinstance(result, Cause):
            causes.append(result)
        elif isinstance(result, Unassessable):
            unassessable.append(result)

    if not causes:
        causes.append(Cause("unknown", 0.0))

    rank = {cid: i for i, cid in enumerate(CAUSE_ORDER)}
    causes.sort(key=lambda c: (-round(c.score, 6), rank[c.id]))

    # A structural tail caps everything else: the staller symptoms a tailed
    # kernel shows are consequences of running with an idle machine, so do not
    # report them as the finding.
    tail = m.get("launch.tail_loss")
    if tail is not None and tail >= TAIL_STRUCTURAL:
        for i, cause in enumerate(causes):
            if cause.id == "wave_tail" and i:
                causes.insert(0, causes.pop(i))
                break

    # A cause the rule could not evaluate is only news if nothing fired.
    if causes[0].id != "unknown":
        unassessable = [u for u in unassessable if u.id not in {c.id for c in causes}]
    return Verdict(causes, unassessable)


def render(verdict: Verdict, header: dict[str, str], limit: int = 30) -> str:
    """Human- and agent-readable verdict, capped at ``limit`` lines."""
    lines: list[str] = []
    if header:
        lines.append("  ".join(f"{k}: {v}" for k, v in header.items()))
    primary = verdict.primary
    if primary is not None:
        evidence = ", ".join(f"{k}={v:.3g}" for k, v in primary.evidence.items())
        lines.append(f"primary: {primary.id} (score {primary.score:.2f})")
        if evidence:
            lines.append(f"  evidence: {evidence}")
        lines.append(f"  => {primary.fix}")
    for other in verdict.causes[1:]:
        evidence = ", ".join(f"{k}={v:.3g}" for k, v in other.evidence.items())
        lines.append(f"secondary: {other.id} (score {other.score:.2f}){' — ' + evidence if evidence else ''}")
    for item in verdict.unassessable:
        lines.append(f"unassessable: {item.id} — {item.reason}")
    return "\n".join(lines[:limit])
