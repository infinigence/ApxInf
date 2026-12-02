"""ncu-based cause diagnosis, hardware-independent by construction.

Public surface:

    from ncu_report import Profile, probe, parse, assess, render

    profile = Profile.for_arch("sm110")
    measurements = parse(raw_csv_text, profile)
    verdict = assess(measurements, profile)
    print(render(verdict, {"arch": profile.arch}))
"""

from .collect import NcuError, Probe, build_collect_command, find_binary, probe, render_probe
from .csvparse import Measurements, ParseError, parse
from .judge import Cause, Unassessable, Verdict, assess, render
from .profile import Profile, ProfileError
from .vocab import CAUSE_ORDER, SLOTS, STALL_REASONS

__all__ = [
    "CAUSE_ORDER",
    "Cause",
    "Measurements",
    "NcuError",
    "ParseError",
    "Probe",
    "Profile",
    "ProfileError",
    "SLOTS",
    "STALL_REASONS",
    "Unassessable",
    "Verdict",
    "assess",
    "build_collect_command",
    "find_binary",
    "parse",
    "probe",
    "render",
    "render_probe",
]
