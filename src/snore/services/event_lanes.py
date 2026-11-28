"""The Day page's event lanes and chart order, shared by REST and MCP.

Lane order follows OSCAR's Daily order (``schema.cpp:61-76``) for the event
types SNORE stores.  Mixed Apnea's slot is a SNORE choice: OSCAR has no Mixed
Apnea channel, and its ``CPAP_AllApnea`` slot after ClearAirway is "Apnea (A)".
Chart order follows OSCAR's standard graph order (``daily.cpp:99-112``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = [
    "CHART_ORDER",
    "EVENT_LANES",
    "LANE_BY_CODE",
    "LARGE_LEAK_LANE",
    "LaneSpec",
    "chart_sort_key",
]

type LaneKind = Literal["flag", "span"]


@dataclass(frozen=True)
class LaneSpec:
    lane: str
    label: str
    kind: LaneKind
    codes: tuple[str, ...]


LARGE_LEAK_LANE = "LL"

EVENT_LANES: tuple[LaneSpec, ...] = (
    LaneSpec("PB", "Periodic Breathing", "span", ("PB",)),
    LaneSpec(LARGE_LEAK_LANE, "Large Leak", "span", ("LL",)),
    LaneSpec("CA", "Central / Clear Airway", "flag", ("CA", "CAA")),
    LaneSpec("MA", "Mixed Apnea", "flag", ("MA",)),
    LaneSpec("OA", "Obstructive Apnea", "flag", ("OA",)),
    LaneSpec("UA", "Unclassified Apnea", "flag", ("UA",)),
    LaneSpec("H", "Hypopnea", "flag", ("H",)),
    LaneSpec("FL", "Flow Limitation", "flag", ("FL",)),
    LaneSpec("RE", "RERA", "flag", ("RE",)),
    LaneSpec("VS", "Vibratory Snore", "flag", ("VS",)),
    LaneSpec("UC", "Unclassified", "flag", ("UC",)),
)

LANE_BY_CODE: dict[str, LaneSpec] = {
    code: spec for spec in EVENT_LANES for code in spec.codes
}

CHART_ORDER: tuple[str, ...] = (
    "flow",
    "therapy_pressure",
    "epap",
    "pressure_hr",
    "leak",
    "fl",
    "snore",
    "ie_ratio",
    "tv",
    "pressure",
    "rr",
    "mv",
    "trigger_cycle",
    "ti",
    "pulse",
    "spo2",
)

_CHART_RANK = {channel: rank for rank, channel in enumerate(CHART_ORDER)}


def chart_sort_key(channel: str) -> tuple[int, str]:
    """Chart order first; a channel outside it sorts after, by name."""
    return (_CHART_RANK.get(channel, len(CHART_ORDER)), channel)
