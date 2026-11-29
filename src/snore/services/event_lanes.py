"""The Day page's event lanes and chart order, shared by REST and MCP.

Lane order follows OSCAR's Daily order (``schema.cpp:61-76``) for the event
types SNORE stores.  Mixed Apnea's slot is a SNORE choice: OSCAR has no Mixed
Apnea channel, and its ``CPAP_AllApnea`` slot after ClearAirway is "Apnea (A)".
Chart order follows OSCAR's standard graph order (``daily.cpp:99-112``).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

__all__ = [
    "CHART_ORDER",
    "EVENT_LANES",
    "LANE_BY_CODE",
    "LARGE_LEAK_LANE",
    "LaneSpec",
    "chart_sort_key",
]

type LaneKind = Literal["flag", "span"]


class LaneSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    lane: str
    label: str
    kind: LaneKind
    codes: tuple[str, ...]


LARGE_LEAK_LANE = "LL"

EVENT_LANES: tuple[LaneSpec, ...] = (
    LaneSpec(lane="PB", label="Periodic Breathing", kind="span", codes=("PB",)),
    LaneSpec(lane=LARGE_LEAK_LANE, label="Large Leak", kind="span", codes=("LL",)),
    LaneSpec(
        lane="CA", label="Central / Clear Airway", kind="flag", codes=("CA", "CAA")
    ),
    LaneSpec(lane="MA", label="Mixed Apnea", kind="flag", codes=("MA",)),
    LaneSpec(lane="OA", label="Obstructive Apnea", kind="flag", codes=("OA",)),
    LaneSpec(lane="UA", label="Unclassified Apnea", kind="flag", codes=("UA",)),
    LaneSpec(lane="H", label="Hypopnea", kind="flag", codes=("H",)),
    LaneSpec(lane="FL", label="Flow Limitation", kind="flag", codes=("FL",)),
    LaneSpec(lane="RE", label="RERA", kind="flag", codes=("RE",)),
    LaneSpec(lane="VS", label="Vibratory Snore", kind="flag", codes=("VS",)),
    LaneSpec(lane="UC", label="Unclassified", kind="flag", codes=("UC",)),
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
