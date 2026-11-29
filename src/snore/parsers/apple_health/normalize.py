"""Apple Health types and value normalisation shared by every ingest channel.

The ``export.zip`` reader (``type_handlers.py``) and the HealthKit sync endpoint
(``POST /health/samples``) both store rows through these rules, so a sample
arriving by either path lands with the same dedup key.

To add a future quantity metric: add one entry to ``QUANTITY_TYPES`` (HK
identifier → expected unit, or ``None`` to accept whatever arrives).
"""

from __future__ import annotations

SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"
SPO2_TYPE = "HKQuantityTypeIdentifierOxygenSaturation"
RESPIRATORY_RATE_TYPE = "HKQuantityTypeIdentifierRespiratoryRate"
BREATHING_DISTURBANCES_TYPE = (
    "HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances"
)

QUANTITY_TYPES: dict[str, str | None] = {
    SPO2_TYPE: "%",
    RESPIRATORY_RATE_TYPE: "count/min",
    # Real exports write unit "count" (a non-integer nightly value); accept whatever arrives.
    BREATHING_DISTURBANCES_TYPE: None,
}

SLEEP_STAGES: frozenset[str] = frozenset(
    {"InBed", "AsleepUnspecified", "Awake", "AsleepCore", "AsleepDeep", "AsleepREM"}
)
"""Canonical sleep stage names stored in ``value_text``."""


def quantity_value(record_type: str, value: float) -> float:
    """Return a quantity sample's stored value: 4-decimal rounding, SpO2 as percent."""
    value = round(value, 4)
    return _spo2_percent(value) if record_type == SPO2_TYPE else value


def _spo2_percent(value: float) -> float:
    """Return an SpO2 value on the percent scale.

    Sources write SpO2 as a fraction (0.95) or a percent (95), both with unit
    ``%``.  The plausible ranges are disjoint, so a value in [0.5, 1.0] is a
    fraction and is scaled.  Anything else is kept as recorded; night aggregates
    drop values outside 50-100 %.  Migration 022 applies the same rule to rows
    imported before this conversion existed.
    """
    return round(value * 100, 4) if 0.5 <= value <= 1.0 else value
