"""Apple Health types and value normalisation shared by every ingest channel.

The ``export.zip`` reader (``type_handlers.py``) and the HealthKit sync endpoint
(``POST /health/samples``) both apply ``quantity_value``, so a sample arriving
by either path lands with the same dedup key.

To add a quantity metric: add it to ``QUANTITY_TYPES`` (HK identifier → expected
unit, or ``None`` to accept whatever arrives) for the zip import.  HealthKit sync
also needs it in ``HealthKitQuantitySample.record_type`` (``api/schemas.py``) and
``_HEALTHKIT_UNITS`` (``api/routers/health.py``).
"""

from __future__ import annotations

SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"
SPO2_TYPE = "HKQuantityTypeIdentifierOxygenSaturation"
RESPIRATORY_RATE_TYPE = "HKQuantityTypeIdentifierRespiratoryRate"
BREATHING_DISTURBANCES_TYPE = (
    "HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances"
)

BODY_MASS_TYPE = "HKQuantityTypeIdentifierBodyMass"
HEIGHT_TYPE = "HKQuantityTypeIdentifierHeight"

QUANTITY_TYPES: dict[str, str | None] = {
    # Body measurements arrive in the user's unit; quantity_value converts.
    BODY_MASS_TYPE: "kg",
    HEIGHT_TYPE: "cm",
    SPO2_TYPE: "%",
    RESPIRATORY_RATE_TYPE: "count/min",
    # Real exports write unit "count" (a non-integer nightly value); accept whatever arrives.
    BREATHING_DISTURBANCES_TYPE: None,
}


# Factor from each accepted source unit to the stored unit (kg, cm).
_UNIT_FACTORS: dict[str, dict[str, float]] = {
    BODY_MASS_TYPE: {"kg": 1.0, "g": 0.001, "lb": 0.45359237, "st": 6.35029318},
    HEIGHT_TYPE: {"cm": 1.0, "m": 100.0, "in": 2.54, "ft": 30.48},
}


class UnknownUnitError(ValueError):
    """A body measurement arrived in a unit SNORE cannot convert."""


def quantity_value(
    record_type: str, value: float, unit: str | None
) -> tuple[float, str | None]:
    """Return a quantity sample's stored value and unit.

    Values are rounded to 4 decimals and SpO2 is put on the percent scale.
    Weight is converted to kg and height to cm; any other unit for those raises
    UnknownUnitError.  Other types keep the unit they arrived with.
    """
    factors = _UNIT_FACTORS.get(record_type)
    if factors is not None:
        if unit not in factors:
            raise UnknownUnitError(f"{record_type} in unknown unit {unit!r}")
        return round(value * factors[unit], 4), QUANTITY_TYPES[record_type]
    value = round(value, 4)
    return (_spo2_percent(value) if record_type == SPO2_TYPE else value), unit


def _spo2_percent(value: float) -> float:
    """Return an SpO2 value on the percent scale.

    Sources write SpO2 as a fraction (0.95) or a percent (95), both with unit
    ``%``.  The plausible ranges are disjoint, so a value in [0.5, 1.0] is a
    fraction and is scaled.  Anything else is kept as recorded; night aggregates
    drop values outside 50-100 %.  Migration 022 applies the same rule to rows
    imported before this conversion existed.
    """
    return round(value * 100, 4) if 0.5 <= value <= 1.0 else value
