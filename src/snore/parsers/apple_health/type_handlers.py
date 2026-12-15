"""Per-record parsing of ``export.xml`` Apple Health records.

The type registry and value normalisation live in ``normalize.py``.
"""

from __future__ import annotations

import logging

from datetime import datetime
from xml.etree.ElementTree import Element

from snore.parsers.apple_health.models import RawHealthRecord
from snore.parsers.apple_health.normalize import (
    QUANTITY_TYPES,
    SLEEP_TYPE,
    UnknownUnitError,
    quantity_value,
)
from snore.parsers.base import session_night

# Maps all 7 XML sleep value strings to canonical stage names.
# Legacy pre-watchOS-9 "Asleep" treated as AsleepUnspecified per spec.
XML_SLEEP_VALUE_MAP: dict[str, str] = {
    "HKCategoryValueSleepAnalysisInBed": "InBed",
    "HKCategoryValueSleepAnalysisAsleep": "AsleepUnspecified",  # legacy alias
    "HKCategoryValueSleepAnalysisAsleepUnspecified": "AsleepUnspecified",
    "HKCategoryValueSleepAnalysisAwake": "Awake",
    "HKCategoryValueSleepAnalysisAsleepCore": "AsleepCore",
    "HKCategoryValueSleepAnalysisAsleepDeep": "AsleepDeep",
    "HKCategoryValueSleepAnalysisAsleepREM": "AsleepREM",
}

logger = logging.getLogger(__name__)

_HANDLED_TYPES: frozenset[str] = frozenset({SLEEP_TYPE} | set(QUANTITY_TYPES))


def is_handled_type(hk_type: str) -> bool:
    """Return ``True`` if this HK type identifier is processed by v1 of the parser."""
    return hk_type in _HANDLED_TYPES


def _parse_hk_timestamp(s: str) -> tuple[datetime, int]:
    """Parse ``'YYYY-MM-DD HH:MM:SS ±HHMM'`` → ``(naive wall-clock, utc_offset_seconds)``."""
    dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S %z")
    offset_secs = int(dt.utcoffset().total_seconds())  # type: ignore[union-attr]
    return dt.replace(tzinfo=None), offset_secs


def parse_xml_record(elem: Element) -> RawHealthRecord | None:
    """Parse a ``<Record>`` Element into a ``RawHealthRecord``.

    Returns ``None`` for unhandled types or unparseable records.  The caller is
    responsible for counting skips and calling ``elem.clear()``.
    """
    hk_type = elem.get("type", "")
    if not is_handled_type(hk_type):
        return None

    try:
        start_time, utc_offset = _parse_hk_timestamp(elem.get("startDate", ""))
        end_time, _ = _parse_hk_timestamp(elem.get("endDate", ""))
    except ValueError:
        return None

    raw_value = elem.get("value", "")
    value_text: str | None = None
    value_num: float | None = None
    unit = elem.get("unit") or None

    if hk_type == SLEEP_TYPE:
        value_text = XML_SLEEP_VALUE_MAP.get(raw_value)
        if value_text is None:
            return None  # unknown sleep value string — skip
    else:
        try:
            value_num, unit = quantity_value(hk_type, float(raw_value), unit)
        except UnknownUnitError as exc:
            logger.warning("Skipping Apple Health record: %s", exc)
            return None
        except ValueError:
            return None
        # Other units are stored as-is even if they mismatch the expected
        # unit — preserving data fidelity over silent coercion.

    return RawHealthRecord(
        record_type=hk_type,
        source_name=elem.get("sourceName", ""),
        source_version=elem.get("sourceVersion") or None,
        device_info=elem.get("device") or None,
        start_time=start_time,
        end_time=end_time,
        value_text=value_text,
        value_num=value_num,
        unit=unit,
        utc_offset_seconds=utc_offset,
        night_date=session_night(start_time),
        ingest_channel="export_xml",
    )
