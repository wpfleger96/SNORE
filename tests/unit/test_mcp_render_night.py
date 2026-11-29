from datetime import date, datetime

from matplotlib.colors import to_hex

from snore.mcp.rendering import (
    LANE_COLORS,
    UNAVAILABLE_NOTE,
    _build_night_figure,
    render_night,
)
from snore.services.event_lanes import EVENT_LANES
from snore.services.schemas import (
    EventLane,
    LaneCompleteness,
    LaneMarker,
    NightChannel,
    NightSegment,
    NightSession,
    NightTimeline,
)


def _timeline(**overrides: object) -> NightTimeline:
    fields = {
        "date": date(2024, 3, 1),
        "device_id": 1,
        "other_device_ids": [],
        "night_start": datetime(2024, 3, 1, 22, 0),
        "duration_seconds": 600.0,
        "sessions": [
            NightSession(session_id=1, offset_seconds=0, duration_seconds=600)
        ],
        "excluded_session_count": 0,
        "overlaps": [],
        "mask_on_spans": [],
        "lanes": [
            EventLane(
                lane="OA",
                label="Obstructive Apnea",
                kind="flag",
                markers=[
                    LaneMarker(
                        session_id=1,
                        event_type="OA",
                        kind="flag",
                        offset_seconds=100,
                        duration_seconds=10,
                        source="device",
                    )
                ],
            ),
            EventLane(
                lane="LL",
                label="Large Leak",
                kind="span",
                markers=[
                    LaneMarker(
                        session_id=1,
                        event_type="LL",
                        kind="span",
                        offset_seconds=200,
                        duration_seconds=30,
                        source="derived",
                    )
                ],
            ),
        ],
        "completeness": LaneCompleteness(
            derived_large_leak_truncated=False, derived_large_leak_unavailable=False
        ),
        "channels": ["flow", "trigger_cycle"],
    }
    return NightTimeline.model_validate(fields | overrides)


def _channel(categorical: bool = False, thinning: str = "none") -> NightChannel:
    segments = (
        []
        if thinning == "unavailable"
        else [
            NightSegment(session_id=1, timestamps=[0, 1, 2, 3], values=[1, 3, None, 1])
        ]
    )
    return NightChannel(
        device_id=1,
        unit="",
        sample_rate=1,
        categorical=categorical,
        segments=segments,
        total_samples=4,
        returned_samples=3,
        thinning=thinning,
        too_dense=thinning == "unavailable",
    )


def test_figure_has_lane_panel_and_one_panel_per_channel_result() -> None:
    fig = _build_night_figure(
        _timeline(),
        [("flow", _channel()), ("trigger_cycle", _channel(True, "run_starts"))],
        (0, 600),
    )
    assert len(fig.axes) == 3
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == [
        "Large Leak",
        "Obstructive Apnea",
    ]


def test_lane_colours_cover_contract_and_are_drawn_result() -> None:
    assert set(LANE_COLORS) == {spec.lane for spec in EVENT_LANES}
    fig = _build_night_figure(_timeline(), [], (0, 600))
    flag_colours = {
        to_hex(c) for coll in fig.axes[0].collections for c in coll.get_colors()
    }
    assert LANE_COLORS["OA"] in flag_colours


def test_categorical_panel_draws_steps_with_integer_ticks_result() -> None:
    fig = _build_night_figure(
        _timeline(), [("trigger_cycle", _channel(True, "run_starts"))], (0, 600)
    )
    [line] = fig.axes[1].get_lines()
    assert line.get_drawstyle() == "steps-post"
    ticks = fig.axes[1].get_yticks()
    assert all(float(t).is_integer() for t in ticks)


def test_unavailable_panel_shows_note_result() -> None:
    fig = _build_night_figure(
        _timeline(), [("trigger_cycle", _channel(True, "unavailable"))], (0, 600)
    )
    assert UNAVAILABLE_NOTE in [t.get_text() for t in fig.axes[1].texts]


def test_title_names_excluded_sessions_other_devices_and_overlaps_result() -> None:
    from snore.services.schemas import NightOverlap

    fig = _build_night_figure(
        _timeline(
            excluded_session_count=2,
            other_device_ids=[7],
            overlaps=[
                NightOverlap(session_ids=[1, 2], offset_seconds=0, duration_seconds=1)
            ],
        ),
        [],
        (0, 600),
    )
    title = fig._suptitle.get_text()
    assert "2 disabled sessions excluded" in title
    assert "other devices: 7" in title
    assert "sessions overlap" in title


def test_empty_night_renders_no_waveform_png_result() -> None:
    png = render_night(_timeline(night_start=None, lanes=[], sessions=[]), [], (0, 1))
    assert png.startswith(b"\x89PNG\r\n\x1a\n")


def test_nested_mask_on_spans_shade_only_outside_their_union_result() -> None:
    from snore.mcp.rendering import mask_off_stretches
    from snore.services.schemas import NightSpan

    timeline = _timeline(
        duration_seconds=1000.0,
        mask_on_spans=[
            NightSpan(session_id=1, offset_seconds=0, duration_seconds=800),
            NightSpan(session_id=2, offset_seconds=60, duration_seconds=120),
        ],
    )
    assert mask_off_stretches(timeline) == [(800.0, 1000.0)]
    fig = _build_night_figure(timeline, [("flow", _channel())], (0, 1000))
    assert len(fig.axes[1].patches) == 1


def test_unknown_mask_spans_shade_nothing_result() -> None:
    timeline = _timeline(mask_on_spans=None)
    fig = _build_night_figure(timeline, [("flow", _channel())], (0, 600))
    assert len(fig.axes[1].patches) == 0


def test_three_overlapping_mask_spans_merge_before_shading_result() -> None:
    from snore.mcp.rendering import mask_off_stretches
    from snore.services.schemas import NightSpan

    spans = [
        NightSpan(session_id=i, offset_seconds=start, duration_seconds=300)
        for i, start in ((1, 0), (2, 100), (3, 200))
    ]
    timeline = _timeline(duration_seconds=900.0, mask_on_spans=spans)
    assert mask_off_stretches(timeline) == [(500.0, 900.0)]


def test_unavailable_derived_large_leak_is_noted_on_image_result() -> None:
    from snore.mcp.rendering import LARGE_LEAK_UNAVAILABLE_NOTE

    timeline = _timeline(
        completeness=LaneCompleteness(
            derived_large_leak_truncated=False, derived_large_leak_unavailable=True
        )
    )
    fig = _build_night_figure(timeline, [], (0, 600))
    assert fig.axes[0].get_title(loc="right") == LARGE_LEAK_UNAVAILABLE_NOTE
