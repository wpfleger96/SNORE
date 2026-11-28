"""Presentation-only renderer for MCP waveform responses.

Converts an already-computed ``WaveformWindow`` DTO into a PNG byte string.
No database access, no domain computation — pure visual presentation over
an in-memory DTO.  Uses matplotlib's OO API exclusively (no pyplot) so there
is no global figure state and the module is safe to import in any thread or
async context.
"""

from __future__ import annotations

import io

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from snore.mcp.schemas import localize_wall_clock
from snore.services.breath.dtos import CATEGORICAL_WAVEFORM_CHANNELS

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from snore.services.breath_service import WaveformWindow
    from snore.services.schemas import NightChannel, NightTimeline


def _build_suptitle(window: WaveformWindow) -> str:
    """Build the figure suptitle string for a waveform window.

    Pure helper — no side effects, no imports.  Extracts the title construction
    so it can be tested directly without rendering a full PNG.
    """
    if window.session_id > 0:
        wall_clock_str = localize_wall_clock(
            window.session_start_wall_clock,
            window.timezone_status,
            window.timezone_name,
        )
        title_parts = [
            f"Session {window.session_id}",
            wall_clock_str,
            f"{window.window_start_offset:.0f}–{window.window_end_offset:.0f} s",
        ]
    else:
        title_parts = [
            "no session",
            f"{window.window_start_offset:.0f}–{window.window_end_offset:.0f} s",
        ]

    if window.missing_channels:
        title_parts.append(
            "missing: " + ", ".join(str(ch) for ch in window.missing_channels)
        )

    return "  |  ".join(title_parts)


# Descriptive y-axis labels for channels where the default "type (unit)" string
# would omit important signal-processing context.  Unmapped channels fall back to
# the default f"{channel_type} ({unit})" format.
_CHANNEL_LABELS: dict[str, str] = {
    # Both pressure channels are 0.5 Hz duty-cycle averages from PLD.edf — the
    # rendered value reads ~time-weighted mean of IPAP/EPAP, not the instantaneous
    # bilevel square wave.  The label makes this explicit so readers don't mistake
    # the trace for the instantaneous delivered pressure.
    "pressure": "mask pressure (cmH2O, 0.5 Hz avg)",
    "therapy_pressure": "therapy pressure (cmH2O, 0.5 Hz avg)",
    "pressure_hr": "mask pressure (cmH2O, 25 Hz)",
    "trigger_cycle": "trigger/cycle code (raw)",
}


def _build_figure(window: WaveformWindow) -> Figure:
    """Lay out a ``WaveformWindow`` as a matplotlib figure.

    Layout: one subplot per channel, stacked vertically.  An empty-channel
    window (``session_id == 0`` or no channels) produces a single panel with a
    centered "No waveform data" label.  Categorical channels are drawn as
    steps holding each code until the next sample, with integer y ticks.
    """
    from matplotlib.figure import Figure  # noqa: PLC0415
    from matplotlib.ticker import MaxNLocator  # noqa: PLC0415

    channels = window.channels
    n = len(channels)

    if n == 0:
        fig: Figure = Figure(figsize=(12.0, 4.0), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            "No waveform data",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=14,
        )
    else:
        fig = Figure(figsize=(12.0, max(4.0, 2.5 * n)), dpi=100)
        for idx, ch in enumerate(channels, start=1):
            ax = fig.add_subplot(n, 1, idx)
            categorical = ch.channel_type in CATEGORICAL_WAVEFORM_CHANNELS
            ax.plot(
                ch.offset_seconds,
                ch.values,
                linewidth=0.8,
                drawstyle="steps-post" if categorical else "default",
            )
            if categorical:
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))

            y_label = _CHANNEL_LABELS.get(
                ch.channel_type,
                f"{ch.channel_type} ({ch.unit})" if ch.unit else ch.channel_type,
            )
            ax.set_ylabel(y_label, fontsize=8)
            ax.tick_params(labelsize=7)

            if ch.is_downsampled:
                method = "run starts" if categorical else "LTTB"
                ax.set_title(
                    f"{method} {len(ch.values)}/{ch.original_sample_count}",
                    loc="right",
                    fontsize=7,
                )

            if idx == n:
                ax.set_xlabel("Offset from session start (s)", fontsize=8)

    fig.suptitle(_build_suptitle(window), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def render_waveform_window(window: WaveformWindow) -> bytes:
    """Render a ``WaveformWindow`` DTO as a PNG and return the raw bytes.

    Args:
        window: A fully-computed ``WaveformWindow`` from ``compute_waveform_window``.

    Returns:
        Raw PNG bytes (always starts with the PNG magic ``\\x89PNG\\r\\n\\x1a\\n``).
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415

    buf = io.BytesIO()
    canvas = FigureCanvasAgg(_build_figure(window))
    canvas.print_png(buf)  # type: ignore[no-untyped-call]
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Whole-night chart (render_night)
# ---------------------------------------------------------------------------

# Solid lane colours, the same values as the web UI's EVENT_SOLID_COLORS.
LANE_COLORS: dict[str, str] = {
    "PB": "#6b7280",
    "LL": "#64748b",
    "CA": "#2563eb",
    "MA": "#a855f7",
    "OA": "#dc2626",
    "UA": "#0d9488",
    "H": "#eab308",
    "FL": "#f97316",
    "RE": "#22c55e",
    "VS": "#ec4899",
    "UC": "#9ca3af",
}

LARGE_LEAK_UNAVAILABLE_NOTE = "Derived Large Leak unavailable: leak data unreadable"
UNREADABLE_NOTE = "data unreadable for this night"
UNAVAILABLE_NOTE = "too dense for this window; narrow the window or use render_window"


def _night_title(timeline: NightTimeline) -> str:
    parts = [f"Night of {timeline.date}", f"device {timeline.device_id}"]
    if timeline.other_device_ids:
        parts.append(
            "other devices: " + ", ".join(str(d) for d in timeline.other_device_ids)
        )
    if timeline.overlaps:
        parts.append("sessions overlap")
    if timeline.excluded_session_count:
        parts.append(f"{timeline.excluded_session_count} disabled sessions excluded")
    return "  |  ".join(parts)


def mask_off_stretches(timeline: NightTimeline) -> list[tuple[float, float]]:
    """Night time outside every mask-on span; nothing when the spans are unknown."""
    if timeline.mask_on_spans is None:
        return []
    gaps = []
    cursor = 0.0
    for span in sorted(timeline.mask_on_spans, key=lambda s: s.offset_seconds):
        if span.offset_seconds > cursor:
            gaps.append((cursor, span.offset_seconds))
        cursor = max(cursor, span.offset_seconds + span.duration_seconds)
    if timeline.duration_seconds > cursor:
        gaps.append((cursor, timeline.duration_seconds))
    return gaps


def _build_night_figure(
    timeline: NightTimeline,
    channels: Sequence[tuple[str, NightChannel | None]],
    window: tuple[float, float],
) -> Figure:
    """Lane panel on top, then one panel per channel, on wall-clock time."""
    from matplotlib.dates import DateFormatter  # noqa: PLC0415
    from matplotlib.figure import Figure  # noqa: PLC0415
    from matplotlib.ticker import MaxNLocator  # noqa: PLC0415

    if timeline.night_start is None:
        fig: Figure = Figure(figsize=(14.0, 4.0), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            "No waveform data",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=14,
        )
        fig.suptitle(_night_title(timeline), fontsize=9)
        return fig

    start = timeline.night_start

    def at(offset: float) -> datetime:
        return start + timedelta(seconds=offset)

    lanes = timeline.lanes
    heights = [max(1.0, 0.3 * len(lanes))] + [2.0] * len(channels)
    fig = Figure(figsize=(14.0, 1.0 + sum(heights)), dpi=100)
    axes = fig.subplots(
        len(heights),
        1,
        sharex=True,
        gridspec_kw={"height_ratios": heights},
        squeeze=False,
    )[:, 0]
    lane_ax = axes[0]
    for row, lane in enumerate(lanes):
        y = len(lanes) - 1 - row
        color = LANE_COLORS.get(lane.lane, "#000000")
        for m in lane.markers:
            if m.kind == "flag":
                lane_ax.vlines(
                    at(m.offset_seconds), y - 0.4, y + 0.4, color=color, linewidth=1.0
                )
            else:
                lane_ax.barh(
                    y,
                    timedelta(seconds=m.duration_seconds or 0.0),
                    left=at(m.offset_seconds),
                    height=0.8,
                    color=color,
                    alpha=1.0 if m.source == "device" else 0.5,
                )
    lane_ax.set_yticks(
        range(len(lanes)), [lane.label for lane in reversed(lanes)], fontsize=7
    )
    lane_ax.set_ylim(-0.5, max(len(lanes), 1) - 0.5)
    lane_ax.set_title("Event flags", loc="left", fontsize=8)
    if timeline.completeness.derived_large_leak_unavailable:
        lane_ax.set_title(LARGE_LEAK_UNAVAILABLE_NOTE, loc="right", fontsize=8)

    mask_off = mask_off_stretches(timeline)
    for ax, (name, channel) in zip(axes[1:], channels, strict=True):
        for lo, hi in mask_off:
            ax.axvspan(at(lo), at(hi), color="#e5e7eb", linewidth=0)
        ax.set_ylabel(_CHANNEL_LABELS.get(name, name), fontsize=7)
        ax.tick_params(labelsize=7)
        if channel is None:
            ax.text(
                0.5,
                0.5,
                UNREADABLE_NOTE,
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=9,
            )
            continue
        for segment in channel.segments:
            xs = [at(t) for t in segment.timestamps]
            ys = [float("nan") if v is None else v for v in segment.values]
            ax.plot(
                xs,
                ys,
                linewidth=0.6,
                color="C0",
                drawstyle="steps-post" if channel.categorical else "default",
            )
        if channel.categorical:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if channel.thinning == "unavailable":
            ax.text(
                0.5,
                0.5,
                UNAVAILABLE_NOTE,
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=9,
            )
        if name not in _CHANNEL_LABELS and channel.unit:
            ax.set_ylabel(f"{name} ({channel.unit})", fontsize=7)
    axes[-1].set_xlim(at(window[0]), at(window[1]))
    axes[-1].xaxis.set_major_formatter(DateFormatter("%H:%M"))  # type: ignore[no-untyped-call]
    fig.suptitle(_night_title(timeline), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def render_night(
    timeline: NightTimeline,
    channels: Sequence[tuple[str, NightChannel | None]],
    window: tuple[float, float],
) -> bytes:
    """Render a night as a PNG: event lanes, then stacked channels."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415

    buf = io.BytesIO()
    FigureCanvasAgg(_build_night_figure(timeline, channels, window)).print_png(buf)  # type: ignore[no-untyped-call]
    return buf.getvalue()
