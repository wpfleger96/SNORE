/**
 * The event-lane contract (plan section 4), mirrored from `src/snore/services/event_lanes.py`.
 * The night timeline carries lanes already ordered and labelled; the Session page builds the
 * same lanes from its own events with this table. Lane colours are the event colours.
 */
import {
    EVENT_SOLID_COLORS,
    type ChartBand,
    type EventItem,
    type EventLane,
    type LaneMarker,
} from '@/types'

interface LaneSpec {
    lane: string
    codes: string[]
    label: string
    kind: 'flag' | 'span'
}

export const EVENT_LANES: LaneSpec[] = [
    { lane: 'PB', codes: ['PB'], label: 'Periodic Breathing', kind: 'span' },
    { lane: 'LL', codes: ['LL'], label: 'Large Leak', kind: 'span' },
    {
        lane: 'CA',
        codes: ['CA', 'CAA'],
        label: 'Central / Clear Airway',
        kind: 'flag',
    },
    { lane: 'MA', codes: ['MA'], label: 'Mixed Apnea', kind: 'flag' },
    { lane: 'OA', codes: ['OA'], label: 'Obstructive Apnea', kind: 'flag' },
    { lane: 'UA', codes: ['UA'], label: 'Unclassified Apnea', kind: 'flag' },
    { lane: 'H', codes: ['H'], label: 'Hypopnea', kind: 'flag' },
    { lane: 'FL', codes: ['FL'], label: 'Flow Limitation', kind: 'flag' },
    { lane: 'RE', codes: ['RE'], label: 'RERA', kind: 'flag' },
    { lane: 'VS', codes: ['VS'], label: 'Vibratory Snore', kind: 'flag' },
    { lane: 'UC', codes: ['UC'], label: 'Unclassified', kind: 'flag' },
]

export const DERIVED_LARGE_LEAK_UNAVAILABLE = 'Derived Large Leak unavailable: leak data unreadable'

export function laneColor(lane: string): string {
    return EVENT_SOLID_COLORS[lane] ?? EVENT_SOLID_COLORS.UC!
}

/**
 * Fill the device's lanes (the night timeline's list, in its order) with one session's markers.
 * Every lane stays, empty when the session has none of its codes. Device events become flags at
 * the annotation time (start plus recorded duration) or spans from their start. `derivedLargeLeak`
 * are SNORE's leak-redline spans for this session, in session-relative seconds; they are dropped
 * when the device recorded Large Leak itself, whose scoring wins (plan section 4).
 */
export function sessionLanes(
    sessionId: number,
    deviceLanes: Pick<EventLane, 'lane' | 'label' | 'kind'>[],
    events: EventItem[],
    derivedLargeLeak: LaneMarker[] = [],
): EventLane[] {
    const deviceLargeLeak = events.some((e) => e.event_type === 'LL')
    // Derived spans need the Large Leak row even when the device's lane list has none (a night of
    // disabled sessions only); it goes in at its contract position.
    let rows = deviceLanes
    if (derivedLargeLeak.length && !rows.some((l) => l.lane === 'LL')) {
        const rank = (lane: string) => EVENT_LANES.findIndex((l) => l.lane === lane)
        const ll = EVENT_LANES[rank('LL')]!
        const at = rows.findIndex((l) => rank(l.lane) > rank('LL'))
        rows = at < 0 ? [...rows, ll] : [...rows.slice(0, at), ll, ...rows.slice(at)]
    }
    return rows.map(({ lane, label, kind }) => {
        const codes = EVENT_LANES.find((l) => l.lane === lane)?.codes ?? [lane]
        const markers: LaneMarker[] = events
            .filter((e) => codes.includes(e.event_type))
            .map((e) => ({
                session_id: sessionId,
                event_type: e.event_type,
                kind,
                offset_seconds:
                    kind === 'flag'
                        ? e.offset_seconds + (e.duration_seconds ?? 0)
                        : e.offset_seconds,
                duration_seconds: e.duration_seconds ?? null,
                source: 'device',
            }))
        if (lane === 'LL' && !deviceLargeLeak) markers.push(...derivedLargeLeak)
        return { lane, label, kind, markers }
    })
}

/** A derived Large Leak span, as a lane marker, in seconds from the session start. */
export function derivedLargeLeakMarker(
    sessionId: number,
    offsetSeconds: number,
    durationSeconds: number,
): LaneMarker {
    return {
        session_id: sessionId,
        event_type: 'LL',
        kind: 'span',
        offset_seconds: offsetSeconds,
        duration_seconds: durationSeconds,
        source: 'derived',
    }
}

/** The leak chart's gray bands: the Large Leak lane's spans, device and derived alike. */
export function largeLeakLaneBands(lanes: EventLane[]): ChartBand[] {
    return (lanes.find((l) => l.lane === 'LL')?.markers ?? []).map((m) => ({
        start: m.offset_seconds,
        end: m.offset_seconds + (m.duration_seconds ?? 0),
    }))
}
