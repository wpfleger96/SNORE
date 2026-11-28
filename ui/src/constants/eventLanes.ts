/**
 * The event-lane contract (plan section 4), mirrored from `src/snore/services/event_lanes.py`.
 * The night timeline carries lanes already ordered and labelled; the Session page builds the
 * same lanes from its own events with this table. Colours are presentation and live here only.
 */
import type { EventItem, EventLane, LaneMarker } from '@/types'

interface LaneSpec {
    lane: string
    codes: string[]
    label: string
    kind: 'flag' | 'span'
    color: string
}

export const EVENT_LANES: LaneSpec[] = [
    { lane: 'PB', codes: ['PB'], label: 'Periodic Breathing', kind: 'span', color: '#6b7280' },
    { lane: 'LL', codes: ['LL'], label: 'Large Leak', kind: 'span', color: '#64748b' },
    {
        lane: 'CA',
        codes: ['CA', 'CAA'],
        label: 'Central / Clear Airway',
        kind: 'flag',
        color: '#2563eb',
    },
    { lane: 'MA', codes: ['MA'], label: 'Mixed Apnea', kind: 'flag', color: '#a855f7' },
    { lane: 'OA', codes: ['OA'], label: 'Obstructive Apnea', kind: 'flag', color: '#dc2626' },
    { lane: 'UA', codes: ['UA'], label: 'Unclassified Apnea', kind: 'flag', color: '#0d9488' },
    { lane: 'H', codes: ['H'], label: 'Hypopnea', kind: 'flag', color: '#eab308' },
    { lane: 'FL', codes: ['FL'], label: 'Flow Limitation', kind: 'flag', color: '#f97316' },
    { lane: 'RE', codes: ['RE'], label: 'RERA', kind: 'flag', color: '#22c55e' },
    { lane: 'VS', codes: ['VS'], label: 'Vibratory Snore', kind: 'flag', color: '#ec4899' },
    { lane: 'UC', codes: ['UC'], label: 'Unclassified', kind: 'flag', color: '#9ca3af' },
]

const FALLBACK_COLOR = '#9ca3af'

export function laneColor(lane: string): string {
    return EVENT_LANES.find((l) => l.lane === lane)?.color ?? FALLBACK_COLOR
}

/**
 * Fill the device's lanes (the night timeline's list, in its order) with one session's events.
 * Every lane stays, empty when the session has none of its codes. Flags sit at the annotation time
 * (start plus recorded duration), spans run from start for their duration, as on the timeline.
 */
export function sessionLanes(
    sessionId: number,
    deviceLanes: Pick<EventLane, 'lane' | 'label' | 'kind'>[],
    events: EventItem[],
): EventLane[] {
    return deviceLanes.map(({ lane, label, kind }) => {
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
        return { lane, label, kind, markers }
    })
}
