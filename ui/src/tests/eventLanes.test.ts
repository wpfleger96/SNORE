// @vitest-environment node
import { describe, expect, it } from 'vitest'
import {
    EVENT_LANES,
    derivedLargeLeakMarker,
    laneColor,
    largeLeakLaneBands,
    sessionLanes,
} from '@/constants/eventLanes'
import { EVENT_COLORS, EVENT_SOLID_COLORS } from '@/types'
import type { EventItem } from '@/types'

function evt(
    event_type: string,
    offset_seconds: number,
    duration_seconds: number | null,
): EventItem {
    return { id: offset_seconds, event_type, offset_seconds, duration_seconds, start_time: 0 }
}

describe('EVENT_LANES', () => {
    it('test_order_and_kinds_match_the_contract', () => {
        expect(EVENT_LANES.map((l) => [l.lane, l.kind])).toEqual([
            ['PB', 'span'],
            ['LL', 'span'],
            ['CA', 'flag'],
            ['MA', 'flag'],
            ['OA', 'flag'],
            ['UA', 'flag'],
            ['H', 'flag'],
            ['FL', 'flag'],
            ['RE', 'flag'],
            ['VS', 'flag'],
            ['UC', 'flag'],
        ])
    })

    it('test_lane_colour_is_its_event_colour', () => {
        expect(laneColor('OA')).toBe(EVENT_SOLID_COLORS.OA)
        expect(laneColor('CA')).toBe(EVENT_SOLID_COLORS.CA)
    })

    it('test_every_coloured_event_type_has_exactly_one_lane', () => {
        for (const code of Object.keys(EVENT_COLORS)) {
            expect(EVENT_LANES.filter((l) => l.codes.includes(code))).toHaveLength(1)
        }
    })

    it('test_unknown_lane_gets_a_fallback_colour', () => {
        expect(laneColor('ZZ')).toBe(EVENT_SOLID_COLORS.UC)
    })
})

const DEVICE_LANES = EVENT_LANES.filter((l) => ['CA', 'OA', 'UA', 'H'].includes(l.lane))

describe('sessionLanes', () => {
    it('test_flag_sits_at_start_plus_duration_and_null_duration_at_start', () => {
        const lanes = sessionLanes(3, DEVICE_LANES, [evt('OA', 100, 12), evt('H', 200, null)])

        expect(lanes.find((l) => l.lane === 'OA')!.markers[0]!.offset_seconds).toBe(112)
        expect(lanes.find((l) => l.lane === 'H')!.markers[0]!.offset_seconds).toBe(200)
    })

    it('test_device_lanes_are_kept_empty_in_device_order', () => {
        const lanes = sessionLanes(3, DEVICE_LANES, [evt('OA', 100, 12)])

        expect(lanes.map((l) => [l.lane, l.markers.length])).toEqual([
            ['CA', 0],
            ['OA', 1],
            ['UA', 0],
            ['H', 0],
        ])
    })

    it('test_caa_lands_in_the_ca_lane_keeping_its_code', () => {
        const [lane] = sessionLanes(3, DEVICE_LANES, [evt('CAA', 50, 10)])

        expect(lane!.lane).toBe('CA')
        expect(lane!.markers[0]!.event_type).toBe('CAA')
    })

    it('test_span_starts_at_event_start', () => {
        const [lane] = sessionLanes(3, EVENT_LANES.slice(0, 1), [evt('PB', 300, 120)])

        expect(lane!.markers[0]).toMatchObject({
            kind: 'span',
            offset_seconds: 300,
            duration_seconds: 120,
        })
    })

    it('test_no_derived_spans_adds_no_large_leak_row', () => {
        const rows = sessionLanes(1, [{ lane: 'OA', label: 'Obstructive Apnea', kind: 'flag' }], [])
        expect(rows.map((l) => l.lane)).toEqual(['OA'])
    })

    it('test_device_large_leak_wins_over_derived_spans', () => {
        const rows = sessionLanes(
            1,
            [{ lane: 'LL', label: 'Large Leak', kind: 'span' }],
            [
                { id: 1, event_type: 'LL', offset_seconds: 5, duration_seconds: 9, start_time: 0 },
            ] as never,
            [derivedLargeLeakMarker(1, 30, 40)],
        )
        expect(rows[0]!.markers.map((m) => m.source)).toEqual(['device'])
    })
})

describe('largeLeakLaneBands', () => {
    it('test_bands_follow_the_large_leak_lane_only', () => {
        const lanes = [
            {
                lane: 'OA',
                label: 'OA',
                kind: 'span',
                markers: [{ offset_seconds: 5, duration_seconds: 10 }],
            },
            {
                lane: 'LL',
                label: 'Large Leak',
                kind: 'span',
                markers: [
                    { offset_seconds: 100, duration_seconds: 60 },
                    { offset_seconds: 300, duration_seconds: null },
                ],
            },
        ] as never
        expect(largeLeakLaneBands(lanes)).toEqual([
            { start: 100, end: 160 },
            { start: 300, end: 300 },
        ])
    })

    it('test_no_large_leak_lane_means_no_bands', () => {
        expect(largeLeakLaneBands([])).toEqual([])
    })
})
