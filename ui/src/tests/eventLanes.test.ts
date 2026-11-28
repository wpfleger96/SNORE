// @vitest-environment node
import { describe, expect, it } from 'vitest'
import { EVENT_LANES, laneColor, sessionLanes } from '@/constants/eventLanes'
import { EVENT_COLORS } from '@/types'
import type { EventItem } from '@/types'

function evt(
    event_type: string,
    offset_seconds: number,
    duration_seconds: number | null,
): EventItem {
    return { id: offset_seconds, event_type, offset_seconds, duration_seconds, start_time: 0 }
}

describe('EVENT_LANES', () => {
    it('test_order_kinds_and_colours_match_the_contract', () => {
        expect(EVENT_LANES.map((l) => [l.lane, l.kind, l.color])).toEqual([
            ['PB', 'span', '#6b7280'],
            ['LL', 'span', '#64748b'],
            ['CA', 'flag', '#2563eb'],
            ['MA', 'flag', '#a855f7'],
            ['OA', 'flag', '#dc2626'],
            ['UA', 'flag', '#0d9488'],
            ['H', 'flag', '#eab308'],
            ['FL', 'flag', '#f97316'],
            ['RE', 'flag', '#22c55e'],
            ['VS', 'flag', '#ec4899'],
            ['UC', 'flag', '#9ca3af'],
        ])
    })

    it('test_every_coloured_event_type_has_exactly_one_lane', () => {
        for (const code of Object.keys(EVENT_COLORS)) {
            expect(EVENT_LANES.filter((l) => l.codes.includes(code))).toHaveLength(1)
        }
    })

    it('test_unknown_lane_gets_a_fallback_colour', () => {
        expect(laneColor('ZZ')).toBe('#9ca3af')
    })
})

describe('sessionLanes', () => {
    it('test_flag_sits_at_start_plus_duration_and_null_duration_at_start', () => {
        const lanes = sessionLanes(3, [evt('OA', 100, 12), evt('H', 200, null)])

        expect(lanes.map((l) => l.lane)).toEqual(['OA', 'H'])
        expect(lanes[0]!.markers[0]!.offset_seconds).toBe(112)
        expect(lanes[1]!.markers[0]!.offset_seconds).toBe(200)
    })

    it('test_caa_lands_in_the_ca_lane_keeping_its_code', () => {
        const [lane] = sessionLanes(3, [evt('CAA', 50, 10)])

        expect(lane!.lane).toBe('CA')
        expect(lane!.markers[0]!.event_type).toBe('CAA')
    })

    it('test_span_starts_at_event_start', () => {
        const [lane] = sessionLanes(3, [evt('PB', 300, 120)])

        expect(lane!.markers[0]).toMatchObject({
            kind: 'span',
            offset_seconds: 300,
            duration_seconds: 120,
        })
    })
})
