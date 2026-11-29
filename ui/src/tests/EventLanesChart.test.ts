import { describe, expect, it, vi, beforeEach } from 'vitest'
import { mount } from '@vue/test-utils'
import { EVENT_SOLID_COLORS, type EventLane } from '@/types'

const mockState = vi.hoisted(() => ({
    opts: null as Record<string, unknown> | null,
    chart: null as Record<string, unknown> | null,
}))

// A uPlot stand-in whose x positions equal epoch seconds, so drawn rects read as times.
vi.mock('uplot', () => {
    function UPlotMock(this: Record<string, unknown>, opts: Record<string, unknown>) {
        const hooks = (opts.hooks ?? {}) as { setScale?: Array<(u: unknown, k: string) => void> }
        this.bbox = { left: 0, top: 0, width: 1000, height: 200 }
        this.scales = { x: { min: 0, max: 1000 } }
        this.cursor = { left: null, top: null }
        this.height = 100
        this.valToPos = (v: number) => v
        this.destroy = vi.fn()
        this.setSize = vi.fn()
        this.setScale = vi.fn(function (this: Record<string, unknown>, key: string, r: object) {
            ;(this.scales as Record<string, object>)[key] = r
            for (const h of hooks.setScale ?? []) h(this, key)
        })
        const ctx = {
            rects: [] as Array<{ x: number; w: number; fill: unknown }>,
            fillStyle: '' as unknown,
            save() {},
            restore() {},
            beginPath() {},
            moveTo() {},
            lineTo() {},
            stroke() {},
            rect() {},
            clip() {},
            fillText() {},
            createPattern: () => 'hatch-pattern',
            fillRect(x: number, _y: number, w: number) {
                ctx.rects.push({ x, w, fill: ctx.fillStyle })
            },
        }
        this.ctx = ctx
        mockState.opts = opts
        mockState.chart = this
        for (const h of hooks.setScale ?? []) h(this, 'x')
    }
    ;(UPlotMock as unknown as Record<string, unknown>).pxRatio = 1
    return { default: UPlotMock }
})

vi.mock('@/composables/useDarkMode', async () => {
    const { ref } = await vi.importActual<typeof import('vue')>('vue')
    return { useDarkMode: () => ({ isDark: ref(false) }) }
})

vi.mock('@/utils/formatting', () => ({ formatWallClockTime: (v: number) => `t${v}` }))

beforeEach(() => {
    ;(globalThis as unknown as Record<string, unknown>).ResizeObserver = vi.fn(function (
        this: Record<string, unknown>,
    ) {
        this.observe = vi.fn()
        this.disconnect = vi.fn()
    })
    // jsdom has no canvas 2D context; the hatch tile falls back to a pattern from the mock ctx.
    HTMLCanvasElement.prototype.getContext = vi.fn(() => ({
        beginPath() {},
        moveTo() {},
        lineTo() {},
        stroke() {},
    })) as unknown as typeof HTMLCanvasElement.prototype.getContext
})

import EventLanesChart from '@/components/EventLanesChart.vue'

const LANES: EventLane[] = [
    {
        lane: 'LL',
        label: 'Large Leak',
        kind: 'span',
        markers: [
            {
                session_id: 1,
                event_type: 'LL',
                kind: 'span',
                offset_seconds: 900,
                duration_seconds: 300, // runs past the 1000 s view edge
                source: 'derived',
            },
        ],
    },
    {
        lane: 'CA',
        label: 'Central / Clear Airway',
        kind: 'flag',
        markers: [
            {
                session_id: 1,
                event_type: 'CAA',
                kind: 'flag',
                offset_seconds: 100,
                duration_seconds: 12,
                source: 'device',
            },
        ],
    },
    { lane: 'OA', label: 'Obstructive Apnea', kind: 'flag', markers: [] },
]

function mountLanes() {
    return mount(EventLanesChart, { props: { lanes: LANES, startEpoch: 0, durationSec: 1000 } })
}

function draw() {
    const chart = mockState.chart as unknown as {
        ctx: { rects: Array<{ x: number; w: number; fill: unknown }> }
    }
    const hooks = mockState.opts!.hooks as { draw: Array<(u: unknown) => void> }
    hooks.draw[0]!(chart)
    return chart.ctx.rects
}

describe('EventLanesChart', () => {
    it('test_one_row_per_lane_including_empty_lanes', () => {
        mountLanes()

        // 3 rows of 18 px plus padding.
        expect(mockState.opts!.height).toBe(3 * 18 + 8)
    })

    it('test_flag_is_a_tick_and_span_is_clipped_bar', () => {
        mountLanes()

        const rects = draw()
        const span = rects.find((r) => r.x === 900)!
        const tick = rects.find((r) => r.x < 900)!
        expect(span.w).toBe(300) // drawn even though it crosses the view edge; the row clip trims it
        expect(tick.x).toBe(99)
        expect(tick.w).toBe(2)
    })

    it('test_derived_large_leak_is_hatched_and_device_flags_solid', () => {
        mountLanes()

        const rects = draw()
        expect(rects.find((r) => r.x === 900)!.fill).toBe('hatch-pattern')
        expect(rects.find((r) => r.x === 99)!.fill).toBe(EVENT_SOLID_COLORS.CA)
    })

    it('test_tooltip_names_the_original_code_time_and_duration', async () => {
        const wrapper = mountLanes()
        const chart = mockState.chart as unknown as { cursor: { left: number; top: number } }
        chart.cursor = { left: 100, top: 18 + 5 } // second row, on the CAA tick
        ;(mockState.opts!.hooks as { setCursor: Array<(u: unknown) => void> }).setCursor[0]!(chart)
        await wrapper.vm.$nextTick()

        expect(wrapper.text()).toContain('CAA at t100, 12 s')
    })

    it('test_drag_zoom_emits_night_offsets', async () => {
        vi.useFakeTimers()
        const wrapper = mount(EventLanesChart, {
            props: { lanes: LANES, startEpoch: 5000, durationSec: 1000 },
        })
        const chart = mockState.chart as unknown as {
            setScale: (k: string, r: { min: number; max: number }) => void
        }
        chart.setScale('x', { min: 5100, max: 5200 })
        vi.runAllTimers()
        vi.useRealTimers()

        expect(wrapper.emitted('zoom')).toEqual([[100, 200]])
    })

    it('test_window_prop_moves_the_view_without_emitting', async () => {
        vi.useFakeTimers()
        const wrapper = mountLanes()
        await wrapper.setProps({ window: { start: 10, end: 60 } })
        vi.runAllTimers()
        vi.useRealTimers()

        expect((mockState.chart as { scales: { x: object } }).scales.x).toEqual({
            min: 10,
            max: 60,
        })
        expect(wrapper.emitted('zoom')).toBeUndefined()
    })

    it('test_lanes_arriving_after_a_zoom_render_the_current_window', async () => {
        const wrapper = mountLanes()
        await wrapper.setProps({ window: { start: 200, end: 260 } })
        await wrapper.setProps({ lanes: [...LANES] })

        expect((mockState.chart as { scales: { x: object } }).scales.x).toEqual({
            min: 200,
            max: 260,
        })
        expect(wrapper.emitted('zoom')).toBeUndefined()
    })
})
