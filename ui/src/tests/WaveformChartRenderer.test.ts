import { describe, expect, it, vi, beforeEach } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import type uPlot from 'uplot'

// The real uPlot, subclassed only to record instances, so series/data reconciliation and the
// x scales are checked against what the renderer actually holds.
const live = vi.hoisted(() => ({ charts: [] as Array<{ series: unknown[]; data: unknown[] }> }))
vi.mock('uplot', async () => {
    const real = (await vi.importActual<{ default: typeof uPlot }>('uplot')).default
    class Recorded extends real {
        constructor(...args: ConstructorParameters<typeof real>) {
            super(...args)
            live.charts.push(this as never)
        }
    }
    return { default: Recorded }
})
vi.mock('@lucide/vue', () => ({ Loader2: { template: '<span />' } }))

import WaveformChart from '@/components/WaveformChart.vue'
import EventLanesChart from '@/components/EventLanesChart.vue'

type Live = uPlot
const latest = (): Live => live.charts.at(-1) as unknown as Live

beforeEach(() => {
    live.charts.length = 0
    // jsdom has no canvas; uPlot only needs a context that swallows draw calls.
    const ctx = new Proxy({} as Record<string, unknown>, {
        get: (t, k) => (k in t ? t[k as string] : () => ({ width: 0 })),
        set: (t, k, v) => ((t[k as string] = v), true),
    })
    HTMLCanvasElement.prototype.getContext = vi.fn(
        () => ctx,
    ) as unknown as typeof HTMLCanvasElement.prototype.getContext
    ;(globalThis as unknown as Record<string, unknown>).Path2D ??= class {
        moveTo() {}
        lineTo() {}
        rect() {}
        arc() {}
        closePath() {}
        addPath() {}
        bezierCurveTo() {}
    }
    window.matchMedia ??= vi.fn(() => ({
        matches: false,
        addEventListener() {},
        removeEventListener() {},
    })) as unknown as typeof window.matchMedia
    ;(globalThis as unknown as Record<string, unknown>).ResizeObserver = vi.fn(function (
        this: Record<string, unknown>,
    ) {
        this.observe = vi.fn()
        this.disconnect = vi.fn()
    })
})

const BASE = { unit: 'L/min', label: 'Flow', startEpoch: 1000 }
const ts = [0, 10, 20, 30]

const xRange = (): [number | undefined, number | undefined] => [
    latest().scales.x!.min,
    latest().scales.x!.max,
]

function expectInSync(): void {
    const u = latest()
    expect(u.series).toHaveLength(u.data.length)
}

describe('WaveformChart with the real uPlot', () => {
    it('test_overlap_count_changes_keep_series_matched_to_data_and_viewport', async () => {
        const window = { start: 5, end: 25 }
        const three = {
            timestamps: ts,
            values: [1, 2, 3, 4],
            extraValues: [
                [5, 6, 7, 8],
                [9, 9, 9, 9],
            ],
        }
        const wrapper = mount(WaveformChart, { props: { ...BASE, ...three, window } })
        expectInSync()
        expect(latest().series).toHaveLength(4)

        await wrapper.setProps({ timestamps: ts, values: [1, 2, 3, 4], extraValues: [] })
        expectInSync()
        expect(latest().series).toHaveLength(2)

        await wrapper.setProps(three)
        await flushPromises()
        expectInSync()
        expect(latest().series).toHaveLength(4)
        expect(xRange()).toEqual([1005, 1025])
    })

    it('test_empty_window_after_overlap_clears_every_series', async () => {
        const wrapper = mount(WaveformChart, {
            props: { ...BASE, timestamps: ts, values: [1, 2, 3, 4], extraValues: [[1, 1, 1, 1]] },
        })
        await wrapper.setProps({ timestamps: [], values: [], extraValues: [] })
        const u = latest()
        expect(u.series).toHaveLength(u.data.length)
        expect(u.data.every((col: ArrayLike<unknown>) => col.length === 0)).toBe(true)
    })

    it('test_rebuild_without_owned_window_keeps_the_viewport', async () => {
        const wrapper = mount(WaveformChart, {
            props: { ...BASE, timestamps: ts, values: [1, 2, 3, 4] },
        })
        latest().setScale('x', { min: 1010, max: 1020 })
        await flushPromises()
        await wrapper.setProps({ extraValues: [[1, 1, 1, 1]] })
        await flushPromises()
        expect(live.charts).toHaveLength(2)
        expect(xRange()).toEqual([1010, 1020])
    })

    it('test_switching_to_and_from_codes_rebuilds_the_paths_and_keeps_the_window', async () => {
        const window = { start: 10, end: 20 }
        const wrapper = mount(WaveformChart, {
            props: { ...BASE, timestamps: ts, values: [1, 2, 3, 4], window },
        })
        const continuous = latest().series[1]!.paths

        await wrapper.setProps({ categorical: true, values: [1, 3, 1, 3] })
        await flushPromises()
        expect(live.charts).toHaveLength(2)
        expect(latest().series[1]!.paths).not.toBe(continuous)
        expect(xRange()).toEqual([1010, 1020])

        await wrapper.setProps({ categorical: false, values: [1, 2, 3, 4] })
        await flushPromises()
        expect(live.charts).toHaveLength(3)
        expect(latest().series[1]!.paths).toBe(continuous)
        expect(xRange()).toEqual([1010, 1020])
    })

    it('test_codes_arriving_after_an_empty_unavailable_switch_draw_as_steps', async () => {
        const window = { start: 10, end: 20 }
        const wrapper = mount(WaveformChart, {
            props: { ...BASE, timestamps: ts, values: [1, 2, 3, 4], window },
        })
        const continuous = latest().series[1]!.paths

        await wrapper.setProps({
            categorical: true,
            resolution: 'unavailable',
            timestamps: [],
            values: [],
        })
        await flushPromises()
        await wrapper.setProps({ resolution: 'lossless', timestamps: ts, values: [1, 3, 1, 3] })
        await flushPromises()

        expect(latest().series[1]!.paths).not.toBe(continuous)
        expect(latest().data[1]).toEqual([1, 3, 1, 3])
        expect(xRange()).toEqual([1010, 1020])
    })

    it('test_extra_categorical_series_step_and_keep_gaps', () => {
        mount(WaveformChart, {
            props: {
                ...BASE,
                label: 'Trigger',
                categorical: true,
                timestamps: ts,
                values: [1, 1, null, 3],
                extraValues: [[1, 3, 3, null]],
            },
        })
        const [, first, extra] = latest().series
        expect(extra!.paths).toBeTypeOf('function')
        expect(extra!.paths).toBe(first!.paths)
        expect(latest().data[2]).toEqual([1, 3, 3, null])
    })

    it('test_trigger_cycle_after_too_dense_shows_exactly_the_requested_window', async () => {
        // Gurney's case: 303-308 s was requested but 302.96-308.04 s was shown, because the chart
        // that replaced the "too dense" note autoscaled to its fetched slice.
        const window = { start: 303, end: 308 }
        const wrapper = mount(WaveformChart, {
            props: {
                ...BASE,
                label: 'Trigger',
                categorical: true,
                resolution: 'unavailable',
                timestamps: [],
                values: [],
                window,
            },
        })
        await wrapper.setProps({
            resolution: 'native',
            timestamps: [302.96, 304, 306, 308.04],
            values: [1, 3, 1, 3],
        })
        await flushPromises()
        expect(xRange()).toEqual([1303, 1308])
        expect(wrapper.emitted('zoom')).toBeUndefined()
    })

    it('test_lanes_plot_area_lines_up_with_the_charts', async () => {
        mount(WaveformChart, { props: { ...BASE, timestamps: ts, values: [1, 2, 3, 4] } })
        const chart = latest()
        mount(EventLanesChart, {
            props: {
                lanes: [{ lane: 'OA', label: 'Obstructive Apnea', kind: 'flag', markers: [] }],
                startEpoch: 1000,
                durationSec: 30,
            },
        })
        const lanes = latest()
        await flushPromises()

        expect(lanes).not.toBe(chart)
        expect(lanes.bbox.left).toBe(chart.bbox.left)
        expect(lanes.bbox.width).toBe(chart.bbox.width)
    })

    it('test_double_click_asks_for_a_reset_instead_of_rescaling', async () => {
        const wrapper = mount(WaveformChart, {
            props: { ...BASE, timestamps: ts, values: [1, 2, 3, 4], window: { start: 5, end: 25 } },
        })
        await flushPromises()

        latest().over.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
        await flushPromises()

        expect(wrapper.emitted('reset')).toHaveLength(1)
        expect(xRange()).toEqual([1005, 1025])
        expect(wrapper.emitted('zoom')).toBeUndefined()
    })

    it('test_chart_whose_samples_stop_early_still_shows_the_whole_window', async () => {
        mount(WaveformChart, {
            props: {
                ...BASE,
                timestamps: [20, 50, 80],
                values: [1, 2, 3],
                window: { start: 0, end: 100 },
            },
        })
        await flushPromises()

        expect(xRange()).toEqual([1000, 1100])
    })

    it('test_double_click_on_another_chart_mid_drag_drops_every_pending_zoom', async () => {
        vi.useFakeTimers()
        try {
            const props = {
                ...BASE,
                timestamps: [0, 50, 100],
                values: [1, 2, 3],
                window: { start: 0, end: 100 },
            }
            const a = mount(WaveformChart, { props })
            const b = mount(WaveformChart, { props })
            await flushPromises()
            const owned = (w: typeof a) =>
                (live.charts as unknown as uPlot[]).filter((u) => w.element.contains(u.root)).at(-1)
            const [ua, ub] = [owned(a), owned(b)]
            // One drag moves both synced charts; each starts its own debounced zoom.
            ua!.setScale('x', { min: 1010, max: 1090 })
            ub!.setScale('x', { min: 1010, max: 1090 })
            await Promise.resolve()
            expect([ua!.scales.x.min, ub!.scales.x.max]).toEqual([1010, 1090])

            ub!.over.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
            vi.advanceTimersByTime(500)
            await Promise.resolve()

            expect(b.emitted('reset')).toHaveLength(1)
            expect(a.emitted('zoom')).toBeUndefined()
            expect(b.emitted('zoom')).toBeUndefined()
            for (const u of [ua!, ub!])
                expect([u.scales.x.min, u.scales.x.max]).toEqual([1000, 1100])
        } finally {
            vi.useRealTimers()
        }
    })

    it('test_owner_move_mid_drag_drops_the_pending_zoom', async () => {
        vi.useFakeTimers()
        try {
            const props = {
                ...BASE,
                timestamps: ts,
                values: [1, 2, 3, 4],
                window: { start: 0, end: 30 },
            }
            const w = mount(WaveformChart, { props })
            await flushPromises()
            latest().setScale('x', { min: 1010, max: 1020 })

            await w.setProps({ window: { start: 5, end: 25 } })
            vi.advanceTimersByTime(500)

            expect(w.emitted('zoom')).toBeUndefined()
            expect(xRange()).toEqual([1005, 1025])
        } finally {
            vi.useRealTimers()
        }
    })
})
