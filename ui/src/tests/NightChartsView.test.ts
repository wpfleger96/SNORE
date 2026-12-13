import { describe, expect, it, vi, beforeEach } from 'vitest'
import { defineComponent, h } from 'vue'
import { flushPromises, mount } from '@vue/test-utils'
import type { NightChannel, NightTimeline } from '@/types'

vi.mock('@/api/days')

// Chart stand-ins that record their props.
vi.mock('@/components/WaveformChart.vue', () => ({
    default: defineComponent({
        name: 'WaveformChart',
        props: [
            'timestamps',
            'values',
            'extraValues',
            'unit',
            'label',
            'categorical',
            'waveformType',
            'resolution',
            'window',
        ],
        emits: ['zoom', 'reset'],
        setup(props) {
            return () => h('div', { class: 'chart-stub', 'data-type': props.waveformType })
        },
    }),
}))
vi.mock('@/components/EventLanesChart.vue', () => ({
    default: defineComponent({
        name: 'EventLanesChart',
        props: ['lanes', 'window'],
        emits: ['zoom', 'reset'],
        setup() {
            return () => h('div', { class: 'lanes-stub' })
        },
    }),
}))

// Controllable IntersectionObserver: tests decide which charts scroll into view.
let observed: Array<{ el: Element; cb: IntersectionObserverCallback }> = []
function reveal(index: number, isIntersecting = true): void {
    const o = observed[index]!
    o.cb(
        [{ isIntersecting, target: o.el } as IntersectionObserverEntry],
        {} as IntersectionObserver,
    )
}

beforeEach(() => {
    vi.resetAllMocks()
    observed = []
    ;(globalThis as unknown as Record<string, unknown>).IntersectionObserver = vi.fn(function (
        this: Record<string, unknown>,
        cb: IntersectionObserverCallback,
    ) {
        this.observe = (el: Element) => observed.push({ el, cb })
        this.disconnect = vi.fn()
    })
})

import { getNightWaveform } from '@/api/days'
import NightChartsView from '@/components/NightChartsView.vue'
import { createWaveformCacheRegistry } from '@/utils/waveformCache'
import { MAX_CACHED_CHUNKS } from '@/constants/waveform'

function timeline(overrides: Partial<NightTimeline> = {}): NightTimeline {
    return {
        date: '2026-05-17',
        device_id: 3,
        other_device_ids: [],
        night_start: '2026-05-17T22:00:00',
        duration_seconds: 30000,
        sessions: [],
        excluded_session_count: 0,
        overlaps: [],
        mask_on_spans: null,
        lanes: [],
        completeness: {
            derived_large_leak_truncated: false,
            derived_large_leak_unavailable: false,
        },
        channels: ['flow', 'leak', 'trigger_cycle'],
        ...overrides,
    }
}

function channel(
    segments: NightChannel['segments'],
    thinning: NightChannel['thinning'] = 'none',
): NightChannel {
    return {
        device_id: 3,
        unit: 'L/min',
        sample_rate: 25,
        categorical: false,
        segments,
        total_samples: 3,
        returned_samples: 3,
        thinning,
        too_dense: false,
    }
}

const ONE_LANE = timeline({
    lanes: [{ lane: 'OA', label: 'Obstructive', kind: 'flag', markers: [] }],
})

function mountView(t = timeline()) {
    return mount(NightChartsView, {
        props: { timeline: t, deviceId: 3, cacheRegistry: createWaveformCacheRegistry() },
    })
}

describe('NightChartsView', () => {
    it('test_one_chart_per_channel_and_no_fetch_until_visible', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            channel([{ session_id: 1, timestamps: [0, 1, 2], values: [1, 2, 3] }]),
        )
        const wrapper = mountView()
        await flushPromises()

        expect(observed).toHaveLength(3)
        expect(getNightWaveform).not.toHaveBeenCalled()

        reveal(0)
        await flushPromises()

        expect(getNightWaveform).toHaveBeenCalledTimes(1)
        expect(vi.mocked(getNightWaveform).mock.calls[0]!.slice(0, 3)).toEqual([
            '2026-05-17',
            'flow',
            { device_id: 3, max_points: 2000 },
        ])
        expect(wrapper.findAll('.chart-stub')).toHaveLength(1)
    })

    it('test_zoom_refetches_visible_charts_and_late_chart_joins_current_window', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            // LTTB-thinned, so a 60 s zoom is too sparse to serve from the overview.
            channel([{ session_id: 1, timestamps: [0, 15000, 30000], values: [1, 2, 3] }], 'lttb'),
        )
        const wrapper = mountView(ONE_LANE)
        reveal(0)
        await flushPromises()

        wrapper.findComponent({ name: 'WaveformChart' }).vm.$emit('zoom', 1000, 1060)
        await flushPromises()

        const flowCalls = vi.mocked(getNightWaveform).mock.calls.filter((c) => c[1] === 'flow')
        expect(flowCalls.at(-1)![2]).toMatchObject({
            device_id: 3,
            start_seconds: expect.any(Number),
        })

        // The leak chart scrolls in after the zoom: it asks for the zoomed window, not the night.
        reveal(1)
        await flushPromises()
        const leak = vi.mocked(getNightWaveform).mock.calls.find((c) => c[1] === 'leak')!
        expect(leak[2].start_seconds).toBeLessThanOrEqual(1000)
        expect(leak[2].end_seconds).toBeGreaterThanOrEqual(1060)
        expect(leak[2].end_seconds! - leak[2].start_seconds!).toBeLessThan(1000)
        const charts = wrapper.findAllComponents({ name: 'WaveformChart' })
        expect(charts.map((c) => c.props('window'))).toEqual([
            { start: 1000, end: 1060 },
            { start: 1000, end: 1060 },
        ])
        expect(wrapper.findComponent({ name: 'EventLanesChart' }).props('window')).toEqual({
            start: 1000,
            end: 1060,
        })
    })

    it('test_unzoomed_charts_show_the_whole_night_and_reset_returns_to_it', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            channel([{ session_id: 1, timestamps: [600, 900], values: [1, 2] }]),
        )
        const wrapper = mountView(ONE_LANE)
        reveal(0)
        await flushPromises()
        const chart = () => wrapper.findComponent({ name: 'WaveformChart' })
        const night = { start: 0, end: timeline().duration_seconds }
        expect(chart().props('window')).toEqual(night)

        chart().vm.$emit('zoom', 1000, 1060)
        await flushPromises()
        await wrapper
            .findAll('button')
            .find((b) => b.text().includes('Reset Zoom'))!
            .trigger('click')
        await flushPromises()

        expect(chart().props('window')).toEqual(night)
        expect(wrapper.findComponent({ name: 'EventLanesChart' }).props('window')).toBeNull()
    })

    it('test_every_request_carries_the_pinned_device', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(channel([]))
        mountView()
        reveal(0)
        reveal(1)
        reveal(2)
        await flushPromises()

        for (const call of vi.mocked(getNightWaveform).mock.calls) {
            expect(call[2].device_id).toBe(3)
        }
    })

    it('test_hidden_chart_can_be_shown_again', async () => {
        const wrapper = mountView()
        await flushPromises()

        const removeButtons = wrapper.findAll('button[aria-label^="Hide"]')
        await removeButtons[0]!.trigger('click')

        expect(wrapper.findAll('button[aria-label^="Hide"]')).toHaveLength(2)
        expect(wrapper.text()).toContain('Show chart')
    })

    it('test_hide_show_hide_show_brings_the_chart_back_each_time', async () => {
        // Stands in for the real Select's uncontrolled contract: it keeps its last value for as long
        // as it stays mounted and emits only when the picked value changes.
        const UncontrolledSelect = defineComponent({
            emits: ['update:modelValue'],
            setup(_p, { emit }) {
                let value: string | null = null
                return () =>
                    h(
                        'div',
                        ['flow', 'leak'].map((t) =>
                            h('button', {
                                class: `pick-${t}`,
                                onClick: () => {
                                    if (value === t) return
                                    value = t
                                    emit('update:modelValue', t)
                                },
                            }),
                        ),
                    )
            },
        })
        const wrapper = mount(NightChartsView, {
            props: {
                timeline: timeline(),
                deviceId: 3,
                cacheRegistry: createWaveformCacheRegistry(),
            },
            global: { stubs: { Select: UncontrolledSelect } },
        })
        await flushPromises()
        const hide = (label: string) =>
            wrapper.find(`button[aria-label="Hide ${label}"]`).trigger('click')
        const shownCount = () => wrapper.findAll('button[aria-label^="Hide"]').length

        await hide('Leak Rate') // keeps a second chart hidden throughout
        await hide('Flow Rate')
        await wrapper.find('.pick-flow').trigger('click')
        expect(shownCount()).toBe(2)
        await hide('Flow Rate')
        await wrapper.find('.pick-flow').trigger('click')
        expect(shownCount()).toBe(2)
    })

    it('test_three_overlapping_sessions_give_three_series_with_alignment_holes', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            channel([
                { session_id: 1, timestamps: [0, 2, 4], values: [1, null, 3] },
                { session_id: 2, timestamps: [1, 3], values: [5, 6] },
                { session_id: 3, timestamps: [2, 5], values: [7, 8] },
            ]),
        )
        const wrapper = mountView(
            timeline({
                overlaps: [{ session_ids: [1, 2, 3], offset_seconds: 1, duration_seconds: 3 }],
            }),
        )
        reveal(0)
        await flushPromises()

        const chart = wrapper.findComponent({ name: 'WaveformChart' })
        expect(chart.props('timestamps')).toEqual([0, 1, 2, 3, 4, 5])
        // Session 1's own gap stays null (breaks the line); holes elsewhere are only alignment.
        expect(chart.props('values')).toEqual([1, undefined, null, undefined, 3, undefined])
        const extra = chart.props('extraValues') as unknown[][]
        expect(extra).toHaveLength(2)
        expect(extra[0]).toEqual([undefined, 5, undefined, 6, undefined, undefined])
        expect(extra[1]).toEqual([undefined, undefined, 7, undefined, undefined, 8])
    })

    it('test_chart_zoomed_while_off_screen_loads_once_for_latest_window_on_return', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            channel([{ session_id: 1, timestamps: [0, 15000, 30000], values: [1, 2, 3] }], 'lttb'),
        )
        const wrapper = mountView(ONE_LANE)
        reveal(0)
        await flushPromises()
        const flowCalls = () =>
            vi.mocked(getNightWaveform).mock.calls.filter((c) => c[1] === 'flow')
        const loadedBefore = flowCalls().length
        reveal(0, false)
        const lanes = wrapper.findComponent({ name: 'EventLanesChart' })
        lanes.vm.$emit('zoom', 1000, 1060)
        await flushPromises()
        lanes.vm.$emit('zoom', 2000, 2060)
        await flushPromises()

        // Off screen, neither zoom loads or prefetches anything.
        expect(flowCalls()).toHaveLength(loadedBefore)

        reveal(0)
        await flushPromises()
        // Back in view: one load, for the latest window only (then its prefetch).
        const back = flowCalls().slice(loadedBefore)
        expect(back[0]![2]!.start_seconds).toBeLessThanOrEqual(2000)
        expect(back[0]![2]!.end_seconds).toBeGreaterThanOrEqual(2060)
        expect(
            back.some(
                (c) =>
                    c[2]!.start_seconds! <= 1000 &&
                    c[2]!.end_seconds! >= 1060 &&
                    c[2]!.end_seconds! < 2000,
            ),
        ).toBe(false)

        // Leaving and coming back with no zoom in between loads nothing.
        const before = vi.mocked(getNightWaveform).mock.calls.length
        reveal(0, false)
        reveal(0)
        await flushPromises()
        expect(vi.mocked(getNightWaveform).mock.calls.length).toBe(before)
    })

    it('test_overlapping_night_reuses_joined_result_for_reset_and_repeated_windows', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            channel([
                { session_id: 1, timestamps: [0, 2, 4], values: [1, null, 3] },
                { session_id: 2, timestamps: [1, 3], values: [5, 6] },
            ]),
        )
        const wrapper = mountView(
            timeline({
                overlaps: [{ session_ids: [1, 2], offset_seconds: 1, duration_seconds: 3 }],
            }),
        )
        reveal(0)
        await flushPromises()
        const chart = wrapper.findComponent({ name: 'WaveformChart' })
        chart.vm.$emit('zoom', 1000, 1060)
        await flushPromises()
        chart.vm.$emit('reset')
        await flushPromises()
        chart.vm.$emit('zoom', 1000, 1060)
        await flushPromises()
        chart.vm.$emit('reset')
        await flushPromises()

        expect(getNightWaveform).toHaveBeenCalledTimes(2)
        expect(chart.props('values')).toEqual([1, undefined, null, undefined, 3])
        expect(chart.props('extraValues')).toEqual([[undefined, 5, undefined, 6, undefined]])
    })

    it('test_overlap_request_settling_after_a_cache_hit_does_not_overwrite_it', async () => {
        const night = channel([{ session_id: 1, timestamps: [0, 1], values: [1, 2] }])
        let settleZoom!: (c: NightChannel) => void
        vi.mocked(getNightWaveform)
            .mockResolvedValueOnce(night)
            .mockImplementationOnce(() => new Promise((resolve) => (settleZoom = resolve)))
        const wrapper = mountView(
            timeline({
                overlaps: [{ session_ids: [1, 2], offset_seconds: 1, duration_seconds: 3 }],
            }),
        )
        reveal(0)
        await flushPromises()
        const chart = wrapper.findComponent({ name: 'WaveformChart' })
        chart.vm.$emit('zoom', 1000, 1060)
        await flushPromises()
        chart.vm.$emit('reset')
        await flushPromises()
        settleZoom(channel([{ session_id: 1, timestamps: [1000, 1001], values: [9, 9] }]))
        await flushPromises()

        expect(getNightWaveform).toHaveBeenCalledTimes(2)
        expect(chart.props('timestamps')).toEqual([0, 1])
        expect(chart.props('values')).toEqual([1, 2])
    })

    it('test_overlap_cache_keeps_every_window_up_to_the_limit_then_evicts_the_oldest', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            channel([{ session_id: 1, timestamps: [0, 1], values: [1, 2] }]),
        )
        const wrapper = mountView(
            timeline({
                overlaps: [{ session_ids: [1, 2], offset_seconds: 1, duration_seconds: 3 }],
            }),
        )
        reveal(0)
        await flushPromises()
        const chart = wrapper.findComponent({ name: 'WaveformChart' })
        const zoomTo = async (i: number) => {
            chart.vm.$emit('zoom', i * 100, i * 100 + 60)
            await flushPromises()
        }
        for (let i = 1; i <= MAX_CACHED_CHUNKS; i++) await zoomTo(i)
        const calls = () => vi.mocked(getNightWaveform).mock.calls.length
        const atLimit = calls()

        // Every window up to the limit is still cached, the full night included.
        await zoomTo(1)
        chart.vm.$emit('reset')
        await flushPromises()
        expect(calls()).toBe(atLimit)

        // One window past the limit evicts the least recently used one, now window 2.
        await zoomTo(MAX_CACHED_CHUNKS + 1)
        await zoomTo(1)
        expect(calls()).toBe(atLimit + 1)
        await zoomTo(2)
        expect(calls()).toBe(atLimit + 2)
    })

    it('test_categorical_drawing_follows_the_response_not_the_channel_name', async () => {
        vi.mocked(getNightWaveform).mockImplementation(async (_d, type) => ({
            ...channel([{ session_id: 1, timestamps: [0, 1], values: [1, 2] }]),
            categorical: type === 'flow',
        }))
        const wrapper = mountView()
        reveal(0)
        reveal(2)
        await flushPromises()

        const charts = wrapper.findAllComponents({ name: 'WaveformChart' })
        expect(charts.map((c) => [c.props('waveformType'), c.props('categorical')])).toEqual([
            ['flow', true],
            ['trigger_cycle', false],
        ])
    })

    it('test_overlapping_whole_night_request_omits_bounds_and_reads_categorical', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue({
            ...channel([{ session_id: 1, timestamps: [0, 1], values: [1, 2] }]),
            categorical: true,
        })
        const wrapper = mountView(
            timeline({
                overlaps: [{ session_ids: [1, 2], offset_seconds: 1, duration_seconds: 3 }],
            }),
        )
        reveal(0)
        await flushPromises()

        const params = vi.mocked(getNightWaveform).mock.calls[0]![2]!
        expect(params).not.toHaveProperty('start_seconds')
        expect(params).not.toHaveProperty('end_seconds')
        expect(wrapper.findComponent({ name: 'WaveformChart' }).props('categorical')).toBe(true)
    })

    it('test_overlapping_sessions_note_names_every_session', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(channel([]))
        const wrapper = mountView(
            timeline({
                overlaps: [
                    { offset_seconds: 100, duration_seconds: 50, session_ids: [12, 11] },
                    { offset_seconds: 120, duration_seconds: 10, session_ids: [11, 12, 13] },
                ],
            }),
        )
        await flushPromises()

        expect(wrapper.text()).toContain('Sessions overlap: 11, 12, 13 record at the same time')
    })

    it('test_no_overlap_shows_no_note', async () => {
        const wrapper = mountView()
        await flushPromises()

        expect(wrapper.text()).not.toContain('Sessions overlap')
        expect(wrapper.text()).not.toContain('Derived Large Leak unavailable')
    })

    it('test_unreadable_leak_data_notes_the_lanes', async () => {
        const wrapper = mountView(
            timeline({
                completeness: {
                    derived_large_leak_truncated: false,
                    derived_large_leak_unavailable: true,
                },
            }),
        )
        await flushPromises()

        expect(wrapper.text()).toContain('Derived Large Leak unavailable: leak data unreadable')
    })

    it('test_unreadable_channel_shows_a_muted_note_and_is_not_refetched', async () => {
        const { UNREADABLE_CHANNEL } =
            await vi.importActual<typeof import('@/api/days')>('@/api/days')
        vi.mocked(getNightWaveform).mockRejectedValue(
            new Error(`${UNREADABLE_CHANNEL} (leak data unreadable for session 12)`),
        )
        const wrapper = mountView()
        reveal(0)
        await flushPromises()
        const calls = vi.mocked(getNightWaveform).mock.calls.length

        const note = wrapper.find('.text-muted-foreground.h-60')
        expect(note.text()).toContain('Data unreadable for this night')
        expect(wrapper.find('.text-destructive').exists()).toBe(false)
        await flushPromises()
        expect(vi.mocked(getNightWaveform).mock.calls.length).toBe(calls)
    })

    it('test_other_failures_still_show_as_errors', async () => {
        vi.mocked(getNightWaveform).mockRejectedValue(new Error('Network Error'))
        const wrapper = mountView()
        reveal(0)
        await flushPromises()

        expect(wrapper.find('.text-destructive').text()).toBe('Network Error')
    })

    it('test_one_drag_across_synced_charts_loads_each_chart_once', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            channel([{ session_id: 1, timestamps: [0, 15000, 30000], values: [1, 2, 3] }], 'lttb'),
        )
        const wrapper = mountView(ONE_LANE)
        reveal(0)
        reveal(1)
        await flushPromises()
        vi.mocked(getNightWaveform).mockClear()

        // A synced drag: every chart and the lanes apply it, and each emits the same window from
        // its own debounce timer, so the emits arrive in separate ticks.
        const emitters = [
            ...wrapper.findAllComponents({ name: 'WaveformChart' }),
            wrapper.findComponent({ name: 'EventLanesChart' }),
        ]
        for (const c of emitters) {
            c.vm.$emit('zoom', 1000, 1060)
            await flushPromises()
        }

        // Each chart loads the window once (with its own prefetches); no request repeats.
        const requests = vi
            .mocked(getNightWaveform)
            .mock.calls.map((c) => JSON.stringify([c[1], c[2]]))
        expect(new Set(requests).size).toBe(requests.length)
        expect(requests.some((r) => r.includes('"flow"'))).toBe(true)
        expect(requests.some((r) => r.includes('"leak"'))).toBe(true)
    })

    it('test_double_click_on_any_chart_resets_every_chart_to_the_whole_night', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            channel([{ session_id: 1, timestamps: [600, 900], values: [1, 2] }]),
        )
        const wrapper = mountView(ONE_LANE)
        reveal(0)
        await flushPromises()
        const chart = () => wrapper.findComponent({ name: 'WaveformChart' })
        chart().vm.$emit('zoom', 1000, 1060)
        await flushPromises()

        wrapper.findComponent({ name: 'EventLanesChart' }).vm.$emit('reset')
        await flushPromises()

        expect(chart().props('window')).toEqual({ start: 0, end: timeline().duration_seconds })
    })
})
