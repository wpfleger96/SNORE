import { beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { computed, ref } from 'vue'
import type { SessionDetail } from '@/types'

vi.mock('vue-router', () => ({
    useRoute: () => ({ query: {} }),
    useRouter: () => ({ push: vi.fn() }),
}))

vi.mock('@/api/sessions', () => ({ getSession: vi.fn() }))
vi.mock('@/api/events', () => ({ getSessionEvents: vi.fn() }))
vi.mock('@/api/days', () => ({
    getDay: vi.fn(),
    getNightTimeline: vi.fn(() => Promise.resolve({ lanes: [], sessions: [], completeness: {} })),
}))
vi.mock('@/api/health', () => ({ getHealthNight: vi.fn() }))

const loadWindow = vi.hoisted(() => vi.fn())
const waveform = vi.hoisted(() => ({ data: null as unknown }))
vi.mock('@/composables/useWaveformWindow', () => ({
    useWaveformWindow: () => ({
        data: ref(waveform.data),
        loading: ref(false),
        error: ref(null),
        loadWindow,
        reset: vi.fn(),
    }),
}))

vi.mock('@/composables/useAvailableDates', () => ({
    useAvailableDates: () => ({
        load: vi.fn(),
        loaded: ref(false),
        minValue: computed(() => undefined),
        maxValue: computed(() => undefined),
        isDateDisabled: () => false,
        sortedDates: computed(() => []),
    }),
    strToCalendarDate: () => undefined,
    calendarDateToStr: () => '',
    adjacentDates: () => ({ prev: null, next: null }),
}))

vi.mock('@/components/WaveformChart.vue', () => ({
    default: {
        name: 'WaveformChart',
        props: ['window', 'categorical', 'resolution', 'label', 'waveformType'],
        emits: ['zoom', 'reset'],
        template: '<div />',
    },
}))
vi.mock('@/components/WaveformToolbar.vue', () => ({
    default: {
        name: 'WaveformToolbar',
        emits: ['update:multiWaveform', 'reset-zoom', 'zoom-in', 'zoom-out', 'add-chart'],
        template: '<div />',
    },
}))
vi.mock('@/components/MultiWaveformView.vue', () => ({
    default: {
        name: 'MultiWaveformView',
        props: ['window'],
        emits: ['zoom', 'reset'],
        template: '<div />',
    },
}))
vi.mock('@/components/EventLanesChart.vue', () => ({
    default: {
        name: 'EventLanesChart',
        props: ['lanes', 'window'],
        emits: ['zoom', 'reset'],
        template: '<div class="lanes-stub" />',
    },
}))

vi.mock('uplot', () => ({
    default: function UPlotMock(this: Record<string, unknown>) {
        this.destroy = vi.fn()
        this.setSize = vi.fn()
    },
}))
vi.stubGlobal(
    'ResizeObserver',
    class {
        observe() {}
        disconnect() {}
    },
)

// Stub InfoHint so stat-card labels render as plain text (no Popover/teleport).
vi.mock('@/components/InfoHint.vue', () => ({
    default: { template: '<span class="info-hint-stub" />' },
}))

import { getSession } from '@/api/sessions'
import { getSessionEvents } from '@/api/events'
import { getNightTimeline } from '@/api/days'
import { createZoomControl } from '@/utils/uplotZoom'
import type { EventLane } from '@/types'
import SessionDetailView from '@/views/SessionDetailView.vue'

// Only the fields SessionDetailView reads are populated.
function makeSession(
    statistics: Record<string, unknown> | null,
    overrides: Record<string, unknown> = {},
): SessionDetail {
    return {
        id: 7,
        therapy_day: '2026-05-03',
        start_time: '2026-05-03T22:00:00Z',
        duration_hours: 8,
        event_count: 0,
        waveform_types: [],
        has_event_data: false,
        statistics,
        ...overrides,
    } as unknown as SessionDetail
}

async function mountSession(
    statistics: Record<string, unknown> | null,
    overrides: Record<string, unknown> = {},
): Promise<VueWrapper> {
    vi.mocked(getSession).mockResolvedValue(makeSession(statistics, overrides))
    const wrapper = mount(SessionDetailView, {
        props: { sessionId: 7 },
        global: { stubs: { RouterLink: { template: '<a><slot /></a>' } } },
    })
    await flushPromises()
    return wrapper
}

function findCard(wrapper: VueWrapper, label: string) {
    return wrapper.findAll('.stat-card').find((c) => c.find('.stat-label').text() === label)
}

const OPTIONAL_COUNT_CARDS: [string, string][] = [
    ['Unclassified Apneas', 'unclassified_apneas'],
    ['Mixed Apneas', 'mixed_apneas'],
    ['RERAs', 'reras'],
    ['Flow Limitations', 'flow_limitations'],
]

describe('SessionDetailView respiratory event cards', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it.each(OPTIONAL_COUNT_CARDS)('test_null_hides_%s_card', async (label, field) => {
        const wrapper = await mountSession({ [field]: null })

        expect(findCard(wrapper, label)).toBeUndefined()
    })

    it.each(OPTIONAL_COUNT_CARDS)('test_zero_shows_%s_card_as_zero', async (label, field) => {
        const wrapper = await mountSession({ [field]: 0 })

        expect(findCard(wrapper, label)?.find('.stat-value').text()).toBe('0')
    })

    it('test_time_in_apnea_renders_as_clock_duration_and_zero', async () => {
        const shown = await mountSession({}, { time_in_apnea_seconds: 221.6 })
        expect(findCard(shown, 'Time in Apnea')?.find('.stat-value').text()).toBe('0:03:41')

        const zero = await mountSession({}, { time_in_apnea_seconds: 0 })
        expect(findCard(zero, 'Time in Apnea')?.find('.stat-value').text()).toBe('0:00:00')
    })

    it('test_null_rei_hides_card_and_value_shows_it', async () => {
        const hidden = await mountSession({ rei: null })
        expect(findCard(hidden, 'REI')).toBeUndefined()

        const shown = await mountSession({ rei: 2.34 })
        expect(findCard(shown, 'REI')?.find('.stat-value').text()).toBe('2.3')
    })

    it('test_unclassified_apneas_card_follows_central_apneas', async () => {
        const wrapper = await mountSession({ central_apneas: 1, unclassified_apneas: 2 })

        const labels = wrapper.findAll('.stat-label').map((l) => l.text())
        expect(labels[labels.indexOf('Central Apneas') + 1]).toBe('Unclassified Apneas')
    })
})

describe('SessionDetailView AHI sources', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('test_device_ahi_card_sits_next_to_the_labelled_recount', async () => {
        const wrapper = await mountSession({ ahi: 2.64, ahi_device: 2.1 })

        const labels = wrapper.findAll('.stat-label').map((l) => l.text())
        expect(labels[labels.indexOf('AHI') + 1]).toBe('Device-reported AHI')
        expect(findCard(wrapper, 'Device-reported AHI')?.find('.stat-value').text()).toBe('2.1')
        expect(findCard(wrapper, 'Device-reported AHI')?.find('.stat-footnote').text()).toBe(
            'Whole therapy day',
        )
        expect(findCard(wrapper, 'AHI')?.find('.stat-footnote').text()).toBe('SNORE recount')
    })

    it('test_null_device_ahi_hides_the_card_and_keeps_the_recount', async () => {
        const wrapper = await mountSession({ ahi: 2.64, ahi_device: null })

        expect(findCard(wrapper, 'Device-reported AHI')).toBeUndefined()
        expect(findCard(wrapper, 'AHI')?.find('.stat-value').text()).toBe('2.6')
    })

    it('test_zero_device_ahi_is_shown', async () => {
        const wrapper = await mountSession({ ahi_device: 0 })

        expect(findCard(wrapper, 'Device-reported AHI')?.find('.stat-value').text()).toBe('0.0')
    })

    it('test_missing_recount_carries_no_source_note', async () => {
        const wrapper = await mountSession({ ahi: null })

        expect(findCard(wrapper, 'AHI')?.find('.stat-footnote').exists()).toBe(false)
    })
})

describe('SessionDetailView device channel and mask-on sections', () => {
    const CHANNEL_STATS = { device_flg_median: 0, device_flg_95th: 0.2, device_flg_max: 0.7 }
    const SPANS = [
        {
            session_id: 7,
            start: '2026-05-03T22:00:00',
            end: '2026-05-04T06:00:00',
            duration_seconds: 28800,
        },
    ]

    beforeEach(() => {
        vi.clearAllMocks()
    })

    function sectionHeadings(wrapper: VueWrapper): string[] {
        return wrapper.findAll('section h2').map((h) => h.text())
    }

    it('test_both_sections_render_from_the_session_payload', async () => {
        const wrapper = await mountSession(
            {},
            { channel_stats: CHANNEL_STATS, mask_on_spans: SPANS },
        )

        expect(sectionHeadings(wrapper)).toEqual(['Device Channel Statistics', 'Mask-On Spans'])
    })

    it('test_sections_do_not_depend_on_session_statistics', async () => {
        const wrapper = await mountSession(null, {
            channel_stats: CHANNEL_STATS,
            mask_on_spans: SPANS,
        })

        expect(sectionHeadings(wrapper)).toEqual(['Device Channel Statistics', 'Mask-On Spans'])
    })

    it('test_null_fields_hide_both_sections', async () => {
        const wrapper = await mountSession({}, { channel_stats: null, mask_on_spans: null })

        expect(sectionHeadings(wrapper)).toEqual([])
    })

    it('test_large_leak_spans_render_after_mask_on_spans', async () => {
        const wrapper = await mountSession(
            {},
            {
                mask_on_spans: SPANS,
                leak_redline: {
                    leak_above_24_pct: 0.8,
                    large_leak_pct: 0.82,
                    large_leak_spans: [{ ...SPANS[0], duration_seconds: 210 }],
                },
            },
        )

        expect(sectionHeadings(wrapper)).toEqual(['Mask-On Spans', 'Large Leak Spans'])
    })
})

describe('SessionDetailView pressure views', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    async function openSections(wrapper: VueWrapper, names: string[]): Promise<void> {
        for (const header of wrapper.findAll('.collapsible-header')) {
            if (names.includes(header.text())) await header.trigger('click')
        }
        await flushPromises()
    }

    it('test_99_5th_cards_and_pressure_charts_render_from_the_session_payload', async () => {
        const wrapper = await mountSession(
            { pressure_95th: 12.0, epap_95th: 8.0, leak_95th: 10.0 },
            {
                pressure_99_5th: 13.46,
                epap_99_5th: 8.84,
                leak_99_5th: 22.0,
                time_at_pressure: {
                    pressures: [8, 8.2],
                    pressure_seconds: [120, 60],
                    epap_seconds: null,
                    event_counts: {},
                },
                running_ahi: [{ session_id: 7, start: '2026-05-03T22:00:00', values: [0, 1] }],
            },
        )
        await openSections(wrapper, ['Pressure', 'Leak'])

        expect(findCard(wrapper, 'Pressure 99.5th')?.find('.stat-value').text()).toBe('13.5 cmH₂O')
        expect(findCard(wrapper, 'EPAP 99.5th')?.find('.stat-value').text()).toBe('8.8 cmH₂O')
        expect(findCard(wrapper, 'Leak 99.5th')?.find('.stat-value').text()).toBe('22.0 L/min')
        const headings = wrapper.findAll('section h2').map((h) => h.text())
        expect(headings).toEqual(['Time at Pressure', 'Running AHI'])
    })

    it('test_null_views_hide_their_cards_and_charts', async () => {
        const wrapper = await mountSession(
            { pressure_95th: 12.0 },
            { pressure_99_5th: null, time_at_pressure: null, running_ahi: null },
        )
        await openSections(wrapper, ['Pressure'])

        expect(findCard(wrapper, 'Pressure 95th')).toBeDefined()
        expect(findCard(wrapper, 'Pressure 99.5th')).toBeUndefined()
        expect(wrapper.findAll('section h2')).toHaveLength(0)
    })
})

describe('SessionDetailView event lanes', () => {
    beforeEach(() => vi.clearAllMocks())

    it('test_device_lane_stays_empty_when_session_has_none_of_its_events', async () => {
        // The device scored UA on another night, so the timeline lists a UA lane.
        const deviceLanes: EventLane[] = [
            { lane: 'CA', label: 'Central / Clear Airway', kind: 'flag', markers: [] },
            { lane: 'OA', label: 'Obstructive Apnea', kind: 'flag', markers: [] },
            { lane: 'UA', label: 'Unclassified Apnea', kind: 'flag', markers: [] },
        ]
        vi.mocked(getNightTimeline).mockResolvedValue({
            lanes: deviceLanes,
            sessions: [],
            completeness: {},
        } as never)
        vi.mocked(getSessionEvents).mockResolvedValue([
            { id: 1, event_type: 'OA', offset_seconds: 100, duration_seconds: 12, start_time: 0 },
        ])

        const wrapper = await mountSession(null, { has_event_data: true, device_id: 4 })

        expect(getNightTimeline).toHaveBeenCalledWith('2026-05-03', 4)
        const lanes = wrapper
            .findComponent({ name: 'EventLanesChart' })
            .props('lanes') as EventLane[]
        expect(lanes.map((l) => [l.lane, l.markers.length])).toEqual([
            ['CA', 0],
            ['OA', 1],
            ['UA', 0],
        ])
    })

    it('test_timeline_failure_hides_lanes_and_keeps_the_page', async () => {
        vi.mocked(getNightTimeline).mockRejectedValue(new Error('boom'))

        const wrapper = await mountSession(null, { device_id: 4 })

        expect(wrapper.find('.lanes-stub').exists()).toBe(false)
        expect(wrapper.text()).not.toContain('boom')
    })
})

describe('SessionDetailView derived Large Leak lane', () => {
    beforeEach(() => vi.clearAllMocks())

    const LL_LANE = (markers: EventLane['markers']): EventLane[] => [
        { lane: 'LL', label: 'Large Leak', kind: 'span', markers },
    ]

    function lanesOf(wrapper: VueWrapper): EventLane[] {
        return wrapper.findComponent({ name: 'EventLanesChart' }).props('lanes') as EventLane[]
    }

    it('test_enabled_session_takes_its_derived_spans_from_the_timeline_in_session_seconds', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue({
            sessions: [{ session_id: 7, offset_seconds: 600, duration_seconds: 28800 }],
            completeness: { derived_large_leak_unavailable: false },
            lanes: LL_LANE([
                {
                    session_id: 7,
                    event_type: 'LL',
                    kind: 'span',
                    offset_seconds: 1600,
                    duration_seconds: 118,
                    source: 'derived',
                },
                {
                    session_id: 8,
                    event_type: 'LL',
                    kind: 'span',
                    offset_seconds: 50,
                    duration_seconds: 30,
                    source: 'derived',
                },
            ]),
        } as never)

        const wrapper = await mountSession(null, { device_id: 4 })

        expect(lanesOf(wrapper)[0]!.markers).toEqual([
            expect.objectContaining({
                offset_seconds: 1000,
                duration_seconds: 118,
                source: 'derived',
            }),
        ])
    })

    it('test_device_large_leak_wins_over_derived_spans', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue({
            sessions: [{ session_id: 7, offset_seconds: 0, duration_seconds: 28800 }],
            completeness: { derived_large_leak_unavailable: false },
            lanes: LL_LANE([
                {
                    session_id: 7,
                    event_type: 'LL',
                    kind: 'span',
                    offset_seconds: 10,
                    duration_seconds: 5,
                    source: 'derived',
                },
            ]),
        } as never)
        vi.mocked(getSessionEvents).mockResolvedValue([
            { id: 1, event_type: 'LL', offset_seconds: 500, duration_seconds: 60, start_time: 0 },
        ])

        const wrapper = await mountSession(null, { device_id: 4, has_event_data: true })

        expect(lanesOf(wrapper)[0]!.markers.map((m) => m.source)).toEqual(['device'])
    })

    it('test_disabled_session_falls_back_to_its_redline_spans_and_notes_the_cap', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue({
            sessions: [],
            completeness: { derived_large_leak_unavailable: false },
            lanes: LL_LANE([]),
        } as never)

        const wrapper = await mountSession(null, {
            device_id: 4,
            enabled: false,
            leak_redline: {
                large_leak_span_count: 501,
                large_leak_spans: [{ offset_seconds: 30, duration_seconds: 40 }],
                leak_above_24_pct: 1,
            },
        })

        expect(lanesOf(wrapper)[0]!.markers).toEqual([
            expect.objectContaining({
                offset_seconds: 30,
                duration_seconds: 40,
                source: 'derived',
            }),
        ])
        expect(wrapper.text()).toContain('shows the 1 longest of 501 derived spans')
    })

    const DISABLED_WITH_SPAN = {
        device_id: 4,
        enabled: false,
        leak_redline: {
            large_leak_span_count: 1,
            large_leak_spans: [{ offset_seconds: 30, duration_seconds: 40 }],
            leak_above_24_pct: 1,
        },
    }

    it('test_disabled_session_keeps_its_spans_when_an_enabled_session_is_unreadable', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue({
            sessions: [{ session_id: 8, offset_seconds: 0, duration_seconds: 28800 }],
            completeness: { derived_large_leak_unavailable: true },
            lanes: LL_LANE([]),
        } as never)

        const wrapper = await mountSession(null, DISABLED_WITH_SPAN)

        expect(lanesOf(wrapper)[0]!.markers).toEqual([
            expect.objectContaining({ offset_seconds: 30, source: 'derived' }),
        ])
        expect(wrapper.text()).not.toContain('Derived Large Leak unavailable')
    })

    it('test_all_disabled_night_adds_the_large_leak_row_in_contract_order', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue({
            sessions: [],
            completeness: { derived_large_leak_unavailable: false },
            lanes: [
                { lane: 'PB', label: 'Periodic Breathing', kind: 'span', markers: [] },
                { lane: 'OA', label: 'Obstructive Apnea', kind: 'flag', markers: [] },
            ],
        } as never)

        const wrapper = await mountSession(null, DISABLED_WITH_SPAN)

        const lanes = lanesOf(wrapper)
        expect(lanes.map((l) => l.lane)).toEqual(['PB', 'LL', 'OA'])
        expect(lanes[1]!.markers).toEqual([
            expect.objectContaining({ offset_seconds: 30, source: 'derived' }),
        ])
    })

    it('test_cap_caption_hidden_when_device_large_leak_replaces_derived_spans', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue({
            sessions: [],
            completeness: { derived_large_leak_unavailable: false },
            lanes: LL_LANE([]),
        } as never)
        vi.mocked(getSessionEvents).mockResolvedValue([
            { id: 1, event_type: 'LL', offset_seconds: 500, duration_seconds: 60, start_time: 0 },
        ])

        const wrapper = await mountSession(null, {
            ...DISABLED_WITH_SPAN,
            has_event_data: true,
            leak_redline: { ...DISABLED_WITH_SPAN.leak_redline, large_leak_span_count: 501 },
        })

        expect(lanesOf(wrapper)[0]!.markers.map((m) => m.source)).toEqual(['device'])
        expect(wrapper.text()).not.toContain('derived spans')
    })

    it('test_unreadable_leak_data_notes_the_lane', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue({
            sessions: [{ session_id: 7, offset_seconds: 0, duration_seconds: 28800 }],
            completeness: { derived_large_leak_unavailable: true },
            lanes: LL_LANE([]),
        } as never)

        const wrapper = await mountSession(null, { device_id: 4 })

        expect(wrapper.text()).toContain('Derived Large Leak unavailable: leak data unreadable')
    })
})

describe('SessionDetailView lanes zoom', () => {
    beforeEach(() => vi.clearAllMocks())

    const TIMELINE = {
        sessions: [],
        completeness: { derived_large_leak_unavailable: false },
        lanes: [{ lane: 'OA', label: 'Obstructive Apnea', kind: 'flag', markers: [] }],
    }
    const lanesChart = (w: VueWrapper) => w.findComponent({ name: 'EventLanesChart' })

    it('test_dragging_on_the_lanes_zooms_the_charts', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(TIMELINE as never)
        const wrapper = await mountSession(null, { device_id: 4 })

        lanesChart(wrapper).vm.$emit('zoom', 100, 160)
        await flushPromises()

        expect(loadWindow).toHaveBeenLastCalledWith(100, 160)
        expect(lanesChart(wrapper).props('window')).toEqual({ start: 100, end: 160 })
    })

    it('test_chart_whose_samples_stop_early_shares_the_lanes_whole_session_range', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(TIMELINE as never)
        // Samples end well before the 8-hour session does.
        waveform.data = {
            timestamps: [0, 100],
            values: [1, 2],
            unit: 'L/min',
            resolution: 'native',
        }
        try {
            const wrapper = await mountSession(null, { device_id: 4 })
            const chart = () => wrapper.findComponent({ name: 'WaveformChart' })
            const whole = { start: 0, end: 8 * 3600 }

            expect(chart().props('window')).toEqual(whole)
            expect(lanesChart(wrapper).props('window')).toEqual(whole)

            chart().vm.$emit('zoom', 100, 160)
            await flushPromises()
            chart().vm.$emit('reset')
            await flushPromises()

            expect(chart().props('window')).toEqual(whole)
            expect(lanesChart(wrapper).props('window')).toEqual(whole)
            expect(loadWindow).toHaveBeenLastCalledWith()
        } finally {
            waveform.data = null
        }
    })

    it('test_single_chart_label_is_the_readable_channel_name', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(TIMELINE as never)
        waveform.data = { timestamps: [0, 100], values: [1, 2], unit: '', resolution: 'native' }
        try {
            const wrapper = await mountSession(null, { device_id: 4, waveform_types: ['ie_ratio'] })
            const chart = wrapper.findComponent({ name: 'WaveformChart' })

            expect(chart.props('waveformType')).toBe('ie_ratio')
            expect(chart.props('label')).toBe('I:E Ratio')
        } finally {
            waveform.data = null
        }
    })

    it('test_categorical_slice_draws_stepped_with_its_resolution', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(TIMELINE as never)
        waveform.data = {
            timestamps: [0, 100],
            values: [1, 2],
            unit: '',
            resolution: 'lossless',
            categorical: true,
        }
        try {
            const wrapper = await mountSession(null, { device_id: 4 })
            const chart = wrapper.findComponent({ name: 'WaveformChart' })

            expect([chart.props('categorical'), chart.props('resolution')]).toEqual([
                true,
                'lossless',
            ])
        } finally {
            waveform.data = null
        }
    })

    it('test_entering_multi_mode_keeps_the_charts_on_the_lanes_window', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(TIMELINE as never)
        const wrapper = await mountSession(null, { device_id: 4 })
        lanesChart(wrapper).vm.$emit('zoom', 100, 160)
        await flushPromises()

        wrapper.findComponent({ name: 'WaveformToolbar' }).vm.$emit('update:multiWaveform', true)
        await flushPromises()

        const multi = wrapper.findComponent({ name: 'MultiWaveformView' })
        expect(multi.props('window')).toEqual({ start: 100, end: 160 })
        expect(lanesChart(wrapper).props('window')).toEqual({ start: 100, end: 160 })
    })

    it('test_reset_button_right_after_a_drag_drops_the_pending_zoom', async () => {
        vi.useFakeTimers()
        const dropped = vi.fn()
        // A chart with a drag still waiting out its debounce.
        const control = createZoomControl({
            startEpoch: () => 0,
            onZoom: dropped,
            onReset: () => {},
        })
        const fakeChart = { scales: { x: { min: 0, max: 100 } }, setScale: vi.fn() }
        control.onSetScale(fakeChart as never, 'x') // the build, swallowed
        fakeChart.scales.x = { min: 30, max: 50 }
        control.onSetScale(fakeChart as never, 'x') // the drag
        try {
            vi.mocked(getNightTimeline).mockResolvedValue(TIMELINE as never)
            const wrapper = await mountSession(null, { device_id: 4 })

            wrapper.findComponent({ name: 'WaveformToolbar' }).vm.$emit('reset-zoom')
            vi.advanceTimersByTime(500)

            expect(dropped).not.toHaveBeenCalled()
            expect(fakeChart.setScale).toHaveBeenLastCalledWith('x', { min: 0, max: 100 })
            expect(lanesChart(wrapper).props('window')).toEqual({ start: 0, end: 8 * 3600 })
        } finally {
            control.dispose()
            vi.useRealTimers()
        }
    })

    it('test_lanes_arriving_after_a_zoom_join_it', async () => {
        let resolveTimeline: (t: unknown) => void = () => {}
        vi.mocked(getNightTimeline).mockReturnValue(
            new Promise((r) => (resolveTimeline = r)) as never,
        )
        vi.mocked(getSessionEvents).mockResolvedValue([
            { id: 1, event_type: 'OA', offset_seconds: 500, duration_seconds: 10, start_time: 0 },
        ])
        const wrapper = await mountSession(null, { device_id: 4, has_event_data: true })
        // Zoom from the toolbar's zoom-in before the timeline (and so the lanes) has arrived.
        wrapper.findComponent({ name: 'WaveformToolbar' }).vm.$emit('zoom-in')
        await flushPromises()

        resolveTimeline(TIMELINE)
        await flushPromises()

        expect(lanesChart(wrapper).exists()).toBe(true)
        expect(lanesChart(wrapper).props('window')).not.toEqual({ start: 0, end: 8 * 3600 })
    })
})
