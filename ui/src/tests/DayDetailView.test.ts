import { describe, expect, it, vi, beforeEach } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import type { DayDetail } from '@/types'

vi.mock('@/api/days', () => ({
    getDay: vi.fn(),
    getDayExperimental: vi.fn(),
    getNightTimeline: vi.fn(() => Promise.resolve(null)),
    getNightWaveform: vi.fn(),
}))

const routerReplace = vi.fn()
const routeQuery: Record<string, string> = {}
vi.mock('vue-router', () => ({
    useRoute: () => ({ query: routeQuery }),
    useRouter: () => ({ replace: routerReplace }),
}))

// Stub InfoHint so stat-card labels render as plain text (no Popover/teleport),
// keeping the real StatCard so its em-dash + title-tooltip logic is exercised.
vi.mock('@/components/InfoHint.vue', () => ({
    default: { template: '<span class="info-hint-stub" />' },
}))

vi.mock('@lucide/vue', async () => ({
    ...(await vi.importActual<object>('@lucide/vue')),
    AlertTriangle: { template: '<svg class="alert-stub" />' },
    Loader2: { template: '<svg class="loader-stub" />' },
    ArrowLeft: { template: '<svg class="arrow-stub" />' },
    FlaskConical: { template: '<svg class="flask-stub" />' },
}))

// Records the props the Day page hands the charts, without mounting uPlot.
vi.mock('@/components/NightChartsView.vue', async () => {
    const { defineComponent, h } = await vi.importActual<typeof import('vue')>('vue')
    return {
        default: defineComponent({
            name: 'NightChartsView',
            props: ['timeline', 'deviceId', 'cacheRegistry'],
            setup: (props) => () =>
                h('div', { class: 'night-charts-stub' }, `device ${props.deviceId}`),
        }),
    }
})

// Records what the Day page hands the notes card; the card has its own tests.
vi.mock('@/components/NightJournalCard.vue', async () => {
    const { defineComponent, h } = await vi.importActual<typeof import('vue')>('vue')
    return {
        default: defineComponent({
            name: 'NightJournalCard',
            props: ['nightDate', 'initial', 'selection', 'canWrite'],
            setup: () => () => h('div', { class: 'journal-card-stub' }),
        }),
    }
})

import { getDay, getDayExperimental, getNightTimeline } from '@/api/days'
import type { NightTimeline } from '@/types'
import type { WaveformCacheRegistry } from '@/utils/waveformCache'
import DayDetailView from '@/views/DayDetailView.vue'

// Only the fields DayDetailView reads are populated.
function makeDay(overrides: Record<string, unknown> = {}): DayDetail {
    return {
        date: '2026-05-03',
        session_count: 1,
        ...overrides,
    } as unknown as DayDetail
}

function mountView(): VueWrapper {
    return mount(DayDetailView, {
        props: { dayDate: '2026-05-03' },
        global: { stubs: { RouterLink: { template: '<a><slot /></a>' } } },
    })
}

async function mountDay(day: DayDetail): Promise<VueWrapper> {
    vi.mocked(getDay).mockResolvedValue(day)
    const wrapper = mountView()
    await flushPromises()
    return wrapper
}

/** Locate a stat card by its (exact) label text; undefined when the card is not rendered. */
function findCard(wrapper: VueWrapper, label: string) {
    return wrapper.findAll('.stat-card').find((c) => c.find('.stat-label').text() === label)
}

describe('DayDetailView experimental gating', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('test_default_page_never_requests_experimental_metrics', async () => {
        const wrapper = await mountDay(makeDay())

        expect(getDayExperimental).not.toHaveBeenCalled()
        expect(findCard(wrapper, 'FL Class ≥4')).toBeUndefined()
        expect(findCard(wrapper, 'RERA Proxy Index')).toBeUndefined()
        expect(findCard(wrapper, 'RERA Proxy Count')).toBeUndefined()
        expect(wrapper.find('[role="note"]').exists()).toBe(false)
    })

    it('test_experimental_link_targets_the_days_experimental_page', async () => {
        const wrapper = await mountDay(makeDay())

        expect(wrapper.find('a[to="/days/2026-05-03/experimental"]').exists()).toBe(true)
    })
})

describe('DayDetailView AHI source note', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    function ahiNote(wrapper: VueWrapper): string | null {
        const note = findCard(wrapper, 'AHI')!.find('.stat-footnote')
        return note.exists() ? note.text() : null
    }

    it('test_device_headline_names_source_and_shows_recount', async () => {
        const wrapper = await mountDay(
            makeDay({ ahi: 2.1, ahi_computed: 2.64, index_source: 'device' }),
        )
        expect(ahiNote(wrapper)).toBe('Device-reported; SNORE recount 2.6')
    })

    it('test_derived_headline_is_labelled_snore_recount', async () => {
        const wrapper = await mountDay(
            makeDay({ ahi: 2.64, ahi_computed: 2.64, index_source: 'derived' }),
        )
        expect(ahiNote(wrapper)).toBe('SNORE recount')
    })

    it('test_unknown_source_or_missing_ahi_shows_no_note', async () => {
        expect(ahiNote(await mountDay(makeDay({ ahi: 2.1, index_source: null })))).toBeNull()
        expect(ahiNote(await mountDay(makeDay({ ahi: null, index_source: 'device' })))).toBeNull()
    })
})

describe('DayDetailView device event cards', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it.each([
        ['RERAs', 'reras'],
        ['Unclassified Apneas', 'unclassified_apneas'],
    ])('test_%s_card_hidden_on_null_and_shows_real_zero', async (label, field) => {
        expect(findCard(await mountDay(makeDay({ [field]: null })), label)).toBeUndefined()

        const card = findCard(await mountDay(makeDay({ [field]: 0 })), label)
        expect(card?.find('.stat-value').text()).toBe('0')
    })

    it('test_unclassified_apneas_card_follows_central_apneas', async () => {
        const wrapper = await mountDay(makeDay({ central_apneas: 1, unclassified_apneas: 2 }))

        const labels = wrapper.findAll('.stat-label').map((l) => l.text())
        expect(labels[labels.indexOf('Central Apneas') + 1]).toBe('Unclassified Apneas')
    })
})

describe('DayDetailView device channel and mask-on sections', () => {
    const CHANNEL_STATS = { snore_median: 0, snore_95th: 0.4, snore_max: 1.2 }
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

    it('test_both_sections_render_from_the_day_payload', async () => {
        const wrapper = await mountDay(
            makeDay({ channel_stats: CHANNEL_STATS, mask_on_spans: SPANS }),
        )

        expect(sectionHeadings(wrapper)).toEqual([
            'Device Channel Statistics',
            'Sessions',
            'Mask-On Spans',
        ])
    })

    it('test_unknown_channels_and_empty_spans_hide_both_sections', async () => {
        const wrapper = await mountDay(makeDay({ channel_stats: null, mask_on_spans: [] }))

        expect(sectionHeadings(wrapper)).toEqual([])
    })

    it('test_null_mask_on_spans_hides_the_section_without_error', async () => {
        const wrapper = await mountDay(
            makeDay({
                channel_stats: CHANNEL_STATS,
                mask_on_spans: null,
            }),
        )

        expect(sectionHeadings(wrapper)).toEqual(['Device Channel Statistics'])
    })
})

describe('DayDetailView date changes', () => {
    const NEXT_DATE = '2026-05-04'
    const notFound = Object.assign(new Error('Not Found'), {
        isAxiosError: true,
        response: { status: 404 },
    })

    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('test_date_change_refetches_and_replaces_the_shown_day', async () => {
        const wrapper = await mountDay(makeDay({ total_therapy_hours: 7 }))
        vi.mocked(getDay).mockResolvedValue(makeDay({ date: NEXT_DATE, total_therapy_hours: 3 }))

        await wrapper.setProps({ dayDate: NEXT_DATE })
        await flushPromises()

        expect(getDay).toHaveBeenLastCalledWith(NEXT_DATE, undefined, expect.any(AbortSignal))
        expect(findCard(wrapper, 'Total Hours')?.text()).toContain('3.0')
    })

    it('test_slow_response_for_the_old_date_never_replaces_the_new_one', async () => {
        let resolveOld: (day: DayDetail) => void = () => {}
        vi.mocked(getDay)
            .mockReturnValueOnce(new Promise((resolve) => (resolveOld = resolve)))
            .mockResolvedValueOnce(makeDay({ date: NEXT_DATE, total_therapy_hours: 3 }))
        const wrapper = mountView()

        await wrapper.setProps({ dayDate: NEXT_DATE })
        await flushPromises()
        resolveOld(makeDay({ total_therapy_hours: 7 }))
        await flushPromises()

        expect(findCard(wrapper, 'Total Hours')?.text()).toContain('3.0')
    })

    it('test_date_with_no_data_replaces_the_shown_day_with_the_empty_state', async () => {
        const wrapper = await mountDay(makeDay({ total_therapy_hours: 7 }))
        vi.mocked(getDay).mockRejectedValue(notFound)

        await wrapper.setProps({ dayDate: NEXT_DATE })
        await flushPromises()

        expect(wrapper.text()).toContain('No CPAP data recorded for this date.')
        expect(findCard(wrapper, 'Total Hours')).toBeUndefined()
        expect(wrapper.find('.error-state').exists()).toBe(false)
    })

    it('test_other_failures_show_the_error_state', async () => {
        vi.mocked(getDay).mockRejectedValue(new Error('boom'))
        const wrapper = mountView()
        await flushPromises()

        expect(wrapper.find('.error-state').text()).toContain('boom')
        expect(wrapper.text()).not.toContain('No CPAP data recorded')
    })
})

describe('DayDetailView time in apnea', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('test_time_in_apnea_renders_as_clock_duration', async () => {
        const card = findCard(
            await mountDay(makeDay({ time_in_apnea_seconds: 3725.4 })),
            'Time in Apnea',
        )
        expect(card?.find('.stat-value').text()).toBe('1:02:05')
    })

    it('test_day_without_enabled_session_shows_empty_time_in_apnea', async () => {
        const card = findCard(
            await mountDay(makeDay({ time_in_apnea_seconds: null })),
            'Time in Apnea',
        )
        expect(card?.find('.stat-value').text()).toBe('---')
    })
})

describe('DayDetailView 99.5th percentiles', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('test_99_5th_cards_render_beside_the_95th', async () => {
        const wrapper = await mountDay(
            makeDay({
                pressure_95th: 12.0,
                pressure_99_5th: 13.46,
                epap_95th: 8.0,
                epap_99_5th: 8.84,
                leak_95th: 10.0,
                leak_99_5th: 22.0,
            }),
        )

        expect(findCard(wrapper, 'Pressure 99.5th')?.find('.stat-value').text()).toBe('13.5 cmH₂O')
        expect(findCard(wrapper, 'EPAP 99.5th')?.find('.stat-value').text()).toBe('8.8 cmH₂O')
        expect(findCard(wrapper, 'Leak 99.5th')?.find('.stat-value').text()).toBe('22.0 L/min')
    })

    it('test_absent_99_5th_hides_its_card', async () => {
        const wrapper = await mountDay(makeDay({ pressure_95th: 12.0, pressure_99_5th: null }))

        expect(findCard(wrapper, 'Pressure 95th')).toBeDefined()
        expect(findCard(wrapper, 'Pressure 99.5th')).toBeUndefined()
    })
})

describe('DayDetailView leak redline', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('test_leak_redline_cards_and_large_leak_spans_render', async () => {
        const wrapper = await mountDay(
            makeDay({
                leak_redline: {
                    leak_above_24_pct: 1.4,
                    large_leak_pct: 0.82,
                    large_leak_spans: [
                        {
                            session_id: 1,
                            start: '2026-05-04T01:12:10',
                            end: '2026-05-04T01:15:40',
                            duration_seconds: 210,
                        },
                    ],
                },
            }),
        )

        expect(findCard(wrapper, 'Time Over Redline')?.text()).toContain('1.4')
        expect(findCard(wrapper, 'Large Leak')?.text()).toContain('0.82')
        const section = wrapper
            .findAll('section')
            .find((s) => s.find('h2').text() === 'Large Leak Spans')
        expect(section?.findAll('tbody tr')).toHaveLength(1)
        expect(section?.find('tbody tr').findAll('td')[2].text()).toBe('0:03:30')
    })

    it('test_night_without_leak_channel_shows_no_redline_cards', async () => {
        const wrapper = await mountDay(makeDay({ leak_redline: null }))

        expect(findCard(wrapper, 'Time Over Redline')).toBeUndefined()
        expect(findCard(wrapper, 'Large Leak')).toBeUndefined()
        expect(wrapper.text()).not.toContain('Large Leak Spans')
    })
})

function makeTimeline(overrides: Partial<NightTimeline> = {}): NightTimeline {
    return {
        date: '2026-05-03',
        device_id: 1,
        other_device_ids: [],
        night_start: '2026-05-03T22:00:00',
        duration_seconds: 28000,
        sessions: [],
        excluded_session_count: 0,
        overlaps: [],
        mask_on_spans: null,
        lanes: [],
        completeness: {
            derived_large_leak_truncated: false,
            derived_large_leak_unavailable: false,
        },
        channels: ['flow'],
        ...overrides,
    }
}

describe('DayDetailView night charts', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        delete routeQuery.device
    })

    it('test_section_renders_with_an_enabled_session', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(makeTimeline())
        const wrapper = await mountDay(makeDay())

        expect(wrapper.text()).toContain('Night charts')
        expect(wrapper.find('.night-charts-stub').text()).toBe('device 1')
    })

    it('test_chart_selection_reaches_notes_card_as_wall_clock', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(makeTimeline())
        const wrapper = await mountDay(makeDay())
        const card = wrapper.findComponent({ name: 'NightJournalCard' })
        expect(card.props('selection')).toBeNull()

        wrapper.findComponent({ name: 'NightChartsView' }).vm.$emit('selection', {
            start: 3600,
            end: 3690,
        })
        await flushPromises()
        expect(card.props('selection')).toEqual({
            start: '2026-05-03T23:00:00',
            end: '2026-05-03T23:01:30',
        })
    })

    it('test_section_absent_without_an_enabled_session', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(makeTimeline({ night_start: null }))
        const wrapper = await mountDay(makeDay())

        expect(wrapper.text()).not.toContain('Night charts')
    })

    it('test_excluded_sessions_are_noted', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(makeTimeline({ excluded_session_count: 2 }))
        const wrapper = await mountDay(makeDay())

        expect(wrapper.text()).toContain('2 disabled sessions not shown')
    })

    it('test_timeline_failure_leaves_the_day_page_intact', async () => {
        vi.mocked(getNightTimeline).mockRejectedValue(new Error('boom'))
        const wrapper = await mountDay(makeDay({ total_therapy_hours: 7 }))

        expect(wrapper.find('.error-state').exists()).toBe(false)
        expect(findCard(wrapper, 'Total Hours')?.text()).toContain('7.0')
    })

    it('test_timeline_failure_says_the_night_charts_are_unavailable', async () => {
        vi.mocked(getNightTimeline).mockRejectedValue(new Error('Network Error'))
        const wrapper = await mountDay(makeDay())

        expect(wrapper.find('.timeline-error').text()).toBe(
            'Night charts unavailable: Network Error',
        )
    })

    it('test_timeline_404_means_no_night_and_shows_no_error', async () => {
        vi.mocked(getNightTimeline).mockRejectedValue(
            Object.assign(new Error('Not Found'), {
                isAxiosError: true,
                response: { status: 404 },
            }),
        )
        const wrapper = await mountDay(makeDay())

        expect(wrapper.find('.timeline-error').exists()).toBe(false)
        expect(wrapper.find('.night-charts-section').exists()).toBe(false)
    })

    it('test_no_switcher_for_a_single_device', async () => {
        vi.mocked(getNightTimeline).mockResolvedValue(makeTimeline())
        const wrapper = await mountDay(makeDay())

        expect(wrapper.find('[aria-label="Device"]').exists()).toBe(false)
    })

    async function mountTwoDevices() {
        vi.mocked(getDay).mockResolvedValueOnce(makeDay({ total_therapy_hours: 7 }))
        vi.mocked(getNightTimeline).mockResolvedValueOnce(makeTimeline({ other_device_ids: [2] }))
        const wrapper = mountView()
        await flushPromises()
        return wrapper
    }

    function pickDevice(wrapper: VueWrapper, id: number): void {
        wrapper.findComponent({ name: 'SelectRoot' }).vm.$emit('update:modelValue', String(id))
    }

    it('test_switching_device_reloads_day_timeline_and_charts_for_that_device', async () => {
        const wrapper = await mountTwoDevices()
        const registry = wrapper
            .findComponent({ name: 'NightChartsView' })
            .props('cacheRegistry') as WaveformCacheRegistry
        registry
            .getCache('flow')
            .store(
                { startSec: 0, endSec: 28000, maxPoints: 2000 },
                { timestamps: [0, 1], values: [1, 2], unit: 'L/min', resolution: 'native' },
                28000,
            )
        vi.mocked(getDay).mockResolvedValueOnce(makeDay({ total_therapy_hours: 3 }))
        vi.mocked(getNightTimeline).mockResolvedValueOnce(
            makeTimeline({ device_id: 2, other_device_ids: [1] }),
        )

        pickDevice(wrapper, 2)
        await flushPromises()

        expect(getDay).toHaveBeenLastCalledWith('2026-05-03', 2, expect.any(AbortSignal))
        expect(getNightTimeline).toHaveBeenLastCalledWith('2026-05-03', 2, expect.any(AbortSignal))
        expect(findCard(wrapper, 'Total Hours')?.text()).toContain('3.0')
        expect(wrapper.find('.night-charts-stub').text()).toBe('device 2')
        // The old device's chunks are gone, so no chart can show device 1's samples.
        expect(registry.getCache('flow').resolve(0, 28000, 28000).slice).toBeNull()
        expect(routerReplace).toHaveBeenCalledWith({ query: { device: '2' } })
    })

    it('test_late_response_for_a_superseded_device_is_ignored', async () => {
        const wrapper = await mountTwoDevices()
        let resolveLate: (d: DayDetail) => void = () => {}
        let lateSignal: AbortSignal | undefined
        vi.mocked(getDay)
            .mockImplementationOnce((_d, _id, signal) => {
                lateSignal = signal
                return new Promise((r) => (resolveLate = r))
            })
            .mockResolvedValueOnce(makeDay({ total_therapy_hours: 7 }))
        vi.mocked(getNightTimeline)
            .mockResolvedValueOnce(makeTimeline({ device_id: 2, other_device_ids: [1] }))
            .mockResolvedValueOnce(makeTimeline({ other_device_ids: [2] }))

        // Device 2's load is still in flight when the user switches back to device 1.
        pickDevice(wrapper, 2)
        pickDevice(wrapper, 1)
        await flushPromises()
        resolveLate(makeDay({ total_therapy_hours: 3 }))
        await flushPromises()

        expect(lateSignal?.aborted).toBe(true)
        expect(findCard(wrapper, 'Total Hours')?.text()).toContain('7.0')
        expect(wrapper.find('.night-charts-stub').text()).toBe('device 1')
    })

    it('test_device_query_restores_the_choice', async () => {
        routeQuery.device = '2'
        vi.mocked(getNightTimeline).mockResolvedValue(makeTimeline({ device_id: 2 }))
        await mountDay(makeDay())

        expect(getDay).toHaveBeenCalledWith('2026-05-03', 2, expect.any(AbortSignal))
        expect(getNightTimeline).toHaveBeenCalledWith('2026-05-03', 2, expect.any(AbortSignal))
    })
})
