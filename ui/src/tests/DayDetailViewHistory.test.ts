import { describe, expect, it, vi } from 'vitest'
import { defineComponent, h } from 'vue'
import { flushPromises, mount } from '@vue/test-utils'
import { createMemoryHistory, createRouter, RouterView } from 'vue-router'
import type { DayDetail, NightTimeline } from '@/types'

vi.mock('@/api/days', () => ({
    getDay: vi.fn(),
    getDayExperimental: vi.fn(),
    getNightTimeline: vi.fn(),
    getNightWaveform: vi.fn(),
}))
vi.mock('@/components/NightChartsView.vue', () => ({
    default: defineComponent({
        props: ['deviceId'],
        setup: (props) => () =>
            h('div', { class: 'night-charts-stub' }, `device ${props.deviceId}`),
    }),
}))
vi.mock('@/components/InfoHint.vue', () => ({ default: { template: '<span />' } }))

import { getDay, getNightTimeline } from '@/api/days'
import DayDetailView from '@/views/DayDetailView.vue'

// Each device answers with its own timeline, so the page shows which device it loaded.
vi.mocked(getDay).mockImplementation(
    async (date) => ({ date, session_count: 1 }) as unknown as DayDetail,
)
vi.mocked(getNightTimeline).mockImplementation(async (date, deviceId) => {
    const id = deviceId ?? 1
    return {
        date,
        device_id: id,
        other_device_ids: id === 1 ? [2] : [1],
        night_start: `${date}T22:00:00`,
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
    } as NightTimeline
})

describe('DayDetailView router history', () => {
    it('test_back_navigation_restores_the_device_in_the_url', async () => {
        const router = createRouter({
            history: createMemoryHistory(),
            routes: [
                {
                    path: '/days/:date',
                    component: DayDetailView,
                    props: (r) => ({ dayDate: r.params.date as string }),
                },
            ],
        })
        await router.push('/days/2026-05-17?device=2')
        const wrapper = mount(RouterView, {
            global: { plugins: [router], stubs: { RouterLink: { template: '<a><slot /></a>' } } },
        })
        await flushPromises()
        expect(wrapper.find('.night-charts-stub').text()).toBe('device 2')

        await router.push('/days/2026-05-18')
        await flushPromises()
        expect(wrapper.find('.night-charts-stub').text()).toBe('device 1')

        router.back()
        await flushPromises()
        await new Promise((r) => setTimeout(r, 0))
        await flushPromises()

        expect(router.currentRoute.value.fullPath).toBe('/days/2026-05-17?device=2')
        expect(wrapper.find('.night-charts-stub').text()).toBe('device 2')
        expect(getNightTimeline).toHaveBeenLastCalledWith('2026-05-17', 2, expect.any(AbortSignal))
    })
})
