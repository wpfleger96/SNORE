import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'

vi.mock('@/api/reports', () => ({ getSummaryReport: vi.fn(), getComparisonReport: vi.fn() }))
vi.mock('@/api/export', () => ({ downloadBlob: vi.fn() }))
vi.mock('@/api/rx', () => ({ getRxHistory: vi.fn().mockResolvedValue([]) }))

vi.mock('@/composables/useAvailableDates', () => ({
    useAvailableDates: () => ({
        load: vi.fn(),
        isDateDisabled: () => false,
        minValue: undefined,
        maxValue: undefined,
    }),
}))

vi.mock('@/components/DatePickerInput.vue', () => ({
    default: {
        props: ['modelValue'],
        emits: ['update:modelValue'],
        template:
            '<input :value="modelValue" @input="$emit(\'update:modelValue\', $event.target.value)" />',
    },
}))

import ReportsView from '@/views/ReportsView.vue'
import { getComparisonReport, getSummaryReport } from '@/api/reports'
import { resetEmbeddedForTests } from '@/utils/embedded'

async function rangeAfterPreset(label: string): Promise<string[]> {
    const wrapper: VueWrapper = mount(ReportsView)
    await flushPromises()
    await wrapper
        .findAll('button')
        .find((b) => b.text().trim() === label)!
        .trigger('click')
    const values = wrapper.findAll('input').map((i) => (i.element as HTMLInputElement).value)
    wrapper.unmount()
    return values
}

describe('ReportsView date presets', () => {
    // Node re-reads TZ on assignment, so each case sets a zone whose local
    // date differs from the UTC date at the pinned instant.
    beforeEach(() => vi.useFakeTimers({ toFake: ['Date'] }))
    afterEach(() => {
        vi.useRealTimers()
        vi.unstubAllEnvs()
    })

    it('test_preset_early_morning_ahead_of_utc_uses_local_dates', async () => {
        vi.stubEnv('TZ', 'Pacific/Auckland')
        // 05:00 NZDT on Oct 15 is still Oct 14 in UTC.
        vi.setSystemTime(new Date(2026, 9, 15, 5))

        expect(await rangeAfterPreset('30d')).toEqual(['2026-09-15', '2026-10-15'])
    })

    it('test_preset_evening_behind_utc_uses_local_dates', async () => {
        vi.stubEnv('TZ', 'America/Los_Angeles')
        // 20:00 PDT on Oct 15 is already Oct 16 in UTC.
        vi.setSystemTime(new Date(2026, 9, 15, 20))

        expect(await rangeAfterPreset('30d')).toEqual(['2026-09-15', '2026-10-15'])
    })
})

describe('ReportsView in embedded mode', () => {
    const postMessage = vi.fn()

    beforeEach(() => {
        sessionStorage.setItem('snore_embedded', '1')
        resetEmbeddedForTests()
        window.SnoreApp = { postMessage }
    })

    afterEach(() => {
        sessionStorage.clear()
        resetEmbeddedForTests()
        delete window.SnoreApp
        vi.clearAllMocks()
    })

    async function generate(comparison: boolean): Promise<unknown> {
        const wrapper = mount(ReportsView)
        await flushPromises()
        if (comparison) {
            await wrapper
                .findAll('button')
                .find((b) => b.text().trim() === 'Comparison')!
                .trigger('click')
        }
        const dates = ['2026-01-01', '2026-01-31', '2025-12-01', '2025-12-31']
        const inputs = wrapper.findAll('input')
        for (const [i, input] of inputs.entries()) await input.setValue(dates[i])
        await wrapper
            .findAll('button')
            .find((b) => b.text().includes('Generate Report'))!
            .trigger('click')
        await flushPromises()
        wrapper.unmount()
        return JSON.parse(postMessage.mock.calls.at(-1)![0])
    }

    it('test_embedded_summary_report_posts_download', async () => {
        expect(await generate(false)).toEqual({
            type: 'download',
            path: '/api/v1/reports/summary?from_date=2026-01-01&to_date=2026-01-31',
            filename: 'snore-report-summary-2026-01-01-2026-01-31.html',
        })
        expect(getSummaryReport).not.toHaveBeenCalled()
    })

    it('test_embedded_comparison_report_posts_download', async () => {
        expect(await generate(true)).toEqual({
            type: 'download',
            path: '/api/v1/reports/comparison?from_a=2026-01-01&to_a=2026-01-31&from_b=2025-12-01&to_b=2025-12-31',
            filename: 'snore-report-comparison-2026-01-01-2026-01-31-vs-2025-12-01-2025-12-31.html',
        })
        expect(getComparisonReport).not.toHaveBeenCalled()
    })
})
