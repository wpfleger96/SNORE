import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'

vi.mock('@/api/devices', () => ({ getDevices: vi.fn() }))
vi.mock('@/composables/useAuth')

vi.mock('@/api/export', () => ({
    exportCsv: vi.fn(),
    exportJson: vi.fn(),
    exportRaw: vi.fn(),
    downloadBlob: vi.fn(),
}))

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

import { chooseSelectOption, openSelect, selectedOptionLabel } from './helpers/selectOption'
import { getDevices } from '@/api/devices'
import { downloadBlob, exportCsv, exportJson, exportRaw } from '@/api/export'
import ExportView from '@/views/ExportView.vue'
import { useAuth } from '@/composables/useAuth'
import { ref } from 'vue'
import { makeAuthMock } from './helpers/mockUseAuth'
import { resetEmbeddedForTests } from '@/utils/embedded'

beforeEach(() => {
    vi.mocked(useAuth).mockReturnValue(makeAuthMock() as never)
})

const DEVICE = { manufacturer: 'ResMed', model: 'AirSense 11', serial_number: 'SN1' }

async function clickExport(wrapper: VueWrapper): Promise<void> {
    const button = wrapper.findAll('button').find((b) => b.text().trim() === 'Export')
    await button!.trigger('click')
    await flushPromises()
}

describe('ExportView demo account', () => {
    afterEach(() => vi.clearAllMocks())

    it('test_demo_account_has_no_waveform_option', async () => {
        vi.mocked(getDevices).mockResolvedValue([DEVICE] as never)
        vi.mocked(useAuth).mockReturnValue(makeAuthMock({ canWrite: ref(false) }) as never)
        const wrapper = mount(ExportView, { attachTo: document.body })
        await flushPromises()

        expect(wrapper.text()).not.toContain('Include Waveforms')
        wrapper.unmount()
    })
})

describe('ExportView device filter', () => {
    let wrapper: VueWrapper

    beforeEach(() => {
        vi.mocked(getDevices).mockResolvedValue([DEVICE] as never)
        vi.mocked(exportCsv).mockResolvedValue(new Blob(['x']))
    })

    afterEach(() => {
        wrapper?.unmount()
        vi.clearAllMocks()
    })

    it('test_device_filter_starts_on_all_devices', async () => {
        wrapper = mount(ExportView, { attachTo: document.body })
        await flushPromises()

        expect(selectedOptionLabel(await openSelect(wrapper))).toBe('All Devices')
    })

    it('test_choosing_all_devices_after_a_device_sends_no_device_param', async () => {
        wrapper = mount(ExportView, { attachTo: document.body })
        await flushPromises()

        await chooseSelectOption(wrapper, 'ResMed AirSense 11')
        await clickExport(wrapper)
        expect(vi.mocked(exportCsv).mock.calls.at(-1)![0]?.device).toBe('SN1')

        await chooseSelectOption(wrapper, 'All Devices')
        await clickExport(wrapper)
        expect(vi.mocked(exportCsv).mock.calls.at(-1)![0]).not.toHaveProperty('device')
    })
})

async function click(wrapper: VueWrapper, label: string): Promise<void> {
    await wrapper
        .findAll('button')
        .find((b) => b.text().trim() === label)!
        .trigger('click')
}

async function setDates(wrapper: VueWrapper, from: string, to: string): Promise<void> {
    const [fromInput, toInput] = wrapper.findAll('input')
    await fromInput.setValue(from)
    await toInput.setValue(to)
}

/** Format, setup, then the expected fetch params / app path and filename. */
const CASES = [
    {
        name: 'csv_with_waveforms',
        setup: async (w: VueWrapper) => click(w, 'Include Waveforms'),
        fetch: exportCsv,
        params: { include_waveforms: true },
        path: '/api/v1/export/csv?include_waveforms=true',
        filename: 'snore-export-csv.zip',
    },
    {
        name: 'json',
        setup: async (w: VueWrapper) => click(w, 'JSON'),
        fetch: exportJson,
        params: {},
        path: '/api/v1/export/json',
        filename: 'snore-export.json',
    },
    {
        name: 'raw_trimmed_with_both_dates',
        setup: async (w: VueWrapper) => {
            await click(w, 'Raw')
            await setDates(w, '2026-01-01', '2026-01-31')
            await click(w, 'Trim STR.edf to date range')
        },
        fetch: exportRaw,
        params: { from_date: '2026-01-01', to_date: '2026-01-31', trim_str: true },
        path: '/api/v1/export/raw?from_date=2026-01-01&to_date=2026-01-31&trim_str=true',
        filename: 'snore-export-raw.zip',
    },
    {
        name: 'raw_trim_dropped_without_both_dates',
        setup: async (w: VueWrapper) => {
            await click(w, 'Raw')
            await setDates(w, '2026-01-01', '2026-01-31')
            await click(w, 'Trim STR.edf to date range')
            const [, toInput] = w.findAll('input')
            await toInput.setValue('')
        },
        fetch: exportRaw,
        params: { from_date: '2026-01-01' },
        path: '/api/v1/export/raw?from_date=2026-01-01',
        filename: 'snore-export-raw.zip',
    },
] as const

describe('ExportView formats', () => {
    let wrapper: VueWrapper
    const postMessage = vi.fn()

    beforeEach(() => {
        vi.mocked(getDevices).mockResolvedValue([] as never)
        for (const fn of [exportCsv, exportJson, exportRaw]) {
            vi.mocked(fn).mockResolvedValue(new Blob(['x']))
        }
    })

    afterEach(() => {
        wrapper?.unmount()
        sessionStorage.clear()
        resetEmbeddedForTests()
        delete window.SnoreApp
        vi.clearAllMocks()
    })

    it.each(CASES)('test_browser_export_$name_fetches_and_saves', async (c) => {
        wrapper = mount(ExportView, { attachTo: document.body })
        await flushPromises()
        await c.setup(wrapper)
        await clickExport(wrapper)

        expect(vi.mocked(c.fetch)).toHaveBeenCalledWith(c.params)
        expect(downloadBlob).toHaveBeenCalledWith(expect.any(Blob), c.filename)
    })

    it.each(CASES)('test_embedded_export_$name_posts_download', async (c) => {
        sessionStorage.setItem('snore_embedded', '1')
        resetEmbeddedForTests()
        window.SnoreApp = { postMessage }
        wrapper = mount(ExportView, { attachTo: document.body })
        await flushPromises()
        await c.setup(wrapper)
        await clickExport(wrapper)

        expect(vi.mocked(c.fetch)).not.toHaveBeenCalled()
        expect(JSON.parse(postMessage.mock.calls.at(-1)![0])).toEqual({
            type: 'download',
            path: c.path,
            filename: c.filename,
        })
    })
})

describe('ExportView in embedded mode', () => {
    let wrapper: VueWrapper
    const postMessage = vi.fn()

    beforeEach(() => {
        vi.mocked(getDevices).mockResolvedValue([DEVICE] as never)
        sessionStorage.setItem('snore_embedded', '1')
        resetEmbeddedForTests()
        window.SnoreApp = { postMessage }
    })

    afterEach(() => {
        wrapper?.unmount()
        sessionStorage.clear()
        resetEmbeddedForTests()
        delete window.SnoreApp
        vi.clearAllMocks()
    })

    it('test_export_hands_relative_path_to_app_instead_of_fetching', async () => {
        wrapper = mount(ExportView, { attachTo: document.body })
        await flushPromises()

        await chooseSelectOption(wrapper, 'ResMed AirSense 11')
        await clickExport(wrapper)

        expect(exportCsv).not.toHaveBeenCalled()
        expect(JSON.parse(postMessage.mock.calls.at(-1)![0])).toEqual({
            type: 'download',
            path: '/api/v1/export/csv?device=SN1',
            filename: 'snore-export-csv.zip',
        })
    })
})
