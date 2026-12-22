import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import { ref } from 'vue'

vi.mock('@/api/profiles', () => ({ recordWeighIn: vi.fn() }))

const weightUnit = ref<'kg' | 'lb'>('lb')
vi.mock('@/composables/useUnits', () => ({ useUnits: () => ({ weightUnit }) }))

import { recordWeighIn } from '@/api/profiles'
import WeighInForm from '@/components/WeighInForm.vue'
import type { ProfileResponse } from '@/types'

const PROFILE = {
    id: 7,
    name: 'Second',
    is_default: false,
    weight: { kg: 80, source: 'apple_health', night_date: '2026-02-20' },
} as ProfileResponse

function mountForm(profile = PROFILE) {
    return mount(WeighInForm, { props: { profile, canWrite: true } })
}

const value = (w: ReturnType<typeof mountForm>) =>
    (w.find('input').element as HTMLInputElement).value

describe('WeighInForm', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        vi.useFakeTimers({ toFake: ['Date'], now: new Date(2026, 2, 1, 8, 30) })
    })

    afterEach(() => {
        vi.useRealTimers()
    })

    it('test_shows_latest_weigh_in_with_its_night_and_source', () => {
        const w = mountForm()
        expect(value(w)).toBe('176.4')
        expect(w.text()).toContain('night of Feb 20, 2026, from Apple Health')
    })

    it('test_logging_same_weight_records_exact_value_at_local_time', async () => {
        vi.mocked(recordWeighIn).mockResolvedValue(PROFILE)
        const w = mountForm()
        await w.find('form').trigger('submit')
        expect(recordWeighIn).toHaveBeenCalledWith(7, {
            weight_kg: 80,
            measured_at: '2026-03-01T08:30:00',
        })
        await flushPromises()
        expect(w.emitted('saved')).toEqual([[PROFILE]])
    })

    it('test_typed_pounds_saved_as_kg', async () => {
        vi.mocked(recordWeighIn).mockResolvedValue(PROFILE)
        const w = mountForm()
        await w.find('input').setValue('180')
        await w.find('form').trigger('submit')
        expect(vi.mocked(recordWeighIn).mock.calls[0][1].weight_kg).toBeCloseTo(81.647, 3)
    })

    it('test_blank_weight_restores_latest_without_saving', async () => {
        const w = mountForm()
        await w.find('input').setValue('')
        await w.find('form').trigger('submit')
        expect(recordWeighIn).not.toHaveBeenCalled()
        expect(value(w)).toBe('176.4')
    })

    it('test_height_save_keeps_weight_being_typed', async () => {
        const w = mountForm()
        await w.find('input').setValue('180')
        await w.setProps({
            profile: { ...PROFILE, height_cm: 180, weight: { ...PROFILE.weight! } },
        })
        expect(value(w)).toBe('180')
    })

    it('test_failed_save_keeps_typed_weight_and_reports_error', async () => {
        vi.mocked(recordWeighIn).mockRejectedValue(new Error('Offline'))
        const w = mountForm()
        await w.find('input').setValue('180')
        await w.find('form').trigger('submit')
        await flushPromises()
        expect(w.emitted('error')?.at(-1)).toEqual(['Offline'])
        expect(value(w)).toBe('180')
    })
})
