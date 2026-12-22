import { beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import { ref } from 'vue'

vi.mock('@/api/journal', () => ({
    updateJournal: vi.fn(),
    createBookmark: vi.fn(),
    updateBookmark: vi.fn(),
    deleteBookmark: vi.fn(),
}))

const weightUnit = ref<'kg' | 'lb'>('kg')
vi.mock('@/composables/useUnits', () => ({
    useUnits: () => ({ weightUnit, heightUnit: ref('cm'), loadUnits: vi.fn(), setUnits: vi.fn() }),
}))

import { createBookmark, updateJournal } from '@/api/journal'
import NightJournalCard from '@/components/NightJournalCard.vue'
import type { NightJournalRead } from '@/types'

const NIGHT = '2026-03-01'

function mountCard(
    initial: NightJournalRead,
    selection: { start: string; end: string } | null = null,
) {
    return mount(NightJournalCard, {
        props: { nightDate: NIGHT, initial, selection, canWrite: true },
        global: { stubs: { RouterLink: { template: '<a><slot /></a>' } } },
    })
}

beforeEach(() => {
    vi.clearAllMocks()
    weightUnit.value = 'kg'
})

describe('NightJournalCard', () => {
    it('test_apple_health_weight_shows_tag_and_bmi', () => {
        const w = mountCard({
            weight: { kg: 80, source: 'apple_health', night_date: NIGHT },
            bmi: 24.7,
        })
        expect(w.text()).toContain('from Apple Health')
        expect(w.text()).toContain('BMI 24.7')
    })

    it('test_typed_weight_has_no_tag_and_prompts_for_height', () => {
        const w = mountCard({ weight: { kg: 80, source: 'manual', night_date: NIGHT }, bmi: null })
        expect(w.text()).not.toContain('from Apple Health')
        expect(w.text()).toContain('Set your height in Profiles')
    })

    it('test_weight_typed_in_pounds_saved_as_kg', async () => {
        weightUnit.value = 'lb'
        vi.mocked(updateJournal).mockResolvedValue({
            weight: { kg: 80, source: 'manual', night_date: NIGHT },
        })
        const w = mountCard({})
        const input = w.find('#journal-weight')
        await input.setValue('176.4')
        await input.trigger('change')
        const body = vi.mocked(updateJournal).mock.calls[0][1]
        expect(updateJournal).toHaveBeenCalledWith(NIGHT, expect.any(Object))
        expect(body.weight_kg).toBeCloseTo(80.015, 2)
        await flushPromises()
        expect((input.element as HTMLInputElement).value).toBe('176.4')
    })

    it('test_clearing_apple_weight_sends_nothing', async () => {
        const w = mountCard({ weight: { kg: 80, source: 'apple_health', night_date: NIGHT } })
        const input = w.find('#journal-weight')
        await input.setValue('')
        await input.trigger('change')
        expect(updateJournal).not.toHaveBeenCalled()
        expect((input.element as HTMLInputElement).value).toBe('80')
    })

    it('test_clearing_typed_weight_sends_null', async () => {
        vi.mocked(updateJournal).mockResolvedValue({})
        const w = mountCard({ weight: { kg: 80, source: 'manual', night_date: NIGHT } })
        const input = w.find('#journal-weight')
        await input.setValue('')
        await input.trigger('change')
        expect(updateJournal).toHaveBeenCalledWith(NIGHT, { weight_kg: null })
    })

    it('test_carried_weight_shown_beside_empty_field', () => {
        weightUnit.value = 'lb'
        const w = mountCard({
            weight: { kg: 80, source: 'apple_health', night_date: '2026-02-20' },
            bmi: 24.7,
        })
        const input = w.find('#journal-weight')
        expect((input.element as HTMLInputElement).value).toBe('')
        expect(input.attributes('placeholder')).toBe('176.4')
        expect(w.text()).toContain('Using 176.4 lb from Feb 20, 2026 (Apple Health)')
        expect(w.find('.source-tag').exists()).toBe(false)
        expect(w.text()).toContain('BMI 24.7')
    })

    it('test_typing_carried_number_records_weigh_in', async () => {
        vi.mocked(updateJournal).mockResolvedValue({
            weight: { kg: 80, source: 'manual', night_date: NIGHT },
        })
        const w = mountCard({ weight: { kg: 80, source: 'manual', night_date: '2026-02-20' } })
        const input = w.find('#journal-weight')
        await input.setValue('80')
        await input.trigger('change')
        expect(updateJournal).toHaveBeenCalledWith(NIGHT, { weight_kg: 80 })
        await flushPromises()
        expect((input.element as HTMLInputElement).value).toBe('80')
        expect(w.text()).not.toContain('Using')
    })

    it('test_clearing_typed_weight_falls_back_to_carried', async () => {
        vi.mocked(updateJournal).mockResolvedValue({
            weight: { kg: 78, source: 'manual', night_date: '2026-02-20' },
        })
        const w = mountCard({ weight: { kg: 80, source: 'manual', night_date: NIGHT } })
        const input = w.find('#journal-weight')
        await input.setValue('')
        await input.trigger('change')
        await flushPromises()
        expect((input.element as HTMLInputElement).value).toBe('')
        expect(w.text()).toContain('Using 78 kg from Feb 20, 2026')
    })

    it('test_feeling_slider_saves_times_ten', async () => {
        vi.mocked(updateJournal).mockResolvedValue({ feeling: 73 })
        const w = mountCard({})
        const slider = w.find('#journal-feeling')
        await slider.setValue('7.3')
        await slider.trigger('change')
        expect(updateJournal).toHaveBeenCalledWith(NIGHT, { feeling: 73 })
        await flushPromises()
        expect(w.text()).toContain('7.3 / 10')
    })

    it('test_notes_save_on_blur_only_when_changed', async () => {
        vi.mocked(updateJournal).mockResolvedValue({ notes: 'Mask leaked' })
        const w = mountCard({ notes: 'Mask leaked' })
        const notes = w.find('#journal-notes')
        await notes.trigger('blur')
        expect(updateJournal).not.toHaveBeenCalled()
        await notes.setValue('  Mask leaked again ')
        await notes.trigger('blur')
        expect(updateJournal).toHaveBeenCalledWith(NIGHT, { notes: 'Mask leaked again' })
    })

    it('test_bookmark_uses_chart_selection', async () => {
        const selection = { start: '2026-03-01T23:10:00', end: '2026-03-01T23:12:30' }
        vi.mocked(createBookmark).mockResolvedValue({
            id: 5,
            night_date: NIGHT,
            start_time: selection.start,
            end_time: selection.end,
            note: 'snoring',
        })
        const w = mountCard({}, selection)
        await w.find('.bookmark-add input').setValue('snoring')
        await w.find('.bookmark-add').trigger('submit')
        expect(createBookmark).toHaveBeenCalledWith(NIGHT, {
            start_time: selection.start,
            end_time: selection.end,
            note: 'snoring',
        })
        await flushPromises()
        expect(w.find('.bookmark-list').text()).toContain('23:10:00–23:12:30')
    })

    it('test_pending_notes_save_keeps_weight_being_typed', async () => {
        let resolveNotes!: (j: NightJournalRead) => void
        vi.mocked(updateJournal)
            .mockImplementationOnce(() => new Promise((r) => (resolveNotes = r)))
            .mockResolvedValueOnce({
                notes: 'new',
                weight: { kg: 90, source: 'manual', night_date: NIGHT },
            })
        const w = mountCard({
            notes: 'old',
            weight: { kg: 80, source: 'manual', night_date: NIGHT },
        })
        const notes = w.find('#journal-notes')
        await notes.setValue('new')
        await notes.trigger('blur')
        const weight = w.find('#journal-weight')
        await weight.setValue('90')

        resolveNotes({ notes: 'new', weight: { kg: 80, source: 'manual', night_date: NIGHT } })
        await flushPromises()
        expect((weight.element as HTMLInputElement).value).toBe('90')

        await weight.trigger('change')
        expect(updateJournal).toHaveBeenLastCalledWith(NIGHT, { weight_kg: 90 })
        await flushPromises()
        expect((weight.element as HTMLInputElement).value).toBe('90')
        expect((notes.element as HTMLTextAreaElement).value).toBe('new')
    })

    it('test_pending_notes_save_keeps_newer_notes_being_typed', async () => {
        let resolveNotes!: (j: NightJournalRead) => void
        vi.mocked(updateJournal).mockImplementationOnce(
            () => new Promise((r) => (resolveNotes = r)),
        )
        const w = mountCard({ notes: 'old' })
        const notes = w.find('#journal-notes')
        await notes.setValue('first edit')
        await notes.trigger('blur')
        await notes.setValue('second edit still being typed')

        resolveNotes({ notes: 'first edit' })
        await flushPromises()
        expect((notes.element as HTMLTextAreaElement).value).toBe('second edit still being typed')

        vi.mocked(updateJournal).mockResolvedValueOnce({ notes: 'second edit still being typed' })
        await notes.trigger('blur')
        expect(updateJournal).toHaveBeenLastCalledWith(NIGHT, {
            notes: 'second edit still being typed',
        })
    })

    it('test_stale_save_response_is_ignored', async () => {
        let resolveFirst!: (j: NightJournalRead) => void
        vi.mocked(updateJournal)
            .mockImplementationOnce(() => new Promise((r) => (resolveFirst = r)))
            .mockResolvedValueOnce({ weight: { kg: 95, source: 'manual', night_date: NIGHT } })
        const w = mountCard({})
        const weight = w.find('#journal-weight')
        await weight.setValue('90')
        await weight.trigger('change')
        await weight.setValue('95')
        await weight.trigger('change')
        await flushPromises()
        resolveFirst({ weight: { kg: 90, source: 'manual', night_date: NIGHT } })
        await flushPromises()
        expect((weight.element as HTMLInputElement).value).toBe('95')
    })

    it('test_bookmark_button_disabled_without_selection', () => {
        const w = mountCard({})
        expect(w.find('.bookmark-add button').attributes('disabled')).toBeDefined()
    })
})
