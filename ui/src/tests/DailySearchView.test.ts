import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'

vi.mock('vue-router')
vi.mock('@/api/days', () => ({ searchDays: vi.fn() }))
vi.mock('@/api/me', () => ({ getPreferences: vi.fn() }))

import { useRoute, useRouter } from 'vue-router'
import { searchDays } from '@/api/days'
import { getPreferences } from '@/api/me'
import { setMediaMatches } from './matchMedia'
import DailySearchView from '@/views/DailySearchView.vue'
import { decodeRows, encodeRows, isComplete, toApiCondition } from '@/utils/searchConditions'

const NIGHT = {
    date: '2026-04-06',
    device_id: 2,
    session_count: 1,
    has_notes: true,
    has_bookmarks: false,
    ahi: 1.25,
    feeling: 70,
    weight_kg: 80,
    bmi: 24.7,
}

describe('searchConditions', () => {
    it('test_feeling_and_lb_weight_converted_to_api_units', () => {
        expect(toApiCondition({ field: 'feeling', op: '>=', value: '7.5' }, 'kg')).toEqual({
            field: 'feeling',
            op: '>=',
            value: 75,
        })
        const weight = toApiCondition({ field: 'weight_kg', op: '<', value: '176.37' }, 'lb')
        expect(weight.value as number).toBeCloseTo(80, 2)
        expect(toApiCondition({ field: 'notes', op: 'exists', value: 'x' }, 'kg')).toEqual({
            field: 'notes',
            op: 'exists',
        })
    })

    it('test_saved_weight_search_keeps_kg_threshold_after_unit_switch', () => {
        const saved = encodeRows([{ field: 'weight_kg', op: '>', value: '80' }], 'kg')
        expect(saved).toEqual(['weight_kg|>|80'])
        const asLb = decodeRows(saved, 'lb')
        expect(asLb[0]!.value).toBe('176.37')
        expect(toApiCondition(asLb[0]!, 'lb').value).toBe(80)
        expect(encodeRows(asLb, 'lb')).toEqual(['weight_kg|>|80'])
    })

    it('test_incomplete_rows_not_searchable', () => {
        expect(isComplete({ field: 'ahi', op: '<', value: '' })).toBe(false)
        expect(isComplete({ field: 'ahi', op: '<', value: 'abc' })).toBe(false)
        expect(isComplete({ field: 'notes', op: 'contains', value: ' ' })).toBe(false)
        expect(isComplete({ field: 'bookmarks', op: 'exists', value: '' })).toBe(true)
    })

    it('test_rows_round_trip_through_url_and_drop_invalid', () => {
        const rows = [
            { field: 'ahi' as const, op: '<' as const, value: '5' },
            { field: 'notes' as const, op: 'contains' as const, value: 'a|b' },
        ]
        expect(decodeRows(encodeRows(rows, 'kg'), 'kg')).toEqual(rows)
        expect(decodeRows(['pressure|<|5', 'ahi|contains|x', 7], 'kg')).toEqual([])
        expect(decodeRows('ahi|<|5', 'kg')).toEqual([rows[0]])
    })
})

describe('DailySearchView', () => {
    let wrapper: VueWrapper
    const replace = vi.fn()

    beforeEach(() => {
        vi.mocked(useRouter).mockReturnValue({ replace } as never)
        vi.mocked(getPreferences).mockResolvedValue({ weight_unit: 'lb' } as never)
        vi.mocked(searchDays).mockResolvedValue({
            items: [NIGHT],
            total: 1,
            limit: 50,
            offset: 0,
        } as never)
    })

    afterEach(() => {
        wrapper?.unmount()
        vi.clearAllMocks()
    })

    function mountView(query: Record<string, unknown>): VueWrapper {
        vi.mocked(useRoute).mockReturnValue({ query } as never)
        return mount(DailySearchView, {
            global: {
                stubs: {
                    RouterLink: {
                        props: ['to'],
                        template: '<a :data-to="JSON.stringify(to)"><slot /></a>',
                    },
                },
            },
        })
    }

    it('test_bookmarked_search_runs_with_both_conditions_and_links_device', async () => {
        wrapper = mountView({ c: ['ahi|<|5', 'feeling|>=|7'], from: '2026-01-01' })
        await flushPromises()

        expect(vi.mocked(searchDays)).toHaveBeenCalledWith({
            conditions: [
                { field: 'ahi', op: '<', value: 5 },
                { field: 'feeling', op: '>=', value: 70 },
            ],
            from_date: '2026-01-01',
            to_date: null,
            limit: 50,
            offset: 0,
        })
        const link = wrapper.get('[data-testid="search-result"] a')
        expect(JSON.parse(link.attributes('data-to')!)).toEqual({
            path: '/days/2026-04-06',
            query: { device: 2 },
        })
        const cells = wrapper.findAll('[data-testid="search-result"] td').map((c) => c.text())
        expect(cells).toContain('7.0')
        expect(cells).toContain('176.4 lb')
        expect(wrapper.text()).toContain('1 night')
    })

    it('test_saved_kg_weight_search_reopened_under_lb_sends_same_threshold', async () => {
        wrapper = mountView({ c: ['weight_kg|>|80'] })
        await flushPromises()

        expect(wrapper.get('input[aria-label="Value"]').element).toHaveProperty('value', '176.37')
        const sent = vi.mocked(searchDays).mock.calls[0]![0].conditions[0]!
        expect(sent.value).toBe(80)
        expect(replace.mock.calls[0]![0].query.c).toEqual(['weight_kg|>|80'])

        await wrapper.get('input[aria-label="Value"]').setValue('200')
        await wrapper.get('form').trigger('submit')
        await flushPromises()
        expect(vi.mocked(searchDays).mock.calls[1]![0].conditions[0]!.value).toBeCloseTo(90.718, 3)
    })

    it('test_phone_width_shows_result_cards', async () => {
        setMediaMatches(true)
        wrapper = mountView({ c: ['ahi|<|5'] })
        await flushPromises()

        expect(wrapper.find('table').exists()).toBe(false)
        const card = wrapper.get('[data-testid="search-result"].data-card')
        expect(card.text()).toContain('176.4 lb')
        setMediaMatches(false)
    })

    it('test_empty_page_does_not_search_until_complete', async () => {
        wrapper = mountView({})
        await flushPromises()

        expect(vi.mocked(searchDays)).not.toHaveBeenCalled()
        expect(wrapper.get('button[type="submit"]').attributes('disabled')).toBeDefined()

        await wrapper.get('input[aria-label="Value"]').setValue('3')
        await wrapper.get('form').trigger('submit')
        await flushPromises()

        expect(vi.mocked(searchDays).mock.calls[0]![0].conditions).toEqual([
            { field: 'ahi', op: '<', value: 3 },
        ])
        expect(replace).toHaveBeenCalledWith({
            query: { c: ['ahi|<|3'], from: undefined, to: undefined },
        })
    })
})
