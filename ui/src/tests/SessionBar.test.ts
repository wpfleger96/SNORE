import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import { RouterLinkStub } from '@vue/test-utils'
import type { MaskOnSpan } from '@/types'
import SessionBar from '@/components/SessionBar.vue'

// A 4 h night: session 7 has two spans, session 8 one.
const SPANS: MaskOnSpan[] = [
    {
        session_id: 7,
        start: '2026-04-06T23:00:00',
        end: '2026-04-07T01:00:00',
        duration_seconds: 7200,
    },
    {
        session_id: 7,
        start: '2026-04-07T01:00:00',
        end: '2026-04-07T02:00:00',
        duration_seconds: 3600,
    },
    {
        session_id: 8,
        start: '2026-04-07T02:30:00',
        end: '2026-04-07T03:00:00',
        duration_seconds: 1800,
    },
]

function mountBar(spans: MaskOnSpan[] | null) {
    return mount(SessionBar, {
        props: { spans },
        global: { stubs: { RouterLink: RouterLinkStub } },
    })
}

describe('SessionBar', () => {
    it('test_spans_placed_across_night_with_length_labels', () => {
        const segs = mountBar(SPANS).findAll('.segment')

        expect(segs).toHaveLength(3)
        expect(segs.map((s) => s.attributes('style'))).toEqual([
            'left: 0%; width: 50%;',
            'left: 50%; width: 25%;',
            'left: 87.5%; width: 12.5%;',
        ])
        expect(segs.map((s) => s.text())).toEqual(['2h 0m', '1h 0m', '0h 30m'])
    })

    it('test_each_segment_links_to_its_session_and_alternates_shade', () => {
        const wrapper = mountBar(SPANS)
        const links = wrapper.findAllComponents(RouterLinkStub)

        expect(links.map((l) => l.props('to'))).toEqual([
            '/sessions/7',
            '/sessions/7',
            '/sessions/8',
        ])
        expect(wrapper.findAll('.segment').map((s) => s.classes('alt'))).toEqual([
            false,
            false,
            true,
        ])
    })

    it('test_no_spans_renders_nothing', () => {
        expect(mountBar(null).find('section').exists()).toBe(false)
    })
})
