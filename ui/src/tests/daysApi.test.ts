import { describe, expect, it, vi } from 'vitest'
import { AxiosError, AxiosHeaders } from 'axios'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/api/client', () => ({ apiGet: () => request, apiPost: () => request }))

import { getNightWaveform, UnreadableChannelError, UNREADABLE_CHANNEL } from '@/api/days'

function reject422(detail: unknown): AxiosError {
    const config = { headers: new AxiosHeaders() }
    return new AxiosError('Request failed with status code 422', '422', config, null, {
        status: 422,
        statusText: 'Unprocessable Entity',
        data: { detail },
        headers: {},
        config,
    })
}

describe('getNightWaveform', () => {
    it('test_string_detail_422_is_an_unreadable_channel', async () => {
        request.mockRejectedValue(reject422('leak data unreadable for session 12'))

        const err = await getNightWaveform('2026-05-17', 'leak', { device_id: 1 }).catch((e) => e)

        expect(err).toBeInstanceOf(UnreadableChannelError)
        expect(err.message).toBe(`${UNREADABLE_CHANNEL} (leak data unreadable for session 12)`)
    })

    it('test_list_detail_422_stays_a_request_error', async () => {
        const bad = reject422([{ loc: ['query', 'max_points'], msg: 'too large' }])
        request.mockRejectedValue(bad)

        const err = await getNightWaveform('2026-05-17', 'leak', { device_id: 1 }).catch((e) => e)

        expect(err).toBe(bad)
    })

    it('test_other_string_detail_422_stays_a_request_error', async () => {
        const bad = reject422('start_seconds must be before end_seconds')
        request.mockRejectedValue(bad)

        const err = await getNightWaveform('2026-05-17', 'leak', { device_id: 1 }).catch((e) => e)

        expect(err).toBe(bad)
    })
})
