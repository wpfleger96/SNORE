// @vitest-environment node
import { describe, expect, it, vi, beforeEach } from 'vitest'

vi.mock('@/api/days')
vi.mock('@/api/waveforms')

import { getNightWaveform } from '@/api/days'
import { getWaveformData } from '@/api/waveforms'
import { flattenSegments, nightFetcher, sessionFetcher } from '@/utils/waveformSources'
import type { NightChannel } from '@/types'

function channel(overrides: Partial<NightChannel> = {}): NightChannel {
    return {
        device_id: 7,
        unit: 'L/min',
        sample_rate: 0.5,
        categorical: false,
        segments: [],
        total_samples: 0,
        returned_samples: 0,
        thinning: 'none',
        too_dense: false,
        ...overrides,
    }
}

beforeEach(() => vi.resetAllMocks())

describe('flattenSegments', () => {
    it('test_two_sessions_join_with_a_null_in_the_gap', () => {
        const r = flattenSegments([
            { session_id: 1, timestamps: [0, 2], values: [1, 2] },
            { session_id: 2, timestamps: [10, 12], values: [3, 4] },
        ])

        expect(r.timestamps).toEqual([0, 2, 6, 10, 12])
        expect(r.values).toEqual([1, 2, null, 3, 4])
    })

    it('test_internal_gap_nulls_are_kept_and_empty_segments_skipped', () => {
        const r = flattenSegments([
            { session_id: 1, timestamps: [], values: [] },
            { session_id: 2, timestamps: [0, 1, 5], values: [1, null, 2] },
        ])

        expect(r.timestamps).toEqual([0, 1, 5])
        expect(r.values).toEqual([1, null, 2])
    })
})

describe('nightFetcher', () => {
    it('test_request_carries_pinned_device_and_window', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(channel({ thinning: 'run_starts' }))
        const signal = new AbortController().signal

        const slice = await nightFetcher(
            '2026-05-17',
            'trigger_cycle',
            7,
            1000,
        )({ startSec: 100, endSec: 200, maxPoints: 2000 }, signal)

        expect(getNightWaveform).toHaveBeenCalledWith(
            '2026-05-17',
            'trigger_cycle',
            { device_id: 7, max_points: 2000, start_seconds: 100, end_seconds: 200 },
            signal,
        )
        expect(slice.resolution).toBe('lossless')
    })

    it('test_too_dense_response_is_unavailable_with_no_samples', async () => {
        vi.mocked(getNightWaveform).mockResolvedValue(
            channel({ thinning: 'unavailable', too_dense: true }),
        )

        const slice = await nightFetcher(
            '2026-05-17',
            'trigger_cycle',
            7,
            1000,
        )({ startSec: 0, endSec: 1000, maxPoints: 2000 }, new AbortController().signal)

        expect(slice).toMatchObject({ resolution: 'unavailable', timestamps: [], values: [] })
    })
})

describe('sessionFetcher', () => {
    it('test_categorical_run_starts_response_is_lossless_and_categorical', async () => {
        vi.mocked(getWaveformData).mockResolvedValue({
            timestamps: [0, 4],
            values: [1, 2],
            unit: '',
            sample_rate: 25,
            total_samples: 200,
            downsampled: true,
            returned_samples: 2,
            thinning: 'run_starts',
            categorical: true,
        })

        const slice = await sessionFetcher(
            9,
            'trigger_cycle',
            8,
        )({ startSec: 0, endSec: 8, maxPoints: 2000 }, new AbortController().signal)

        expect([slice.resolution, slice.categorical]).toEqual(['lossless', true])
    })
})
