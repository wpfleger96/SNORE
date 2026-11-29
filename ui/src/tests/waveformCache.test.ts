// @vitest-environment node
import { describe, expect, it } from 'vitest'
import {
    createWaveformCacheRegistry,
    WaveformWindowCache,
    resolutionOf,
    type FetchWindow,
    type WaveformResolution,
    type WaveformSlice,
} from '@/utils/waveformCache'
import {
    BASE_MAX_POINTS,
    MAX_CACHED_CHUNKS,
    MIN_INVIEW_POINTS,
    SERVER_MAX_POINTS,
} from '@/constants/waveform'

function fw(startSec: number, endSec: number, maxPoints: number): FetchWindow {
    return { startSec, endSec, maxPoints }
}

function makeSlice(timestamps: number[], resolution: WaveformResolution = 'native'): WaveformSlice {
    return { timestamps, values: timestamps.map((t) => t / 10), unit: 'L/s', resolution }
}

/** `count` timestamps evenly spanning [start, end] inclusive. */
function linspace(start: number, end: number, count: number): number[] {
    if (count === 1) return [start]
    const step = (end - start) / (count - 1)
    return Array.from({ length: count }, (_, i) => start + i * step)
}

describe('WaveformWindowCache.resolve', () => {
    it('test_subwindow_of_exact_chunk_is_hit_with_no_fetch', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(100, 200, 2000), makeSlice(linspace(100, 200, 50)), 1000)

        const r = cache.resolve(120, 180, 1000)

        expect(r.hit).toBe(true)
        expect(r.fetchWindow).toBeNull()
        expect(r.slice).not.toBeNull()
        expect(r.slice!.unit).toBe('L/s')
    })

    it('test_dense_but_inexact_chunk_serves_from_cache', () => {
        const cache = new WaveformWindowCache()
        // 6000 pts over 300 s, returned == maxPoints ⇒ inexact, yet the in-view slice is dense.
        cache.store(fw(0, 300, 6000), makeSlice(linspace(0, 300, 6000), 'lossy'), 1000)

        const r = cache.resolve(100, 200, 1000)

        expect(r.hit).toBe(true)
        expect(r.fetchWindow).toBeNull()
        expect(r.slice!.timestamps.length).toBeGreaterThanOrEqual(MIN_INVIEW_POINTS)
    })

    it('test_exact_cover_beats_denser_inexact_cover', () => {
        const cache = new WaveformWindowCache()
        // Inexact cover that slices to MANY points over [0, 300].
        cache.store(fw(0, 300, 6000), makeSlice(linspace(0, 300, 6000), 'lossy'), 1000)
        // Exact cover over the same span that slices to FAR fewer points.
        cache.store(fw(0, 300, 2000), makeSlice(linspace(0, 300, 40)), 1000)

        const r = cache.resolve(100, 200, 1000)

        // Exact = native resolution and cannot be improved, so it wins outright — no refetch —
        // even though the inexact cover would slice to more points.
        expect(r.hit).toBe(true)
        expect(r.fetchWindow).toBeNull()
        expect(r.slice!.timestamps.length).toBeLessThan(MIN_INVIEW_POINTS)
    })

    it('test_covered_but_sparse_returns_slice_and_fetch', () => {
        const cache = new WaveformWindowCache()
        // 100 downsampled pts over the whole chunk; a narrow view is far below the density floor.
        cache.store(fw(0, 300, 100), makeSlice(linspace(0, 300, 100), 'lossy'), 1000)

        const r = cache.resolve(100, 200, 1000)

        expect(r.hit).toBe(false)
        expect(r.slice).not.toBeNull()
        expect(r.slice!.timestamps.length).toBeLessThan(MIN_INVIEW_POINTS)
        expect(r.fetchWindow).not.toBeNull()
    })

    it('test_overlapping_not_covering_returns_partial_slice_and_fetch', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(100, 200, 2000), makeSlice(linspace(100, 200, 50)), 1000)

        const r = cache.resolve(150, 300, 1000)

        expect(r.hit).toBe(false)
        expect(r.slice).not.toBeNull()
        // Only data up to 200 exists; the partial slice cannot extend past the chunk.
        expect(Math.max(...r.slice!.timestamps)).toBeLessThanOrEqual(200)
        expect(r.fetchWindow).not.toBeNull()
    })

    it('test_no_overlap_returns_null_slice_and_fetch', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(100, 200, 2000), makeSlice(linspace(100, 200, 50)), 1000)

        const r = cache.resolve(500, 600, 1000)

        expect(r.hit).toBe(false)
        expect(r.slice).toBeNull()
        expect(r.fetchWindow).not.toBeNull()
    })

    it('test_empty_cache_miss_returns_three_times_window_with_scaled_max_points', () => {
        const cache = new WaveformWindowCache()

        const r = cache.resolve(400, 500, 1000)

        expect(r.hit).toBe(false)
        expect(r.slice).toBeNull()
        // ±1 window width around a 100 s span → [300, 600], ratio 3 → 3 * BASE_MAX_POINTS.
        expect(r.fetchWindow).toEqual({
            startSec: 300,
            endSec: 600,
            maxPoints: BASE_MAX_POINTS * 3,
        })
    })

    it('test_fetch_window_clamps_to_zero_at_start_of_night', () => {
        const cache = new WaveformWindowCache()

        const r = cache.resolve(0, 100, 1000)

        expect(r.fetchWindow!.startSec).toBe(0)
        expect(r.fetchWindow!.endSec).toBe(200)
        expect(r.fetchWindow!.maxPoints).toBe(BASE_MAX_POINTS * 2)
    })

    it('test_fetch_window_clamps_to_duration_at_end_of_night', () => {
        const cache = new WaveformWindowCache()

        const r = cache.resolve(900, 1000, 1000)

        expect(r.fetchWindow!.startSec).toBe(800)
        expect(r.fetchWindow!.endSec).toBe(1000)
    })

    it('test_fetch_window_max_points_never_exceeds_server_cap', () => {
        const cache = new WaveformWindowCache()

        const r = cache.resolve(0, 5000, 10000)

        expect(r.fetchWindow!.maxPoints).toBeLessThanOrEqual(10000)
        expect(r.fetchWindow!.maxPoints).toBeGreaterThanOrEqual(100)
    })
})

describe('WaveformWindowCache resolution states', () => {
    it('test_thinning_maps_to_resolution', () => {
        expect(resolutionOf('none')).toBe('native')
        expect(resolutionOf('run_starts')).toBe('lossless')
        expect(resolutionOf('lttb')).toBe('lossy')
        expect(resolutionOf('unavailable')).toBe('unavailable')
        expect(() => resolutionOf('bogus')).toThrow()
    })

    it('test_lossy_response_shorter_than_budget_is_not_native', () => {
        const cache = new WaveformWindowCache()
        // 99 < 100 points, but the server said LTTB ran: a sparse sub-window must refetch.
        cache.store(fw(0, 300, 100), makeSlice(linspace(0, 300, 99), 'lossy'), 1000)

        expect(cache.resolve(100, 200, 1000).hit).toBe(false)
    })

    it('test_native_chunk_answers_narrower_windows_without_fetch', () => {
        const cache = new WaveformWindowCache()
        // A full-resolution session window (thinning "none", whatever downsampled says).
        cache.store(fw(0, 300, 2000), makeSlice(linspace(0, 300, 150)), 1000)

        expect(cache.resolve(0, 300, 1000).hit).toBe(true)
        expect(cache.resolve(120, 130, 1000).hit).toBe(true)
    })

    it('test_lossless_chunk_is_hit_at_any_narrower_zoom', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(0, 300, 2000), makeSlice([0, 40, 41, 290], 'lossless'), 1000)

        const r = cache.resolve(30, 60, 1000)

        expect(r.hit).toBe(true)
        expect(r.slice!.resolution).toBe('lossless')
    })

    it('test_unavailable_night_then_zoom_in_fetches_then_hits_then_zoom_out_reuses', () => {
        const night = 30000
        const cache = new WaveformWindowCache()
        cache.store(fw(0, night, BASE_MAX_POINTS), makeSlice([], 'unavailable'), night)

        // A 60 s zoom is strictly narrower: never answered by the unavailable whole night.
        const zoom = cache.resolve(1000, 1060, night)
        expect(zoom.hit).toBe(false)
        expect(zoom.slice).toBeNull()

        cache.store(zoom.fetchWindow!, makeSlice([940, 1000, 1030, 1110], 'lossless'), night)
        expect(cache.resolve(1010, 1050, night).hit).toBe(true)

        // Back out to the whole night: only a 2,000-point request failed, so the night is tried once
        // at the server's largest budget; once that fails too, the failure is reused.
        const retry = cache.resolve(0, night, night)
        expect(retry.hit).toBe(false)
        expect(retry.fetchWindow).toEqual({
            startSec: 0,
            endSec: night,
            maxPoints: SERVER_MAX_POINTS,
        })
        cache.store(retry.fetchWindow!, makeSlice([], 'unavailable'), night)
        const out = cache.resolve(0, night, night)
        expect(out.hit).toBe(true)
        expect(out.slice!.resolution).toBe('unavailable')
        expect(out.slice!.timestamps).toEqual([])
    })

    it('test_unavailable_not_reused_for_larger_budget', () => {
        const cache = new WaveformWindowCache()
        // 100 s window failed at 2000 points; a 300 s request scales to 6000 points and may fit.
        cache.store(fw(400, 500, 2000), makeSlice([], 'unavailable'), 10000)

        const r = cache.resolve(400, 500, 10000)

        expect(r.fetchWindow).toEqual({ startSec: 300, endSec: 600, maxPoints: 6000 })
        expect(r.hit).toBe(false)
    })

    it('test_padded_failure_alone_retries_the_visible_window', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(300, 600, 6000), makeSlice([], 'unavailable'), 10000)

        // Only the padding is proven too dense: ask for the view itself at its own budget.
        const r = cache.resolve(400, 500, 10000)
        expect(r.hit).toBe(false)
        expect(r.fetchWindow).toEqual({ startSec: 400, endSec: 500, maxPoints: SERVER_MAX_POINTS })
    })

    it('test_same_window_reuses_failure_once_padded_and_visible_both_failed', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(300, 600, 6000), makeSlice([], 'unavailable'), 10000)
        cache.store(fw(400, 500, SERVER_MAX_POINTS), makeSlice([], 'unavailable'), 10000)

        const r = cache.resolve(400, 500, 10000)
        expect(r.hit).toBe(true)
        expect(r.slice!.resolution).toBe('unavailable')
    })

    it('test_pan_to_adjacent_window_is_not_answered_by_a_failure', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(300, 600, 6000), makeSlice([], 'unavailable'), 10000)
        cache.store(fw(400, 500, SERVER_MAX_POINTS), makeSlice([], 'unavailable'), 10000)

        // The padded 400-700 s request contains a proven failure, so only the new view is asked for.
        const r = cache.resolve(500, 600, 10000)
        expect(r.hit).toBe(false)
        expect(r.fetchWindow).toEqual({ startSec: 500, endSec: 600, maxPoints: SERVER_MAX_POINTS })
    })

    it('test_narrower_lossless_beats_covering_unavailable', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(0, 10000, 2000), makeSlice([], 'unavailable'), 10000)
        cache.store(fw(0, 10000, 2000), makeSlice([0, 5000, 9000], 'lossless'), 10000)

        const r = cache.resolve(0, 10000, 10000)

        expect(r.slice!.resolution).toBe('lossless')
    })
})

describe('WaveformWindowCache binary slice edges', () => {
    it('test_slice_includes_one_sample_past_each_edge', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(0, 50, 2000), makeSlice([0, 10, 20, 30, 40, 50]), 1000)

        // Interior points are 20 and 30; expect 10 (before) and 40 (after) to bracket them.
        const r = cache.resolve(15, 35, 1000)

        expect(r.slice!.timestamps).toEqual([10, 20, 30, 40])
    })

    it('test_slice_brackets_edges_when_window_lands_on_samples', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(0, 50, 2000), makeSlice([0, 10, 20, 30, 40, 50]), 1000)

        const r = cache.resolve(10, 40, 1000)

        // Edges 10 and 40 are on samples; the bracketing 0 and 50 are still included.
        expect(r.slice!.timestamps).toEqual([0, 10, 20, 30, 40, 50])
    })

    it('test_slice_is_empty_when_window_does_not_overlap_chunk', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(0, 50, 2000), makeSlice([0, 10, 20, 30, 40, 50]), 1000)

        // No covering chunk and no overlap ⇒ nothing to render.
        const r = cache.resolve(500, 600, 1000)

        expect(r.slice).toBeNull()
    })
})

describe('WaveformWindowCache LRU + overview', () => {
    // Exact, dense chunk covering [i*100, i*100+50].
    function storeWindow(cache: WaveformWindowCache, i: number): void {
        const start = i * 100
        const end = start + 50
        cache.store(fw(start, end, 2000), makeSlice(linspace(start, end, 100)), 100000)
    }

    it('test_oldest_chunk_evicts_past_max_cached_chunks', () => {
        const cache = new WaveformWindowCache()
        for (let i = 0; i < MAX_CACHED_CHUNKS + 1; i++) storeWindow(cache, i)

        // Chunk 0 (oldest) is evicted; chunk 1 survives.
        expect(cache.resolve(10, 40, 100000).hit).toBe(false)
        expect(cache.resolve(110, 140, 100000).hit).toBe(true)
    })

    it('test_hit_touches_lru_so_touched_chunk_survives_eviction', () => {
        const cache = new WaveformWindowCache()
        for (let i = 0; i < MAX_CACHED_CHUNKS; i++) storeWindow(cache, i) // fill the LRU exactly

        // Touch chunk 0 via a hit, then push one more chunk to force one eviction.
        expect(cache.resolve(10, 40, 100000).hit).toBe(true)
        storeWindow(cache, MAX_CACHED_CHUNKS)

        // Chunk 0 was refreshed, so chunk 1 becomes the eviction victim instead.
        expect(cache.resolve(10, 40, 100000).hit).toBe(true)
        expect(cache.resolve(110, 140, 100000).hit).toBe(false)
    })

    it('test_overview_is_never_evicted', () => {
        const cache = new WaveformWindowCache()
        // Store the full-night overview first, then flood the LRU.
        cache.store(fw(0, 10000, 2000), makeSlice(linspace(0, 10000, 2000), 'lossy'), 10000)
        for (let i = 0; i < 9; i++) {
            const start = i * 100
            cache.store(
                fw(start, start + 50, 2000),
                makeSlice(linspace(start, start + 50, 100)),
                10000,
            )
        }

        // Full-night resolve is still a dense hit ⇒ the overview outlived every LRU eviction.
        const r = cache.resolve(0, 10000, 10000)
        expect(r.hit).toBe(true)
        expect(r.slice!.timestamps.length).toBeGreaterThanOrEqual(MIN_INVIEW_POINTS)
    })

    it('test_clear_empties_the_cache', () => {
        const cache = new WaveformWindowCache()
        cache.store(fw(100, 200, 2000), makeSlice(linspace(100, 200, 50)), 1000)
        expect(cache.resolve(120, 180, 1000).hit).toBe(true)

        cache.clear()

        const r = cache.resolve(120, 180, 1000)
        expect(r.hit).toBe(false)
        expect(r.slice).toBeNull()
    })
})

describe('createWaveformCacheRegistry', () => {
    it('test_get_cache_returns_same_instance_per_type', () => {
        const registry = createWaveformCacheRegistry()

        expect(registry.getCache('flow')).toBe(registry.getCache('flow'))
        expect(registry.getCache('flow')).not.toBe(registry.getCache('pressure'))
    })

    it('test_clear_empties_every_cache_but_keeps_instances', () => {
        const registry = createWaveformCacheRegistry()
        const flow = registry.getCache('flow')
        flow.store(fw(100, 200, 2000), makeSlice(linspace(100, 200, 50)), 1000)
        expect(flow.resolve(120, 180, 1000).hit).toBe(true)

        registry.clear()

        expect(registry.getCache('flow')).toBe(flow) // identity stable across clear
        expect(flow.resolve(120, 180, 1000).hit).toBe(false)
    })
})
