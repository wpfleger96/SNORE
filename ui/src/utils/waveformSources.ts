/**
 * Fetch functions that adapt each waveform endpoint to the cache's WaveformSlice, so the cache,
 * the loader and prefetch stay source-agnostic.
 */
import { getWaveformData } from '@/api/waveforms'
import { getNightWaveform } from '@/api/days'
import type { NightSegment } from '@/types'
import { buildWaveformParams, resolutionOf, type WaveformFetcher } from './waveformCache'

/** `GET /sessions/{id}/waveforms/{type}`; offsets are seconds from session start. */
export function sessionFetcher(
    sessionId: number,
    waveformType: string,
    durationSec: number,
): WaveformFetcher {
    return async (fetchWindow, signal) => {
        const r = await getWaveformData(
            sessionId,
            waveformType,
            buildWaveformParams(fetchWindow, durationSec),
            signal,
        )
        return {
            timestamps: r.timestamps,
            values: r.values,
            unit: r.unit,
            resolution: resolutionOf(r.thinning),
            categorical: r.categorical,
        }
    }
}

/** `GET /days/{date}/waveforms/{type}` pinned to one device; offsets are seconds from night start. */
export function nightFetcher(
    date: string,
    waveformType: string,
    deviceId: number,
    durationSec: number,
): WaveformFetcher {
    return async (fetchWindow, signal) => {
        const r = await getNightWaveform(
            date,
            waveformType,
            { device_id: deviceId, ...buildWaveformParams(fetchWindow, durationSec) },
            signal,
        )
        return {
            ...flattenSegments(r.segments),
            unit: r.unit,
            resolution: resolutionOf(r.thinning),
            categorical: r.categorical,
        }
    }
}

/**
 * Join non-overlapping segments into one ascending series, with a null midway through each
 * between-session gap so the line breaks there instead of bridging mask-off time.
 */
export function flattenSegments(segments: NightSegment[]): {
    timestamps: number[]
    values: (number | null)[]
} {
    const timestamps: number[] = []
    const values: (number | null)[] = []
    for (const seg of segments) {
        if (!seg.timestamps.length) continue
        const prev = timestamps.at(-1)
        if (prev !== undefined) {
            timestamps.push((prev + seg.timestamps[0]!) / 2)
            values.push(null)
        }
        timestamps.push(...seg.timestamps)
        values.push(...seg.values)
    }
    return { timestamps, values }
}
