import type uPlot from 'uplot'
import { ZOOM_FETCH_DEBOUNCE_MS } from '@/constants/waveform'

/**
 * The x-scale zoom wiring shared by every uPlot chart on the page: user gestures emit one debounced
 * `zoom` (session-relative seconds), programmatic moves emit nothing, and double-click asks the
 * owner to reset instead of uPlot rescaling each chart to its own data.
 */
export interface ZoomControl {
    /** uPlot `setScale` hook. */
    onSetScale: (u: uPlot, key: string) => void
    /** `cursor.bind` that turns double-click into a reset request. */
    bind: uPlot.Cursor['bind']
    /** Move the x scale (epoch seconds) without emitting; a no-op when already there. */
    apply: (u: uPlot, min: number, max: number) => void
    /** Swallow the next setScale (uPlot's own initial one on construction). */
    arm: () => void
    dispose: () => void
}

// Every live control. One drag moves every synced chart, and each starts its own debounced zoom; a
// double-click on any chart must drop all of them, or one firing late would undo the reset.
const controls = new Set<{ abandonDrag: () => void }>()

/** Drop every chart's pending drag zoom. Every reset path calls this before resetting. */
export function abandonPendingZooms(): void {
    controls.forEach((c) => c.abandonDrag())
}

export function createZoomControl(opts: {
    startEpoch: () => number
    onZoom: (startSec: number, endSec: number) => void
    onReset: () => void
}): ZoomControl {
    let swallowNext = true
    let timer: ReturnType<typeof setTimeout> | null = null
    // The chart and the x range it last settled at (built, moved by the owner, or zoom emitted).
    let chart: uPlot | null = null
    let settled: { min: number; max: number } | null = null

    const cancel = () => {
        if (timer) clearTimeout(timer)
        timer = null
    }
    const entry = {
        // Drop a drag still waiting out the debounce and put the chart back where it settled, so a
        // reset that leaves the owner's window unchanged still shows that window.
        abandonDrag() {
            if (!timer) return
            cancel()
            if (chart && settled) {
                swallowNext = true
                chart.setScale('x', settled)
            }
        },
    }
    controls.add(entry)

    return {
        onSetScale(u, key) {
            if (key !== 'x') return
            chart = u
            const { min, max } = u.scales.x
            if (min == null || max == null) return
            if (swallowNext) {
                swallowNext = false
                settled = { min, max }
                return
            }
            cancel()
            timer = setTimeout(() => {
                timer = null
                settled = { min, max }
                opts.onZoom(min - opts.startEpoch(), max - opts.startEpoch())
            }, ZOOM_FETCH_DEBOUNCE_MS)
        },
        bind: {
            dblclick: () => () => {
                abandonPendingZooms()
                opts.onReset()
                return null
            },
        },
        apply(u, min, max) {
            cancel()
            chart = u
            const cur = u.scales.x
            if (
                cur.min != null &&
                cur.max != null &&
                Math.abs(cur.min - min) < 1e-6 &&
                Math.abs(cur.max - max) < 1e-6
            ) {
                settled = { min, max }
                return
            }
            swallowNext = true
            u.setScale('x', { min, max })
        },
        arm() {
            cancel()
            swallowNext = true
        },
        dispose() {
            cancel()
            controls.delete(entry)
        },
    }
}
