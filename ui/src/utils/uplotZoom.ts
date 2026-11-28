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

export function createZoomControl(opts: {
    startEpoch: () => number
    onZoom: (startSec: number, endSec: number) => void
    onReset: () => void
}): ZoomControl {
    let swallowNext = true
    let timer: ReturnType<typeof setTimeout> | null = null
    return {
        onSetScale(u, key) {
            if (key !== 'x') return
            if (swallowNext) {
                swallowNext = false
                return
            }
            const { min, max } = u.scales.x
            if (min == null || max == null) return
            if (timer) clearTimeout(timer)
            timer = setTimeout(
                () => opts.onZoom(min - opts.startEpoch(), max - opts.startEpoch()),
                ZOOM_FETCH_DEBOUNCE_MS,
            )
        },
        bind: {
            dblclick: () => () => {
                opts.onReset()
                return null
            },
        },
        apply(u, min, max) {
            const cur = u.scales.x
            if (
                cur.min != null &&
                cur.max != null &&
                Math.abs(cur.min - min) < 1e-6 &&
                Math.abs(cur.max - max) < 1e-6
            ) {
                return
            }
            swallowNext = true
            u.setScale('x', { min, max })
        },
        arm() {
            swallowNext = true
        },
        dispose() {
            if (timer) clearTimeout(timer)
        },
    }
}
