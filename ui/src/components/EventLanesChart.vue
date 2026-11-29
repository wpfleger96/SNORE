<template>
    <div class="relative">
        <div ref="containerRef" class="event-lanes-chart" @mouseleave="hover = null" />
        <div
            v-if="hover"
            class="lane-tooltip pointer-events-none absolute z-10 rounded border border-border bg-popover px-2 py-1 text-xs shadow"
            :style="{ left: `${hover.x}px`, top: `${hover.y}px` }"
        >
            {{ hover.text }}
        </div>
    </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch } from 'vue'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import type { EventLane, LaneMarker } from '@/types'
import { laneColor } from '@/constants/eventLanes'
import { useDarkMode } from '@/composables/useDarkMode'
import { formatWallClockTime } from '@/utils/formatting'
import {
    MIN_ZOOM_WINDOW_SEC,
    PLOT_RIGHT_PADDING,
    Y_AXIS_LABEL_SIZE,
    Y_AXIS_SIZE,
} from '@/constants/waveform'
import { createZoomControl } from '@/utils/uplotZoom'
import type { ZoomWindow } from '@/utils/zoomMath'

// Event Flags rows above the waveform charts (OSCAR gFlagsLine). Same x convention as
// WaveformChart: the scale is wall-clock epoch seconds; offsets add `startEpoch`.
const props = defineProps<{
    lanes: EventLane[]
    startEpoch: number
    durationSec: number
    syncKey?: uPlot.SyncPubSub
    // Session-relative x range to show; null = the whole duration. Applied on every (re)build too.
    window?: ZoomWindow | null
}>()

const emit = defineEmits<{
    zoom: [startSec: number, endSec: number]
    reset: []
}>()

const { isDark } = useDarkMode()

const ROW_HEIGHT = 18
const TICK_PX = 2
const HOVER_PX = 4

const containerRef = ref<HTMLDivElement>()
const hover = ref<{ x: number; y: number; text: string } | null>(null)
let chart: uPlot | null = null
const zoom = createZoomControl({
    startEpoch: () => props.startEpoch,
    onZoom: (s, e) => emit('zoom', s, e),
    onReset: () => emit('reset'),
})

/** Canvas x-span of a marker: a flag is a TICK_PX tick, a span its clipped extent. */
function markerSpan(u: uPlot, m: LaneMarker): [number, number] {
    const x0 = u.valToPos(m.offset_seconds + props.startEpoch, 'x', true)
    if (m.kind === 'flag')
        return [x0 - (TICK_PX * uPlot.pxRatio) / 2, x0 + (TICK_PX * uPlot.pxRatio) / 2]
    const x1 = u.valToPos(
        m.offset_seconds + (m.duration_seconds ?? 0) + props.startEpoch,
        'x',
        true,
    )
    return [x0, Math.max(x1, x0 + TICK_PX * uPlot.pxRatio)]
}

function hatch(ctx: CanvasRenderingContext2D, color: string): CanvasPattern | string {
    const size = 6 * uPlot.pxRatio
    const tile = document.createElement('canvas')
    tile.width = size
    tile.height = size
    const t = tile.getContext('2d')
    if (!t) return color
    t.strokeStyle = color
    t.lineWidth = uPlot.pxRatio
    t.beginPath()
    t.moveTo(0, size)
    t.lineTo(size, 0)
    t.stroke()
    return ctx.createPattern(tile, 'repeat') ?? color
}

function drawLanes(u: uPlot): void {
    const ctx = u.ctx
    const { left, top, width } = u.bbox
    const rowH = ROW_HEIGHT * uPlot.pxRatio
    ctx.save()
    ctx.font = `${Math.round(10 * uPlot.pxRatio)}px sans-serif`
    ctx.textBaseline = 'middle'
    ctx.textAlign = 'right'
    props.lanes.forEach((lane, row) => {
        const y = top + row * rowH
        const color = laneColor(lane.lane)
        ctx.fillStyle = isDark.value ? '#a1a1aa' : '#666'
        ctx.fillText(lane.lane, left - 6 * uPlot.pxRatio, y + rowH / 2)
        ctx.strokeStyle = isDark.value ? '#27272a' : '#eee'
        ctx.beginPath()
        ctx.moveTo(left, y + rowH)
        ctx.lineTo(left + width, y + rowH)
        ctx.stroke()
        ctx.save()
        ctx.beginPath()
        ctx.rect(left, y, width, rowH)
        ctx.clip()
        const derivedFill = hatch(ctx, color)
        for (const m of lane.markers) {
            const [x0, x1] = markerSpan(u, m)
            if (x1 < left || x0 > left + width) continue
            ctx.fillStyle = m.source === 'derived' ? derivedFill : color
            ctx.fillRect(x0, y + 2 * uPlot.pxRatio, x1 - x0, rowH - 4 * uPlot.pxRatio)
        }
        ctx.restore()
    })
    ctx.restore()
}

function describe(m: LaneMarker): string {
    const at = formatWallClockTime(m.offset_seconds + props.startEpoch, 0)
    const dur = m.duration_seconds != null ? `, ${m.duration_seconds.toFixed(0)} s` : ''
    const source = m.source === 'derived' ? ' (derived from leak redline)' : ''
    return `${m.event_type} at ${at}${dur}${source}`
}

function onCursor(u: uPlot): void {
    const { left, top } = u.cursor
    if (left == null || top == null || left < 0) {
        hover.value = null
        return
    }
    const row = Math.floor(top / ROW_HEIGHT)
    const lane = props.lanes[row]
    const px = left * uPlot.pxRatio + u.bbox.left
    const hit = lane?.markers.find((m) => {
        const [x0, x1] = markerSpan(u, m)
        return px >= x0 - HOVER_PX * uPlot.pxRatio && px <= x1 + HOVER_PX * uPlot.pxRatio
    })
    hover.value = hit ? { x: u.bbox.left / uPlot.pxRatio + 8, y: top, text: describe(hit) } : null
}

// Widen a too-narrow zoom to the floor, kept inside the night so it never asks for negative time.
function clampSpan(min: number, max: number): [number, number] {
    if (max - min >= MIN_ZOOM_WINDOW_SEC) return [min, max]
    const lo = props.startEpoch
    const hi = props.startEpoch + props.durationSec
    const floor = Math.min(MIN_ZOOM_WINDOW_SEC, hi - lo)
    const start = Math.min(Math.max((min + max) / 2 - floor / 2, lo), hi - floor)
    return [start, start + floor]
}

function createChart(): void {
    if (!containerRef.value) return
    chart?.destroy()
    zoom.arm()
    const axis = isDark.value ? '#a1a1aa' : '#888'
    const opts: uPlot.Options = {
        width: containerRef.value.clientWidth || 800,
        height: Math.max(props.lanes.length, 1) * ROW_HEIGHT + 8,
        padding: [4, PLOT_RIGHT_PADDING, 4, 0],
        legend: { show: false },
        cursor: {
            sync: props.syncKey ? { key: props.syncKey.key } : undefined,
            drag: { x: true, y: false, setScale: true },
            bind: zoom.bind,
            points: { show: false },
            y: false,
        },
        scales: {
            x: { time: true, range: (_u, min, max) => clampSpan(min, max) },
            y: { range: [0, 1] },
        },
        axes: [
            { show: false },
            {
                // The charts' y-axis plus its title, so both plot areas start at the same x.
                size: Y_AXIS_SIZE + Y_AXIS_LABEL_SIZE,
                stroke: axis,
                values: () => [],
                grid: { show: false },
                ticks: { show: false },
            },
        ],
        series: [{}],
        hooks: {
            draw: [drawLanes],
            setCursor: [onCursor],
            setScale: [zoom.onSetScale],
        },
    }
    const data: uPlot.AlignedData = [[props.startEpoch, props.startEpoch + props.durationSec]]
    chart = new uPlot(opts, data, containerRef.value)
    applyWindow()
}

function applyWindow(): void {
    if (!chart) return
    const lo = (props.window?.start ?? 0) + props.startEpoch
    const hi = (props.window?.end ?? props.durationSec) + props.startEpoch
    zoom.apply(chart, lo, hi)
}

let resizeObserver: ResizeObserver | null = null

onMounted(() => {
    createChart()
    resizeObserver = new ResizeObserver(() => {
        if (chart && containerRef.value) {
            chart.setSize({ width: containerRef.value.clientWidth, height: chart.height })
        }
    })
    if (containerRef.value) resizeObserver.observe(containerRef.value)
})

onBeforeUnmount(() => {
    chart?.destroy()
    chart = null
    resizeObserver?.disconnect()
    zoom.dispose()
})

watch(
    () => [props.lanes, props.startEpoch, props.durationSec, isDark.value],
    () => createChart(),
)

watch(() => props.window, applyWindow)
</script>

<style scoped>
.event-lanes-chart {
    width: 100%;
}

.event-lanes-chart :deep(.uplot) {
    width: 100% !important;
}
</style>
