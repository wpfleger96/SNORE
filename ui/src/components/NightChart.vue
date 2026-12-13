<template>
    <div ref="rootRef" class="border border-border rounded-lg p-3 bg-card">
        <div class="mb-2 flex items-center justify-between">
            <span class="text-sm font-medium">{{ label }}</span>
            <Button
                variant="ghost"
                size="icon"
                class="text-muted-foreground"
                :aria-label="`Hide ${label}`"
                @click="emit('remove')"
            >
                <X class="h-4 w-4" />
            </Button>
        </div>
        <div
            v-if="!data && !error"
            class="h-60 flex items-center justify-center gap-2 text-muted-foreground"
        >
            <Loader2 v-if="loading" class="h-4 w-4 animate-spin" />
            {{ loading ? `Loading ${label}...` : '' }}
        </div>
        <div
            v-else-if="error && !data"
            class="h-60 flex items-center justify-center"
            :class="unreadable ? 'text-muted-foreground' : 'text-destructive'"
        >
            {{ error }}
        </div>
        <WaveformChart
            v-else-if="data"
            :timestamps="data.timestamps"
            :values="data.values"
            :extra-values="data.extraValues"
            :unit="data.unit"
            :label="label"
            :waveform-type="type"
            :bands="bands"
            :categorical="data.categorical ?? false"
            :resolution="data.resolution"
            :sync-key="syncKey"
            :start-epoch="startEpoch"
            :window="view ?? { start: 0, end: durationSec }"
            :refetching="loading"
            @zoom="(s, e) => emit('zoom', s, e)"
            @reset="emit('reset')"
        />
    </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, toRef, watch } from 'vue'
import type uPlot from 'uplot'
import uPlotLib from 'uplot'
import { Loader2, X } from '@lucide/vue'
import { Button } from '@/components/ui/button'
import WaveformChart from './WaveformChart.vue'
import { getNightWaveform, UNREADABLE_CHANNEL } from '@/api/days'
import { BASE_MAX_POINTS, MAX_CACHED_CHUNKS } from '@/constants/waveform'
import { useWaveformWindow } from '@/composables/useWaveformWindow'
import { WAVEFORM_LABELS, type ChartBand } from '@/types'
import {
    buildWaveformParams,
    resolutionOf,
    type WaveformCacheRegistry,
    type WaveformSlice,
} from '@/utils/waveformCache'
import { nightFetcher } from '@/utils/waveformSources'
import type { ZoomWindow } from '@/utils/zoomMath'

// One channel of the night. Fetches only once scrolled into view, and then for the CURRENT shared
// zoom window, so a chart that mounts after a zoom joins it.
const props = defineProps<{
    date: string
    deviceId: number
    type: string
    durationSec: number
    startEpoch: number
    view: ZoomWindow | null // null = whole night
    cacheRegistry: WaveformCacheRegistry
    // Overlapping sessions keep one series each, so the cache's single-series flattening is skipped.
    overlapping: boolean
    bands?: ChartBand[]
    syncKey: uPlot.SyncPubSub
}>()

const emit = defineEmits<{
    zoom: [startSec: number, endSec: number]
    reset: []
    remove: []
}>()

const label = computed(() => WAVEFORM_LABELS[props.type] ?? props.type)

// Overlap series keep `undefined` for alignment holes (line continues) and `null` for real gaps.
type ChartData = Omit<WaveformSlice, 'values'> & {
    values: (number | null | undefined)[]
    extraValues?: (number | null | undefined)[][]
}

const cached = useWaveformWindow(
    (type) => nightFetcher(props.date, type, props.deviceId, props.durationSec),
    toRef(props, 'type'),
    props.cacheRegistry,
    toRef(props, 'durationSec'),
)

const overlapData = shallowRef<ChartData | null>(null)
const overlapLoading = ref(false)
const overlapError = ref<string | null>(null)
let overlapAbort: AbortController | null = null
// Joined overlap results by exact window. The shared cache can't hold them: it flattens every
// segment into one series. Like it, the full night is never evicted; the rest evict LRU.
const overlapCache = new Map<string, ChartData>()

const data = computed<ChartData | null>(() =>
    props.overlapping ? overlapData.value : cached.data.value,
)
const loading = computed(() => (props.overlapping ? overlapLoading.value : cached.loading.value))
const error = computed(() => (props.overlapping ? overlapError.value : cached.error.value))
// An unreadable channel is a state of the data, not a failed request, so it is not shown as one.
const unreadable = computed(() => error.value?.startsWith(UNREADABLE_CHANNEL) ?? false)

async function loadOverlapping(start: number, end: number): Promise<void> {
    // Supersede any pending request first, so it can't overwrite a cache hit when it settles.
    overlapAbort?.abort()
    overlapAbort = null
    const key = `${start}:${end}`
    const hit = overlapCache.get(key)
    if (hit) {
        overlapCache.delete(key)
        overlapCache.set(key, hit)
        overlapData.value = hit
        overlapError.value = null
        overlapLoading.value = false
        return
    }
    const controller = new AbortController()
    overlapAbort = controller
    overlapLoading.value = true
    try {
        const r = await getNightWaveform(
            props.date,
            props.type,
            {
                device_id: props.deviceId,
                ...buildWaveformParams(
                    { startSec: start, endSec: end, maxPoints: BASE_MAX_POINTS },
                    props.durationSec,
                ),
            },
            controller.signal,
        )
        if (overlapAbort !== controller) return
        const tables = r.segments.map((s) => [s.timestamps, s.values] as uPlot.AlignedData)
        // Retain each segment's own nulls (real gaps); join holes become undefined (aligned only).
        const joined = tables.length
            ? uPlotLib.join(
                  tables,
                  tables.map(() => [0, 1]),
              )
            : [[], []]
        const [ts, first, ...rest] = joined as [number[], ...(number | null | undefined)[][]]
        overlapData.value = {
            timestamps: ts,
            values: first ?? [],
            extraValues: rest,
            unit: r.unit,
            resolution: resolutionOf(r.thinning),
            categorical: r.categorical,
        }
        overlapCache.set(key, overlapData.value)
        const fullNight = `0:${props.durationSec}`
        const evictable = [...overlapCache.keys()].filter((k) => k !== fullNight)
        for (const k of evictable.slice(0, Math.max(0, evictable.length - MAX_CACHED_CHUNKS))) {
            overlapCache.delete(k)
        }
        overlapError.value = null
    } catch (err: unknown) {
        if (overlapAbort !== controller) return
        if (err instanceof Error && err.name !== 'CanceledError') overlapError.value = err.message
    } finally {
        if (overlapAbort === controller) overlapLoading.value = false
    }
}

const visible = ref(false)
const rootRef = ref<HTMLElement>()
let observer: IntersectionObserver | null = null
// The window last dispatched; `undefined` until the first load. A zoom while off-screen leaves it
// behind `props.view`, and the chart catches up once it scrolls back into view.
let loadedView: ZoomWindow | null | undefined

function load(): void {
    if (!visible.value) return
    loadedView = props.view
    const start = props.view?.start ?? 0
    const end = props.view?.end ?? props.durationSec
    if (props.overlapping) void loadOverlapping(start, end)
    else cached.loadWindow(start, end)
}

onMounted(() => {
    observer = new IntersectionObserver((entries) => {
        visible.value = entries[entries.length - 1].isIntersecting
        if (visible.value && loadedView !== props.view) load()
    })
    if (rootRef.value) observer.observe(rootRef.value)
})

onBeforeUnmount(() => {
    observer?.disconnect()
    overlapAbort?.abort()
    cached.reset()
})

watch(() => props.view, load)
</script>
