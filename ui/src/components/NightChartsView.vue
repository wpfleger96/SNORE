<template>
    <div class="flex flex-col gap-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
            <p class="text-xs text-muted-foreground">
                Drag across any chart to zoom; every chart and the event lanes follow.
            </p>
            <div class="flex items-center gap-2">
                <!-- Keyed on the hidden list: an uncontrolled Select emits only when its value
                     changes, so without a fresh one, showing the same chart twice would do nothing. -->
                <Select
                    v-if="hidden.length"
                    :key="hidden.join()"
                    @update:model-value="(v) => showChart(v as string)"
                >
                    <SelectTrigger class="h-8 w-[180px] text-sm">
                        <SelectValue placeholder="Show chart" />
                    </SelectTrigger>
                    <SelectContent>
                        <SelectItem v-for="t in hidden" :key="t" :value="t">
                            {{ WAVEFORM_LABELS[t] ?? t }}
                        </SelectItem>
                    </SelectContent>
                </Select>
                <Button variant="outline" size="sm" :disabled="!view" @click="resetZoom">
                    <ZoomOut class="mr-2 h-4 w-4" />
                    Reset Zoom
                </Button>
            </div>
        </div>
        <!-- Inset like the chart cards (border + p-3) so the lanes' plot area lines up with theirs. -->
        <EventLanesChart
            v-if="timeline.lanes.length"
            class="border-x border-transparent px-3"
            :lanes="timeline.lanes"
            :start-epoch="startEpoch"
            :duration-sec="timeline.duration_seconds"
            :window="view"
            :sync-key="syncKey"
            @zoom="onZoom"
            @reset="resetZoom"
        />
        <p
            v-if="timeline.completeness.derived_large_leak_unavailable"
            class="text-xs text-muted-foreground"
        >
            {{ DERIVED_LARGE_LEAK_UNAVAILABLE }}
        </p>
        <p v-if="overlapNote" class="text-xs text-muted-foreground">{{ overlapNote }}</p>
        <NightChart
            v-for="type in shown"
            :key="`${deviceId}-${type}`"
            :date="timeline.date"
            :device-id="deviceId"
            :type="type"
            :duration-sec="timeline.duration_seconds"
            :start-epoch="startEpoch"
            :view="view"
            :cache-registry="cacheRegistry"
            :overlapping="timeline.overlaps.length > 0"
            :bands="type === 'leak' ? largeLeakBands : undefined"
            :sync-key="syncKey"
            @zoom="onZoom"
            @reset="resetZoom"
            @remove="hideChart(type)"
        />
    </div>
</template>

<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import uPlot from 'uplot'
import { ZoomOut } from '@lucide/vue'
import { Button } from '@/components/ui/button'
import {
    Select,
    SelectContent,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from '@/components/ui/select'
import EventLanesChart from './EventLanesChart.vue'
import { abandonPendingZooms } from '@/utils/uplotZoom'
import { DERIVED_LARGE_LEAK_UNAVAILABLE, largeLeakLaneBands } from '@/constants/eventLanes'
import NightChart from './NightChart.vue'
import { WAVEFORM_LABELS, type NightTimeline } from '@/types'
import type { WaveformCacheRegistry } from '@/utils/waveformCache'
import { sameWindow, type ZoomWindow } from '@/utils/zoomMath'

const props = defineProps<{
    timeline: NightTimeline
    deviceId: number
    cacheRegistry: WaveformCacheRegistry
}>()

const emit = defineEmits<{
    /** The selected x range in seconds from night_start; null for the whole night. */
    selection: [window: ZoomWindow | null]
}>()

const syncKey = uPlot.sync(`night-sync-${crypto.randomUUID()}`)
const view = shallowRef<ZoomWindow | null>(null)
const hiddenSet = ref(new Set<string>())
const shown = computed(() => props.timeline.channels.filter((t) => !hiddenSet.value.has(t)))
const hidden = computed(() => props.timeline.channels.filter((t) => hiddenSet.value.has(t)))

const startEpoch = computed(() => {
    const ms = props.timeline.night_start ? new Date(props.timeline.night_start).getTime() : NaN
    return Number.isFinite(ms) ? Math.floor(ms / 1000) : 0
})

// Overlapping sessions are drawn as separate lines; say so, naming every session involved.
const overlapNote = computed(() => {
    const ids = [...new Set(props.timeline.overlaps.flatMap((o) => o.session_ids))].sort(
        (a, b) => a - b,
    )
    return ids.length
        ? `Sessions overlap: ${ids.join(', ')} record at the same time, each drawn as its own line.`
        : null
})

// The leak chart bands Large Leak from the timeline's LL lane (device and derived alike).
const largeLeakBands = computed(() => largeLeakLaneBands(props.timeline.lanes))

// The one owner of the night's x range: every lane and chart renders `view`, including ones that
// mount or rebuild after a zoom.
// One drag zooms every synced chart and the lanes, and each emits the same window: only the first
// may change `view`, or every chart would reload once per chart.
function onZoom(start: number, end: number): void {
    if (!sameWindow(view.value, { start, end })) view.value = { start, end }
}

watch(view, (w) => emit('selection', w))

function resetZoom(): void {
    abandonPendingZooms()
    view.value = null
}

function hideChart(type: string): void {
    hiddenSet.value = new Set([...hiddenSet.value, type])
}

function showChart(type: string): void {
    const next = new Set(hiddenSet.value)
    next.delete(type)
    hiddenSet.value = next
}
</script>
