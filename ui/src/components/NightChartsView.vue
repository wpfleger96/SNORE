<template>
    <div class="flex flex-col gap-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
            <p class="text-xs text-muted-foreground">
                Drag across any chart to zoom; every chart and the event lanes follow.
            </p>
            <div class="flex items-center gap-2">
                <Select v-if="hidden.length" @update:model-value="(v) => showChart(v as string)">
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
        <EventLanesChart
            v-if="timeline.lanes.length"
            ref="lanesRef"
            :lanes="timeline.lanes"
            :start-epoch="startEpoch"
            :duration-sec="timeline.duration_seconds"
            :sync-key="syncKey"
            @zoom="onZoom"
        />
        <NightChart
            v-for="type in shown"
            :key="`${deviceId}-${type}`"
            :ref="(el) => setChartRef(type, el)"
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
            @remove="hideChart(type)"
        />
    </div>
</template>

<script setup lang="ts">
import { computed, nextTick, ref, shallowRef } from 'vue'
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
import NightChart from './NightChart.vue'
import { WAVEFORM_LABELS, type ChartBand, type NightTimeline } from '@/types'
import type { WaveformCacheRegistry } from '@/utils/waveformCache'
import type { ZoomWindow } from '@/utils/zoomMath'

const props = defineProps<{
    timeline: NightTimeline
    deviceId: number
    cacheRegistry: WaveformCacheRegistry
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

// The leak chart bands Large Leak from the timeline's LL lane (device and derived alike).
const largeLeakBands = computed((): ChartBand[] =>
    (props.timeline.lanes.find((l) => l.lane === 'LL')?.markers ?? []).map((m) => ({
        start: m.offset_seconds,
        end: m.offset_seconds + (m.duration_seconds ?? 0),
    })),
)

const lanesRef = ref<InstanceType<typeof EventLanesChart>>()
const chartRefs = new Map<string, InstanceType<typeof NightChart>>()

function setChartRef(type: string, el: unknown): void {
    if (el) chartRefs.set(type, el as InstanceType<typeof NightChart>)
    else chartRefs.delete(type)
}

function onZoom(start: number, end: number): void {
    lanesRef.value?.setScaleX(start, end)
    chartRefs.forEach((c) => c.setScaleX(start, end))
    view.value = { start, end }
}

async function resetZoom(): Promise<void> {
    view.value = null
    await nextTick()
    const end = props.timeline.duration_seconds
    lanesRef.value?.setScaleX(0, end)
    chartRefs.forEach((c) => c.setScaleX(0, end))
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
