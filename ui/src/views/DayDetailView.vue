<template>
    <div v-if="loading" class="loading-state">
        <Loader2 class="inline h-4 w-4 animate-spin" /> Loading day...
    </div>

    <ErrorState v-else-if="error" :message="error" :retry="reload" />

    <div v-else-if="!data" class="empty-day">
        <p class="empty-message">No CPAP data recorded for this date.</p>
        <RouterLink :to="`/apple-health/${props.dayDate}`" class="back-link">
            <ArrowLeft class="inline h-4 w-4" /> Apple Health night detail
        </RouterLink>
    </div>

    <div v-else class="day-detail">
        <RouterLink to="/" class="back-link">
            <ArrowLeft class="inline h-4 w-4" /> Dashboard
        </RouterLink>

        <div class="day-header">
            <h1>{{ formatDateWithWeekday(data.date) }}</h1>
            <Select
                v-if="timeline?.other_device_ids.length && timeline.device_id != null"
                :model-value="String(timeline.device_id)"
                @update:model-value="(v) => selectDevice(Number(v))"
            >
                <SelectTrigger class="device-switcher h-8 w-[180px] text-sm" aria-label="Device">
                    <SelectValue />
                </SelectTrigger>
                <SelectContent>
                    <SelectItem v-for="id in deviceIds" :key="id" :value="String(id)">
                        Device {{ id }}
                    </SelectItem>
                </SelectContent>
            </Select>
        </div>

        <div class="stats-grid mb-6">
            <StatCard
                label="Total Hours"
                :value="data.total_therapy_hours ?? null"
                unit="hr"
                :decimals="1"
                glossary-key="usage"
            />
            <StatCard label="AHI" :value="data.ahi ?? null" :decimals="1" glossary-key="ahi">
                <template v-if="ahiSourceNote" #default>{{ ahiSourceNote }}</template>
            </StatCard>
            <StatCard label="Sessions" :value="data.session_count" :decimals="0" />
            <StatCard label="OAI" :value="data.oai ?? null" :decimals="2" glossary-key="oai" />
            <StatCard label="CAI" :value="data.cai ?? null" :decimals="2" glossary-key="cai" />
            <StatCard label="HI" :value="data.hi ?? null" :decimals="2" glossary-key="hi" />
            <StatCard
                label="Obstructive Apneas"
                :value="data.obstructive_apneas"
                :decimals="0"
                glossary-key="obstructive_apneas"
            />
            <StatCard
                label="Central Apneas"
                :value="data.central_apneas"
                :decimals="0"
                glossary-key="central_apneas"
            />
            <StatCard
                v-if="data.unclassified_apneas != null"
                label="Unclassified Apneas"
                :value="data.unclassified_apneas"
                :decimals="0"
                glossary-key="unclassified_apneas"
            />
            <StatCard
                label="Hypopneas"
                :value="data.hypopneas"
                :decimals="0"
                glossary-key="hypopneas"
            />
            <StatCard
                v-if="data.reras != null"
                label="RERAs"
                :value="data.reras"
                :decimals="0"
                glossary-key="reras"
            />
            <StatCard
                label="Time in Apnea"
                :value="data.time_in_apnea_seconds ?? null"
                :display="
                    data.time_in_apnea_seconds != null
                        ? formatTimeOffset(data.time_in_apnea_seconds)
                        : null
                "
                glossary-key="time_in_apnea"
            />
        </div>

        <NightJournalCard
            :night-date="data.date"
            :initial="data.journal"
            :selection="bookmarkSelection"
            :can-write="canWrite"
        />

        <p class="mb-6">
            <RouterLink :to="`/days/${data.date}/experimental`" class="session-link">
                Experimental breath analysis →
            </RouterLink>
        </p>

        <!-- Pressure group -->
        <div
            v-if="
                data.avg_pressure != null || data.pressure_min != null || data.pressure_95th != null
            "
            class="stats-grid mb-6"
        >
            <StatCard
                v-if="data.avg_pressure != null"
                label="Pressure Mean"
                :value="data.avg_pressure"
                unit="cmH₂O"
                :decimals="1"
                glossary-key="pressure"
            />
            <StatCard
                v-if="data.pressure_min != null"
                label="Pressure Min"
                :value="data.pressure_min"
                unit="cmH₂O"
                :decimals="1"
            />
            <StatCard
                v-if="data.pressure_max != null"
                label="Pressure Max"
                :value="data.pressure_max"
                unit="cmH₂O"
                :decimals="1"
            />
            <StatCard
                v-if="data.pressure_median != null"
                label="Pressure Median"
                :value="data.pressure_median"
                unit="cmH₂O"
                :decimals="1"
            />
            <StatCard
                v-if="data.pressure_95th != null"
                label="Pressure 95th"
                :value="data.pressure_95th"
                unit="cmH₂O"
                :decimals="1"
            />
            <StatCard
                v-if="data.pressure_99_5th != null"
                label="Pressure 99.5th"
                :value="data.pressure_99_5th"
                unit="cmH₂O"
                :decimals="1"
            />
        </div>

        <!-- EPAP group -->
        <div
            v-if="data.epap_min != null || data.epap_mean != null || data.epap_95th != null"
            class="stats-grid mb-6"
        >
            <StatCard
                v-if="data.epap_mean != null"
                label="EPAP Mean"
                :value="data.epap_mean"
                unit="cmH₂O"
                :decimals="1"
                glossary-key="epap"
            />
            <StatCard
                v-if="data.epap_min != null"
                label="EPAP Min"
                :value="data.epap_min"
                unit="cmH₂O"
                :decimals="1"
            />
            <StatCard
                v-if="data.epap_max != null"
                label="EPAP Max"
                :value="data.epap_max"
                unit="cmH₂O"
                :decimals="1"
            />
            <StatCard
                v-if="data.epap_median != null"
                label="EPAP Median"
                :value="data.epap_median"
                unit="cmH₂O"
                :decimals="1"
            />
            <StatCard
                v-if="data.epap_95th != null"
                label="EPAP 95th"
                :value="data.epap_95th"
                unit="cmH₂O"
                :decimals="1"
            />
            <StatCard
                v-if="data.epap_99_5th != null"
                label="EPAP 99.5th"
                :value="data.epap_99_5th"
                unit="cmH₂O"
                :decimals="1"
            />
        </div>

        <!-- Leak group -->
        <div
            v-if="
                data.avg_leak != null ||
                data.leak_min != null ||
                data.leak_95th != null ||
                data.leak_redline
            "
            class="stats-grid mb-6"
        >
            <StatCard
                v-if="data.avg_leak != null"
                label="Leak Mean"
                :value="data.avg_leak"
                unit="L/min"
                :decimals="1"
                glossary-key="leak"
            />
            <StatCard
                v-if="data.leak_min != null"
                label="Leak Min"
                :value="data.leak_min"
                unit="L/min"
                :decimals="1"
            />
            <StatCard
                v-if="data.leak_max != null"
                label="Leak Max"
                :value="data.leak_max"
                unit="L/min"
                :decimals="1"
            />
            <StatCard
                v-if="data.leak_95th != null"
                label="Leak 95th"
                :value="data.leak_95th"
                unit="L/min"
                :decimals="1"
            />
            <StatCard
                v-if="data.leak_99_5th != null"
                label="Leak 99.5th"
                :value="data.leak_99_5th"
                unit="L/min"
                :decimals="1"
            />
            <template v-if="data.leak_redline">
                <StatCard
                    label="Time Over Redline"
                    :value="data.leak_redline.leak_above_24_pct ?? null"
                    unit="%"
                    :decimals="1"
                    glossary-key="leak_redline"
                />
                <StatCard
                    label="Large Leak"
                    :value="data.leak_redline.large_leak_pct ?? null"
                    unit="%"
                    :decimals="2"
                    glossary-key="large_leak"
                />
            </template>
        </div>

        <!-- SpO₂ group -->
        <div
            v-if="data.avg_spo2 != null || data.spo2_min != null || data.spo2_max != null"
            class="stats-grid mb-6"
        >
            <StatCard
                v-if="data.avg_spo2 != null"
                label="SpO₂ Mean"
                :value="data.avg_spo2"
                unit="%"
                :decimals="1"
                glossary-key="spo2"
            />
            <StatCard
                v-if="data.spo2_min != null"
                label="SpO₂ Min"
                :value="data.spo2_min"
                unit="%"
                :decimals="1"
            />
            <StatCard
                v-if="data.spo2_max != null"
                label="SpO₂ Max"
                :value="data.spo2_max"
                unit="%"
                :decimals="1"
            />
        </div>

        <DeviceChannelStatsTable :stats="data.channel_stats" />
        <TimeAtPressureChart :tap="data.time_at_pressure" />
        <RunningAhiChart :segments="data.running_ahi" />
        <SessionBar :spans="data.mask_on_spans" />
        <MaskOnSpansTable :spans="data.mask_on_spans" />
        <MaskOnSpansTable
            title="Large Leak Spans"
            :spans="data.leak_redline?.large_leak_spans"
            :total="data.leak_redline?.large_leak_span_count"
        />

        <!-- Apple Health group -->
        <template v-if="data.health_sleep">
            <div class="apple-health-section">
                <h2>Apple Health</h2>
                <div class="stats-grid mb-4">
                    <StatCard
                        label="Time in Bed"
                        :value="secToHours(data.health_sleep.time_in_bed_seconds)"
                        unit="hr"
                        :decimals="1"
                        glossary-key="time_in_bed"
                    />
                    <StatCard
                        label="Total Sleep"
                        :value="secToHours(data.health_sleep.total_sleep_seconds)"
                        unit="hr"
                        :decimals="1"
                        glossary-key="total_sleep"
                    />
                    <StatCard
                        label="Efficiency"
                        :value="data.health_sleep.sleep_efficiency_pct ?? null"
                        unit="%"
                        :decimals="1"
                        glossary-key="sleep_efficiency"
                    />
                    <StatCard
                        label="Core"
                        :value="secToHours(data.health_sleep.core_seconds)"
                        unit="hr"
                        :decimals="1"
                        glossary-key="core_sleep"
                    />
                    <StatCard
                        label="Deep"
                        :value="secToHours(data.health_sleep.deep_seconds)"
                        unit="hr"
                        :decimals="1"
                        glossary-key="deep_sleep"
                    />
                    <StatCard
                        label="REM"
                        :value="secToHours(data.health_sleep.rem_seconds)"
                        unit="hr"
                        :decimals="1"
                        glossary-key="rem_sleep"
                    />
                </div>
                <RouterLink :to="`/apple-health/${data.date}`" class="session-link">
                    Apple Health night detail →
                </RouterLink>
            </div>
        </template>

        <p v-if="timelineError" class="timeline-error">
            Night charts unavailable: {{ timelineError }}
        </p>
        <div
            v-else-if="timeline?.night_start && timeline.device_id != null"
            class="night-charts-section"
        >
            <h2>Night charts</h2>
            <p v-if="timeline.excluded_session_count > 0" class="excluded-note">
                {{ timeline.excluded_session_count }} disabled
                {{ timeline.excluded_session_count === 1 ? 'session' : 'sessions' }} not shown
            </p>
            <NightChartsView
                :key="timeline.device_id"
                :timeline="timeline"
                :device-id="timeline.device_id"
                :cache-registry="cacheRegistry"
                @selection="(w) => (chartSelection = w)"
            />
        </div>

        <div v-if="data.session_ids?.length" class="sessions-section">
            <h2>Sessions</h2>
            <Table>
                <TableHeader>
                    <TableRow>
                        <TableHead>#</TableHead>
                        <TableHead>Session ID</TableHead>
                    </TableRow>
                </TableHeader>
                <TableBody>
                    <TableRow v-for="(id, i) in data.session_ids" :key="id">
                        <TableCell class="text-muted-foreground">{{ i + 1 }}</TableCell>
                        <TableCell>
                            <RouterLink :to="`/sessions/${id}`" class="session-link">
                                {{ id }}
                            </RouterLink>
                        </TableCell>
                    </TableRow>
                </TableBody>
            </Table>
        </div>
    </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { isAxiosError } from 'axios'
import NightChartsView from '@/components/NightChartsView.vue'
import {
    Select,
    SelectContent,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from '@/components/ui/select'
import StatCard from '@/components/StatCard.vue'
import DeviceChannelStatsTable from '@/components/DeviceChannelStatsTable.vue'
import MaskOnSpansTable from '@/components/MaskOnSpansTable.vue'
import SessionBar from '@/components/SessionBar.vue'
import RunningAhiChart from '@/components/RunningAhiChart.vue'
import TimeAtPressureChart from '@/components/TimeAtPressureChart.vue'
import {
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
} from '@/components/ui/table'
import { Loader2, ArrowLeft } from '@lucide/vue'
import { getDay, getNightTimeline } from '@/api/days'
import type { DayDetail, NightTimeline } from '@/types'
import { createWaveformCacheRegistry } from '@/utils/waveformCache'
import { formatDateWithWeekday, formatTimeOffset, secToHours } from '@/utils/formatting'
import ErrorState from '@/components/ErrorState.vue'
import NightJournalCard from '@/components/NightJournalCard.vue'
import { useAuth } from '@/composables/useAuth'
import { useUnits } from '@/composables/useUnits'
import { addSecondsToWallClock } from '@/utils/journal'
import type { ZoomWindow } from '@/utils/zoomMath'

const props = defineProps<{ dayDate: string }>()

const route = useRoute()
const router = useRouter()

const data = shallowRef<DayDetail | null>(null)
const timeline = shallowRef<NightTimeline | null>(null)
// A failed timeline request (not a 404, which means no night) hides the charts with a one-line note.
const timelineError = ref<string | null>(null)
const loading = ref(true)
const error = ref<string | null>(null)

// One device per page: Day detail, the timeline and every chart load for the same device. Unset
// (the server's lowest-ID default) until the timeline resolves it or `?device=` pins it.
function routeDevice(): number | undefined {
    const id = Number(route?.query.device)
    return Number.isInteger(id) && id > 0 ? id : undefined
}
const deviceId = ref<number | undefined>(routeDevice())
const cacheRegistry = createWaveformCacheRegistry()
const { canWrite } = useAuth()
const { loadUnits } = useUnits()

// The charts' zoom window is the range a new bookmark covers, as device wall-clock times.
const chartSelection = shallowRef<ZoomWindow | null>(null)
const bookmarkSelection = computed(() => {
    const start = timeline.value?.night_start
    const w = chartSelection.value
    if (!start || !w) return null
    return {
        start: addSecondsToWallClock(start, w.start),
        end: addSecondsToWallClock(start, w.end),
    }
})

const deviceIds = computed(() =>
    timeline.value?.device_id == null
        ? []
        : [timeline.value.device_id, ...timeline.value.other_device_ids].sort((a, b) => a - b),
)

/** A 404 is the "no such day" empty state, not a load failure. */
function orNull<T>(p: Promise<T>): Promise<T | null> {
    return p.catch((err: unknown) => {
        if (isAxiosError(err) && err.response?.status === 404) return null
        throw err
    })
}

// Each load is one generation with its own AbortController; a response from an older generation
// (another date or device) is dropped, so two devices never mix on the page.
let controller: AbortController | null = null

async function reload(): Promise<void> {
    controller?.abort()
    const thisController = new AbortController()
    controller = thisController
    cacheRegistry.clear()
    loading.value = true
    error.value = null
    try {
        let nightError: string | null = null
        // Units load with the day, so the notes card never shows a weight in the wrong unit.
        const [day, night] = await Promise.all([
            orNull(getDay(props.dayDate, deviceId.value, thisController.signal)),
            // The charts are additive: a timeline failure leaves the rest of the page intact.
            orNull(getNightTimeline(props.dayDate, deviceId.value, thisController.signal)).catch(
                (err: unknown) => {
                    nightError = err instanceof Error ? err.message : 'request failed'
                    return null
                },
            ),
            loadUnits(),
        ])
        if (controller !== thisController) return
        data.value = day
        timeline.value = night
        chartSelection.value = null
        timelineError.value = nightError
        if (night?.device_id != null) deviceId.value = night.device_id
    } catch (err: unknown) {
        if (controller !== thisController) return
        error.value = err instanceof Error ? err.message : 'Failed to load day'
    } finally {
        if (controller === thisController) loading.value = false
    }
}

function selectDevice(id: number): void {
    if (id === deviceId.value) return
    deviceId.value = id
    void router?.replace({ query: { ...route?.query, device: String(id) } })
    void reload()
}

onMounted(() => void reload())
onBeforeUnmount(() => controller?.abort())

// The router reuses this component across dates and history entries: every navigation restores
// the device from the URL (none means the server default). The switcher's own URL update finds
// the device already selected and reloads nothing extra.
watch(
    () => [props.dayDate, route?.query.device] as const,
    ([date], [prevDate]) => {
        const id = routeDevice()
        if (date === prevDate && id === deviceId.value) return
        deviceId.value = id
        void reload()
    },
)

// Which value the headline AHI is (index_source), so a recount is never
// mistaken for the device's own number.
const ahiSourceNote = computed((): string | null => {
    const day = data.value
    if (day?.ahi == null) return null
    if (day.index_source === 'derived') return 'SNORE recount'
    if (day.index_source !== 'device') return null
    return day.ahi_computed != null
        ? `Device-reported; SNORE recount ${day.ahi_computed.toFixed(1)}`
        : 'Device-reported'
})
</script>

<style scoped>
.day-detail {
    max-width: 1000px;
}

.day-header {
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
}

.night-charts-section {
    margin-bottom: 1.5rem;
}

.night-charts-section h2 {
    font-size: 1.1rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
}

.timeline-error {
    font-size: 0.875rem;
    color: var(--color-destructive);
}

.excluded-note {
    font-size: 0.875rem;
    color: var(--color-muted-foreground);
    margin-bottom: 0.5rem;
}

.day-header h1 {
    font-size: 1.5rem;
    font-weight: 600;
}

.apple-health-section {
    margin-bottom: 1.5rem;
}

.apple-health-section h2 {
    font-size: 1.1rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
}

.sessions-section h2 {
    font-size: 1.1rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
}

.session-link {
    color: var(--color-primary);
}

.session-link:hover {
    text-decoration: underline;
}
</style>
