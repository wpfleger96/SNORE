<template>
    <div ref="heatmapEl" class="calendar-heatmap">
        <div class="day-labels">
            <span>Mon</span>
            <span />
            <span>Wed</span>
            <span />
            <span>Fri</span>
            <span />
            <span />
        </div>
        <div class="weeks">
            <div class="month-labels" :style="{ gridTemplateColumns: `repeat(${weeks}, 14px)` }">
                <span v-for="m in monthLabels" :key="m.offset" :style="{ gridColumn: m.offset }">
                    {{ m.label }}
                </span>
            </div>
            <div class="grid" :style="{ gridTemplateColumns: `repeat(${weeks}, 14px)` }">
                <div
                    v-for="cell in cells"
                    :key="cell.date"
                    class="cell"
                    :class="[cell.class, { 'cell--journal': cell.journal }]"
                    :title="cell.title"
                    @click="cell.ahi != null && $emit('day-click', cell.date)"
                />
            </div>
        </div>
    </div>
</template>

<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import type { DayListItem } from '@/types'
import { formatIso, parseLocalDate } from '@/utils/formatting'
import { ahiColorClass } from '@/utils/ahiScale'

const props = defineProps<{
    days: DayListItem[]
    monthsBack?: number
}>()

defineEmits<{
    'day-click': [date: string]
}>()

// Which value a day's headline AHI is (DayListItem.index_source), shown in the
// cell tooltip so a recount is never mistaken for the device's own number.
const AHI_SOURCE_LABELS: Record<NonNullable<DayListItem['index_source']>, string> = {
    device: 'device-reported',
    derived: 'SNORE recount',
}

function cellTitle(date: string, day: DayListItem | undefined): string {
    if (day?.ahi == null) return `${date}: AHI N/A`
    const source = day.index_source ? ` (${AHI_SOURCE_LABELS[day.index_source]})` : ''
    const journal = day.has_notes || day.has_bookmarks ? ', has your notes' : ''
    return `${date}: AHI ${day.ahi.toFixed(1)}${source}${journal}`
}

const monthsBack = computed(() => props.monthsBack ?? 6)

const heatmapEl = ref<HTMLElement | null>(null)

const dayMap = computed(() => {
    const map = new Map<string, DayListItem>()
    for (const d of props.days) map.set(d.date, d)
    return map
})

const cells = computed(() => {
    const end = new Date()
    const start = new Date()
    start.setMonth(start.getMonth() - monthsBack.value)
    // Align start to Monday
    const dayOfWeek = start.getDay()
    const diff = dayOfWeek === 0 ? -6 : 1 - dayOfWeek
    start.setDate(start.getDate() + diff)

    const result: {
        date: string
        ahi: number | null
        class: string
        title: string
        journal: boolean
    }[] = []
    const cur = new Date(start)
    while (cur <= end) {
        const iso = formatIso(cur)
        const day = dayMap.value.get(iso)
        result.push({
            date: iso,
            ahi: day?.ahi ?? null,
            class: ahiColorClass(day?.ahi ?? null),
            title: cellTitle(iso, day),
            journal: Boolean(day?.has_notes || day?.has_bookmarks),
        })
        cur.setDate(cur.getDate() + 1)
    }
    return result
})

const weeks = computed(() => Math.ceil(cells.value.length / 7))

// Show the most recent weeks first when the grid overflows horizontally.
// Watch the cells source (not just mount): monthsBack flips 3↔6 on rotation,
// rebuilding the grid, so the scroll anchor must be re-applied.
watch(
    cells,
    async () => {
        await nextTick()
        if (heatmapEl.value) heatmapEl.value.scrollLeft = heatmapEl.value.scrollWidth
    },
    { immediate: true },
)

// Drop the first label when its month covers only one column before the next
// starts (Monday alignment spills the grid into the prior month). Only the
// first label can be that close: full months span ≥4 week columns.
const MIN_LABEL_GAP = 2

const monthLabels = computed(() => {
    const labels: { label: string; offset: number }[] = []
    let lastMonth = -1
    for (let i = 0; i < cells.value.length; i += 7) {
        const d = parseLocalDate(cells.value[i].date)
        if (d.getMonth() !== lastMonth) {
            lastMonth = d.getMonth()
            const offset = Math.floor(i / 7) + 1
            const prev = labels.at(-1)
            if (prev && offset - prev.offset < MIN_LABEL_GAP) labels.pop()
            labels.push({
                label: d.toLocaleString(undefined, { month: 'short' }),
                offset,
            })
        }
    }
    return labels
})
</script>

<style scoped>
.calendar-heatmap {
    --month-row: 1.25rem;
    display: flex;
    gap: 0.25rem;
    overflow-x: auto;
}

.day-labels {
    /* Pin to the left edge of the scroll container; cells slide under it. */
    position: sticky;
    left: 0;
    z-index: 1;
    background: var(--color-card);
    display: grid;
    grid-template-rows: repeat(7, 14px);
    gap: 2px;
    font-size: 0.65rem;
    color: var(--color-muted-foreground);
    /* Match the month-label row height so weekday rows align with cell rows.
       Padding, not margin, so the sticky background covers month labels
       scrolling under it when the grid overflows horizontally. */
    padding-top: var(--month-row);
    text-align: right;
    padding-right: 0.25rem;
}

.month-labels {
    display: grid;
    gap: 2px;
    font-size: 0.65rem;
    color: var(--color-muted-foreground);
    height: var(--month-row);
    line-height: 1rem;
    /* Labels are wider than a week column: overflow it rather than wrap. */
    white-space: nowrap;
}

.grid {
    display: grid;
    grid-template-rows: repeat(7, 14px);
    grid-auto-flow: column;
    gap: 2px;
}

.cell {
    width: 14px;
    height: 14px;
    border-radius: 2px;
    cursor: pointer;
    position: relative;
}

/* A night with the user's notes or bookmarks gets a small dot in the corner. */
.cell--journal::after {
    content: '';
    position: absolute;
    top: 2px;
    right: 2px;
    width: 4px;
    height: 4px;
    border-radius: 50%;
    background: var(--color-foreground);
}

.cell--empty {
    background: var(--color-muted);
    cursor: default;
}
.cell--good {
    background: var(--ahi-good-fill);
}
.cell--mild {
    background: var(--ahi-mild-fill);
}
.cell--moderate {
    background: var(--ahi-moderate-fill);
}
.cell--severe {
    background: var(--ahi-severe-fill);
}
</style>
