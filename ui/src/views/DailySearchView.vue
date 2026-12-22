<template>
    <div class="daily-search">
        <h1 class="page-title">Daily Search</h1>
        <p class="text-muted-foreground mb-4 text-sm">
            Find CPAP nights that meet every condition. Device conditions must all be met by one
            device.
        </p>

        <form class="section-card" @submit.prevent="newSearch">
            <div
                v-for="(row, i) in rows"
                :key="i"
                class="condition-row"
                data-testid="condition-row"
            >
                <NativeSelect
                    :model-value="row.field"
                    aria-label="Field"
                    @update:model-value="setField(i, String($event) as SearchField)"
                >
                    <NativeSelectOption
                        v-for="(label, key) in FIELD_LABELS"
                        :key="key"
                        :value="key"
                    >
                        {{ key === 'weight_kg' ? `Weight (${weightUnit})` : label }}
                    </NativeSelectOption>
                </NativeSelect>
                <NativeSelect v-model="row.op" aria-label="Operator">
                    <NativeSelectOption v-for="op in opsFor(row.field)" :key="op" :value="op">
                        {{ op }}
                    </NativeSelectOption>
                </NativeSelect>
                <input
                    v-if="row.op !== 'exists'"
                    :value="row.value"
                    class="condition-value"
                    @input="editValue(i, ($event.target as HTMLInputElement).value)"
                    aria-label="Value"
                    :inputmode="TEXT_FIELDS.has(row.field) ? 'text' : 'decimal'"
                    :placeholder="TEXT_FIELDS.has(row.field) ? 'text' : 'value'"
                />
                <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    aria-label="Remove condition"
                    :disabled="rows.length === 1"
                    @click="rows.splice(i, 1)"
                >
                    <X class="h-4 w-4" />
                </Button>
            </div>

            <div class="search-actions">
                <Button
                    type="button"
                    variant="outline"
                    :disabled="rows.length >= MAX_CONDITIONS"
                    @click="rows.push(emptyRow())"
                >
                    <Plus class="h-4 w-4" /> Add condition
                </Button>
                <label class="date-bound">
                    From <input v-model="fromDate" type="date" aria-label="From date" />
                </label>
                <label class="date-bound">
                    To <input v-model="toDate" type="date" aria-label="To date" />
                </label>
                <Button type="submit" :disabled="!canSearch || loading">Search</Button>
            </div>
        </form>

        <div v-if="loading" class="loading-state">
            <Loader2 class="h-4 w-4 animate-spin" /> Searching...
        </div>
        <ErrorState v-else-if="error" :message="error" :retry="runSearch" />
        <div v-else-if="results" class="section-card">
            <h2>{{ results.total }} {{ results.total === 1 ? 'night' : 'nights' }}</h2>
            <p v-if="results.total === 0" class="text-muted-foreground text-sm">
                No nights meet every condition.
            </p>
            <div v-else-if="isMobile" class="card-list">
                <div
                    v-for="night in results.items"
                    :key="`${night.date}-${night.device_id}`"
                    class="data-card"
                    data-testid="search-result"
                >
                    <div class="data-card-header">
                        <RouterLink
                            :to="{
                                path: `/days/${night.date}`,
                                query: { device: night.device_id },
                            }"
                            class="result-link"
                        >
                            {{ formatDateWithWeekday(night.date) }}
                        </RouterLink>
                    </div>
                    <div
                        v-for="[label, value] in resultCells(night)"
                        :key="label"
                        class="data-card-row"
                    >
                        <span class="data-card-label">{{ label }}</span>
                        <span class="data-card-value">{{ value }}</span>
                    </div>
                </div>
            </div>
            <Table v-else>
                <TableHeader>
                    <TableRow>
                        <TableHead>Night</TableHead>
                        <TableHead v-for="label in RESULT_LABELS" :key="label">{{
                            label
                        }}</TableHead>
                    </TableRow>
                </TableHeader>
                <TableBody>
                    <TableRow
                        v-for="night in results.items"
                        :key="`${night.date}-${night.device_id}`"
                        data-testid="search-result"
                    >
                        <TableCell>
                            <RouterLink
                                :to="{
                                    path: `/days/${night.date}`,
                                    query: { device: night.device_id },
                                }"
                                class="result-link"
                            >
                                {{ formatDateWithWeekday(night.date) }}
                            </RouterLink>
                        </TableCell>
                        <TableCell v-for="[label, value] in resultCells(night)" :key="label">{{
                            value
                        }}</TableCell>
                    </TableRow>
                </TableBody>
            </Table>
            <PaginationBar
                v-if="results.total > PAGE_SIZE"
                :total="results.total"
                :page-size="PAGE_SIZE"
                :offset="offset"
                @page="changePage"
            />
        </div>
    </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { Loader2, Plus, X } from '@lucide/vue'
import { searchDays } from '@/api/days'
import { getPreferences } from '@/api/me'
import ErrorState from '@/components/ErrorState.vue'
import PaginationBar from '@/components/PaginationBar.vue'
import { useIsMobile } from '@/composables/useIsMobile'
import { Button } from '@/components/ui/button'
import { NativeSelect, NativeSelectOption } from '@/components/ui/native-select'
import {
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
} from '@/components/ui/table'
import type { NightSearchResult, PaginatedResponse } from '@/types'
import { formatDateWithWeekday } from '@/utils/formatting'
import {
    FIELD_LABELS,
    TEXT_FIELDS,
    decodeRows,
    emptyRow,
    encodeRows,
    formatWeight,
    isComplete,
    opsFor,
    toApiCondition,
    type ConditionRow,
    type SearchField,
    type WeightUnit,
} from '@/utils/searchConditions'

const MAX_CONDITIONS = 10
const { isMobile } = useIsMobile()
const PAGE_SIZE = 50

const route = useRoute()
const router = useRouter()

const rows = ref<ConditionRow[]>([emptyRow()])
const fromDate = ref(typeof route.query.from === 'string' ? route.query.from : '')
const toDate = ref(typeof route.query.to === 'string' ? route.query.to : '')
const weightUnit = ref<WeightUnit>('kg')
const offset = ref(0)
const results = ref<PaginatedResponse<NightSearchResult> | null>(null)
const loading = ref(false)
const error = ref<string | null>(null)

const canSearch = computed(() => rows.value.every(isComplete))

const RESULT_LABELS = ['AHI', 'Hours', 'Leak 95th', 'Feeling', 'Weight', 'BMI'] as const

function resultCells(night: NightSearchResult): [string, string][] {
    const values = [
        night.ahi?.toFixed(2),
        night.total_therapy_hours?.toFixed(1),
        night.leak_95th?.toFixed(1),
        night.feeling != null ? (night.feeling / 10).toFixed(1) : undefined,
        formatWeight(night.weight_kg, weightUnit.value),
        night.bmi?.toFixed(1),
    ]
    return RESULT_LABELS.map((label, i) => [label, values[i] ?? '—'])
}

function editValue(i: number, value: string) {
    rows.value[i] = { ...rows.value[i]!, value, kg: undefined }
}

function setField(i: number, field: SearchField) {
    const row = rows.value[i]!
    const keepOp = opsFor(field).includes(row.op)
    rows.value[i] = {
        field,
        op: keepOp ? row.op : opsFor(field)[0]!,
        value: keepOp ? row.value : '',
    }
}

async function runSearch() {
    if (!canSearch.value) return
    loading.value = true
    error.value = null
    router.replace({
        query: {
            c: encodeRows(rows.value, weightUnit.value),
            from: fromDate.value || undefined,
            to: toDate.value || undefined,
        },
    })
    try {
        results.value = await searchDays({
            conditions: rows.value.map((r) => toApiCondition(r, weightUnit.value)),
            from_date: fromDate.value || null,
            to_date: toDate.value || null,
            limit: PAGE_SIZE,
            offset: offset.value,
        })
    } catch (err: unknown) {
        error.value = err instanceof Error ? err.message : 'Search failed'
    } finally {
        loading.value = false
    }
}

function newSearch() {
    offset.value = 0
    void runSearch()
}

function changePage(next: number) {
    offset.value = next
    void runSearch()
}

onMounted(async () => {
    try {
        weightUnit.value = (await getPreferences()).weight_unit ?? 'kg'
    } catch {
        // Fall back to kg; the search itself reports real errors.
    }
    // Decode only once the unit is known: the URL holds kg, the inputs show the preference.
    const saved = decodeRows(route.query.c, weightUnit.value)
    if (saved.length) {
        rows.value = saved
        await runSearch()
    }
})
</script>

<style scoped>
.condition-row {
    display: grid;
    grid-template-columns: minmax(9rem, 1fr) 6.5rem minmax(6rem, 1fr) auto;
    gap: 0.5rem;
    align-items: center;
    margin-bottom: 0.5rem;
}
.condition-value,
.date-bound input {
    height: 2.25rem;
    border: 1px solid var(--border);
    border-radius: 0.375rem;
    padding: 0 0.5rem;
    background: transparent;
    min-width: 0;
}
.search-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    align-items: center;
    margin-top: 0.75rem;
}
.date-bound {
    display: flex;
    gap: 0.375rem;
    align-items: center;
    font-size: 0.875rem;
}
.result-link {
    text-decoration: underline;
}
@media (max-width: 767.98px) {
    .condition-row {
        grid-template-columns: 1fr 5.5rem auto;
    }
    .condition-value {
        grid-column: 1 / 3;
    }
}
</style>
