import type { SearchCondition } from '@/types'

export type SearchField = SearchCondition['field']
export type SearchOp = SearchCondition['op']
export type WeightUnit = 'kg' | 'lb'

/** One condition as the user types it: display units, value as entered. */
export interface ConditionRow {
    field: SearchField
    op: SearchOp
    value: string
    /** Exact kg threshold restored from a saved URL; cleared when the user edits the value. */
    kg?: number
}

const LB_PER_KG = 2.2046226218

export const NUMBER_OPS = ['<', '<=', '>', '>=', '=', '!='] as const
export const TEXT_OPS = ['exists', 'contains'] as const
export const TEXT_FIELDS: ReadonlySet<SearchField> = new Set(['notes', 'bookmarks'])

export const FIELD_LABELS: Record<SearchField, string> = {
    ahi: 'AHI',
    hours_used: 'Hours used',
    leak_95th: 'Leak 95th (L/min)',
    leak_median: 'Leak median (L/min)',
    feeling: 'Feeling (0–10)',
    weight_kg: 'Weight',
    bmi: 'BMI',
    notes: 'Notes',
    bookmarks: 'Bookmarks',
}

export function opsFor(field: SearchField): readonly SearchOp[] {
    return TEXT_FIELDS.has(field) ? TEXT_OPS : NUMBER_OPS
}

export function emptyRow(field: SearchField = 'ahi'): ConditionRow {
    return { field, op: opsFor(field)[0]!, value: '' }
}

/** Whether the row can be sent: text "exists" needs no value, everything else does. */
export function isComplete(row: ConditionRow): boolean {
    if (row.op === 'exists') return true
    const value = row.value.trim()
    if (TEXT_FIELDS.has(row.field)) return value.length > 0
    return value !== '' && Number.isFinite(Number(value))
}

/** The API condition for a row: feeling ×10 (stored 0–100), weight in kg. */
export function toApiCondition(row: ConditionRow, weightUnit: WeightUnit): SearchCondition {
    if (TEXT_FIELDS.has(row.field)) {
        return row.op === 'exists'
            ? ({ field: row.field, op: 'exists' } as SearchCondition)
            : ({ field: row.field, op: 'contains', value: row.value.trim() } as SearchCondition)
    }
    if (row.kg !== undefined)
        return { field: row.field, op: row.op, value: row.kg } as SearchCondition
    let value = Number(row.value)
    if (row.field === 'feeling') value *= 10
    if (row.field === 'weight_kg' && weightUnit === 'lb') value /= LB_PER_KG
    return { field: row.field, op: row.op, value } as SearchCondition
}

/**
 * Rows as repeated `c` query values, `field|op|value`, so a search can be bookmarked.
 * Weight is stored in kg so a saved URL means the same search under any unit preference.
 */
export function encodeRows(rows: ConditionRow[], weightUnit: WeightUnit): string[] {
    return rows.map((r) => {
        const value =
            r.kg !== undefined
                ? String(r.kg)
                : r.field === 'weight_kg' && weightUnit === 'lb' && isComplete(r)
                  ? String(Number(r.value) / LB_PER_KG)
                  : r.value
        return [r.field, r.op, value].join('|')
    })
}

export function decodeRows(values: unknown, weightUnit: WeightUnit): ConditionRow[] {
    const list = Array.isArray(values) ? values : values == null ? [] : [values]
    return list.flatMap((raw) => {
        if (typeof raw !== 'string') return []
        const [field, op, ...rest] = raw.split('|')
        if (!field || !(field in FIELD_LABELS)) return []
        const typed = field as SearchField
        if (!opsFor(typed).includes(op as SearchOp)) return []
        const value = rest.join('|')
        if (
            typed === 'weight_kg' &&
            weightUnit === 'lb' &&
            value &&
            Number.isFinite(Number(value))
        ) {
            const kg = Number(value)
            const lb = String(Number((kg * LB_PER_KG).toFixed(2)))
            return [{ field: typed, op: op as SearchOp, value: lb, kg }]
        }
        return [{ field: typed, op: op as SearchOp, value }]
    })
}

export function formatWeight(kg: number | null | undefined, unit: WeightUnit): string {
    if (kg == null) return '—'
    return unit === 'lb' ? `${(kg * LB_PER_KG).toFixed(1)} lb` : `${kg.toFixed(1)} kg`
}
