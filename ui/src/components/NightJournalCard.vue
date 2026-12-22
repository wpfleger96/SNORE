<template>
    <section class="section-card journal-card" aria-labelledby="journal-heading">
        <h2 id="journal-heading">Your notes</h2>

        <div class="journal-grid">
            <div class="journal-field journal-notes">
                <label for="journal-notes" class="field-label">Notes</label>
                <textarea
                    id="journal-notes"
                    v-model="notesDraft"
                    class="field-input journal-textarea"
                    rows="4"
                    maxlength="10000"
                    placeholder="How did the night go?"
                    :disabled="!canWrite"
                    @blur="saveNotes"
                />
            </div>

            <div class="journal-field">
                <label for="journal-feeling" class="field-label">
                    Feeling
                    <span class="journal-value">{{
                        feelingDraft == null ? 'not set' : `${feelingDraft.toFixed(1)} / 10`
                    }}</span>
                </label>
                <div class="journal-inline">
                    <input
                        id="journal-feeling"
                        type="range"
                        min="0"
                        max="10"
                        step="0.1"
                        class="journal-slider"
                        :value="feelingDraft ?? 5"
                        :disabled="!canWrite"
                        @input="feelingDraft = Number(($event.target as HTMLInputElement).value)"
                        @change="saveFeeling"
                    />
                    <button
                        v-if="canWrite && journal.feeling != null"
                        type="button"
                        class="action-btn action-btn--ghost"
                        @click="clearFeeling"
                    >
                        Clear
                    </button>
                </div>
            </div>

            <div class="journal-field">
                <label for="journal-weight" class="field-label">
                    Weight ({{ weightUnit }})
                    <span v-if="ownWeight?.source === 'apple_health'" class="source-tag">
                        from Apple Health
                    </span>
                </label>
                <input
                    id="journal-weight"
                    v-model="weightDraft"
                    type="number"
                    inputmode="decimal"
                    min="0"
                    step="0.1"
                    class="field-input"
                    :placeholder="carriedWeight ? String(shownWeight(carriedWeight)) : ''"
                    :disabled="!canWrite"
                    @change="saveWeight"
                />
                <p v-if="carriedWeight" class="journal-hint">
                    Using {{ shownWeight(carriedWeight) }} {{ weightUnit }} from
                    {{ formatDateFull(carriedWeight.night_date)
                    }}{{ carriedWeight.source === 'apple_health' ? ' (Apple Health)' : '' }}
                </p>
                <p class="journal-hint">
                    <template v-if="journal.bmi != null">BMI {{ journal.bmi.toFixed(1) }}</template>
                    <template v-else-if="journal.weight">
                        <RouterLink to="/profiles" class="journal-link">
                            Set your height in Profiles
                        </RouterLink>
                        to see BMI
                    </template>
                </p>
            </div>
        </div>

        <div class="bookmarks">
            <h3>Bookmarks</h3>
            <p v-if="!journal.bookmarks.length" class="journal-hint">
                No bookmarks yet. Drag across a night chart to select a time range, then bookmark
                it.
            </p>
            <ul v-else class="bookmark-list">
                <li v-for="b in journal.bookmarks" :key="b.id" class="bookmark-item">
                    <span class="bookmark-range">
                        {{ wallClockTime(b.start_time) }}–{{ wallClockTime(b.end_time) }}
                    </span>
                    <template v-if="editingId === b.id">
                        <input
                            v-model="editNote"
                            class="field-input bookmark-note-input"
                            maxlength="500"
                            aria-label="Bookmark note"
                            @keydown.enter.prevent="saveBookmark(b.id)"
                            @keydown.escape.prevent="editingId = null"
                        />
                        <button
                            v-if="selection"
                            type="button"
                            class="action-btn action-btn--ghost"
                            @click="moveBookmark(b.id)"
                        >
                            Use selection
                        </button>
                        <button type="button" class="action-btn" @click="saveBookmark(b.id)">
                            Save
                        </button>
                        <button
                            type="button"
                            class="action-btn action-btn--ghost"
                            @click="editingId = null"
                        >
                            Cancel
                        </button>
                    </template>
                    <template v-else>
                        <span class="bookmark-note">{{ b.note }}</span>
                        <span v-if="canWrite" class="bookmark-actions">
                            <button
                                type="button"
                                class="action-btn action-btn--ghost"
                                @click="startEdit(b)"
                            >
                                Edit
                            </button>
                            <button
                                type="button"
                                class="action-btn action-btn--ghost"
                                @click="removeBookmark(b.id)"
                            >
                                Delete
                            </button>
                        </span>
                    </template>
                </li>
            </ul>

            <form v-if="canWrite" class="bookmark-add" @submit.prevent="addBookmark">
                <input
                    v-model="newNote"
                    class="field-input bookmark-note-input"
                    maxlength="500"
                    placeholder="Note (optional)"
                    aria-label="New bookmark note"
                />
                <button type="submit" class="action-btn" :disabled="!selection">
                    Bookmark {{ selectionLabel }}
                </button>
            </form>
        </div>

        <p v-if="saveError" role="alert" class="form-error">{{ saveError }}</p>
    </section>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { createBookmark, deleteBookmark, updateBookmark, updateJournal } from '@/api/journal'
import { useUnits } from '@/composables/useUnits'
import type { NightBookmarkRead, NightJournalRead } from '@/types'
import type { components } from '@/types/generated'
import { formatDateFull } from '@/utils/formatting'
import {
    displayToFeeling,
    displayToKg,
    feelingToDisplay,
    kgToDisplay,
    oneDecimal,
    wallClockTime,
} from '@/utils/journal'

type JournalUpdate = components['schemas']['NightJournalUpdateRequest']
type JournalWeight = components['schemas']['JournalWeight']

const props = defineProps<{
    nightDate: string
    initial?: NightJournalRead
    /** The night chart's selected range as device wall-clock times; null when none. */
    selection: { start: string; end: string } | null
    canWrite: boolean
}>()

const { weightUnit } = useUnits()

// The API omits empty fields: normalise so every journal has a bookmark list.
type Journal = NightJournalRead & { bookmarks: NightBookmarkRead[] }

const journal = ref<Journal>({ bookmarks: [] })
const notesDraft = ref('')
const feelingDraft = ref<number | null>(null)
const weightDraft = ref<number | ''>('')
const saveError = ref<string | null>(null)

// A night without its own weigh-in uses an earlier one. That weight is shown beside the field, never
// in it, so typing the same number still records a weigh-in for this night.
const ownWeight = computed(() =>
    journal.value.weight?.night_date === props.nightDate ? journal.value.weight : null,
)
const carriedWeight = computed(() => (ownWeight.value ? null : journal.value.weight))

function shownWeight(weight: JournalWeight): number {
    return oneDecimal(kgToDisplay(weight.kg, weightUnit.value))
}

function setJournal(j: NightJournalRead): void {
    journal.value = { ...j, bookmarks: j.bookmarks ?? [] }
}

// Each field's draft is reset from the stored journal only by that field's own save, so a save
// never overwrites what the user is typing in another field.
const resetDraft = {
    notes: () => (notesDraft.value = journal.value.notes ?? ''),
    feeling: () => {
        const f = journal.value.feeling
        feelingDraft.value = f == null ? null : feelingToDisplay(f)
    },
    weight_kg: () => {
        weightDraft.value = ownWeight.value ? shownWeight(ownWeight.value) : ''
    },
}

const drafts = { notes: notesDraft, feeling: feelingDraft, weight_kg: weightDraft }

function showAll(j: NightJournalRead = {}): void {
    setJournal(j)
    Object.values(resetDraft).forEach((reset) => reset())
}

watch(() => props.initial, showAll, { immediate: true })
watch(weightUnit, resetDraft.weight_kg)

async function run(action: () => Promise<void>): Promise<void> {
    saveError.value = null
    try {
        await action()
    } catch (e: unknown) {
        saveError.value = e instanceof Error ? e.message : 'Save failed'
    }
}

// Saves can overlap; only the latest one's response is current. The server applies PATCHes in
// order, so the latest response already includes every earlier save.
let latestSave = 0

function patch(body: JournalUpdate): Promise<void> {
    const save = ++latestSave
    const fields = Object.keys(body) as (keyof typeof resetDraft)[]
    // What the user had typed when this save started: editing again since then keeps the new text.
    const submitted = fields.map((field) => drafts[field].value)
    return run(async () => {
        const saved = await updateJournal(props.nightDate, body)
        if (save !== latestSave) return
        setJournal(saved)
        fields.forEach((field, i) => {
            if (drafts[field].value === submitted[i]) resetDraft[field]()
        })
    })
}

function saveNotes(): void {
    const notes = notesDraft.value.trim() || null
    if (notes !== (journal.value.notes ?? null)) void patch({ notes })
}

function saveFeeling(): void {
    if (feelingDraft.value != null) void patch({ feeling: displayToFeeling(feelingDraft.value) })
}

function clearFeeling(): void {
    void patch({ feeling: null })
}

function saveWeight(): void {
    const shown = weightDraft.value
    if (shown === '') {
        // Clearing removes only a typed weight; an Apple Health weight is not the user's to clear.
        if (ownWeight.value?.source === 'manual') void patch({ weight_kg: null })
        else resetDraft.weight_kg()
        return
    }
    if (!(shown > 0)) return resetDraft.weight_kg()
    if (ownWeight.value && shownWeight(ownWeight.value) === shown) return
    void patch({ weight_kg: displayToKg(shown, weightUnit.value) })
}

// Bookmarks
const newNote = ref('')
const editingId = ref<number | null>(null)
const editNote = ref('')

const selectionLabel = computed(() =>
    props.selection
        ? `${wallClockTime(props.selection.start)}–${wallClockTime(props.selection.end)}`
        : 'selection',
)

function replaceBookmark(id: number, next: NightBookmarkRead | null): void {
    const rest = journal.value.bookmarks.filter((b) => b.id !== id)
    const bookmarks = next ? [...rest, next] : rest
    bookmarks.sort((a, b) => a.start_time.localeCompare(b.start_time))
    journal.value = { ...journal.value, bookmarks }
}

function addBookmark(): void {
    const sel = props.selection
    if (!sel) return
    void run(async () => {
        const created = await createBookmark(props.nightDate, {
            start_time: sel.start,
            end_time: sel.end,
            note: newNote.value.trim() || null,
        })
        replaceBookmark(created.id, created)
        newNote.value = ''
    })
}

function startEdit(b: NightBookmarkRead): void {
    editingId.value = b.id
    editNote.value = b.note ?? ''
}

function saveBookmark(id: number): void {
    void run(async () => {
        replaceBookmark(id, await updateBookmark(id, { note: editNote.value.trim() || null }))
        editingId.value = null
    })
}

function moveBookmark(id: number): void {
    const sel = props.selection
    if (!sel) return
    void run(async () =>
        replaceBookmark(id, await updateBookmark(id, { start_time: sel.start, end_time: sel.end })),
    )
}

function removeBookmark(id: number): void {
    void run(async () => {
        await deleteBookmark(id)
        replaceBookmark(id, null)
    })
}
</script>

<style scoped>
.journal-card {
    margin-bottom: 1.5rem;
}

.journal-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr));
    gap: 1rem;
}

.journal-notes {
    grid-column: 1 / -1;
}

.journal-field {
    display: flex;
    flex-direction: column;
    gap: 0.375rem;
}

.journal-textarea {
    resize: vertical;
    min-height: 5rem;
}

.journal-inline {
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.journal-slider {
    flex: 1;
    accent-color: var(--color-primary);
}

.journal-value {
    margin-left: 0.375rem;
    font-weight: 400;
    color: var(--color-muted-foreground);
}

.source-tag {
    margin-left: 0.375rem;
    padding: 0 0.375rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 500;
    background: var(--color-muted);
    color: var(--color-muted-foreground);
}

.journal-hint {
    font-size: 0.8rem;
    color: var(--color-muted-foreground);
}

.journal-link {
    color: var(--color-primary);
}

.bookmarks {
    margin-top: 1.25rem;
    padding-top: 1rem;
    border-top: 1px solid var(--color-border);
}

.bookmarks h3 {
    font-size: 0.9rem;
    font-weight: 600;
    margin-bottom: 0.5rem;
}

.bookmark-list {
    display: flex;
    flex-direction: column;
    gap: 0.375rem;
    margin-bottom: 0.75rem;
}

.bookmark-item,
.bookmark-add {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.875rem;
}

.bookmark-range {
    font-variant-numeric: tabular-nums;
    font-weight: 500;
}

.bookmark-note {
    flex: 1;
    min-width: 0;
    overflow-wrap: anywhere;
}

.bookmark-note-input {
    flex: 1;
    min-width: 10rem;
}

.bookmark-actions {
    margin-left: auto;
}

.form-error {
    margin-top: 0.75rem;
    font-size: 0.875rem;
    color: var(--color-destructive);
}
</style>
