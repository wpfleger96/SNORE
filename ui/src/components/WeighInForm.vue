<template>
    <form class="weigh-in" novalidate @submit.prevent="save">
        <label :for="`weight-${profile.id}`">Weight ({{ weightUnit }})</label>
        <input
            :id="`weight-${profile.id}`"
            v-model="draft"
            type="number"
            inputmode="decimal"
            min="0"
            step="0.1"
            class="field-input weight-input"
            :disabled="!canWrite || saving"
        />
        <button v-if="canWrite" type="submit" class="action-btn" :disabled="saving">
            Log weight
        </button>
        <span v-if="profile.weight" class="weigh-in-date">
            Last: night of {{ formatDateFull(profile.weight.night_date)
            }}{{ profile.weight.source === 'apple_health' ? ', from Apple Health' : '' }}
        </span>
    </form>
</template>

<script setup lang="ts">
import { ref, watch } from 'vue'
import { recordWeighIn } from '@/api/profiles'
import { useUnits } from '@/composables/useUnits'
import type { ProfileResponse } from '@/types'
import { formatDateFull } from '@/utils/formatting'
import { displayToKg, kgToDisplay, localWallClock, oneDecimal } from '@/utils/journal'

const props = defineProps<{ profile: ProfileResponse; canWrite: boolean }>()
const emit = defineEmits<{ saved: [profile: ProfileResponse]; error: [message: string | null] }>()

const { weightUnit } = useUnits()
const draft = ref<number | ''>('')
const saving = ref(false)

function latest(): number | '' {
    const weight = props.profile.weight
    return weight ? oneDecimal(kgToDisplay(weight.kg, weightUnit.value)) : ''
}

function resetDraft(): void {
    draft.value = latest()
}

// Only a new weigh-in or unit resets the draft, so saving the height keeps a weight being typed.
watch(
    [() => props.profile.weight?.kg, () => props.profile.weight?.night_date, weightUnit],
    resetDraft,
    { immediate: true },
)

async function save(): Promise<void> {
    const shown = draft.value
    if (shown === '' || !(shown > 0)) return resetDraft()
    // Logging the shown weight again repeats the stored value, not its rounded display.
    const weight = props.profile.weight
    const weight_kg =
        weight && shown === latest() ? weight.kg : displayToKg(shown, weightUnit.value)
    saving.value = true
    emit('error', null)
    try {
        const measured_at = localWallClock(new Date())
        emit('saved', await recordWeighIn(props.profile.id, { weight_kg, measured_at }))
    } catch (e: unknown) {
        emit('error', e instanceof Error ? e.message : 'Failed to save weight')
    } finally {
        saving.value = false
    }
}
</script>

<style scoped>
.weigh-in {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.375rem;
    margin-top: 0.25rem;
    font-size: 0.75rem;
    color: var(--color-muted-foreground);
}

.weight-input {
    flex: none;
    width: 4.5rem;
    padding: 0.125rem 0.375rem;
}
</style>
