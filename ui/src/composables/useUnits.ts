import { ref } from 'vue'
import { useAuth } from '@/composables/useAuth'
import client from '@/api/client'
import type { components } from '@/types/generated'
import type { HeightUnit, WeightUnit } from '@/utils/journal'

type UserPreferences = components['schemas']['UserPreferences']

// Module-level singleton, shared by every caller (same pattern as useDateFormat).
const weightUnit = ref<WeightUnit>('kg')
const heightUnit = ref<HeightUnit>('cm')
// The one in-flight or finished load, so every caller waits for the same answer.
let _load: Promise<void> | null = null

export function useUnits() {
    /** Fetch the weight and height unit preferences once; metric stays on any failure. */
    function loadUnits(): Promise<void> {
        const { isAuthenticated, isLocal } = useAuth()
        if (!isAuthenticated.value || isLocal.value) return Promise.resolve()
        _load ??= client.get<UserPreferences>('/auth/me/preferences').then(
            ({ data }) => {
                weightUnit.value = data.weight_unit
                heightUnit.value = data.height_unit
            },
            () => {
                // Metric defaults remain in effect.
            },
        )
        return _load
    }

    /** Apply units after a successful preference save, so open views update without a reload. */
    function setUnits(weight: WeightUnit, height: HeightUnit): void {
        weightUnit.value = weight
        heightUnit.value = height
        _load = Promise.resolve()
    }

    return { weightUnit, heightUnit, loadUnits, setUnits }
}
