import { ref } from 'vue'
import { useAuth } from '@/composables/useAuth'
import client from '@/api/client'
import type { components } from '@/types/generated'
import type { HeightUnit, WeightUnit } from '@/utils/journal'

type UserPreferences = components['schemas']['UserPreferences']

// Module-level singleton, shared by every caller (same pattern as useDateFormat).
const weightUnit = ref<WeightUnit>('kg')
const heightUnit = ref<HeightUnit>('cm')
// The one in-flight or finished load for the signed-in user, so every caller waits for the same
// answer and another user's sign-in loads their own units.
let _load: Promise<void> | null = null
let _loadUserId: number | null = null

export function useUnits() {
    /** Fetch the weight and height unit preferences once; metric stays on any failure. */
    function loadUnits(): Promise<void> {
        const { isAuthenticated, isLocal, user } = useAuth()
        if (!isAuthenticated.value || isLocal.value) return Promise.resolve()
        const userId = user.value?.id ?? null
        if (_load && _loadUserId === userId) return _load
        _loadUserId = userId
        weightUnit.value = 'kg'
        heightUnit.value = 'cm'
        const load = client.get<UserPreferences>('/auth/me/preferences').then(
            ({ data }) => {
                weightUnit.value = data.weight_unit
                heightUnit.value = data.height_unit
            },
            () => {
                // Metric stays for now; forget the failure so the next load retries.
                if (_load === load) _load = null
            },
        )
        _load = load
        return load
    }

    /** Apply units after a successful preference save, so open views update without a reload. */
    function setUnits(weight: WeightUnit, height: HeightUnit): void {
        weightUnit.value = weight
        heightUnit.value = height
        _load = Promise.resolve()
    }

    return { weightUnit, heightUnit, loadUnits, setUnits }
}
