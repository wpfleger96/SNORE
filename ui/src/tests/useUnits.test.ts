import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ref } from 'vue'

const user = ref<{ id: number } | null>({ id: 1 })
vi.mock('@/composables/useAuth', () => ({
    useAuth: () => ({ isAuthenticated: ref(true), isLocal: ref(false), user }),
}))
vi.mock('@/api/client', () => ({ default: { get: vi.fn() } }))

import client from '@/api/client'

const imperial = { data: { weight_unit: 'lb', height_unit: 'in' } }
const metric = { data: { weight_unit: 'kg', height_unit: 'cm' } }

// Each test gets a fresh module so the shared cache starts empty.
async function freshUnits() {
    vi.resetModules()
    return (await import('@/composables/useUnits')).useUnits
}

beforeEach(() => {
    vi.mocked(client.get).mockReset()
    user.value = { id: 1 }
})

describe('useUnits', () => {
    it('test_concurrent_loads_share_one_fetch_and_wait_for_units', async () => {
        vi.mocked(client.get).mockResolvedValue(imperial)
        const useUnits = await freshUnits()
        const a = useUnits()
        const b = useUnits()
        await Promise.all([a.loadUnits(), b.loadUnits()])
        expect(client.get).toHaveBeenCalledTimes(1)
        expect(b.weightUnit.value).toBe('lb')
        expect(b.heightUnit.value).toBe('in')
    })

    it('test_failed_load_retries_on_next_load', async () => {
        vi.mocked(client.get)
            .mockRejectedValueOnce(Object.assign(new Error('429'), { status: 429 }))
            .mockResolvedValueOnce(imperial)
        const useUnits = await freshUnits()
        const units = useUnits()
        await units.loadUnits()
        expect(units.weightUnit.value).toBe('kg')
        await units.loadUnits()
        expect(client.get).toHaveBeenCalledTimes(2)
        expect(units.weightUnit.value).toBe('lb')
        expect(units.heightUnit.value).toBe('in')
    })

    it('test_another_user_signing_in_loads_their_units', async () => {
        vi.mocked(client.get).mockResolvedValueOnce(imperial).mockResolvedValueOnce(metric)
        const useUnits = await freshUnits()
        const units = useUnits()
        await units.loadUnits()
        expect(units.weightUnit.value).toBe('lb')
        user.value = { id: 2 }
        await units.loadUnits()
        expect(units.weightUnit.value).toBe('kg')
        expect(units.heightUnit.value).toBe('cm')
    })
})
