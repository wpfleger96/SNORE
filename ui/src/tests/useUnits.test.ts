import { describe, expect, it, vi } from 'vitest'
import { ref } from 'vue'

vi.mock('@/composables/useAuth', () => ({
    useAuth: () => ({ isAuthenticated: ref(true), isLocal: ref(false) }),
}))
vi.mock('@/api/client', () => ({
    default: {
        get: vi.fn(() => Promise.resolve({ data: { weight_unit: 'lb', height_unit: 'in' } })),
    },
}))

import client from '@/api/client'
import { useUnits } from '@/composables/useUnits'

describe('useUnits', () => {
    it('test_concurrent_loads_share_one_fetch_and_wait_for_units', async () => {
        const a = useUnits()
        const b = useUnits()
        await Promise.all([a.loadUnits(), b.loadUnits()])
        expect(client.get).toHaveBeenCalledTimes(1)
        expect(b.weightUnit.value).toBe('lb')
        expect(b.heightUnit.value).toBe('in')
    })
})
