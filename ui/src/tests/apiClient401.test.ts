import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AxiosError } from 'axios'

const { routerPush, clearAuth } = vi.hoisted(() => ({ routerPush: vi.fn(), clearAuth: vi.fn() }))

vi.mock('@/router', () => ({ default: { push: routerPush } }))
vi.mock('@/composables/useAuth', () => ({ useAuth: () => ({ clearAuth }) }))
vi.mock('@/lib/embedded')

import api from '@/api/client'
import { postToApp } from '@/lib/embedded'

async function get401(url: string): Promise<void> {
    await api
        .get(url, {
            adapter: (config) => {
                const response = { status: 401, statusText: '', data: {}, headers: {}, config }
                return Promise.reject(new AxiosError('Unauthorized', '', config, null, response))
            },
        })
        .catch(() => undefined)
}

describe('API client 401 handling', () => {
    beforeEach(() => vi.clearAllMocks())

    it('test_data_endpoint_401_tells_app_once_then_signs_out', async () => {
        await get401('/sessions')

        expect(vi.mocked(postToApp).mock.calls).toEqual([[{ type: 'session_expired' }]])
        expect(clearAuth).toHaveBeenCalledOnce()
        expect(routerPush).toHaveBeenCalledWith('/')
    })

    it('test_auth_endpoint_401_sends_nothing', async () => {
        await get401('/auth/login')

        expect(postToApp).not.toHaveBeenCalled()
        expect(clearAuth).not.toHaveBeenCalled()
    })
})
