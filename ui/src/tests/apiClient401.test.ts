import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AxiosError } from 'axios'

const { routerPush, clearAuth, isAuthenticated } = vi.hoisted(() => {
    const isAuthenticated = { value: true }
    return {
        routerPush: vi.fn(),
        isAuthenticated,
        clearAuth: vi.fn(() => {
            isAuthenticated.value = false
        }),
    }
})

vi.mock('@/router', () => ({ default: { push: routerPush } }))
vi.mock('@/composables/useAuth', () => ({ useAuth: () => ({ isAuthenticated, clearAuth }) }))
vi.mock('@/utils/embedded')

import api from '@/api/client'
import { postToApp } from '@/utils/embedded'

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
    beforeEach(() => {
        vi.clearAllMocks()
        isAuthenticated.value = true
    })

    it('test_data_endpoint_401_tells_app_once_then_signs_out', async () => {
        await get401('/sessions')

        expect(vi.mocked(postToApp).mock.calls).toEqual([[{ type: 'session_expired' }]])
        expect(clearAuth).toHaveBeenCalledOnce()
        expect(routerPush).toHaveBeenCalledWith('/')
    })

    it('test_parallel_401s_tell_app_once', async () => {
        await Promise.all([get401('/sessions'), get401('/days')])

        expect(vi.mocked(postToApp).mock.calls).toEqual([[{ type: 'session_expired' }]])
    })

    it('test_signs_out_before_telling_app', async () => {
        await get401('/sessions')
        // The bridge runs last, so even a failing one can't skip sign-out.
        expect(clearAuth.mock.invocationCallOrder[0]).toBeLessThan(
            vi.mocked(postToApp).mock.invocationCallOrder[0],
        )
    })

    it('test_auth_endpoint_401_sends_nothing', async () => {
        await get401('/auth/login')

        expect(postToApp).not.toHaveBeenCalled()
        expect(clearAuth).not.toHaveBeenCalled()
    })
})
