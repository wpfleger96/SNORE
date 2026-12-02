import { describe, expect, it, vi } from 'vitest'

const calls: string[] = []

vi.mock('vue', async (orig) => ({
    ...(await orig<typeof import('vue')>()),
    createApp: () => ({
        use: () => calls.push('app.use(router)'),
        mount: () => calls.push('mount'),
    }),
}))
vi.mock('@/router', () => ({ default: { isReady: async () => calls.push('router.isReady') } }))
vi.mock('@/utils/embedded', () => ({ isEmbedded: () => calls.push('isEmbedded') }))
vi.mock('@/App.vue', () => ({ default: {} }))
vi.mock('@/composables/useDarkMode', () => ({}))

describe('main.ts', () => {
    it('test_embedded_flag_is_read_before_router_can_redirect', async () => {
        await import('@/main')
        // The router's first navigation (started by app.use) can redirect away
        // from ?embedded=1, so the flag must be read before it.
        expect(calls).toEqual(['isEmbedded', 'app.use(router)', 'router.isReady', 'mount'])
    })
})
