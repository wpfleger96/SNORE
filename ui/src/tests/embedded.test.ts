import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { apiPath, isEmbedded, postToApp, resetEmbeddedForTests } from '@/utils/embedded'

function visit(search: string): void {
    window.history.replaceState(null, '', `/dashboard${search}`)
}

describe('embedded mode', () => {
    const postMessage = vi.fn()

    beforeEach(() => {
        sessionStorage.clear()
        resetEmbeddedForTests()
        window.SnoreApp = { postMessage }
        postMessage.mockClear()
    })

    afterEach(() => {
        delete window.SnoreApp
        visit('')
    })

    it('test_embedded_query_turns_mode_on_and_survives_navigation', () => {
        visit('?embedded=1')
        expect(isEmbedded()).toBe(true)

        visit('')
        resetEmbeddedForTests()
        expect(isEmbedded()).toBe(true)
    })

    it('test_embedded_zero_turns_mode_off', () => {
        visit('?embedded=1')
        expect(isEmbedded()).toBe(true)

        visit('?embedded=0')
        resetEmbeddedForTests()
        expect(isEmbedded()).toBe(false)
    })

    it('test_plain_page_is_not_embedded', () => {
        visit('')
        expect(isEmbedded()).toBe(false)
    })

    it('test_post_sends_json_to_app_channel', () => {
        visit('?embedded=1')
        postToApp({ type: 'route', path: '/days?x=1' })
        expect(postMessage).toHaveBeenCalledWith('{"type":"route","path":"/days?x=1"}')
    })

    it('test_post_outside_embedded_mode_sends_nothing', () => {
        visit('')
        postToApp({ type: 'session_expired' })
        expect(postMessage).not.toHaveBeenCalled()
    })

    it('test_blocked_storage_falls_back_to_url_parameter', () => {
        const spy = vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
            throw new DOMException('blocked', 'SecurityError')
        })
        try {
            visit('?embedded=1')
            expect(isEmbedded()).toBe(true)
        } finally {
            spy.mockRestore()
        }
    })

    it('test_throwing_bridge_does_not_throw', () => {
        visit('?embedded=1')
        postMessage.mockImplementationOnce(() => {
            throw new Error('channel gone')
        })
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
        expect(() => postToApp({ type: 'session_expired' })).not.toThrow()
        warn.mockRestore()
    })

    it('test_api_path_is_relative_and_skips_undefined_params', () => {
        expect(apiPath('/export/csv', { from_date: '2026-01-01', device: undefined })).toBe(
            '/api/v1/export/csv?from_date=2026-01-01',
        )
        expect(apiPath('/export/json')).toBe('/api/v1/export/json')
    })
})
