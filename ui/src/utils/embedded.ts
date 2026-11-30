/** Embedded mode: the SNORE mobile app shows this UI in a web view.
 *
 * The app loads `<route>?embedded=1`; the flag is kept in `sessionStorage` so
 * in-app navigation keeps the mode, and `?embedded=0` clears it.  Messages go
 * to the app through the `SnoreApp` JavaScript channel that `webview_flutter`
 * registers.  `main.ts` reads the flag before the router can redirect away
 * from the URL that carries it. */

const STORAGE_KEY = 'snore_embedded'

export type BridgeMessage =
    | { type: 'route'; path: string }
    | { type: 'download'; path: string; filename: string }
    | { type: 'connect_google' }
    | { type: 'profile_changed'; profile_id: number }
    | { type: 'session_expired' }

declare global {
    interface Window {
        SnoreApp?: { postMessage(message: string): void }
    }
}

let embedded: boolean | undefined

/** True when this page runs inside the app's web view. */
export function isEmbedded(): boolean {
    if (embedded === undefined) {
        const param = new URLSearchParams(window.location.search).get('embedded')
        embedded = param === '1'
        // Storage can throw (blocked site data); the URL parameter alone then decides.
        try {
            if (param === '1') sessionStorage.setItem(STORAGE_KEY, '1')
            // Lets a browser tab that once loaded ?embedded=1 leave the mode.
            if (param === '0') sessionStorage.removeItem(STORAGE_KEY)
            embedded = sessionStorage.getItem(STORAGE_KEY) === '1'
        } catch {
            // Keep the URL's answer.
        }
    }
    return embedded
}

/** Send a message to the app.  A no-op outside embedded mode, and never throws:
 *  a broken bridge must not break the page's own flow. */
export function postToApp(message: BridgeMessage): void {
    if (!isEmbedded()) return
    try {
        window.SnoreApp?.postMessage(JSON.stringify(message))
    } catch (err) {
        console.warn('SnoreApp bridge failed', err)
    }
}

/** Relative `/api/v1` path plus query string, for a `download` message. */
export function apiPath(path: string, params: object = {}): string {
    const query = new URLSearchParams(
        Object.entries(params)
            .filter(([, v]) => v !== undefined)
            .map(([k, v]) => [k, String(v)]),
    ).toString()
    return `/api/v1${path}${query ? `?${query}` : ''}`
}

/** Test hook: forget the cached flag so the next `isEmbedded()` re-reads it. */
export function resetEmbeddedForTests(): void {
    embedded = undefined
}
