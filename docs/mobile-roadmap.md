# SNORE Mobile Roadmap

Completed work and plans for the SNORE mobile app. The server and web UI roadmap is in [roadmap.md](roadmap.md).

---

## Project Vision

**SNORE Mobile** is a Flutter app for iOS, kept in this repository under `mobile/`. Android comes later. It connects to a SNORE server over the server's public URL, so it works anywhere with no LAN or VPN.

**Key principles:**
- **Native-first:** the most-used screens (Dashboard, Day detail, Apple Health night, Stats) are native Flutter screens.
- **Usable from day one:** every screen without a native version shows the existing web UI in an embedded web view, signed in as the same user. Native screens replace web screens over time until the app reaches full parity.
- **Background Apple Health sync:** sleep stages, SpO2, respiratory rate and breathing disturbances sync from HealthKit in the background. They land in the same `health_samples` rows the `export.zip` import writes, so the zip upload is no longer needed and nights already imported from a zip are not duplicated.
- **One repository:** an API change and the app change that uses it can land in one PR.

**Platform:** iOS 18+, because `appleSleepingBreathingDisturbances` needs iOS 18.
**Distribution:** TestFlight internal testing.

---

## Recently Completed ✅

### Phase M1: Server Support for the App (2026-11-29)

- [x] **Device tokens and bearer sign-in** ([#514](https://github.com/wpfleger96/SNORE/pull/514))
  - The app signs in with the existing password + TOTP flow, then exchanges the login session for a long-lived device token. Lockout, rate limiting and TOTP enforcement all still apply.
  - `Authorization: Bearer <token>` authenticates API requests. The raw token is shown once and only its hash is stored.
  - `POST /auth/device-tokens/web-session` gives the app's web view a session cookie bound to the device, so the native screens, the web view and background sync share one sign-in.
  - The Account page has a **Devices** list. Revoking a device signs out its native screens, its web view and its sync at once. A password change elsewhere signs out every other device.
  - Each device has its own **sync profile**, the profile Health sync writes to. It is separate from the profile being viewed, and it changes only through an explicit setting.
- [x] **Google sign-in and account linking for the app** ([#515](https://github.com/wpfleger96/SNORE/pull/515))
  - Google sign-in runs in the system sign-in sheet, because Google blocks OAuth inside embedded web views. The callback returns a one-time code to the app over the `io.pfleger.snore://` scheme, and the app exchanges it for a device token. A PKCE-style challenge binds the code to the app that started the flow.
  - A signed-in app can connect Google to an existing password account through a short-lived, single-use ticket. The device token never appears in a URL.
- [x] **HealthKit upload endpoint** ([#513](https://github.com/wpfleger96/SNORE/pull/513))
  - `POST /api/v1/health/samples` accepts batches of up to 2,000 samples and 2,000 deletions, with an 8 MiB body cap. It requires a device token.
  - Uploads are idempotent, keyed on the HealthKit sample UUID. Replaying a batch changes nothing, and a sample that matches a row already imported from a zip adopts that row instead of creating a second one.
  - Each batch applies in full or not at all, and the nightly summaries of every affected night are recomputed.
  - A batch addressed to a profile other than the device's current sync profile gets 409, so a batch queued before a sync-profile change never lands in the new profile.
- [x] **Commit before the response** ([#516](https://github.com/wpfleger96/SNORE/pull/516))
  - Every route commits its database work before the response is sent, so a 2xx always means the write is stored. Background sync depends on that guarantee.
- [x] **Sign-in and account writes on a busy database** ([#517](https://github.com/wpfleger96/SNORE/pull/517))
  - Sign-in, TOTP, account changes and device-token creation wait for the database write lock instead of failing while an import is running.
  - If the database stays busy past the wait limit, they return a retryable 409 ("Database is busy") instead of a 500.

---

## Planned Features 📋

### Phase M2: Verify HealthKit Data on a Device

**Goal:** fix the upload payload and the time rule against what a real device returns, before the sync code is built.

A small test app reads the four HealthKit types and writes the mapped payloads to a file. A comparison script matches them against `health_samples` rows imported from a zip for the same nights: recent nights, nights on both sides of a DST change, nights in another timezone, and nights from the oldest export.

- [ ] **Times:** find the time formatting that reproduces the zip rows' `start_time`, `end_time` and `utc_offset_seconds` exactly. If no rule matches every night, decide whether the duplicate check needs a fuzzy match, accepted only when it matches exactly one row.
- [ ] **SpO2:** confirm the scale (0–1 or 0–100), the units and the 4-decimal rounding.
- [ ] **Sources:** confirm that HealthKit's source name matches the export's `sourceName`, and what the source version and device fields give.
- [ ] **Sleep segments:** confirm that sleep stages come back as individual segments, as in the export.

---

### Phase M3: Embedded Mode in the Web UI

**Goal:** let the web UI run inside the app's web view.

- [ ] **`?embedded=1`** turns on embedded mode for the rest of the visit, and hides the sidebar and the mobile tab bar
- [ ] **Bridge messages** to the app over a JavaScript channel:
  - `route` on every route change, including history-mode navigation
  - `download` for exports, with a relative export path the app downloads itself
  - `connect_google`, so the app runs Google linking in the system sign-in sheet
  - `profile_changed` after a profile switch
  - `session_expired` on a 401, so the app renews the web session and reloads

---

### Phase M4: App Foundation

**Goal:** an app that is fully usable through the web view, signed in natively, installable from TestFlight.

- [ ] **Scaffold**
  - Flutter with Riverpod and hooks, features in `lib/features/<feature>` sharing only `lib/shared/`
  - iOS 18 deployment target. The bundle ID and team are build settings, overridable locally.
  - `just mobile-*` recipes for install, check, test, dev and builds
  - A CI job, run when `mobile/**` or the OpenAPI schema changes, covering format, analysis, tests, an unsigned iOS build and the Swift tests
  - A Dart API client generated from the OpenAPI schema. CI fails if it is stale.
- [ ] **Connect and sign in**
  - HTTPS server URL, then password + TOTP or Google sign-in. The Google button shows only when the server has it configured, through a new `/auth/status` flag.
  - A native TOTP enrollment screen for accounts that must enroll before signing in
  - The app asks which profile Health sync should write to, then stores the device token in the keychain. It stays readable while the phone is locked, after the first unlock since boot, so background sync can use it.
  - The bearer client keeps no cookies. A 429 means retry later, never signed out.
  - Signing out revokes the token and clears the web view's data, cached data and sync state. Any 401 clears the same local state without calling the server.
  - A settings screen: server, user, viewed profile, sync profile and sign-out
- [ ] **Web view fallback and navigation**
  - Bottom tabs for Dashboard, Days, Stats and Apple Health, and a More tab for every other web screen
  - One shared web view, signed in with the device-bound cookie that the app renews on launch, on return to the foreground and on `session_expired`
  - A route table that sends a web route with a native screen to that screen. Every native screen keeps an "Open web version" action.
  - **Origin boundary:** the web view stays on the server's origin, and other links open in Safari. Bridge messages count only from that origin and must match a known message type. Downloads accept only `/api/v1/export/*` paths and never follow a redirect with the token.
  - Profile switches from either side refresh every native screen and the web view. Responses from the old profile are discarded.
- [ ] **First TestFlight build** through `flutter build ipa`, with a release recipe once uploads are routine

---

### Phase M5: Background Apple Health Sync

**Goal:** new Apple Health data reaches the server without the app being opened.

- [ ] **Native Swift sync module** in `ios/Runner/HealthSync/`, called from Flutter over a method channel. It has no Flutter plugin, because iOS wakes the app only briefly for HealthKit and starting the Flutter engine in that window is slow and fragile.
- [ ] **Synced types:** sleep stages (`HKCategoryTypeIdentifierSleepAnalysis`), SpO2, respiratory rate and Apple sleeping breathing disturbances, mapped with the time rule from Phase M2
- [ ] **Sync destination** of server, user and sync profile. Changing the sync profile starts a fresh full backfill. Viewing another profile never affects sync.
- [ ] **One anchored query for backfill and new data.** An `HKAnchoredObjectQuery`, in pages of 2,000, returns all history the first time and only new samples and deletions after that. Deletions made during a long backfill come through the same anchor.
- [ ] **Background delivery**
  - An `HKObserverQuery` with background delivery wakes the app when new data arrives.
  - Each wake captures within a small budget, 3 pages or 10 seconds, and always calls the completion handler, even when the phone is locked or the query fails, so iOS keeps waking the app.
  - A large first backfill runs in the foreground with a progress screen. It then continues through a network-requiring `BGProcessingTask`, which usually runs overnight while charging, and on each app open.
- [ ] **Offline queue**
  - A local SQLite outbox holds each captured batch, and the anchor moves forward in the same transaction. A crash never loses or duplicates data.
  - Batches upload strictly in order, one at a time per type, through a background `URLSession` that keeps going after the app is suspended.
  - The anchor of confirmed data moves forward only on a 2xx. A network error or 5xx retries with backoff, and a replayed batch is harmless.
  - A 401 pauses sync until the user signs in again, a 409 drops batches for the old destination, and a 422 pauses that type until a **Re-capture** re-reads every change since the last confirmed batch.
  - On relaunch, uploads in flight are reconciled, orphaned files are removed and observers are re-registered.
- [ ] **Sync status screen:** last sync, queue size, backfill progress, paused reason, Re-capture, and Sync now. It flags a sync that has fallen behind, for example after a force-quit, which stops background work until the app is opened again.
- [ ] **Tests:** Swift unit tests for mapping, ordering and partial failure. Crash tests at each step of capture and upload. Simulator tests for offline capture, a kill during upload, deletion during backfill and three years of history.

---

### Phase M6: Native Screens

**Goal:** replace the most-used web screens with native ones, without losing anything.

- [ ] **Dashboard**
- [ ] **Day detail**
- [ ] **Apple Health night**
- [ ] **Stats**

Each screen first lists everything its web screen does: sections, controls, filters, actions and links, plus empty and missing values, source labels and how experimental metrics are kept apart. The native screen replaces the web one in the route table only once every item is matched. Screens only display API responses, with no metric logic in Dart. Charts use `fl_chart`.

**Next:** Session detail, with a pan-and-zoom waveform view that fetches windows from the existing downsampled waveform endpoint.

---

### Later

- [ ] **Android:** Health Connect sync through a WorkManager job with the same outbox and destination design. Health Connect has no breathing-disturbances type and no "in bed" stage.
- [ ] **Remaining screens ported natively,** each with the same parity checklist
- [ ] **Public App Store release:** privacy policy and labels, in-app account deletion, and Sign in with Apple alongside Google sign-in

---

## Architecture Decisions

### Why native-first Flutter over a pure web view or Capacitor?

**Benefits:**
- **Native feel where it matters:** the screens opened every morning get native performance, gestures and charts.
- **Full coverage from day one:** the embedded web view covers every screen not ported yet, so nothing waits on porting.
- **One codebase** for iOS and later Android

**Why not a wrapped web app:** a pure web view or Capacitor shell would always feel like a website, and Apple Health sync needs native code either way.

---

### Why device tokens instead of cookies for the app?

**Benefits:**
- **One revocable credential per device:** the Devices list shows each phone, and revoking it ends the native session, the web view session and background sync together.
- **Works for background sync:** a background upload has no browser cookie jar, and a keychain token can be read while the phone is locked.
- **No CSRF exposure:** browsers never send a bearer header on their own, so bearer requests skip the origin check safely. The web view's device-bound cookie keeps the normal check.

---

### Why a private-use URL scheme for the Google callback?

The system sign-in sheet returns control to the app through a URL. A private-use scheme (`io.pfleger.snore://`) works with the server's existing Google callback, so the Google Cloud redirect URI doesn't change, and it needs no Associated Domains setup on the server.

**Risk accepted:** another app could register the same scheme (RFC 8252 §8.6). The one-time code is bound to a challenge only the original app holds, so an intercepted code is useless. The consent sheet and an ephemeral sign-in session limit the remaining risk of another app starting its own flow.

---

### Why is the server idempotent on HealthKit UUIDs?

**Benefits:**
- **Safe retries:** a phone on a bad network, or killed mid-upload, can resend a batch without creating duplicates, so the client can treat any doubt as "send again".
- **Deletions sync:** HealthKit reports deletions by UUID, so the server must know which row each UUID maps to.
- **No duplicate nights:** a sample that matches a row imported from a zip adopts that row's identity.

Two HealthKit samples can have different UUIDs but identical content. The server keeps one row and maps both UUIDs to it, and deletes the row only when no UUID still points at it. Rows imported from a zip and never matched to a UUID are never deleted by sync.
