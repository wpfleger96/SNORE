# SNORE mobile

Flutter client for SNORE, iOS first (iOS 18+). See [`docs/mobile-roadmap.md`](../docs/mobile-roadmap.md) for what it will do.

## Layout

- `lib/features/<feature>/`: one folder per feature. A feature may import `lib/shared/` but never another feature.
- `lib/shared/`: code shared across features.
- `packages/snore_api/`: the Dart API client, generated from the server's OpenAPI schema. Never edit it by hand; run `just mobile-api` after an API change and commit the result. CI fails when it is stale.

State uses `hooks_riverpod` and `flutter_hooks`: widgets are `HookWidget` or `HookConsumerWidget`, never `StatefulWidget`.

## Commands

Run from the repository root:

| Command | What it does |
|---|---|
| `just mobile-install` | `flutter pub get` |
| `just mobile-check` | `dart format` check and `flutter analyze` |
| `just mobile-test` | Widget and unit tests |
| `just mobile-dev` | Run on a simulator or connected device |
| `just mobile-build-ios` | Release iOS build (add `--no-codesign` for an unsigned one) |
| `just mobile-build-android` | Release Android app bundle |
| `just mobile-api` | Regenerate `packages/snore_api` (needs Docker; run with the Flutter version in `.github/workflows/mobile.yml`) |

## Signing

**iOS.** The bundle ID, display name and Apple team come from `ios/Flutter/AppIdentity.xcconfig`, with automatic signing. No team is committed. To sign, create the gitignored `ios/Flutter/AppOverrides.xcconfig`:

```
SNORE_DEVELOPMENT_TEAM = ABCDE12345
```

It can also set `BUNDLE_IDENTIFIER` to build under your own ID. Never pick the team in Xcode's Signing & Capabilities pane: it writes the team ID into the tracked `project.pbxproj`.

**Android.** Release builds sign with a keystore kept outside the repository, named by `SNORE_ANDROID_KEYSTORE_PATH` (an absolute path; a relative one resolves from `mobile/android/app`), `SNORE_ANDROID_KEYSTORE_PASSWORD`, `SNORE_ANDROID_KEY_ALIAS` and `SNORE_ANDROID_KEY_PASSWORD`. `just mobile-build-android` requires all four. A plain `flutter build` or `flutter run --release` with none set uses the debug key; with only some set, the build fails.
