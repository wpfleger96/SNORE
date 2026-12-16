import { apiDelete, apiPatch, apiPost } from './client'
import type { NightBookmarkRead, NightJournalRead } from '@/types'
import type { components } from '@/types/generated'

type NightJournalUpdateRequest = components['schemas']['NightJournalUpdateRequest']
type NightBookmarkCreateRequest = components['schemas']['NightBookmarkCreateRequest']
type NightBookmarkUpdateRequest = components['schemas']['NightBookmarkUpdateRequest']

export const updateJournal = apiPatch<
    NightJournalRead,
    [nightDate: string, body: NightJournalUpdateRequest]
>(
    (nightDate) => `/journal/${nightDate}`,
    (_nightDate, body) => ({ data: body }),
)

export const createBookmark = apiPost<
    NightBookmarkRead,
    [nightDate: string, body: NightBookmarkCreateRequest]
>(
    (nightDate) => `/journal/${nightDate}/bookmarks`,
    (_nightDate, body) => ({ data: body }),
)

export const updateBookmark = apiPatch<
    NightBookmarkRead,
    [bookmarkId: number, body: NightBookmarkUpdateRequest]
>(
    (bookmarkId) => `/journal/bookmarks/${bookmarkId}`,
    (_bookmarkId, body) => ({ data: body }),
)

export const deleteBookmark = apiDelete<void, [bookmarkId: number]>(
    (bookmarkId) => `/journal/bookmarks/${bookmarkId}`,
)
