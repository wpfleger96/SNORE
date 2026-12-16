import { isAxiosError } from 'axios'
import { apiGet, apiPost } from './client'
import type {
    PaginatedResponse,
    DayListItem,
    DayDetail,
    DayExperimentalMetrics,
    DateListResponse,
    DaySearchRequest,
    NightSearchResult,
    NightChannel,
    NightTimeline,
} from '@/types'

export interface DaysParams {
    limit?: number
    offset?: number
    from_date?: string
    to_date?: string
    device_id?: number
}

export const getDays = apiGet<PaginatedResponse<DayListItem>, [params?: DaysParams]>(
    '/days/',
    (params = {}) => ({ params }),
)

export const getDay = apiGet<DayDetail, [date: string, deviceId?: number, signal?: AbortSignal]>(
    (date) => `/days/${date}`,
    (_date, deviceId, signal) => ({ params: { device_id: deviceId }, signal }),
)

export const getDayExperimental = apiGet<DayExperimentalMetrics, [date: string]>(
    (date) => `/days/${date}/experimental`,
)

export const searchDays = apiPost<PaginatedResponse<NightSearchResult>, [body: DaySearchRequest]>(
    '/days/search',
    (body) => ({ data: body }),
)

export const getDates = apiGet<DateListResponse>('/days/dates')

export const getNightTimeline = apiGet<
    NightTimeline,
    [date: string, deviceId?: number, signal?: AbortSignal]
>(
    (date) => `/days/${date}/timeline`,
    (_date, deviceId, signal) => ({ params: { device_id: deviceId }, signal }),
)

export interface NightWaveformParams {
    device_id: number
    max_points?: number
    start_seconds?: number
    end_seconds?: number
}

const fetchNightWaveform = apiGet<
    NightChannel,
    [date: string, waveformType: string, params: NightWaveformParams, signal?: AbortSignal]
>(
    (date, waveformType) => `/days/${date}/waveforms/${waveformType}`,
    (_date, _waveformType, params, signal) => ({ params, signal }),
)

export const UNREADABLE_CHANNEL = 'Data unreadable for this night'

/** The server could not decode a session's samples for this channel; retrying cannot help. */
export class UnreadableChannelError extends Error {
    constructor(detail: string) {
        super(`${UNREADABLE_CHANNEL} (${detail})`)
        this.name = 'UnreadableChannelError'
    }
}

// The backend's message for a session whose samples can't be decoded. Other 422s (a list detail for
// bad parameters, or a string such as "start_seconds must be before end_seconds") stay errors.
const UNREADABLE_DETAIL = /^\S+ data unreadable for session \d+$/
export async function getNightWaveform(
    ...args: Parameters<typeof fetchNightWaveform>
): Promise<NightChannel> {
    try {
        return await fetchNightWaveform(...args)
    } catch (err: unknown) {
        const detail: unknown = isAxiosError(err) ? err.response?.data?.detail : undefined
        if (
            isAxiosError(err) &&
            err.response?.status === 422 &&
            typeof detail === 'string' &&
            UNREADABLE_DETAIL.test(detail)
        ) {
            throw new UnreadableChannelError(detail)
        }
        throw err
    }
}
