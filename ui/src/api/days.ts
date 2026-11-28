import { apiGet } from './client'
import type {
    PaginatedResponse,
    DayListItem,
    DayDetail,
    DayExperimentalMetrics,
    DateListResponse,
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

export const getNightWaveform = apiGet<
    NightChannel,
    [date: string, waveformType: string, params: NightWaveformParams, signal?: AbortSignal]
>(
    (date, waveformType) => `/days/${date}/waveforms/${waveformType}`,
    (_date, _waveformType, params, signal) => ({ params, signal }),
)
