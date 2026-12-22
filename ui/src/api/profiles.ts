import { apiGet, apiPatch, apiPost } from './client'
import type { ProfileResponse } from '@/types'
import type { components } from '@/types/generated'

type CreateProfileRequest = components['schemas']['CreateProfileRequest']
type RenameProfileRequest = components['schemas']['RenameProfileRequest']
type WeighInRequest = components['schemas']['WeighInRequest']

export const listProfiles = apiGet<ProfileResponse[]>('/profiles/')

export const createProfile = apiPost<ProfileResponse, [body: CreateProfileRequest]>(
    '/profiles/',
    (body) => ({ data: body }),
)

export const updateProfile = apiPatch<
    ProfileResponse,
    [profileId: number, body: RenameProfileRequest]
>(
    (profileId) => `/profiles/${profileId}`,
    (_profileId, body) => ({ data: body }),
)

/** Records a weigh-in on the given profile, which need not be the active one. */
export const recordWeighIn = apiPost<ProfileResponse, [profileId: number, body: WeighInRequest]>(
    (profileId) => `/profiles/${profileId}/weigh-ins`,
    (_profileId, body) => ({ data: body }),
)

export const setDefaultProfile = (profileId: number): Promise<ProfileResponse> =>
    updateProfile(profileId, { default: true })

export const setProfileTimezone = (
    profileId: number,
    timezone: string | null,
): Promise<ProfileResponse> => updateProfile(profileId, { timezone })
