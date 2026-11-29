import { apiDelete, apiGet } from './client'
import type { components } from '@/types/generated'

type DeviceTokenInfo = components['schemas']['DeviceTokenInfo']
type MessageResponse = components['schemas']['MessageResponse']

// Minting, web-session and sync-profile are called by the mobile app, not the web UI.
export const listDeviceTokens = apiGet<DeviceTokenInfo[]>('/auth/device-tokens')

export const revokeDeviceToken = apiDelete<MessageResponse, [id: number]>(
    (id) => `/auth/device-tokens/${id}`,
)
