"""Auth router package.

Routes
------
POST /api/v1/auth/login                               (routes_session)
POST /api/v1/auth/login/totp                          (routes_session)
POST /api/v1/auth/logout                              (routes_session)
POST /api/v1/auth/demo-login                          (routes_session)
GET  /api/v1/auth/status                              (routes_session)
POST /api/v1/auth/active-profile                      (routes_session)
POST /api/v1/auth/invites/lookup                      (routes_invites — token in body)
POST /api/v1/auth/invites/redeem                      (routes_invites — token + password in body)
GET  /api/v1/auth/google/login                        (routes_google)
POST /api/v1/auth/invites/google                      (routes_google — token in body)
GET  /api/v1/auth/google/callback                     (routes_google — both flow kinds)
GET  /api/v1/auth/me/totp                             (routes_totp)
POST /api/v1/auth/me/totp/setup                       (routes_totp)
POST /api/v1/auth/me/totp/confirm                     (routes_totp)
DELETE /api/v1/auth/me/totp                           (routes_totp)
POST /api/v1/auth/me/totp/recovery-codes/regenerate   (routes_totp)
POST   /api/v1/auth/device-tokens                     (routes_device_tokens)
GET    /api/v1/auth/device-tokens                     (routes_device_tokens)
DELETE /api/v1/auth/device-tokens/{id}                (routes_device_tokens)
PUT    /api/v1/auth/device-tokens/current/sync-profile (routes_device_tokens — bearer)
POST   /api/v1/auth/device-tokens/web-session         (routes_device_tokens — bearer)

All auth/invite responses carry ``Cache-Control: no-store`` to prevent
credential caching by proxies or browsers.  CSRF: all unsafe methods check
the Origin or Referer header against the configured public base URL
(AuthPathMiddleware); SameSite=Lax is the belt, the check is the suspenders.
Requests authenticated by a valid device bearer token are exempt, since browsers
cannot forge them.
"""

from fastapi import APIRouter

from snore.api.routers.auth import (
    routes_device_tokens,
    routes_google,
    routes_invites,
    routes_session,
    routes_totp,
)

router = APIRouter()
router.include_router(routes_session.router)
router.include_router(routes_invites.router)
router.include_router(routes_google.router)
router.include_router(routes_totp.router, prefix="/me/totp")
router.include_router(routes_device_tokens.router, prefix="/device-tokens")
