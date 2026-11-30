"""OpenAPI operation IDs are the route function names, and must be unique."""

import pytest

from fastapi import APIRouter, FastAPI

from snore.api.app import _check_operation_ids, _operation_id, create_app


def _app_with(*routers: APIRouter) -> FastAPI:
    app = FastAPI(generate_unique_id_function=_operation_id)
    for router in routers:
        app.include_router(router, prefix="/api/v1")
    return app


def test_operation_id_is_route_function_name():
    router = APIRouter()

    @router.get("/auth/status")
    def auth_status() -> None: ...

    spec = _app_with(router).openapi()

    assert spec["paths"]["/api/v1/auth/status"]["get"]["operationId"] == "auth_status"


def test_duplicate_function_names_across_routers_raise():
    first, second = APIRouter(), APIRouter()

    @first.get("/devices")
    def list_items() -> None: ...

    # ``name`` stands in for a second module's same-named function.
    @second.get("/masks", name="list_items")
    def list_masks() -> None: ...

    with pytest.raises(
        RuntimeError, match="Duplicate OpenAPI operation ID 'list_items'"
    ):
        _check_operation_ids(_app_with(first, second))


def test_unique_function_names_pass():
    router = APIRouter()

    @router.get("/a")
    def get_a() -> None: ...

    @router.post("/a")
    def create_a() -> None: ...

    _check_operation_ids(_app_with(router))


def test_create_app_uses_function_name_operation_ids():
    spec = create_app().openapi()

    assert spec["paths"]["/api/v1/auth/status"]["get"]["operationId"] == "auth_status"
