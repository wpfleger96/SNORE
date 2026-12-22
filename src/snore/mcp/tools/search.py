"""search_nights: the web Daily Search (``POST /days/search``).

Serves ``DaySearchService.search``: device conditions filter Day rows
(profile-scoped through Device.profile_id), and feeling, weight and BMI are the
values the Day page shows (typed, else Apple Health).
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Annotated, Any

from fastmcp import Context
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from snore.mcp.schemas import NightSearchResponse
from snore.mcp.tools._scaffold import _scope_and_run, tool_error_boundary
from snore.mcp.validation import parse_open_date_range
from snore.services.schemas import NumberCondition, TextCondition
from snore.services.search_service import DaySearchService, SearchCondition

if TYPE_CHECKING:
    from fastmcp import FastMCP


async def search_nights(
    db_session: AsyncSession,
    profile_id: int,
    conditions: list[SearchCondition],
    start: date | None = None,
    end: date | None = None,
    page: int = 1,
    page_size: int = 30,
) -> NightSearchResponse:
    """Return one page of nights meeting every condition."""
    nights, total = await DaySearchService(db_session, profile_id).search(
        conditions,
        from_date=start,
        to_date=end,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    return NightSearchResponse(
        nights=nights, total_nights=total, page=page, page_size=page_size
    )


def register(mcp: FastMCP) -> None:
    @mcp.tool()
    @tool_error_boundary
    async def search_nights(
        ctx: Context,
        conditions: Annotated[
            list[
                Annotated[
                    NumberCondition | TextCondition, Field(union_mode="left_to_right")
                ]
            ],
            Field(min_length=1, max_length=10),
        ],
        start: str | None = None,
        end: str | None = None,
        page: Annotated[int, Field(ge=1)] = 1,
        page_size: Annotated[int, Field(ge=1, le=100)] = 30,
    ) -> dict[str, Any]:
        """Find nights meeting every condition, as the web Daily Search does, newest first.

        Number fields (metric, ``op`` one of < <= > >= = !=): device ``ahi``,
        ``hours_used``, ``leak_95th``, ``leak_median``; the user's ``feeling`` (0-100),
        ``weight_kg`` and ``bmi`` (latest weigh-in as of the night). Text fields
        ``notes`` and ``bookmarks`` take ``exists`` or ``contains`` with a value. A night
        without a value never matches. One device must meet all device conditions;
        the row names it. CPAP nights only.

        Args:
            conditions: 1-10 conditions, all of which must hold.
            start: Optional first night (YYYY-MM-DD).
            end: Optional last night (YYYY-MM-DD).
        """
        from snore.mcp.tools.search import (  # noqa: PLC0415
            search_nights as _impl,
        )

        start_d, end_d = parse_open_date_range(start, end)
        return await _scope_and_run(
            ctx,
            _impl,
            tool_name="search_nights",
            conditions=conditions,
            start=start_d,
            end=end_d,
            page=page,
            page_size=page_size,
        )
