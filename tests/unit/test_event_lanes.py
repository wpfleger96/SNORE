from snore.parsers.unified import RespiratoryEventType
from snore.services.event_lanes import CHART_ORDER, EVENT_LANES, LANE_BY_CODE
from snore.services.night_timeline_service import share_budget


def test_every_event_type_in_exactly_one_lane_result() -> None:
    codes = [code for spec in EVENT_LANES for code in spec.codes]
    assert sorted(codes) == sorted(t.value for t in RespiratoryEventType)


def test_lane_order_and_kinds_match_contract_result() -> None:
    assert [(s.lane, s.kind) for s in EVENT_LANES] == [
        ("PB", "span"),
        ("LL", "span"),
        ("CA", "flag"),
        ("MA", "flag"),
        ("OA", "flag"),
        ("UA", "flag"),
        ("H", "flag"),
        ("FL", "flag"),
        ("RE", "flag"),
        ("VS", "flag"),
        ("UC", "flag"),
    ]
    assert LANE_BY_CODE["CAA"].lane == "CA"
    assert len(set(CHART_ORDER)) == len(CHART_ORDER)


def test_share_budget_floor_exceeds_target_for_many_short_runs_result() -> None:
    assert sum(share_budget([2] * 51, 100)) == 102


def test_share_budget_fills_target_without_exceeding_run_length_result() -> None:
    shares = share_budget([1, 1000, 3000], 400)
    assert shares[0] == 1 and sum(shares) == 400 and shares[2] > shares[1]
