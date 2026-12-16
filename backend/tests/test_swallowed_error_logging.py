from app.core.error_metrics import (
    get_swallowed_error_counts,
    record_swallowed_error,
    reset_swallowed_error_counts,
)


def test_record_swallowed_error_increments_counter_by_scope_and_type() -> None:
    reset_swallowed_error_counts()
    c1 = record_swallowed_error("market.redis_overview_get", TimeoutError("timed out"))
    c2 = record_swallowed_error("market.redis_overview_get", TimeoutError("timed out again"))
    c3 = record_swallowed_error("ws.pubsub_unsubscribe", RuntimeError("closed"))

    assert c1 == 1
    assert c2 == 2
    assert c3 == 1
    assert get_swallowed_error_counts() == {
        "market.redis_overview_get:TimeoutError": 2,
        "ws.pubsub_unsubscribe:RuntimeError": 1,
    }
