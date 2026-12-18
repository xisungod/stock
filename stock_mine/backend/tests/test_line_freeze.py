"""线第一次凑满 3 个点之后不再加点。默认仍可以重画。"""
import numpy as np
import pandas as pd
from dataclasses import replace

from app.services.platform_events import PlatformEngine, ValidationEvent
from app.services.strategy import StrategyConfig


def config(**changes):
    return replace(StrategyConfig(
        precision_engine="platform_events", signal_offset=0, min_history_bars=10,
        ma_period=5, ma_slope_days=2, max_line_distance_pct=0,
        max_prebreakout_extension_pct=None, prebreakout_reject_above_days=None,
    ), **changes)


def frame():
    values = np.full(20, 10.0)
    return pd.DataFrame({
        "trade_date": pd.bdate_range("2020-01-01", periods=len(values)),
        "open": values, "high": values + 0.08, "low": values - 0.08,
        "close": values, "volume": np.full(len(values), 1000.0),
    })


def event(kind, pivot, confirmed, price, origins=("local_turn",)):
    return ValidationEvent(
        kind, pivot, confirmed, pivot - 1, price, 0.2,
        price if kind == "resistance" else price + 0.2,
        price if kind == "support" else price - 0.2, origins,
    )


def draw_three(engine):
    engine._register(event("resistance", 1, 2, 10), 2)
    support = replace(event("support", 3, 4, 10, origins=("support_test",)), episode_id="seed:support")
    engine._register(support, 4, owner=engine.platforms[0])
    third = replace(event("resistance", 5, 6, 10, origins=("resistance_test",)), episode_id="seed:third")
    engine._register(third, 6, owner=engine.platforms[0])
    return engine.platforms[0]


def test_third_point_draws_the_line_and_a_later_point_does_not_rewrite_it():
    engine = PlatformEngine("000001", "test", frame(), config(freeze_line_after_draw=True))
    line = draw_three(engine)
    assert line.confirmed == 6 and line.snapshot["point_count"] == 3
    price, version = line.band.price, line.version
    fourth = replace(event("support", 8, 9, 10.05, origins=("support_test",)), episode_id="later")
    engine._register(fourth, 9, owner=line)
    assert fourth.key not in line.events
    assert line.band.price == price and line.version == version and line.snapshot["point_count"] == 3
    open_line = PlatformEngine("000001", "test", frame(), config())
    original = draw_three(open_line)
    open_line._register(fourth, 9, owner=original)
    assert fourth.key in original.events and original.snapshot["point_count"] == 4


def test_two_point_candidate_can_still_take_the_third_point():
    engine = PlatformEngine("000001", "test", frame(), config(freeze_line_after_draw=True))
    engine._register(event("resistance", 1, 2, 10), 2)
    support = replace(event("support", 3, 4, 10, origins=("support_test",)), episode_id="seed:support")
    engine._register(support, 4, owner=engine.platforms[0])
    line = engine.platforms[0]
    assert line.confirmed is None
    third = replace(event("resistance", 5, 6, 10, origins=("resistance_test",)), episode_id="seed:third")
    engine._register(third, 6, owner=line)
    assert line.confirmed == 6 and len(line.events) == 3
