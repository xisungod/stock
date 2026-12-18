"""同一条线上相邻验证点至少隔开 3 根。默认不限间距。"""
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


def event(kind, pivot, confirmed, price, origins=("resistance_test",)):
    return replace(
        ValidationEvent(
            kind, pivot, confirmed, max(pivot - 1, 0), price, 0.2,
            price if kind == "resistance" else price + 0.2,
            price if kind == "support" else price - 0.2, origins,
        ),
        episode_id=f"gap:{kind}:{pivot}",
    )


def test_three_bar_gap_rejects_a_neighbor_and_keeps_a_later_point():
    engine = PlatformEngine("000001", "test", frame(), config(min_point_gap_bars=3))
    first = event("resistance", 1, 2, 10)
    engine._register(first, 2)
    line = engine.platforms[0]
    near = event("resistance", 3, 4, 10)
    engine._register(near, 4, owner=line)
    assert near.key not in line.events
    assert len(engine.platforms) == 1
    later = event("support", 4, 5, 10)
    engine._register(later, 5, owner=line)
    assert later.key in line.events
    assert sorted(item.pivot for item in line.events.values()) == [1, 4]


def test_default_still_accepts_a_point_one_bar_away():
    engine = PlatformEngine("000001", "test", frame(), config())
    assert engine.cfg.min_point_gap_bars is None
    engine._register(event("resistance", 1, 2, 10), 2)
    line = engine.platforms[0]
    near = event("resistance", 2, 3, 10)
    engine._register(near, 3, owner=line)
    assert near.key in line.events
