"""突破确认之后，收盘再明显跌破线，这次突破作废。默认仍是 1.5%。"""
import numpy as np
import pandas as pd
from dataclasses import replace

from app.services.platform_events import Observation, Platform, PlatformEngine
from app.services.price_bands import bounded_band
from app.services.strategy import StrategyConfig


def config(**changes):
    return replace(StrategyConfig(
        precision_engine="platform_events", signal_offset=0, min_history_bars=10,
        ma_period=5, ma_slope_days=2, max_line_distance_pct=0,
        max_prebreakout_extension_pct=None, prebreakout_reject_above_days=None,
    ), **changes)


def engine_with_breakout(closes, **changes):
    values = np.asarray(closes, dtype=float)
    frame = pd.DataFrame({
        "trade_date": pd.bdate_range("2020-01-01", periods=len(values)),
        "open": values, "high": values + 0.05, "low": values - 0.05,
        "close": values, "volume": np.full(len(values), 1000.0),
    })
    engine = PlatformEngine("000001", "test", frame, config(**changes))
    snapshot = {
        "price": 10.0, "usable_after_index": 0, "version_id": "test:v1",
        "resistance_points": [], "support_points": [],
        "confirmation_date": "2020-01-02", "formation_index": 1,
    }
    platform = Platform("000001:band:test", {}, bounded_band([10.0], 0.02))
    platform.snapshot = snapshot
    platform.observation = Observation(snapshot, 6, breakout={"index": 7, "volume": 1000.0, "avg_volume": 1000.0, "volume_ratio": 1.0})
    platform.can_start = False
    engine.platforms.append(platform)
    engine.index = len(values) - 2
    engine.feed(len(values) - 1)
    return platform


def test_half_percent_close_under_the_line_voids_only_after_the_breakout():
    voided = engine_with_breakout([10.0] * 10 + [9.94], max_post_breakout_close_break_pct=0.005)
    assert voided.observation is None and voided.invalidated == 10
    held = engine_with_breakout([10.0] * 10 + [9.96], max_post_breakout_close_break_pct=0.005)
    assert held.observation is not None and held.invalidated is None
    default = engine_with_breakout([10.0] * 10 + [9.94])
    assert default.observation is not None and default.invalidated is None


def test_tighter_limit_does_not_apply_before_the_breakout_is_recorded():
    values = [10.0] * 10 + [9.94]
    frame = pd.DataFrame({
        "trade_date": pd.bdate_range("2020-01-01", periods=len(values)),
        "open": values, "high": np.array(values) + 0.05, "low": np.array(values) - 0.05,
        "close": values, "volume": np.full(len(values), 1000.0),
    })
    engine = PlatformEngine("000001", "test", frame, config(max_post_breakout_close_break_pct=0.005))
    snapshot = {"price": 10.0, "usable_after_index": 0, "version_id": "test:v1"}
    platform = Platform("000001:band:test", {}, bounded_band([10.0], 0.02))
    platform.snapshot = snapshot
    platform.observation = Observation(snapshot, 6, breakout=None)
    engine.platforms.append(platform)
    engine.index = 9
    engine.feed(10)
    assert platform.observation is not None and platform.invalidated is None
