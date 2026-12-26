"""回踩确认日实体至少达到当天振幅的一半。恰好一半算通过。当天振幅为 0 时不通过。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.schemas import production_strategy_config
from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(opened: float, high: float, low: float, close: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(open=9.9, close=10.1, high=10.1, low=9.9)
    rows[-1].update(open=opened, high=high, low=low, close=close)
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_body_above_prior=True,
    ), **changes)


def test_confirm_body_must_reach_half_of_today_range():
    half, half_breakout = _frame(10.0, 10.2, 9.8, 10.2)
    short, short_breakout = _frame(10.0, 10.2, 9.8, 10.19)
    bearish, bearish_breakout = _frame(10.2, 10.2, 9.8, 10.0)
    flat, flat_breakout = _frame(10.1, 10.1, 10.1, 10.1)
    strict = _config(require_body_at_least_half_range=True)
    assert _pullback_conditions(half, 10.0, half_breakout, strict)["body_half_range_ok"] is True
    assert _pullback_conditions(short, 10.0, short_breakout, strict)["body_half_range_ok"] is False
    assert _pullback_conditions(bearish, 10.0, bearish_breakout, strict)["body_half_range_ok"] is True
    assert _pullback_conditions(flat, 10.0, flat_breakout, strict)["body_half_range_ok"] is False
    default = StrategyConfig()
    assert default.require_body_at_least_half_range is False
    assert default.require_body_above_prior is True
    assert default.require_body_at_least_1_5x_prior is False
    assert default.require_close_above_prior_mid is False
    precision = production_strategy_config(strategy_mode="precision_pullback")
    assert precision.require_body_above_prior is True
    assert precision.require_body_at_least_half_range is False
    assert production_strategy_config().require_body_above_prior is False
    off = _config(require_body_at_least_half_range=False)
    assert _pullback_conditions(short, 10.0, short_breakout, off)["body_half_range_ok"] is True
