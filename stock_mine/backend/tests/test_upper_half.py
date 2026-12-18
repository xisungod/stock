"""回踩确认日收盘必须位于当天振幅的上半部。中点算上半部。默认不看位置。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(low: float, high: float, close: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-1].update(low=low, high=high, close=close, open=line)
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_close_at_the_midpoint_counts_as_the_upper_half():
    mid, mid_breakout = _frame(9.8, 10.2, 10.0)
    upper, upper_breakout = _frame(9.8, 10.2, 10.1)
    lower, lower_breakout = _frame(9.8, 10.2, 9.9)
    strict = _config(require_close_upper_half=True)
    assert _pullback_conditions(mid, 10.0, mid_breakout, strict)["upper_half_ok"] is True
    assert _pullback_conditions(upper, 10.0, upper_breakout, strict)["upper_half_ok"] is True
    assert _pullback_conditions(lower, 10.0, lower_breakout, strict)["upper_half_ok"] is False
    default = _config()
    assert default.require_close_upper_half is False
    assert default.require_bullish_confirm is False
    assert _pullback_conditions(lower, 10.0, lower_breakout, default)["upper_half_ok"] is True
