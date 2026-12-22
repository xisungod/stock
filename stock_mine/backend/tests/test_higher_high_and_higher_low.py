"""回踩确认日必须同时创出更高的最高价和更高的最低价。任一相等都不算通过。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_low: float, prior_high: float, today_low: float, today_high: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(low=prior_low, high=prior_high)
    rows[-1].update(low=today_low, high=today_high)
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_confirm_day_must_lift_both_high_and_low():
    lifted, lifted_breakout = _frame(9.8, 10.1, 9.9, 10.2)
    high_equal, high_equal_breakout = _frame(9.8, 10.1, 9.9, 10.1)
    low_equal, low_equal_breakout = _frame(9.8, 10.1, 9.8, 10.2)
    high_only, high_only_breakout = _frame(9.9, 10.1, 9.8, 10.2)
    low_only, low_only_breakout = _frame(9.8, 10.2, 9.9, 10.1)
    strict = _config(require_higher_high_and_higher_low=True)
    assert _pullback_conditions(lifted, 10.0, lifted_breakout, strict)["higher_high_and_low_ok"] is True
    assert _pullback_conditions(high_equal, 10.0, high_equal_breakout, strict)["higher_high_and_low_ok"] is False
    assert _pullback_conditions(low_equal, 10.0, low_equal_breakout, strict)["higher_high_and_low_ok"] is False
    assert _pullback_conditions(high_only, 10.0, high_only_breakout, strict)["higher_high_and_low_ok"] is False
    assert _pullback_conditions(low_only, 10.0, low_only_breakout, strict)["higher_high_and_low_ok"] is False
    default = StrategyConfig()
    assert default.require_higher_high_and_higher_low is False
    assert default.require_high_above_prior_high is False
    assert default.require_low_above_prior_low is False
    assert default.require_outside_bar is False
    assert default.require_inside_bar is False
    assert _pullback_conditions(high_only, 10.0, high_only_breakout, _config())["higher_high_and_low_ok"] is True
