"""回踩确认日振幅必须大于前一日振幅。相等不算通过。默认不要求振幅放大。"""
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


def test_range_must_be_wider_than_yesterday():
    wider, wider_breakout = _frame(9.9, 10.1, 9.8, 10.2)
    equal, equal_breakout = _frame(9.9, 10.1, 9.9, 10.1)
    narrower, narrower_breakout = _frame(9.8, 10.2, 9.9, 10.1)
    strict = _config(require_range_above_prior=True)
    assert _pullback_conditions(wider, 10.0, wider_breakout, strict)["wider_range_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["wider_range_ok"] is False
    assert _pullback_conditions(narrower, 10.0, narrower_breakout, strict)["wider_range_ok"] is False
    default = StrategyConfig()
    assert default.require_range_above_prior is False
    assert default.require_range_below_prior is False
    assert default.require_volume_above_prior is False
    assert default.require_close_upper_half is False
    assert _pullback_conditions(narrower, 10.0, narrower_breakout, _config())["wider_range_ok"] is True
