"""回踩确认日收盘必须等于当天最低价。收盘高于最低价不算通过。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.schemas import production_strategy_config
from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(close: float, low: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(open=9.9, close=10.1, high=10.1, low=9.9)
    rows[-1].update(open=close + 0.2, close=close, high=close + 0.2, low=low)
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_body_above_prior=True,
    ), **changes)


def test_confirm_close_must_equal_today_low():
    at_low, at_low_breakout = _frame(10.3, 10.3)
    above, above_breakout = _frame(10.3, 10.2)
    strict = _config(require_close_equals_low=True)
    assert _pullback_conditions(at_low, 10.0, at_low_breakout, strict)["close_equals_low_ok"] is True
    assert _pullback_conditions(above, 10.0, above_breakout, strict)["close_equals_low_ok"] is False
    default = StrategyConfig()
    assert default.require_close_equals_low is False
    assert default.require_body_above_prior is True
    assert default.require_close_equals_high is False
    precision = production_strategy_config(strategy_mode="precision_pullback")
    assert precision.require_body_above_prior is True
    assert precision.require_close_equals_low is False
    assert production_strategy_config().require_body_above_prior is False
    off = _config(require_close_equals_low=False)
    assert _pullback_conditions(above, 10.0, above_breakout, off)["close_equals_low_ok"] is True
