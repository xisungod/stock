"""回踩确认日收盘必须等于当天最高价。收盘低于最高价不算通过。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.schemas import production_strategy_config
from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(close: float, high: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(open=9.9, close=10.1, high=10.1, low=9.9)
    rows[-1].update(open=close - 0.2, close=close, high=high, low=close - 0.2)
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_body_above_prior=True,
    ), **changes)


def test_confirm_close_must_equal_today_high():
    at_high, at_high_breakout = _frame(10.3, 10.3)
    below, below_breakout = _frame(10.3, 10.4)
    strict = _config(require_close_equals_high=True)
    assert _pullback_conditions(at_high, 10.0, at_high_breakout, strict)["close_equals_high_ok"] is True
    assert _pullback_conditions(below, 10.0, below_breakout, strict)["close_equals_high_ok"] is False
    default = StrategyConfig()
    assert default.require_close_equals_high is False
    assert default.require_body_above_prior is True
    assert default.require_upper_shadow_above_lower is False
    precision = production_strategy_config(strategy_mode="precision_pullback")
    assert precision.require_body_above_prior is True
    assert precision.require_close_equals_high is False
    assert production_strategy_config().require_body_above_prior is False
    off = _config(require_close_equals_high=False)
    assert _pullback_conditions(below, 10.0, below_breakout, off)["close_equals_high_ok"] is True
