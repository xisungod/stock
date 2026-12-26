"""回踩确认日收盘必须严格高于前一日最高价与最低价的中点。相等不算通过。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.schemas import production_strategy_config
from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_high: float, prior_low: float, today_close: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(high=prior_high, low=prior_low, open=prior_low, close=prior_high)
    rows[-1].update(close=today_close, open=today_close - 0.2, high=today_close, low=today_close - 0.2)
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_body_above_prior=True,
    ), **changes)


def test_confirm_close_must_exceed_yesterday_midpoint():
    above, above_breakout = _frame(10.4, 10.0, 10.21)
    equal, equal_breakout = _frame(10.4, 10.0, 10.2)
    below, below_breakout = _frame(10.4, 10.0, 10.19)
    strict = _config(require_close_above_prior_mid=True)
    assert _pullback_conditions(above, 10.0, above_breakout, strict)["close_above_prior_mid_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["close_above_prior_mid_ok"] is False
    assert _pullback_conditions(below, 10.0, below_breakout, strict)["close_above_prior_mid_ok"] is False
    default = StrategyConfig()
    assert default.require_close_above_prior_mid is False
    assert default.require_body_above_prior is True
    assert default.require_body_at_least_1_5x_prior is False
    precision = production_strategy_config(strategy_mode="precision_pullback")
    assert precision.require_body_above_prior is True
    assert precision.require_close_above_prior_mid is False
    assert precision.require_body_at_least_1_5x_prior is False
    assert production_strategy_config().require_body_above_prior is False
    off = _config(require_close_above_prior_mid=False)
    assert _pullback_conditions(below, 10.0, below_breakout, off)["close_above_prior_mid_ok"] is True
