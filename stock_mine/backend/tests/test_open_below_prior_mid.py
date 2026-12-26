"""回踩确认日开盘必须严格低于前一日最高价与最低价的中点。相等不算通过。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.schemas import production_strategy_config
from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_high: float, prior_low: float, today_open: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    prior_open = prior_low + 0.04
    prior_close = prior_low + 0.08
    rows[-2].update(open=prior_open, close=prior_close, high=prior_high, low=prior_low)
    today_close = min(today_open - 0.05, prior_close - 0.02)
    rows[-1].update(open=today_open, close=today_close, high=max(today_open, prior_high) + 0.04, low=min(today_close, line * 0.995))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_body_above_prior=True, require_bearish_confirm=True,
        require_lower_close=True, require_close_below_prior_open=True,
        require_close_below_prior_mid=True, require_open_below_prior_high=True,
    ), **changes)


def test_confirm_open_must_be_below_prior_midpoint():
    below, below_breakout = _frame(10.40, 10.00, 10.10)
    equal, equal_breakout = _frame(10.40, 10.00, 10.20)
    above, above_breakout = _frame(10.40, 10.00, 10.30)
    strict = _config(require_open_below_prior_mid=True)
    assert _pullback_conditions(below, 10.0, below_breakout, strict)["open_below_prior_mid_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["open_below_prior_mid_ok"] is False
    assert _pullback_conditions(above, 10.0, above_breakout, strict)["open_below_prior_mid_ok"] is False
    default = StrategyConfig()
    assert default.require_open_below_prior_mid is False
    assert default.require_open_below_prior_high is True
    assert default.require_open_above_prior_high is False
    assert default.require_open_below_prior_low is False
    assert default.require_open_below_prior_open is False
    assert default.require_open_below_prior_close is False
    assert default.require_body_above_prior is True
    assert default.require_bearish_confirm is True
    assert default.require_lower_close is True
    assert default.require_close_below_prior_open is True
    assert default.require_close_below_prior_mid is True
    assert default.require_close_below_prior_low is False
    precision = production_strategy_config(strategy_mode="precision_pullback")
    assert precision.require_open_below_prior_high is True
    assert precision.require_close_below_prior_mid is True
    assert precision.require_open_below_prior_mid is False
    assert precision.require_open_below_prior_low is False
    assert production_strategy_config().require_open_below_prior_high is False
    assert production_strategy_config().require_open_below_prior_mid is False
    off = _config(require_open_below_prior_mid=False)
    assert _pullback_conditions(above, 10.0, above_breakout, off)["open_below_prior_mid_ok"] is True
