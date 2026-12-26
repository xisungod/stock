"""回踩确认日收盘必须严格低于前一日开盘。相等不算通过。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.schemas import production_strategy_config
from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_open: float, today_close: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(open=prior_open, close=prior_open - 0.05, high=prior_open + 0.05, low=prior_open - 0.08)
    rows[-1].update(open=today_close + 0.15, close=today_close, high=today_close + 0.18, low=min(today_close, line * 0.995))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_body_above_prior=True, require_bearish_confirm=True, require_lower_close=True,
    ), **changes)


def test_confirm_close_must_be_below_prior_open():
    below, below_breakout = _frame(10.2, 10.0)
    equal, equal_breakout = _frame(10.0, 10.0)
    above, above_breakout = _frame(9.9, 10.1)
    strict = _config(require_close_below_prior_open=True)
    assert _pullback_conditions(below, 10.0, below_breakout, strict)["below_prior_open_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["below_prior_open_ok"] is False
    assert _pullback_conditions(above, 10.0, above_breakout, strict)["below_prior_open_ok"] is False
    default = StrategyConfig()
    assert default.require_close_below_prior_open is True
    assert default.require_close_above_prior_open is False
    assert default.require_body_above_prior is True
    assert default.require_bearish_confirm is True
    assert default.require_lower_close is True
    precision = production_strategy_config(strategy_mode="precision_pullback")
    assert precision.require_body_above_prior is True
    assert precision.require_bearish_confirm is True
    assert precision.require_lower_close is True
    assert precision.require_close_below_prior_open is True
    assert production_strategy_config().require_lower_close is False
    assert production_strategy_config().require_close_below_prior_open is False
    from app.services.strategy import build_strategy_config
    assert build_strategy_config({"strategy_mode": "precision_pullback"}).require_close_below_prior_open is False
    off = _config(require_close_below_prior_open=False)
    assert _pullback_conditions(above, 10.0, above_breakout, off)["below_prior_open_ok"] is True
