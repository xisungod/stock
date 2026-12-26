"""回踩确认日实体必须严格大于前一日实体。相等不算通过。阴线按绝对值计算。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_open: float, prior_close: float, today_open: float, today_close: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(open=prior_open, close=prior_close, high=max(prior_open, prior_close), low=min(prior_open, prior_close))
    rows[-1].update(open=today_open, close=today_close, high=max(today_open, today_close), low=min(today_open, today_close))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_confirm_body_must_exceed_yesterday_body():
    wider, wider_breakout = _frame(10.0, 10.1, 10.0, 10.3)
    bearish, bearish_breakout = _frame(10.0, 10.1, 10.3, 10.0)
    equal, equal_breakout = _frame(10.0, 10.2, 10.1, 9.9)
    smaller, smaller_breakout = _frame(10.0, 10.3, 10.0, 10.1)
    strict = _config(require_body_above_prior=True)
    assert _pullback_conditions(wider, 10.0, wider_breakout, strict)["wider_body_ok"] is True
    assert _pullback_conditions(bearish, 10.0, bearish_breakout, strict)["wider_body_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["wider_body_ok"] is False
    assert _pullback_conditions(smaller, 10.0, smaller_breakout, strict)["wider_body_ok"] is False
    from app.schemas import production_strategy_config
    assert production_strategy_config(strategy_mode="precision_pullback").require_body_above_prior is True
    assert production_strategy_config().require_body_above_prior is False
    default = StrategyConfig()
    assert default.require_body_above_prior is True
    assert default.require_bullish_confirm is False
    assert default.require_range_above_prior is False
    assert default.require_range_below_prior is False
    assert default.require_lower_high_and_lower_low is False
    off = _config(require_body_above_prior=False)
    assert _pullback_conditions(smaller, 10.0, smaller_breakout, off)["wider_body_ok"] is True
