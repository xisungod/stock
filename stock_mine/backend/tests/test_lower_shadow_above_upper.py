"""回踩确认日下影线必须严格大于上影线。相等不算通过。默认不要求。"""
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


def test_confirm_lower_shadow_must_exceed_upper_shadow():
    longer, longer_breakout = _frame(10.0, 10.2, 9.7, 10.1)
    equal, equal_breakout = _frame(10.0, 10.2, 9.9, 10.1)
    shorter, shorter_breakout = _frame(10.0, 10.3, 9.95, 10.1)
    bearish, bearish_breakout = _frame(10.1, 10.2, 9.7, 10.0)
    strict = _config(require_lower_shadow_above_upper=True)
    assert _pullback_conditions(longer, 10.0, longer_breakout, strict)["lower_shadow_above_upper_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["lower_shadow_above_upper_ok"] is False
    assert _pullback_conditions(shorter, 10.0, shorter_breakout, strict)["lower_shadow_above_upper_ok"] is False
    assert _pullback_conditions(bearish, 10.0, bearish_breakout, strict)["lower_shadow_above_upper_ok"] is True
    default = StrategyConfig()
    assert default.require_lower_shadow_above_upper is False
    assert default.require_body_above_prior is True
    assert default.require_body_at_least_half_range is False
    assert default.require_close_above_prior_mid is False
    assert default.require_body_at_least_1_5x_prior is False
    precision = production_strategy_config(strategy_mode="precision_pullback")
    assert precision.require_body_above_prior is True
    assert precision.require_lower_shadow_above_upper is False
    assert production_strategy_config().require_body_above_prior is False
    off = _config(require_lower_shadow_above_upper=False)
    assert _pullback_conditions(shorter, 10.0, shorter_breakout, off)["lower_shadow_above_upper_ok"] is True
