"""回踩确认日上影线不得超过实体。实体为 0 时只有上影线也为 0 才通过。默认不看上影线。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(opened: float, high: float, close: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-1].update(open=opened, high=max(high, opened, close), low=min(line * 0.99, opened, close), close=close)
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_upper_shadow_may_match_the_body_but_not_exceed_it():
    fit, fit_breakout = _frame(10.0, 10.2, 10.2)
    equal, equal_breakout = _frame(10.0, 10.2, 10.1)
    long_shadow, long_breakout = _frame(10.0, 10.4, 10.1)
    doji, doji_breakout = _frame(10.0, 10.0, 10.0)
    doji_shadow, doji_shadow_breakout = _frame(10.0, 10.2, 10.0)
    bearish, bearish_breakout = _frame(10.2, 10.3, 10.0)
    strict = _config(require_upper_shadow_within_body=True)
    assert _pullback_conditions(fit, 10.0, fit_breakout, strict)["upper_shadow_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["upper_shadow_ok"] is True
    assert _pullback_conditions(long_shadow, 10.0, long_breakout, strict)["upper_shadow_ok"] is False
    assert _pullback_conditions(doji, 10.0, doji_breakout, strict)["upper_shadow_ok"] is True
    assert _pullback_conditions(doji_shadow, 10.0, doji_shadow_breakout, strict)["upper_shadow_ok"] is False
    assert _pullback_conditions(bearish, 10.0, bearish_breakout, strict)["upper_shadow_ok"] is True
    default = _config()
    assert default.require_upper_shadow_within_body is False
    assert default.require_bullish_confirm is False
    assert default.require_close_upper_half is False
    assert _pullback_conditions(long_shadow, 10.0, long_breakout, default)["upper_shadow_ok"] is True
