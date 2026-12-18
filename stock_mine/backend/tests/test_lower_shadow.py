"""回踩确认日下影线至少等于实体。实体为 0 时下影线不为负即可。默认不看下影线。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(opened: float, low: float, close: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-1].update(open=opened, low=low, close=close, high=max(line * 1.01, opened, close))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_lower_shadow_must_cover_the_body():
    covers, covers_breakout = _frame(10.2, 9.7, 10.0)
    equal, equal_breakout = _frame(10.2, 9.8, 10.0)
    short, short_breakout = _frame(10.2, 9.9, 10.0)
    doji, doji_breakout = _frame(10.0, 10.0, 10.0)
    bullish, bullish_breakout = _frame(10.0, 9.7, 10.2)
    strict = _config(require_lower_shadow_covers_body=True)
    assert _pullback_conditions(covers, 10.0, covers_breakout, strict)["lower_shadow_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["lower_shadow_ok"] is True
    assert _pullback_conditions(short, 10.0, short_breakout, strict)["lower_shadow_ok"] is False
    assert _pullback_conditions(doji, 10.0, doji_breakout, strict)["lower_shadow_ok"] is True
    assert _pullback_conditions(bullish, 10.0, bullish_breakout, strict)["lower_shadow_ok"] is True
    default = _config()
    assert default.require_lower_shadow_covers_body is False
    assert default.require_upper_shadow_within_body is False
    assert default.require_bullish_confirm is False
    assert _pullback_conditions(short, 10.0, short_breakout, default)["lower_shadow_ok"] is True
