"""回踩确认日收盘必须高于开盘。默认不看阴阳。阴线当天不确认，后面的阳线仍可以。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(opened: float, closed: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-1].update(open=opened, close=closed, low=min(opened, closed, line * 0.995), high=max(opened, closed, line * 1.005))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_bearish_confirm=False,
        require_lower_close=False,
        require_close_below_prior_open=False,
        require_close_below_prior_mid=False,
        require_open_below_prior_high=False,
    ), **changes)


def test_bullish_day_passes_and_a_down_close_does_not():
    up, breakout = _frame(9.9, 10.0)
    strict = _config(require_bullish_confirm=True)
    assert _pullback_conditions(up, 10.0, breakout, strict)["bullish_ok"] is True
    down, down_breakout = _frame(10.1, 10.0)
    assert _pullback_conditions(down, 10.0, down_breakout, strict)["bullish_ok"] is False
    flat, flat_breakout = _frame(10.0, 10.0)
    assert _pullback_conditions(flat, 10.0, flat_breakout, strict)["bullish_ok"] is False
    default = _config()
    assert default.require_bullish_confirm is False
    assert _pullback_conditions(down, 10.0, down_breakout, default)["bullish_ok"] is True
