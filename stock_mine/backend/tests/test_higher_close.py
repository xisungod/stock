"""回踩确认日收盘必须高于前一日收盘。默认不和前一日比。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior: float, closed: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(close=prior)
    rows[-1].update(close=closed, low=min(closed, line * 0.995), high=max(closed, line * 1.005))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_higher_close_passes_only_when_today_closes_above_yesterday():
    up, breakout = _frame(9.8, 10.0)
    strict = _config(require_higher_close=True)
    assert _pullback_conditions(up, 10.0, breakout, strict)["higher_close_ok"] is True
    down, down_breakout = _frame(10.2, 10.0)
    assert _pullback_conditions(down, 10.0, down_breakout, strict)["higher_close_ok"] is False
    flat, flat_breakout = _frame(10.0, 10.0)
    assert _pullback_conditions(flat, 10.0, flat_breakout, strict)["higher_close_ok"] is False
    default = _config()
    assert default.require_higher_close is False
    assert default.require_bullish_confirm is False
    assert _pullback_conditions(down, 10.0, down_breakout, default)["higher_close_ok"] is True
