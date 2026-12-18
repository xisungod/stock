"""回踩确认日开盘必须高于前一日最高价。相等不算通过。默认不和前一日最高价比开盘。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_high: float, today_open: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(high=prior_high, close=min(line, prior_high))
    rows[-1].update(open=today_open, high=max(line * 1.01, today_open), low=min(line * 0.99, today_open))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_open_must_clear_yesterday_high():
    cleared, cleared_breakout = _frame(9.9, 10.1)
    equal, equal_breakout = _frame(10.0, 10.0)
    short, short_breakout = _frame(10.2, 10.1)
    strict = _config(require_open_above_prior_high=True)
    assert _pullback_conditions(cleared, 10.0, cleared_breakout, strict)["open_above_prior_high_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["open_above_prior_high_ok"] is False
    assert _pullback_conditions(short, 10.0, short_breakout, strict)["open_above_prior_high_ok"] is False
    default = StrategyConfig()
    assert default.require_open_above_prior_high is False
    assert default.require_open_above_prior_close is False
    assert default.require_close_above_prior_high is False
    assert default.require_high_above_prior_close is False
    assert _pullback_conditions(short, 10.0, short_breakout, _config())["open_above_prior_high_ok"] is True
