"""回踩确认日最低价必须高于前一日开盘。相等不算通过。默认不和前一日开盘比最低价。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_open: float, today_low: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(open=prior_open, high=max(line * 1.01, prior_open))
    rows[-1].update(
        low=today_low,
        open=max(line, today_low),
        close=max(line, today_low),
        high=max(line * 1.01, today_low),
    )
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_low_must_clear_yesterday_open():
    cleared, cleared_breakout = _frame(10.0, 10.1)
    equal, equal_breakout = _frame(10.0, 10.0)
    under, under_breakout = _frame(10.2, 10.1)
    strict = _config(require_low_above_prior_open=True)
    assert _pullback_conditions(cleared, 10.0, cleared_breakout, strict)["low_above_prior_open_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["low_above_prior_open_ok"] is False
    assert _pullback_conditions(under, 10.0, under_breakout, strict)["low_above_prior_open_ok"] is False
    default = StrategyConfig()
    assert default.require_low_above_prior_open is False
    assert default.require_open_above_prior_open is False
    assert default.require_low_above_prior_close is False
    assert _pullback_conditions(under, 10.0, under_breakout, _config())["low_above_prior_open_ok"] is True
