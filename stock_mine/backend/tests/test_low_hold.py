"""回踩确认日最低价不得低于前一日最低价。相等算守住。默认不比最低价。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_low: float, today_low: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(low=prior_low)
    rows[-1].update(low=today_low, high=max(line * 1.01, today_low + 0.05))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_low_may_match_yesterday_but_not_undercut_it():
    held, breakout = _frame(9.8, 9.8)
    strict = _config(require_low_not_below_prior=True)
    assert _pullback_conditions(held, 10.0, breakout, strict)["higher_low_ok"] is True
    lifted, lifted_breakout = _frame(9.8, 9.9)
    assert _pullback_conditions(lifted, 10.0, lifted_breakout, strict)["higher_low_ok"] is True
    under, under_breakout = _frame(9.8, 9.7)
    assert _pullback_conditions(under, 10.0, under_breakout, strict)["higher_low_ok"] is False
    default = _config()
    assert default.require_low_not_below_prior is False
    assert default.require_higher_close is False
    assert _pullback_conditions(under, 10.0, under_breakout, default)["higher_low_ok"] is True
