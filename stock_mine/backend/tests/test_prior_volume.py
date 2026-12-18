"""回踩确认日成交量必须高于前一日。相等不算通过。默认不和前一日成交量比。"""
import pandas as pd
from dataclasses import replace

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_volume: float, today_volume: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(volume=prior_volume)
    rows[-1].update(volume=today_volume)
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
    ), **changes)


def test_today_volume_must_exceed_yesterday():
    higher, higher_breakout = _frame(1000.0, 1100.0)
    equal, equal_breakout = _frame(1000.0, 1000.0)
    lower, lower_breakout = _frame(1000.0, 900.0)
    strict = _config(require_volume_above_prior=True)
    assert _pullback_conditions(higher, 10.0, higher_breakout, strict)["prior_volume_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["prior_volume_ok"] is False
    assert _pullback_conditions(lower, 10.0, lower_breakout, strict)["prior_volume_ok"] is False
    default = StrategyConfig()
    assert default.require_volume_above_prior is False
    assert default.pullback_vol_max_ratio == 0.75
    assert default.require_lower_shadow_covers_body is False
    assert _pullback_conditions(lower, 10.0, lower_breakout, _config())["prior_volume_ok"] is True
