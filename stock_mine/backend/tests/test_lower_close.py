"""回踩确认日收盘必须严格低于前一日收盘。相等不算通过。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.schemas import production_strategy_config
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
    rows[-2].update(open=prior + 0.05, close=prior, high=prior + 0.08, low=prior - 0.08)
    rows[-1].update(open=closed + 0.15, close=closed, high=closed + 0.18, low=min(closed, line * 0.995))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_body_above_prior=True, require_bearish_confirm=True,
    ), **changes)


def test_confirm_close_must_be_below_prior_close():
    down, down_breakout = _frame(10.2, 10.0)
    flat, flat_breakout = _frame(10.0, 10.0)
    up, up_breakout = _frame(9.8, 10.0)
    strict = _config(require_lower_close=True)
    assert _pullback_conditions(down, 10.0, down_breakout, strict)["lower_close_ok"] is True
    assert _pullback_conditions(flat, 10.0, flat_breakout, strict)["lower_close_ok"] is False
    assert _pullback_conditions(up, 10.0, up_breakout, strict)["lower_close_ok"] is False
    default = StrategyConfig()
    assert default.require_lower_close is True
    assert default.require_higher_close is False
    assert default.require_body_above_prior is True
    assert default.require_bearish_confirm is True
    precision = production_strategy_config(strategy_mode="precision_pullback")
    assert precision.require_body_above_prior is True
    assert precision.require_bearish_confirm is True
    assert precision.require_lower_close is True
    assert production_strategy_config().require_bearish_confirm is False
    assert production_strategy_config().require_lower_close is False
    from app.services.strategy import build_strategy_config
    assert build_strategy_config({"strategy_mode": "precision_pullback"}).require_lower_close is False
    off = _config(require_lower_close=False)
    assert _pullback_conditions(up, 10.0, up_breakout, off)["lower_close_ok"] is True
