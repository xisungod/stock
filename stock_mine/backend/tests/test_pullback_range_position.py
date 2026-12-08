"""确认日收盘不得落在近 20 日高低区间的上 20%。默认不设这条上限。"""
import pandas as pd

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(last_close: float, rows_n: int = 25) -> tuple[pd.DataFrame, dict]:
    rows = []
    for index in range(rows_n):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": 15.0, "high": 20.0, "low": 10.0, "close": 15.0, "volume": 1000.0,
        })
    if rows_n > 3:
        rows[rows_n - 3].update(high=20.0, close=16.0, volume=2000.0)
    rows[-1].update(high=20.0, low=10.0, close=last_close, volume=800.0)
    return pd.DataFrame(rows), {"index": max(0, rows_n - 3), "volume": 2000.0, "avg_volume": 1000.0}


def _config(**overrides) -> StrategyConfig:
    base = dict(
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        max_pullback_days=10, min_pullback_days=1,
    )
    base.update(overrides)
    return StrategyConfig(**base)


def test_default_ignores_where_the_close_sits_in_the_recent_range():
    frame, breakout = _frame(19.0)
    default = _config()
    assert default.max_close_range_position is None
    assert _pullback_conditions(frame, 10.0, breakout, default)["range_position_ok"] is True


def test_top_fifth_rejects_a_close_already_high_in_the_range():
    high, breakout = _frame(18.5)
    strict = _config(max_close_range_position=0.80)
    assert _pullback_conditions(high, 10.0, breakout, strict)["range_position_ok"] is False
    lower, lower_breakout = _frame(17.0)
    assert _pullback_conditions(lower, 10.0, lower_breakout, strict)["range_position_ok"] is True
    short, short_breakout = _frame(15.0, rows_n=10)
    assert _pullback_conditions(short, 10.0, short_breakout, strict)["range_position_ok"] is False
