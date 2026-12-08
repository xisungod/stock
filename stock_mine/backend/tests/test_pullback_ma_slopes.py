"""确认日 5、10、20 日均线在 5 日内都要向上。默认不要求这条斜率。"""
import pandas as pd

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(rising: bool) -> tuple[pd.DataFrame, dict]:
    rows = []
    for index in range(30):
        price = 10.0 + index * 0.3 if rising else 20.0 - index * 0.3
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": price, "high": price + 0.2, "low": price - 0.2, "close": price, "volume": 1000.0,
        })
    rows[27].update(volume=2000.0)
    return pd.DataFrame(rows), {"index": 27, "volume": 2000.0, "avg_volume": 1000.0}


def _config(**overrides) -> StrategyConfig:
    base = dict(
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        max_pullback_days=10, min_pullback_days=1,
    )
    base.update(overrides)
    return StrategyConfig(**base)


def test_default_ignores_whether_each_average_is_rising():
    frame, breakout = _frame(False)
    default = _config()
    assert default.require_ma_slopes is False
    assert _pullback_conditions(frame, 10.0, breakout, default)["ma_slopes_ok"] is True


def test_five_day_rise_keeps_a_climb_and_rejects_a_decline():
    strict = _config(require_ma_slopes=True)
    rising, rising_breakout = _frame(True)
    assert _pullback_conditions(rising, 10.0, rising_breakout, strict)["ma_slopes_ok"] is True
    falling, falling_breakout = _frame(False)
    assert _pullback_conditions(falling, 10.0, falling_breakout, strict)["ma_slopes_ok"] is False
