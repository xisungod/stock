"""回踩量相对突破日：默认不超过 0.75 倍，收到 0.50 倍后更响的回踩不算确认。"""
import pandas as pd

from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(volume: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(13):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.995, "close": line, "volume": 1000.0,
        })
    rows[10].update(high=line * 1.02, close=line * 1.012, volume=2000.0)
    rows[12].update(low=line * 0.99, close=line, volume=volume)
    return pd.DataFrame(rows), {"index": 10, "volume": 2000.0, "avg_volume": 1000.0}


def _config(ratio: float) -> StrategyConfig:
    return StrategyConfig(
        pullback_vol_max_ratio=ratio,
        pullback_max_normal_volume_ratio=1.0,
        max_post_breakout_runup_pct=0.10,
        max_pullback_days=10,
        min_pullback_days=1,
    )


def test_default_allows_sixty_percent_of_breakout_volume():
    frame, breakout = _frame(1200.0)
    default = _config(0.75)
    assert default.pullback_vol_max_ratio == 0.75
    assert _pullback_conditions(frame, 10.0, breakout, default)["shrink_vs_breakout"] is True


def test_half_breakout_volume_rejects_sixty_percent_and_keeps_forty():
    loud, breakout = _frame(1200.0)
    strict = _config(0.50)
    assert _pullback_conditions(loud, 10.0, breakout, strict)["shrink_vs_breakout"] is False
    quiet, quiet_breakout = _frame(800.0)
    assert _pullback_conditions(quiet, 10.0, quiet_breakout, strict)["shrink_vs_breakout"] is True
