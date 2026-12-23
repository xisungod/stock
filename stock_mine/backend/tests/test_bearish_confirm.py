"""回踩确认日收盘必须严格低于开盘。收盘等于开盘不算通过。默认不要求。"""
import pandas as pd
from dataclasses import replace

from app.schemas import production_strategy_config
from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(opened: float, close: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(open=9.9, close=10.1, high=10.1, low=9.9)
    rows[-1].update(open=opened, close=close, high=max(opened, close) + 0.05, low=min(opened, close) - 0.05)
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_body_above_prior=True,
    ), **changes)


def test_confirm_close_must_be_below_open():
    bearish, bearish_breakout = _frame(10.4, 10.2)
    equal, equal_breakout = _frame(10.2, 10.2)
    bullish, bullish_breakout = _frame(10.1, 10.3)
    strict = _config(require_bearish_confirm=True)
    assert _pullback_conditions(bearish, 10.0, bearish_breakout, strict)["bearish_ok"] is True
    assert _pullback_conditions(equal, 10.0, equal_breakout, strict)["bearish_ok"] is False
    assert _pullback_conditions(bullish, 10.0, bullish_breakout, strict)["bearish_ok"] is False
    default = StrategyConfig()
    assert default.require_bearish_confirm is True
    assert default.require_bullish_confirm is False
    assert default.require_body_above_prior is True
    precision = production_strategy_config(strategy_mode="precision_pullback")
    assert precision.require_body_above_prior is True
    assert precision.require_bearish_confirm is True
    assert production_strategy_config().require_body_above_prior is False
    assert production_strategy_config().require_bearish_confirm is False
    # 旧批次没有这个字段时，build_strategy_config 仍关闭，避免改写已保存结果。
    from app.services.strategy import build_strategy_config
    assert build_strategy_config({"strategy_mode": "precision_pullback"}).require_bearish_confirm is False
    off = _config(require_bearish_confirm=False)
    assert _pullback_conditions(bullish, 10.0, bullish_breakout, off)["bearish_ok"] is True
