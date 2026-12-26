"""回踩确认日实体至少达到前一日实体的 1.5 倍。恰好 1.5 倍算通过。前一日实体为 0 时当天实体必须严格大于 0。默认不收紧。"""
import pandas as pd
from dataclasses import replace

from app.schemas import production_strategy_config
from app.services.strategy import StrategyConfig, _pullback_conditions


def _frame(prior_open: float, prior_close: float, today_open: float, today_close: float) -> tuple[pd.DataFrame, dict]:
    line = 10.0
    rows = []
    for index in range(16):
        rows.append({
            "trade_date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=index),
            "open": line, "high": line * 1.01, "low": line * 0.99, "close": line, "volume": 1000.0,
        })
    rows[10].update(close=line * 1.012, volume=3000.0)
    rows[-2].update(open=prior_open, close=prior_close, high=max(prior_open, prior_close), low=min(prior_open, prior_close))
    rows[-1].update(open=today_open, close=today_close, high=max(today_open, today_close), low=min(today_open, today_close))
    return pd.DataFrame(rows), {"index": 10, "volume": 3000.0, "avg_volume": 1000.0}


def _config(**changes) -> StrategyConfig:
    return replace(StrategyConfig(
        max_pullback_days=10, min_pullback_days=1,
        pullback_max_normal_volume_ratio=1.0, max_post_breakout_runup_pct=0.10,
        require_body_above_prior=True,
    ), **changes)


def test_confirm_body_must_reach_one_and_a_half_times_yesterday():
    exact, exact_breakout = _frame(10.0, 10.2, 10.0, 10.3)
    short, short_breakout = _frame(10.0, 10.2, 10.0, 10.29)
    bearish, bearish_breakout = _frame(10.0, 10.2, 10.3, 10.0)
    zero_prior_up, zero_prior_up_breakout = _frame(10.0, 10.0, 10.0, 10.01)
    zero_both, zero_both_breakout = _frame(10.0, 10.0, 10.1, 10.1)
    strict = _config(require_body_at_least_1_5x_prior=True)
    assert _pullback_conditions(exact, 10.0, exact_breakout, strict)["body_1_5x_ok"] is True
    assert _pullback_conditions(short, 10.0, short_breakout, strict)["body_1_5x_ok"] is False
    assert _pullback_conditions(bearish, 10.0, bearish_breakout, strict)["body_1_5x_ok"] is True
    assert _pullback_conditions(zero_prior_up, 10.0, zero_prior_up_breakout, strict)["body_1_5x_ok"] is True
    assert _pullback_conditions(zero_both, 10.0, zero_both_breakout, strict)["body_1_5x_ok"] is False
    default = StrategyConfig()
    assert default.require_body_at_least_1_5x_prior is False
    assert default.require_body_above_prior is True
    assert production_strategy_config(strategy_mode="precision_pullback").require_body_above_prior is True
    assert production_strategy_config(strategy_mode="precision_pullback").require_body_at_least_1_5x_prior is False
    assert production_strategy_config().require_body_above_prior is False
    off = _config(require_body_at_least_1_5x_prior=False)
    assert _pullback_conditions(short, 10.0, short_breakout, off)["body_1_5x_ok"] is True
