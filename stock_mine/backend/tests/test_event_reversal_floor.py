"""入线反转的百分比下限。默认 1%。收到 3% 后，更小的收盘回落不能变成画线的点。"""
from dataclasses import replace

from app.services.platform_events import LocalTurnDetector
from app.services.strategy import StrategyConfig


def config(**changes):
    return replace(StrategyConfig(
        precision_engine="platform_events", signal_offset=0, min_history_bars=10,
        ma_period=5, ma_slope_days=2, max_line_distance_pct=0,
        max_prebreakout_extension_pct=None, prebreakout_reject_above_days=None,
    ), **changes)


def confirm(cfg, last_close):
    detector = LocalTurnDetector("resistance")
    assert detector.feed(0, 9.6, 9.5, 9.55, 0.05, cfg) is None
    assert detector.feed(1, 10.0, 9.7, 9.9, 0.05, cfg) is None
    return detector.feed(2, 9.9, 9.7, last_close, 0.05, cfg)


def test_two_percent_close_dip_draws_a_point_at_one_percent_and_not_at_three():
    loose = confirm(config(), 9.80)
    assert loose is not None and loose.price == 10.0 and loose.pivot == 1
    assert confirm(config(event_min_reversal_pct=0.03), 9.80) is None
    tight = confirm(config(event_min_reversal_pct=0.03), 9.65)
    assert tight is not None and tight.price == 10.0 and tight.pivot == 1
