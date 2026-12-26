"""K 线图上的 W 底与三角形标注：识别规则、时点化（不看未来）与详情接口字段。"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from app.services.bars_cache import with_data_quality
from app.services.chart_patterns import detect_chart_patterns, find_triangles, find_w_bottoms, pattern_pivots
from app.services.detail import build_full_chart


def path_bars(knots: list[tuple[int, float]]) -> pd.DataFrame:
    """按折点线性插值的收盘价；最高/最低 ±0.5%，开盘取前收，波动小，反转阈值落在 3% 下限。"""
    xs, ys = zip(*knots)
    closes = np.interp(np.arange(xs[-1] + 1), xs, ys)
    opens = np.r_[closes[0], closes[:-1]]
    start = date(2024, 1, 1)
    return pd.DataFrame({
        "trade_date": [pd.Timestamp(start + timedelta(days=i)) for i in range(len(closes))],
        "open": opens, "high": np.maximum(opens, closes) * 1.005, "low": np.minimum(opens, closes) * 0.995,
        "close": closes, "volume": np.full(len(closes), 1000.0),
    })


W_KNOTS = [(0, 10.5), (20, 12.0), (40, 10.0), (55, 11.2), (70, 10.1), (95, 11.8), (110, 11.6)]
TRIANGLE_KNOTS = [(0, 9.0), (15, 12.0), (30, 10.0), (42, 11.6), (54, 10.4), (75, 12.5), (85, 12.3)]


def dates_of(bars: pd.DataFrame) -> list[str]:
    return bars["trade_date"].dt.strftime("%Y-%m-%d").tolist()


def test_w_bottom_is_found_with_neckline_breakout():
    bars = path_bars(W_KNOTS)
    patterns = detect_chart_patterns(bars, dates_of(bars))
    assert len(patterns["w_bottoms"]) == 1
    w = patterns["w_bottoms"][0]
    assert [p["role"] for p in w["points"]] == ["前高", "第一底", "颈线", "第二底", "突破"]
    assert w["status"] == "breakout" and w["status_label"] == "已突破颈线"
    assert w["neckline"]["price"] == round(float(bars["high"].iloc[45:65].max()), 3), "颈线画在颈线峰的真实最高价"
    first, second = w["points"][1]["price"], w["points"][3]["price"]
    assert w["stop"] == round(min(first, second) * 0.985, 3)
    breakout = w["points"][-1]
    assert breakout["price"] >= w["neckline"]["price"] and breakout["date"] == w["breakout_date"]  # 均已四舍五入到 0.001


def test_w_bottom_status_only_uses_bars_up_to_each_day():
    """截断到第二底确认日：形态已出现但尚未突破；截断到突破日：已突破。结果不随后来的行情改变。"""
    bars = path_bars(W_KNOTS)
    full = detect_chart_patterns(bars, dates_of(bars))["w_bottoms"][0]
    dates = dates_of(bars)
    cut = bars.iloc[: dates.index(full["confirmed_date"]) + 1].reset_index(drop=True)
    early = detect_chart_patterns(cut, dates_of(cut))["w_bottoms"]
    assert len(early) == 1 and early[0]["status"] == "active" and early[0]["confirmed_date"] == full["confirmed_date"]
    assert early[0]["points"][:4] == full["points"][:4]
    cut = bars.iloc[: dates.index(full["breakout_date"]) + 1].reset_index(drop=True)
    assert detect_chart_patterns(cut, dates_of(cut))["w_bottoms"][0]["status"] == "breakout"
    cut = bars.iloc[: dates.index(full["confirmed_date"])].reset_index(drop=True)
    assert detect_chart_patterns(cut, dates_of(cut))["w_bottoms"] == [], "第二底确认前不能提前画出 W 底"


def upward_triangle(bars: pd.DataFrame) -> dict:
    """起涨段本身（低点抬高、高点回落）也符合三角形定义并向下突破；它与后面的三角形重叠，图上只保留较新的那个。"""
    triangles = detect_chart_patterns(bars, dates_of(bars))["triangles"]
    assert len(triangles) == 1
    return triangles[0]


def test_converging_triangle_breaks_upward():
    bars = path_bars(TRIANGLE_KNOTS)
    t = upward_triangle(bars)
    assert t["direction"] == "up" and t["status_label"] == "向上突破"
    assert t["upper"][1]["price"] < t["upper"][0]["price"], "上沿不上升"
    assert t["lower"][1]["price"] > t["lower"][0]["price"], "下沿不下降"
    assert t["width_ratio"] <= 0.6
    end = dates_of(bars).index(t["breakout_date"])
    assert bars["close"].iloc[end] > t["upper"][1]["price"] - 1e-9


def test_triangle_draws_each_edge_from_its_first_touch():
    t = upward_triangle(path_bars(TRIANGLE_KNOTS))
    for edge, role in (("upper", "峰"), ("lower", "谷")):
        first = next(point for point in t["points"] if point["role"] == role)
        assert t[edge][0] == {"date": first["date"], "price": first["price"]}


def triangle_pivots(*touches):
    return [dict(kind=kind, idx=index, price=price, conf=index + 2)
            for kind, index, price in touches]


def test_zero_edge_slack_rejects_a_slightly_rising_upper_rail():
    rising = triangle_pivots(("P", 0, 13.0), ("V", 8, 10.0), ("P", 30, 13.05), ("V", 50, 11.6))
    close = np.full(70, 11.8)
    close[56] = 14.0
    assert find_triangles(rising, close) != []
    assert find_triangles(rising, close, edge_slack=0.0) == []


def test_triangle_rejects_a_support_anchor_from_the_prior_rally():
    pivots = triangle_pivots(("V", 0, 10.0), ("P", 40, 20.0), ("V", 45, 16.0), ("P", 50, 20.0))
    close = np.linspace(10.0, 20.0, 56)
    close[53:] = [19.0, 17.19, 17.1]
    assert find_triangles(pivots, close) == []


def test_triangle_rejects_an_early_rally_even_if_both_edges_have_enough_bars():
    bars = path_bars([(0, 12.0), (5, 10.0), (45, 20.0), (64, 16.2), (87, 19.6), (96, 17.7), (109, 19.5)])
    prefix = bars.iloc[:93]
    assert detect_chart_patterns(prefix, dates_of(prefix))["triangles"] == []


def test_triangle_ignores_a_small_close_outside_the_line():
    pivots = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    close = np.full(55, 11.5)
    close[43:45] = [10.98, 10.80]  # 第 43 根只比下沿 10.99 低 0.01，第 44 根明显跌破。
    (triangle,) = find_triangles(pivots, close)
    assert triangle["direction"] == "down" and triangle["end"] == 44


def test_triangle_keeps_its_edges_after_another_confirmed_touch():
    pivots = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9),
                             ("P", 45, 12.1))
    close = np.full(55, 11.5)
    close[48] = 12.2
    (triangle,) = find_triangles(pivots, close)
    assert triangle["detected"] == 42
    assert triangle["direction"] == "up" and triangle["end"] == 48


def test_breakout_range_skips_a_high_close_and_keeps_a_later_one():
    """确认日收盘落在近 20 日区间上 20% 时不当确认。下一天回到区间中部，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    high = np.full(100, 12.0)
    low = np.full(100, 11.0)
    close[88], high[88] = 13.8, 14.0
    close[89], high[89] = 12.2, 12.3
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, high=high, low=low, max_close_range_position=0.80)
    assert waited and waited[0]["entry"] == 89
    stalled = close.copy()
    stalled[89] = 11.5
    skipped = find_triangles(pivots, stalled, high=high, low=low, max_close_range_position=0.80)
    assert all(item.get("entry") is None for item in skipped)


def test_breakout_ma_skips_an_extended_day_and_keeps_a_later_one():
    """突破日收盘高出 20 日均线超过 10% 时不当确认。下一天回到 10% 以内，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 13.5
    close[89] = 12.5
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, max_close_above_ma_pct=0.10)
    assert waited and waited[0]["entry"] == 89
    moderate = close.copy()
    moderate[89] = 11.5
    skipped = find_triangles(pivots, moderate, max_close_above_ma_pct=0.10)
    assert all(item.get("entry") is None for item in skipped)


def test_low_inside_prior_open_waits_for_a_day_that_stays_above_it():
    """确认日最低价不高于前一日开盘时不当确认。下一天守住并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    opened[87] = 12.30
    opened[88] = 12.10
    low = np.full(100, 11.0)
    low[89] = 12.20
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, low=low, require_breakout_low_above_prior_open=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal = low.copy()
    equal[89] = 12.10
    skipped = find_triangles(
        pivots, close, open_=opened, low=equal, require_breakout_low_above_prior_open=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_high_inside_prior_open_waits_for_a_day_that_clears_it():
    """确认日最高价不高于前一日开盘时不当确认。下一天越过并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    opened[87] = 12.40
    opened[88] = 12.00
    high = np.full(100, 11.6)
    high[88] = 12.20
    high[89] = 12.30
    default = find_triangles(pivots, close, open_=opened, high=high)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, high=high, require_breakout_high_above_prior_open=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal = high.copy()
    equal[89] = 12.00
    skipped = find_triangles(
        pivots, close, open_=opened, high=equal, require_breakout_high_above_prior_open=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_open_inside_prior_low_waits_for_a_day_that_clears_it():
    """确认日开盘不高于前一日最低价时不当确认。下一天开得更高并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    low = np.full(100, 11.0)
    low[87] = 12.40
    low[88] = 12.00
    opened = np.full(100, 11.4)
    opened[88] = 12.10
    opened[89] = 12.30
    default = find_triangles(pivots, close, open_=opened, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, low=low, require_breakout_open_above_prior_low=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal = opened.copy()
    equal[89] = 12.00
    skipped = find_triangles(
        pivots, close, open_=equal, low=low, require_breakout_open_above_prior_low=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_close_not_below_prior_low_waits_for_a_day_under_yesterday_low():
    """确认日收盘不低于前一日最低价时不当确认。相等也不算。下一天收盘低于其前一日最低价并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[87] = 11.8
    close[88] = 12.20
    close[89] = 12.15
    low = close - 0.05
    low[87] = 11.70
    low[88] = 12.30
    default = find_triangles(pivots, close, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, low=low, require_breakout_close_below_prior_low=True)
    assert waited and waited[0]["entry"] == 89
    equal = low.copy()
    equal[88] = 12.15
    skipped = find_triangles(pivots, close, low=equal, require_breakout_close_below_prior_low=True)
    assert all(item.get("entry") is None for item in skipped)


def test_close_inside_prior_low_waits_for_a_day_that_clears_it():
    """确认日收盘不高于前一日最低价时不当确认。下一天收得更高并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    low = np.full(100, 11.0)
    low[87] = 12.40
    low[88] = 12.00
    default = find_triangles(pivots, close, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, low=low, require_breakout_close_above_prior_low=True)
    assert waited and waited[0]["entry"] == 89
    equal = low.copy()
    equal[88] = 12.15
    skipped = find_triangles(pivots, close, low=equal, require_breakout_close_above_prior_low=True)
    assert all(item.get("entry") is None for item in skipped)


def test_high_inside_prior_low_waits_for_a_day_that_clears_it():
    """确认日最高价不高于前一日最低价时不当确认。下一天越过并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    low = np.full(100, 11.0)
    low[87] = 12.40
    low[88] = 12.00
    high = np.full(100, 11.6)
    high[88] = 12.20
    high[89] = 12.30
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, high=high, low=low, require_breakout_high_above_prior_low=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal = high.copy()
    equal[89] = 12.00
    skipped = find_triangles(
        pivots, close, high=equal, low=low, require_breakout_high_above_prior_low=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_high_inside_prior_close_waits_for_a_day_that_clears_it():
    """确认日最高价不高于前一日收盘时不当确认。下一天越过并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = np.full(100, 11.6)
    high[88] = 11.40
    high[89] = 12.30
    default = find_triangles(pivots, close, high=high)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, high=high, require_breakout_high_above_prior_close=True)
    assert waited and waited[0]["entry"] == 89
    equal = high.copy()
    equal[89] = 12.15
    skipped = find_triangles(pivots, close, high=equal, require_breakout_high_above_prior_close=True)
    assert all(item.get("entry") is None for item in skipped)


def test_open_inside_prior_high_waits_for_a_day_that_clears_it():
    """确认日开盘不高于前一日最高价时不当确认。下一天开得更高并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = np.full(100, 11.6)
    high[87] = 12.40
    high[88] = 12.00
    opened = np.full(100, 11.4)
    opened[88] = 12.10
    opened[89] = 12.30
    default = find_triangles(pivots, close, open_=opened, high=high)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, high=high, require_breakout_open_above_prior_high=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal = opened.copy()
    equal[89] = 12.00
    skipped = find_triangles(
        pivots, close, open_=equal, high=high, require_breakout_open_above_prior_high=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_flat_open_waits_for_a_day_that_opens_higher():
    """确认日开盘不高于前一日开盘时不当确认。下一天开得更高并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    opened[87] = 12.20
    opened[88] = 12.10
    opened[89] = 12.30
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, require_breakout_open_above_prior_open=True)
    assert waited and waited[0]["entry"] == 89
    equal = opened.copy()
    equal[89] = 12.10
    skipped = find_triangles(pivots, close, open_=equal, require_breakout_open_above_prior_open=True)
    assert all(item.get("entry") is None for item in skipped)


def test_close_not_below_prior_open_waits_for_a_day_under_yesterday_open():
    """确认日收盘不低于前一日开盘时不当确认。相等也不算。下一天收盘低于其前一日开盘并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[87] = 11.6
    close[88] = 12.20
    close[89] = 12.15
    opened = close.copy()
    opened[87] = 12.00
    opened[88] = 12.30
    opened[89] = 12.25
    default = find_triangles(pivots, close, open_=opened)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, require_breakout_close_below_prior_open=True)
    assert waited and waited[0]["entry"] == 89
    equal = opened.copy()
    equal[88] = 12.15
    skipped = find_triangles(pivots, close, open_=equal, require_breakout_close_below_prior_open=True)
    assert all(item.get("entry") is None for item in skipped)


def test_close_below_prior_open_waits_for_a_day_that_clears_it():
    """确认日收盘不高于前一日开盘时不当确认。下一天越过并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    opened[87] = 12.30
    opened[88] = 12.10
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, require_breakout_close_above_prior_open=True)
    assert waited and waited[0]["entry"] == 89
    equal = opened.copy()
    equal[88] = 12.15
    skipped = find_triangles(pivots, close, open_=equal, require_breakout_close_above_prior_open=True)
    assert all(item.get("entry") is None for item in skipped)


def test_filled_gap_waits_for_a_day_whose_low_stays_above_yesterday():
    """确认日最低价不高于前一日收盘时不当确认。下一天没回补并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    low = np.full(100, 11.0)
    low[89] = 12.20
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, low=low, require_breakout_low_above_prior_close=True)
    assert waited and waited[0]["entry"] == 89
    filled = low.copy()
    filled[89] = 12.15
    skipped = find_triangles(pivots, close, low=filled, require_breakout_low_above_prior_close=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_open_waits_for_a_day_that_gaps_above_yesterday():
    """确认日开盘不高于前一日收盘时不当确认。下一天跳空并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    opened[89] = 12.20
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, require_breakout_open_above_prior_close=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = opened.copy()
    still_flat[89] = 12.15
    skipped = find_triangles(pivots, close, open_=still_flat, require_breakout_open_above_prior_close=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_open_waits_for_a_day_that_gaps_below_yesterday():
    """确认日开盘不低于前一日收盘时不当确认。相等也不算。下一天向下跳空并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    opened[88] = 11.50
    opened[89] = 12.10
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, require_breakout_open_below_prior_close=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = opened.copy()
    still_flat[89] = 12.15
    skipped = find_triangles(pivots, close, open_=still_flat, require_breakout_open_below_prior_close=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_open_waits_for_a_day_whose_open_is_below_yesterday_open():
    """确认日开盘不低于前一日开盘时不当确认。相等也不算。下一天开盘低于其前一日开盘并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    opened[87] = 11.40
    opened[88] = 11.40
    opened[89] = 11.30
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, require_breakout_open_below_prior_open=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = opened.copy()
    still_flat[89] = 11.40
    skipped = find_triangles(pivots, close, open_=still_flat, require_breakout_open_below_prior_open=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_open_waits_for_a_day_whose_open_is_below_yesterday_midpoint():
    """确认日开盘不低于前一日中点时不当确认。相等也不算。下一天开盘低于其前一日中点并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    high = np.full(100, 11.6)
    low = np.full(100, 11.0)
    opened[88] = 11.30
    high[87] = 11.60
    low[87] = 11.00
    opened[89] = 11.20
    high[88] = 11.60
    low[88] = 11.00
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, high=high, low=low, require_breakout_open_below_prior_mid=True,
    )
    assert waited and waited[0]["entry"] == 89
    still_flat = opened.copy()
    still_flat[89] = 11.30
    skipped = find_triangles(
        pivots, close, open_=still_flat, high=high, low=low, require_breakout_open_below_prior_mid=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_flat_open_waits_for_a_day_whose_open_is_below_yesterday_high():
    """确认日开盘不低于前一日最高价时不当确认。相等也不算。下一天开盘低于其前一日最高价并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    high = np.full(100, 11.6)
    opened[88] = 11.60
    high[87] = 11.60
    opened[89] = 11.40
    high[88] = 11.60
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, high=high, require_breakout_open_below_prior_high=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = opened.copy()
    still_flat[89] = 11.60
    skipped = find_triangles(pivots, close, open_=still_flat, high=high, require_breakout_open_below_prior_high=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_open_waits_for_a_day_whose_open_is_below_yesterday_low():
    """确认日开盘不低于前一日最低价时不当确认。相等也不算。下一天开盘低于其前一日最低价并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = np.full(100, 11.4)
    low = np.full(100, 11.0)
    opened[88] = 11.20
    low[87] = 11.20
    opened[89] = 11.10
    low[88] = 11.20
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, low=low, require_breakout_open_below_prior_low=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = opened.copy()
    still_flat[89] = 11.20
    skipped = find_triangles(pivots, close, open_=still_flat, low=low, require_breakout_open_below_prior_low=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_high_waits_for_a_day_whose_high_is_below_yesterday_open():
    """确认日最高价不低于前一日开盘时不当确认。相等也不算。下一天最高价低于其前一日开盘并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = close + 0.05
    opened = np.full(100, 11.4)
    high[88] = 12.20
    opened[87] = 12.20
    high[89] = 12.10
    opened[88] = 12.20
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, high=high, open_=opened, require_breakout_high_below_prior_open=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = high.copy()
    still_flat[89] = 12.20
    skipped = find_triangles(pivots, close, high=still_flat, open_=opened, require_breakout_high_below_prior_open=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_high_waits_for_a_day_whose_high_is_below_yesterday_close():
    """确认日最高价不低于前一日收盘时不当确认。相等也不算。下一天最高价低于其前一日收盘并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = close + 0.05
    high[88] = 12.20
    high[89] = 12.10
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, high=high, require_breakout_high_below_prior_close=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = high.copy()
    still_flat[89] = 12.15
    skipped = find_triangles(pivots, close, high=still_flat, require_breakout_high_below_prior_close=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_high_waits_for_a_day_whose_high_is_below_yesterday_high():
    """确认日最高价不低于前一日最高价时不当确认。相等也不算。下一天最高价低于其前一日最高价并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = close + 0.05
    high[87] = 12.20
    high[88] = 12.30
    high[89] = 12.25
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, high=high, require_breakout_high_below_prior_high=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = high.copy()
    still_flat[89] = 12.30
    skipped = find_triangles(pivots, close, high=still_flat, require_breakout_high_below_prior_high=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_high_waits_for_a_day_with_a_higher_high():
    """确认日最高价不高于前一日时不当确认。下一天创出更高高点并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = close + 0.05
    high[87] = 12.30
    high[88] = 12.20
    high[89] = 12.40
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, high=high, require_breakout_high_above_prior_high=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = high.copy()
    still_flat[89] = 12.20
    skipped = find_triangles(pivots, close, high=still_flat, require_breakout_high_above_prior_high=True)
    assert all(item.get("entry") is None for item in skipped)


def test_close_inside_yesterday_waits_for_a_day_above_the_prior_high():
    """确认日收盘不高于前一日最高价时不当确认。下一天越过并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = close + 0.05
    high[87] = 12.20
    high[88] = 12.10
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, high=high, require_breakout_close_above_prior_high=True)
    assert waited and waited[0]["entry"] == 89
    still_inside = high.copy()
    still_inside[88] = 12.30
    skipped = find_triangles(pivots, close, high=still_inside, require_breakout_close_above_prior_high=True)
    assert all(item.get("entry") is None for item in skipped)


def test_heavier_volume_waits_for_a_day_that_trades_less_than_yesterday():
    """确认日成交量不低于前一日时不当确认。下一天缩量并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    volume = np.full(100, 1000.0)
    volume[88] = 1200.0
    volume[89] = 800.0
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, volume=volume, require_breakout_volume_below_prior=True)
    assert waited and waited[0]["entry"] == 89
    still_heavy = volume.copy()
    still_heavy[89] = 1200.0
    skipped = find_triangles(pivots, close, volume=still_heavy, require_breakout_volume_below_prior=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_volume_waits_for_a_day_that_trades_more_than_yesterday():
    """确认日成交量不高于前一日时不当确认。下一天放量并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    volume = np.full(100, 1000.0)
    volume[88] = 1000.0
    volume[89] = 1200.0
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, volume=volume, require_breakout_volume_above_prior=True)
    assert waited and waited[0]["entry"] == 89
    still_flat = volume.copy()
    still_flat[89] = 1000.0
    skipped = find_triangles(pivots, close, volume=still_flat, require_breakout_volume_above_prior=True)
    assert all(item.get("entry") is None for item in skipped)


def test_short_lower_shadow_waits_for_a_day_whose_shadow_covers_the_body():
    """确认日下影线短于实体时不当确认。下一天下影线够长并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = close.copy()
    low = close - 0.02
    opened[88] = 12.10
    low[88] = 12.08
    opened[89] = 12.10
    low[89] = 12.00
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, low=low, require_breakout_lower_shadow_covers_body=True,
    )
    assert waited and waited[0]["entry"] == 89
    still_short = low.copy()
    still_short[89] = 12.08
    skipped = find_triangles(
        pivots, close, open_=opened, low=still_short, require_breakout_lower_shadow_covers_body=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_long_upper_shadow_waits_for_a_day_whose_shadow_fits():
    """确认日上影线长于实体时不当确认。下一天上影线不长于实体并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = close.copy()
    high = close + 0.02
    opened[88] = 12.10
    high[88] = 12.40
    opened[89] = 12.05
    high[89] = 12.20
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, high=high, require_breakout_upper_shadow_within_body=True,
    )
    assert waited and waited[0]["entry"] == 89
    still_long = high.copy()
    still_long[89] = 12.50
    skipped = find_triangles(
        pivots, close, open_=opened, high=still_long, require_breakout_upper_shadow_within_body=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_lower_half_close_waits_for_a_day_in_the_upper_half():
    """确认日收在当天振幅下半部时不当确认。下一天收在上半部并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = close + 0.05
    low = close - 0.05
    high[88] = 12.60
    low[88] = 11.80
    high[89] = 12.30
    low[89] = 11.90
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, high=high, low=low, require_breakout_close_upper_half=True)
    assert waited and waited[0]["entry"] == 89
    still_low = high.copy()
    still_low[89] = 12.80
    skipped = find_triangles(pivots, close, high=still_low, low=low, require_breakout_close_upper_half=True)
    assert all(item.get("entry") is None for item in skipped)


def test_body_below_1_5x_prior_waits_for_a_day_that_reaches_1_5x():
    """确认日实体不到前一日 1.5 倍时不当确认。恰好 1.5 倍算通过。下一天达到 1.5 倍并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[87] = 11.5
    close[88] = 12.5
    close[89] = 12.5
    opened = close.copy()
    opened[87] = 11.0
    opened[88] = 12.0
    opened[89] = 11.75
    default = find_triangles(pivots, close, open_=opened)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, require_breakout_body_at_least_1_5x_prior=True,
    )
    assert waited and waited[0]["entry"] == 89
    short = opened.copy()
    short[89] = 12.0
    skipped = find_triangles(
        pivots, close, open_=short, require_breakout_body_at_least_1_5x_prior=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_close_below_high_waits_for_a_day_that_closes_at_the_high():
    """确认日收盘低于最高价时不当确认。下一天收盘等于最高价并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = close + 0.05
    high[88] = 12.30
    high[89] = 12.15
    default = find_triangles(pivots, close, high=high)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, high=high, require_breakout_close_equals_high=True)
    assert waited and waited[0]["entry"] == 89
    still_below = high.copy()
    still_below[89] = 12.25
    skipped = find_triangles(pivots, close, high=still_below, require_breakout_close_equals_high=True)
    assert all(item.get("entry") is None for item in skipped)


def test_short_upper_shadow_waits_for_a_day_whose_upper_shadow_exceeds_the_lower():
    """确认日上影线不大于下影线时不当确认。相等也不算。下一天上影线更长并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = close.copy()
    high = close + 0.05
    low = close - 0.05
    opened[88] = 12.10
    high[88] = 12.20
    low[88] = 11.90
    opened[89] = 12.10
    high[89] = 12.40
    low[89] = 12.05
    default = find_triangles(pivots, close, open_=opened, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, high=high, low=low, require_breakout_upper_shadow_above_lower=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal_high = high.copy()
    equal_low = low.copy()
    equal_high[89] = 12.25
    equal_low[89] = 12.00
    skipped = find_triangles(
        pivots, close, open_=opened, high=equal_high, low=equal_low, require_breakout_upper_shadow_above_lower=True,
    )
    assert all(item.get("entry") is None for item in skipped)
    short_high = high.copy()
    short_low = low.copy()
    short_high[89] = 12.20
    short_low[89] = 11.90
    still_short = find_triangles(
        pivots, close, open_=opened, high=short_high, low=short_low, require_breakout_upper_shadow_above_lower=True,
    )
    assert all(item.get("entry") is None for item in still_short)


def test_short_lower_shadow_waits_for_a_day_whose_lower_shadow_exceeds_the_upper():
    """确认日下影线不大于上影线时不当确认。相等也不算。下一天上影线更短并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = close.copy()
    high = close + 0.05
    low = close - 0.05
    opened[88] = 12.10
    high[88] = 12.40
    low[88] = 12.05
    opened[89] = 12.10
    high[89] = 12.20
    low[89] = 11.90
    default = find_triangles(pivots, close, open_=opened, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, high=high, low=low, require_breakout_lower_shadow_above_upper=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal_high = high.copy()
    equal_low = low.copy()
    equal_high[89] = 12.25
    equal_low[89] = 12.00
    skipped = find_triangles(
        pivots, close, open_=opened, high=equal_high, low=equal_low, require_breakout_lower_shadow_above_upper=True,
    )
    assert all(item.get("entry") is None for item in skipped)
    short_high = high.copy()
    short_low = low.copy()
    short_high[89] = 12.35
    short_low[89] = 12.05
    still_short = find_triangles(
        pivots, close, open_=opened, high=short_high, low=short_low, require_breakout_lower_shadow_above_upper=True,
    )
    assert all(item.get("entry") is None for item in still_short)


def test_short_body_waits_for_a_day_whose_body_reaches_half_the_range():
    """确认日实体不到当天振幅一半时不当确认。恰好一半算通过。振幅为 0 不通过。下一天达到一半并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = close.copy()
    high = close + 0.05
    low = close - 0.05
    opened[88] = 12.10
    high[88] = 12.40
    low[88] = 11.90
    opened[89] = 12.00
    high[89] = 12.15
    low[89] = 11.85
    default = find_triangles(pivots, close, open_=opened, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, high=high, low=low, require_breakout_body_at_least_half_range=True,
    )
    assert waited and waited[0]["entry"] == 89
    short_open = opened.copy()
    short_open[89] = 12.10
    skipped = find_triangles(
        pivots, close, open_=short_open, high=high, low=low, require_breakout_body_at_least_half_range=True,
    )
    assert all(item.get("entry") is None for item in skipped)
    flat_open = opened.copy()
    flat_high = high.copy()
    flat_low = low.copy()
    flat_open[89] = 12.15
    flat_high[89] = 12.15
    flat_low[89] = 12.15
    flat = find_triangles(
        pivots, close, open_=flat_open, high=flat_high, low=flat_low, require_breakout_body_at_least_half_range=True,
    )
    assert all(item.get("entry") is None for item in flat)


def test_close_not_below_prior_mid_waits_for_a_day_under_that_midpoint():
    """确认日收盘不低于前一日高低点中点时不当确认。相等也不算。下一天收盘低于其前一日中点并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.20
    close[89] = 12.15
    high = np.full(100, 11.8)
    low = np.full(100, 11.2)
    high[87], low[87] = 12.10, 11.90
    high[88], low[88] = 12.40, 12.20
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, high=high, low=low, require_breakout_close_below_prior_mid=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal_high = high.copy()
    equal_low = low.copy()
    equal_high[88], equal_low[88] = 12.20, 12.10
    skipped = find_triangles(
        pivots, close, high=equal_high, low=equal_low, require_breakout_close_below_prior_mid=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_close_below_prior_mid_waits_for_a_day_above_that_midpoint():
    """确认日收盘不高于前一日高低点中点时不当确认。相等也不算。下一天收盘高于其前一日中点并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = np.full(100, 11.8)
    low = np.full(100, 11.2)
    high[87], low[87] = 12.6, 11.8
    high[88], low[88] = 12.20, 11.90
    high[89], low[89] = 12.30, 12.00
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, high=high, low=low, require_breakout_close_above_prior_mid=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal_high = high.copy()
    equal_low = low.copy()
    equal_high[88], equal_low[88] = 12.30, 12.00
    skipped = find_triangles(
        pivots, close, high=equal_high, low=equal_low, require_breakout_close_above_prior_mid=True,
    )
    assert all(item.get("entry") is None for item in skipped)
    below_high = high.copy()
    below_low = low.copy()
    below_high[88], below_low[88] = 12.40, 12.10
    still_below = find_triangles(
        pivots, close, high=below_high, low=below_low, require_breakout_close_above_prior_mid=True,
    )
    assert all(item.get("entry") is None for item in still_below)


def test_larger_body_waits_for_a_day_whose_body_is_below_yesterday():
    """确认日实体不小于前一日时不当确认。相等也不算。阴线按绝对值计算。下一天实体更小并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[87] = 11.6
    close[88] = 12.15
    close[89] = 12.15
    opened = close.copy()
    opened[87] = 11.2
    opened[88] = 11.70
    opened[89] = 12.30
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, require_breakout_body_below_prior=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal = opened.copy()
    equal[89] = 12.15 - abs(close[88] - opened[88])
    skipped = find_triangles(
        pivots, close, open_=equal, require_breakout_body_below_prior=True,
    )
    assert all(item.get("entry") is None for item in skipped)
    larger = opened.copy()
    larger[89] = 11.60
    still_large = find_triangles(
        pivots, close, open_=larger, require_breakout_body_below_prior=True,
    )
    assert all(item.get("entry") is None for item in still_large)


def test_smaller_body_waits_for_a_day_whose_body_exceeds_yesterday():
    """确认日实体不大于前一日时不当确认。相等也不算。阴线按绝对值计算。下一天实体更大并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[87] = 11.6
    close[88] = 12.15
    close[89] = 12.15
    opened = close.copy()
    opened[87] = 11.4
    opened[88] = 12.10
    opened[89] = 12.40
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, open_=opened, require_breakout_body_above_prior=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal = opened.copy()
    equal[89] = 12.15 - abs(close[88] - opened[88])
    skipped = find_triangles(
        pivots, close, open_=equal, require_breakout_body_above_prior=True,
    )
    assert all(item.get("entry") is None for item in skipped)
    smaller = opened.copy()
    smaller[89] = 12.14
    still_small = find_triangles(
        pivots, close, open_=smaller, require_breakout_body_above_prior=True,
    )
    assert all(item.get("entry") is None for item in still_small)


def test_rising_bar_waits_for_a_day_that_lowers_high_and_low():
    """确认日没有同时降低最高价和最低价时不当确认。任一相等也不算。下一天同时降低并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = np.full(100, 11.8)
    low = np.full(100, 11.2)
    high[87], low[87] = 12.6, 11.8
    high[88], low[88] = 12.5, 11.9
    high[89], low[89] = 12.3, 11.7
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, high=high, low=low, require_breakout_lower_high_and_lower_low=True,
    )
    assert waited and waited[0]["entry"] == 89
    high_equal = high.copy()
    high_equal[89] = 12.5
    skipped_high = find_triangles(
        pivots, close, high=high_equal, low=low, require_breakout_lower_high_and_lower_low=True,
    )
    assert all(item.get("entry") is None for item in skipped_high)
    low_equal = low.copy()
    low_equal[89] = 11.9
    skipped_low = find_triangles(
        pivots, close, high=high, low=low_equal, require_breakout_lower_high_and_lower_low=True,
    )
    assert all(item.get("entry") is None for item in skipped_low)


def test_flat_bar_waits_for_a_day_that_lifts_high_and_low():
    """确认日没有同时抬高最高价和最低价时不当确认。任一相等也不算。下一天同时抬高并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = np.full(100, 11.8)
    low = np.full(100, 11.2)
    high[87], low[87] = 12.2, 11.8
    high[88], low[88] = 12.4, 11.6
    high[89], low[89] = 12.6, 11.8
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, high=high, low=low, require_breakout_higher_high_and_higher_low=True,
    )
    assert waited and waited[0]["entry"] == 89
    high_equal = high.copy()
    high_equal[89] = 12.4
    skipped_high = find_triangles(
        pivots, close, high=high_equal, low=low, require_breakout_higher_high_and_higher_low=True,
    )
    assert all(item.get("entry") is None for item in skipped_high)
    low_equal = low.copy()
    low_equal[89] = 11.6
    skipped_low = find_triangles(
        pivots, close, high=high, low=low_equal, require_breakout_higher_high_and_higher_low=True,
    )
    assert all(item.get("entry") is None for item in skipped_low)


def test_inside_bar_waits_for_an_outside_day():
    """确认日不是前一日外包线时不当确认。最高价或最低价任一相等也不算。下一天包住前一日并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = np.full(100, 11.8)
    low = np.full(100, 11.2)
    high[87], low[87] = 12.4, 11.6
    high[88], low[88] = 12.3, 11.7
    high[89], low[89] = 12.5, 11.5
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, high=high, low=low, require_breakout_outside_bar=True,
    )
    assert waited and waited[0]["entry"] == 89
    high_equal = high.copy()
    high_equal[89] = 12.3
    skipped_high = find_triangles(
        pivots, close, high=high_equal, low=low, require_breakout_outside_bar=True,
    )
    assert all(item.get("entry") is None for item in skipped_high)
    low_equal = low.copy()
    low_equal[89] = 11.7
    skipped_low = find_triangles(
        pivots, close, high=high, low=low_equal, require_breakout_outside_bar=True,
    )
    assert all(item.get("entry") is None for item in skipped_low)


def test_outside_bar_waits_for_an_inside_day():
    """确认日不是前一日内包线时不当确认。最高价或最低价任一相等也不算。下一天包进前一日并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = np.full(100, 11.8)
    low = np.full(100, 11.2)
    high[87], low[87] = 12.5, 11.5
    high[88], low[88] = 12.6, 11.4
    high[89], low[89] = 12.4, 11.6
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, high=high, low=low, require_breakout_inside_bar=True,
    )
    assert waited and waited[0]["entry"] == 89
    high_equal = high.copy()
    high_equal[89] = 12.6
    skipped_high = find_triangles(
        pivots, close, high=high_equal, low=low, require_breakout_inside_bar=True,
    )
    assert all(item.get("entry") is None for item in skipped_high)
    low_equal = low.copy()
    low_equal[89] = 11.4
    skipped_low = find_triangles(
        pivots, close, high=high, low=low_equal, require_breakout_inside_bar=True,
    )
    assert all(item.get("entry") is None for item in skipped_low)


def test_narrow_range_waits_for_a_day_wider_than_yesterday():
    """确认日振幅不大于前一日时不当确认。相等也不算。下一天放大并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = np.full(100, 11.8)
    low = np.full(100, 11.2)
    high[87], low[87] = 12.4, 11.6
    high[88], low[88] = 12.4, 11.6
    high[89], low[89] = 12.7, 11.3
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, high=high, low=low, require_breakout_range_above_prior=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal_high = high.copy()
    equal_low = low.copy()
    equal_high[89], equal_low[89] = 12.4, 11.6
    skipped = find_triangles(
        pivots, close, high=equal_high, low=equal_low, require_breakout_range_above_prior=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_wide_range_waits_for_a_day_narrower_than_yesterday():
    """确认日振幅不小于前一日时不当确认。相等也不算。下一天收窄并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    high = np.full(100, 11.8)
    low = np.full(100, 11.2)
    high[87], low[87] = 12.5, 11.5
    high[88], low[88] = 12.5, 11.5
    high[89], low[89] = 12.25, 11.75
    default = find_triangles(pivots, close, high=high, low=low)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(
        pivots, close, high=high, low=low, require_breakout_range_below_prior=True,
    )
    assert waited and waited[0]["entry"] == 89
    equal_high = high.copy()
    equal_low = low.copy()
    equal_high[89], equal_low[89] = 12.5, 11.5
    skipped = find_triangles(
        pivots, close, high=equal_high, low=equal_low, require_breakout_range_below_prior=True,
    )
    assert all(item.get("entry") is None for item in skipped)


def test_flat_low_waits_for_a_day_that_lifts_the_prior_low():
    """确认日最低价不高于前一日时不当确认。相等也不算。下一天抬高并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    low = np.full(100, 11.4)
    low[87] = 12.0
    low[88] = 12.0
    low[89] = 12.1
    default = find_triangles(pivots, close, low=low)
    assert default and default[0]["entry"] == 88
    held = find_triangles(pivots, close, low=low, require_breakout_low_hold=True)
    assert held and held[0]["entry"] == 88
    waited = find_triangles(pivots, close, low=low, require_breakout_low_above_prior_low=True)
    assert waited and waited[0]["entry"] == 89
    equal = low.copy()
    equal[89] = 12.0
    skipped = find_triangles(pivots, close, low=equal, require_breakout_low_above_prior_low=True)
    assert all(item.get("entry") is None for item in skipped)


def test_undercut_low_waits_for_a_day_that_holds_the_prior_low():
    """确认日最低价跌破前一日时不当确认。下一天守住并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    low = np.full(100, 11.4)
    low[87] = 12.0
    low[88] = 11.9
    low[89] = 12.0
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, low=low, require_breakout_low_hold=True)
    assert waited and waited[0]["entry"] == 89
    under = low.copy()
    under[89] = 11.8
    skipped = find_triangles(pivots, close, low=under, require_breakout_low_hold=True)
    assert all(item.get("entry") is None for item in skipped)


def test_higher_close_waits_for_a_day_that_closes_below_yesterday():
    """确认日收盘不低于前一日时不当确认。相等也不算。下一天收低并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[87] = 12.10
    close[88] = 12.20
    close[89] = 12.15
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, require_lower_breakout_close=True)
    assert waited and waited[0]["entry"] == 89
    equal = close.copy()
    equal[89] = 12.20
    skipped = find_triangles(pivots, equal, require_lower_breakout_close=True)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_close_waits_for_a_day_that_closes_above_yesterday():
    """确认日收盘不高于前一日时不当确认。下一天收高并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[87] = 12.11
    close[88] = 12.11
    close[89] = 12.15
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, require_higher_breakout_close=True)
    assert waited and waited[0]["entry"] == 89
    stalled = close.copy()
    stalled[89] = 12.11
    skipped = find_triangles(pivots, stalled, require_higher_breakout_close=True)
    assert all(item.get("entry") is None for item in skipped)


def test_anchors_two_bars_apart_do_not_form_when_the_gap_is_three():
    """相邻锚点只隔 2 根时，这组四点不成立。隔开 3 根的仍成立。"""
    close = np.full(120, 11.5)
    close[100] = 13.5
    tight = triangle_pivots(("P", 40, 13.0), ("V", 42, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    assert find_triangles(tight, close)
    assert find_triangles(tight, close, min_anchor_gap_bars=3) == []
    wide = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    assert find_triangles(wide, close, min_anchor_gap_bars=3)


def test_bullish_close_waits_for_a_day_that_closes_below_the_open():
    """确认日收盘不低于开盘时不当确认。相等也不算。下一天收阴并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.15
    close[89] = 12.15
    opened = close.copy()
    opened[88] = 12.00
    opened[89] = 12.40
    default = find_triangles(pivots, close, open_=opened)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, require_bearish_breakout=True)
    assert waited and waited[0]["entry"] == 89
    equal = opened.copy()
    equal[89] = 12.15
    skipped = find_triangles(pivots, close, open_=equal, require_bearish_breakout=True)
    assert all(item.get("entry") is None for item in skipped)


def test_bearish_breakout_waits_for_a_day_that_closes_above_the_open():
    """确认日收盘不高于开盘时不当确认。下一天收阳并且仍在上沿之上，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 13.5
    close[89] = 12.5
    opened = close.copy()
    opened[88] = 13.8
    opened[89] = 12.0
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, open_=opened, require_bullish_breakout=True)
    assert waited and waited[0]["entry"] == 89
    both = opened.copy()
    both[89] = 12.8
    skipped = find_triangles(pivots, close, open_=both, require_bullish_breakout=True)
    assert all(item.get("entry") is None for item in skipped)


def test_mild_clearance_waits_for_a_close_one_percent_above_the_rail():
    """收盘只高出上沿 0.5%～1% 时不当确认。下一天超过 1%，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.13
    close[89] = 12.20
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, min_up_break_pct=0.01)
    assert waited and waited[0]["entry"] == 89
    mild = close.copy()
    mild[89] = 12.13
    skipped = find_triangles(pivots, mild, min_up_break_pct=0.01)
    assert all(item.get("entry") is None for item in skipped)


def test_flat_averages_wait_for_a_day_when_all_three_are_rising():
    """确认日有一条均线没有抬高时不当确认。下一天三条都抬高，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.linspace(14.0, 11.0, 100)
    close[88] = 13.2
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    skipped = find_triangles(pivots, close, require_breakout_ma_slopes=True)
    assert all(item.get("entry") is None for item in skipped)
    lifted = close.copy()
    lifted[89:] = np.linspace(13.3, 14.2, 11)
    waited = find_triangles(pivots, lifted, require_breakout_ma_slopes=True)
    assert waited and waited[0]["entry"] == 89


def test_unstuck_averages_wait_for_a_day_with_the_short_average_on_top():
    """确认日均线没有短的在上时不当确认。下一天排好了，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.linspace(14.0, 11.0, 100)
    close[88] = 13.2
    default = find_triangles(pivots, close)
    assert default and default[0]["entry"] == 88
    waited_close = close.copy()
    waited_close[89] = 13.4
    waited = find_triangles(pivots, waited_close, require_breakout_ma_stack=True)
    assert waited and waited[0]["entry"] == 89
    skipped = find_triangles(pivots, close, require_breakout_ma_stack=True)
    assert all(item.get("entry") is None for item in skipped)


def test_breakout_quieter_than_the_formation_waits_for_a_louder_day():
    """确认日量低于形成期均量的 1.2 倍时不当确认。下一天够量，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 13.5
    close[89] = 12.5
    volume = np.full(100, 1000.0)
    volume[88] = 1100.0
    volume[89] = 1300.0
    default = find_triangles(pivots, close, volume=volume)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, volume=volume, min_breakout_formation_volume_ratio=1.2)
    assert waited and waited[0]["entry"] == 89
    quiet = volume.copy()
    quiet[89] = 1100.0
    skipped = find_triangles(pivots, close, volume=quiet, min_breakout_formation_volume_ratio=1.2)
    assert all(item.get("entry") is None for item in skipped)


def test_quiet_breakout_waits_for_a_day_at_least_as_loud_as_the_average():
    """确认日量低于前 10 日均量时不当确认。下一天不低于均量，确认日改到这一天。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 13.5
    close[89] = 12.5
    volume = np.full(100, 1000.0)
    volume[88] = 400.0
    volume[89] = 1500.0
    default = find_triangles(pivots, close, volume=volume)
    assert default and default[0]["entry"] == 88
    waited = find_triangles(pivots, close, volume=volume, min_breakout_volume_ratio=1.0)
    assert waited and waited[0]["entry"] == 89
    quiet = volume.copy()
    quiet[89] = 400.0
    skipped = find_triangles(pivots, close, volume=quiet, min_breakout_volume_ratio=1.0)
    assert all(item.get("entry") is None for item in skipped)


def test_second_half_volume_rejects_a_louder_finish():
    """形成期后半段比前半段更响时，这组边界不成立。后半段更安静的仍成立。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.6
    loud = np.full(100, 1000.0)
    loud[66:83] = 1600.0
    quiet = np.full(100, 1000.0)
    quiet[66:83] = 600.0
    assert find_triangles(pivots, close, volume=loud) != []
    assert find_triangles(pivots, close, volume=loud, max_formation_half_volume_ratio=1.0) == []
    kept = find_triangles(pivots, close, volume=quiet, max_formation_half_volume_ratio=1.0)
    assert kept and kept[0]["direction"] == "up"


def test_formation_volume_rejects_a_louder_consolidation():
    """形成期均量高于前一段等长均量时，这组边界不成立。更安静的形成期仍成立。"""
    pivots = triangle_pivots(("P", 40, 13.0), ("V", 50, 10.0), ("P", 60, 12.6), ("V", 80, 10.9))
    close = np.full(100, 11.5)
    close[88] = 12.6
    loud = np.full(100, 1000.0)
    loud[50:83] = 1600.0
    quiet = np.full(100, 1000.0)
    quiet[50:83] = 700.0
    assert find_triangles(pivots, close, volume=loud) != []
    assert find_triangles(pivots, close, volume=loud, max_formation_volume_ratio=1.0) == []
    kept = find_triangles(pivots, close, volume=quiet, max_formation_volume_ratio=1.0)
    assert kept and kept[0]["direction"] == "up"
    early = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    early_close = np.full(55, 11.5)
    early_close[48] = 12.6
    assert find_triangles(early, early_close) != []
    assert find_triangles(early, early_close, volume=np.full(55, 1000.0), max_formation_volume_ratio=1.0) == []


def test_height_band_rejects_a_flat_channel_and_keeps_a_normal_one():
    """确认时上下沿只有约 2% 太扁。大约 10% 的高度留在 4%～15% 里。"""
    flat_close = np.full(60, 11.5)
    flat_close[48] = 12.8
    flat = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.4), ("V", 40, 11.4))
    assert find_triangles(flat, flat_close) != []
    assert find_triangles(flat, flat_close, min_height_pct=0.04, max_height_pct=0.15) == []
    normal_close = np.full(55, 11.5)
    normal_close[48] = 12.6
    normal = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    assert find_triangles(normal, normal_close, min_height_pct=0.04, max_height_pct=0.15) != []


def test_descending_flat_keeps_a_level_base_and_rejects_a_rising_one():
    """下沿抬高约 9% 时默认仍认定；下降三角要求下沿涨幅不超过 3%，且上沿下降。"""
    close = np.full(55, 11.5)
    close[48] = 12.6
    rising_base = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    assert find_triangles(rising_base, close) != []
    assert find_triangles(rising_base, close, descending_flat_pct=0.03) == []
    level_base = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.4), ("V", 40, 10.2))
    level_close = np.full(55, 11.0)
    level_close[48] = 13.0
    assert find_triangles(level_base, level_close, descending_flat_pct=0.03) != []


def test_ascending_flat_keeps_a_nearly_level_top_and_rejects_a_falling_one():
    """上沿跌约 3.1% 时默认仍认定；3% 走平上限不认。上沿跌约 2.3% 且下沿抬高才留下。"""
    close = np.full(55, 11.5)
    close[48] = 12.6
    falling = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    assert find_triangles(falling, close) != []
    assert find_triangles(falling, close, ascending_flat_pct=0.03) == []
    flat = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.7), ("V", 40, 10.9))
    assert find_triangles(flat, close, ascending_flat_pct=0.03) != []


def test_ten_bars_to_apex_rejects_a_triangle_about_to_close():
    """确认日离顶点只剩一两根时，默认仍可突破。要求至少还剩 10 根时，这组边界不成立。"""
    tight = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 11.9))
    tight_close = np.full(50, 12.05)
    tight_close[43] = 12.4
    assert find_triangles(tight, tight_close) != []
    assert find_triangles(tight, tight_close, min_bars_to_apex=10) == []
    roomy = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    roomy_close = np.full(55, 11.5)
    roomy_close[48] = 12.2
    assert find_triangles(roomy, roomy_close, min_bars_to_apex=10) != []


def test_symmetric_balance_rejects_a_nearly_flat_lower_rail():
    """下沿几乎走平时，默认仍认定。较陡一边不得超过较缓一边的 2 倍时，这组边界不成立。"""
    tilted = triangle_pivots(("P", 0, 16.0), ("V", 10, 10.0), ("P", 30, 13.5), ("V", 55, 10.8))
    close = np.full(70, 11.0)
    close[59] = 11.6
    assert find_triangles(tilted, close) != []
    assert find_triangles(tilted, close, max_slope_balance=2.0) == []
    balanced = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    balanced_close = np.full(55, 11.5)
    balanced_close[48] = 12.2
    assert find_triangles(balanced, balanced_close, max_slope_balance=2.0) != []


def test_span_window_rejects_a_consolidation_longer_than_sixty_bars():
    """四个锚点跨度 80 根时，默认仍认定；收到 20～60 根后这组边界不成立。"""
    pivots = triangle_pivots(("P", 0, 13.0), ("V", 20, 10.0), ("P", 50, 12.5), ("V", 80, 11.2))
    close = np.full(100, 11.5)
    close[85] = 12.5
    assert find_triangles(pivots, close) != []
    assert find_triangles(pivots, close, min_span_bars=20, max_span_bars=60) == []
    short = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    short_close = np.full(55, 11.5)
    short_close[48] = 12.2
    assert find_triangles(short, short_close, min_span_bars=20, max_span_bars=60) != []


def test_rail_deviation_rejects_a_high_above_the_upper_rail():
    """收盘留在轨道内时，默认仍认定。最高价高出上沿超过 0.5% 时，这组边界不成立。"""
    pivots = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    close = np.full(55, 11.5)
    close[48] = 12.2
    high = close * 1.002
    low = close * 0.998
    high[30] = 12.4 * 1.02  # 第 30 根上沿是 12.4，最高价高出 2%。
    assert find_triangles(pivots, close, high=high, low=low) != []
    assert find_triangles(pivots, close, high=high, low=low, max_rail_deviation_pct=0.005) == []
    high[30] = 12.4 * 1.003
    assert find_triangles(pivots, close, high=high, low=low, max_rail_deviation_pct=0.005) != []


def test_triangle_rejects_a_close_outside_the_channel_during_formation():
    pivots = triangle_pivots(("P", 0, 13.0), ("V", 10, 10.0), ("P", 20, 12.6), ("V", 40, 10.9))
    close = np.full(55, 11.5)
    close[34] = 10.6
    assert find_triangles(pivots, close) == []


def test_triangle_is_not_drawn_before_its_fourth_pivot_is_confirmed():
    bars = path_bars(TRIANGLE_KNOTS)
    t = upward_triangle(bars)
    dates = dates_of(bars)
    cut = bars.iloc[: dates.index(t["detected_date"])].reset_index(drop=True)
    before = detect_chart_patterns(cut, dates_of(cut))["triangles"]
    assert all(item["detected_date"] < t["detected_date"] for item in before), "第四个峰谷点确认前不能画出这个三角形"
    cut = bars.iloc[: dates.index(t["detected_date"]) + 1].reset_index(drop=True)
    early = [item for item in detect_chart_patterns(cut, dates_of(cut))["triangles"]
             if item["detected_date"] == t["detected_date"]]
    assert len(early) == 1 and early[0]["status"] == "active" and early[0]["direction"] is None
    assert early[0]["upper"][0] == t["upper"][0] and early[0]["lower"][0] == t["lower"][0]


def test_detectors_match_the_backtest_entry_points():
    """回测脚本只把 W 底 A/B 与三角形向上突破转成入场；这里锁定这些入场日。"""
    bars = path_bars(W_KNOTS)
    piv = pattern_pivots(bars)
    close = bars["close"].to_numpy(dtype=float)
    (w,) = find_w_bottoms(piv, close)
    assert w["a_signal"] == w["confirm"] and close[w["a_signal"]] < w["neck"]
    assert close[w["b_signal"]] > w["neck"] >= close[w["b_signal"] - 1]
    tri_bars = path_bars(TRIANGLE_KNOTS)
    found = find_triangles(pattern_pivots(tri_bars), tri_bars["close"].to_numpy(dtype=float))
    assert [item["direction"] for item in found] == ["down", "up"]
    assert found[0]["entry"] is None, "向下突破不产生买入"
    assert found[1]["entry"] == found[1]["end"] and found[1]["entry"] > found[1]["detected"]


def test_full_chart_ships_patterns_and_skips_unsettled_bars():
    bars = path_bars(W_KNOTS)
    chart = build_full_chart(bars)
    assert chart["chart_patterns"]["version"] == "chart-patterns-v2"
    assert chart["chart_patterns"]["w_bottoms"] and "仅作结构参考" in chart["chart_patterns"]["note"]
    settled = bars.copy()
    settled.attrs["data_quality"] = {"expected_bar_date": dates_of(bars)[-3]}
    chart = build_full_chart(settled)
    assert chart["chart_patterns"]["as_of"] == dates_of(bars)[-3], "盘中未收盘的K线不参与形态识别"
    assert chart["range"]["count"] == len(bars), "K线图本身仍显示全部K线"


def test_after_close_patterns_wait_for_an_after_close_quote():
    bars = path_bars(TRIANGLE_KNOTS)
    triangle = upward_triangle(bars)
    dates = dates_of(bars)
    index = dates.index(triangle["breakout_date"])
    prefix = bars.iloc[:index + 1]
    check = f"{dates[index]}T14:00:00+08:00"
    clock = datetime.fromisoformat(f"{dates[index]}T16:30:00+08:00")
    for stale in (with_data_quality(prefix, check, verify=True, now=clock),
                  with_data_quality(prefix, check, "最新行情获取失败")):
        chart = build_full_chart(stale)
        assert chart["chart_patterns"]["as_of"] == dates[index - 1]
        assert chart["chart_patterns"]["triangles"][-1]["status"] == "active"
        assert chart["range"]["count"] == len(prefix)

    fresh = with_data_quality(prefix, clock.isoformat(), verify=True, now=clock)
    assert build_full_chart(fresh)["chart_patterns"]["triangles"][-1]["status"] == "up"


def test_short_history_has_no_patterns():
    bars = path_bars([(0, 10.0), (20, 11.0)])
    assert detect_chart_patterns(bars, dates_of(bars))["w_bottoms"] == []
