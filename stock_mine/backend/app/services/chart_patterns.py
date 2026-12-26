"""三角形整理与 W 底的时点化识别，用于 K 线图标注。

定义与 scripts/pattern_backtest.py 的回测口径是同一份代码（回测脚本直接调用这里的函数）：
- 峰谷点来自 confirmed_swings，反转阈值 clip(1.5 × ATR20%, 3%, 8%)；一个峰谷点只有在确认日之后才能使用。
- W 底：前高 P0、第一底 V1、颈线 P1、第二底 V2。两底相差 ≤ 4%、相隔 10～120 根，颈线高于底 ≥ 8%，
  P0 高于颈线且比第一底高 ≥ 15%；止损线 = 较低的底 × (1 − 1.5%)；第二底确认后 40 根内等颈线突破。
- 三角形：两峰两谷确立边界。两边都有触点后的共同区间至少 15 根且占四点跨度的一半，
  宽度收敛到 ≤ 60%。后续触点可继续验证边界，收盘越过边界 0.5% 后才标记突破。

形态仅用于结构标注。reports/logic_fixes_20261127/patterns 中的历史回测采用初版口径。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.services.strategy import _atr_pct_series
from app.services.zigzag import confirmed_swings

PATTERN_VERSION = "chart-patterns-v2"
BREAK_PCT = 0.015
TRIANGLE_BREAK_PCT = 0.005
TRIANGLE_MIN_SHARED_BARS = 15
TRIANGLE_MAX_FIRST_SWING_RATIO = 1.5
# 扫描默认仍是两峰两谷。3 表示上下沿在突破前都必须再被确认触到一次，本轮只作对照，不改默认。
TRIANGLE_MIN_TOUCHES_PER_SIDE = 2
# 后峰可以比前峰高 1%，后谷可以比前谷低 1%。0 表示上沿不许上升、下沿不许下降。默认仍是 1%。
TRIANGLE_EDGE_SLACK = 0.01
# 四个锚点从第一点到第四点的跨度上限。默认 100 根；更短的窗口只作对照。
TRIANGLE_MAX_SPAN_BARS = 100
WAIT_BARS = 40
MAX_DRAWN = 200  # 只为防止异常数据撑大接口；正常全历史也到不了这么多
PATTERN_NOTE = "只用已确认峰谷和已收盘 K 线识别，形态仅作结构参考。"

W_STATUS = {
    "breakout": "已突破颈线",
    "stopped": "跌破底部，形态失效",
    "changed": "走势改变，形态作废",
    "expired": f"{WAIT_BARS}日内未突破颈线",
    "active": "第二底已确认，等待突破颈线",
}
TRIANGLE_STATUS = {
    "up": "向上突破",
    "down": "向下突破",
    "changed": "走势改变，形态作废",
    "expired": "未突破（超时或到达顶点）",
    "active": "收敛中，等待突破",
}


def pattern_pivots(bars: pd.DataFrame) -> list[dict[str, Any]]:
    """按 K 线顺序交替的已确认峰谷点：kind P/V、idx 极值所在根、price、conf 确认所在根。"""
    o, h, l, c = (bars[name].to_numpy(dtype=float) for name in ("open", "high", "low", "close"))
    if len(c) < 3:
        return []
    threshold = np.clip(1.5 * np.nan_to_num(_atr_pct_series(bars), nan=3.0), 3.0, 8.0)
    peaks, valleys, meta = confirmed_swings(h, l, c, threshold, opens=o, with_confirmation=True)
    out = [{"kind": "P", "idx": i, "price": h[i], "conf": k} for i, k in zip(peaks, meta["peak_confirmed_at"])]
    out += [{"kind": "V", "idx": i, "price": l[i], "conf": k} for i, k in zip(valleys, meta["valley_confirmed_at"])]
    out.sort(key=lambda p: p["idx"])
    for a, b in zip(out, out[1:]):
        if a["kind"] == b["kind"] or b["conf"] < a["conf"]:
            raise AssertionError("峰谷点未交替或确认顺序颠倒")
    return out


def _next_conf(piv: list[dict[str, Any]], j: int) -> int:
    return piv[j + 1]["conf"] if j + 1 < len(piv) else 10 ** 9


def find_w_bottoms(piv: list[dict[str, Any]], close: np.ndarray) -> list[dict[str, Any]]:
    n, out = len(close), []
    for j in range(3, len(piv)):
        p0, v1, p1, v2 = piv[j - 3:j + 1]
        if v2["kind"] != "V":
            continue
        low, high = min(v1["price"], v2["price"]), max(v1["price"], v2["price"])
        if not (low > 0 and high / low - 1 <= 0.04 and 10 <= v2["idx"] - v1["idx"] <= 120
                and p1["price"] / low - 1 >= 0.08 and p0["price"] > p1["price"] and p0["price"] / v1["price"] - 1 >= 0.15):
            continue
        t0, neck, stop = v2["conf"], p1["price"], low * (1 - BREAK_PCT)
        if close[t0] < stop:
            continue
        item = {"pivots": [p0, v1, p1, v2], "confirm": t0, "neck": neck, "stop": stop, "start": v1["idx"],
                "a_signal": t0 if close[t0] < neck else None, "b_signal": None}
        dead, last = _next_conf(piv, j), min(t0 + WAIT_BARS, n - 1)
        for t in range(t0, last + 1):
            if t >= dead or close[t] < stop:
                item.update(outcome="changed" if t >= dead else "stopped", end=t)
                break
            if close[t] > neck:
                item.update(outcome="breakout", end=t, b_signal=t)
                break
        else:
            item.update(outcome="expired" if t0 + WAIT_BARS <= n - 1 else "active", end=last)
        out.append(item)
    return out


def _close_inside_recent_range(high: np.ndarray, low: np.ndarray, close: np.ndarray, index: int, limit: float) -> bool:
    """收盘不得高于近 20 日高低区间的给定位置。区间含当天。历史不足或高低相同则不放行。"""
    if index < 19:
        return False
    highs = high[index - 19:index + 1]
    lows = low[index - 19:index + 1]
    if np.any(~np.isfinite(highs)) or np.any(~np.isfinite(lows)):
        return False
    top = float(highs.max())
    bottom = float(lows.min())
    spot = float(close[index])
    if not np.isfinite(spot) or top <= bottom:
        return False
    return (spot - bottom) / (top - bottom) <= limit + 1e-12


def _volume_below_prior(volume: np.ndarray, index: int) -> bool:
    """成交量低于前一根。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(volume[index])
    prior = float(volume[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today < prior)


def _volume_above_prior(volume: np.ndarray, index: int) -> bool:
    """成交量高于前一根。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(volume[index])
    prior = float(volume[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _lower_shadow_covers_body(open_: np.ndarray, low: np.ndarray, close: np.ndarray, index: int) -> bool:
    """下影线至少等于实体。实体为 0 时下影线不为负即可。缺失或最低价高于开盘和收盘都不通过。"""
    opened = float(open_[index])
    bottom = float(low[index])
    spot = float(close[index])
    if not (np.isfinite(opened) and np.isfinite(bottom) and np.isfinite(spot)):
        return False
    body = abs(spot - opened)
    shadow = min(opened, spot) - bottom
    if shadow < -1e-12:
        return False
    return bool(shadow + 1e-12 >= body)


def _upper_shadow_within_body(open_: np.ndarray, high: np.ndarray, close: np.ndarray, index: int) -> bool:
    """上影线不得超过实体。实体为 0 时只有上影线也为 0 才通过。缺失或最高价低于开盘和收盘都不通过。"""
    opened = float(open_[index])
    top = float(high[index])
    spot = float(close[index])
    if not (np.isfinite(opened) and np.isfinite(top) and np.isfinite(spot)):
        return False
    body = abs(spot - opened)
    shadow = top - max(opened, spot)
    if shadow < -1e-12:
        return False
    return bool(shadow <= body + 1e-12)


def _close_in_upper_half(high: np.ndarray, low: np.ndarray, close: np.ndarray, index: int) -> bool:
    """收盘不低于当天最低价加上高低差的一半。中点算上半部。缺失或最高价低于最低价都不通过。"""
    top = float(high[index])
    bottom = float(low[index])
    spot = float(close[index])
    if not (np.isfinite(top) and np.isfinite(bottom) and np.isfinite(spot) and top + 1e-12 >= bottom):
        return False
    return bool(spot + 1e-12 >= bottom + 0.5 * (top - bottom))


def _range_below_prior(high: np.ndarray, low: np.ndarray, index: int) -> bool:
    """当天振幅小于前一根振幅。相等、缺失、没有前一根或振幅为负都不通过。"""
    if index < 1:
        return False
    today = float(high[index]) - float(low[index])
    prior = float(high[index - 1]) - float(low[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today >= 0 and prior >= 0 and today < prior)


def _range_above_prior(high: np.ndarray, low: np.ndarray, index: int) -> bool:
    """当天振幅大于前一根振幅。相等、缺失、没有前一根或振幅为负都不通过。"""
    if index < 1:
        return False
    today = float(high[index]) - float(low[index])
    prior = float(high[index - 1]) - float(low[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today >= 0 and prior >= 0 and today > prior)


def _inside_bar(high: np.ndarray, low: np.ndarray, index: int) -> bool:
    """当天是前一根的内包线。最高价严格低于前一根，最低价严格高于前一根。任一相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today_high = float(high[index])
    today_low = float(low[index])
    prior_high = float(high[index - 1])
    prior_low = float(low[index - 1])
    return bool(
        np.isfinite(today_high) and np.isfinite(today_low)
        and np.isfinite(prior_high) and np.isfinite(prior_low)
        and today_high < prior_high and today_low > prior_low
    )


def _outside_bar(high: np.ndarray, low: np.ndarray, index: int) -> bool:
    """当天是前一根的外包线。最高价严格高于前一根，最低价严格低于前一根。任一相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today_high = float(high[index])
    today_low = float(low[index])
    prior_high = float(high[index - 1])
    prior_low = float(low[index - 1])
    return bool(
        np.isfinite(today_high) and np.isfinite(today_low)
        and np.isfinite(prior_high) and np.isfinite(prior_low)
        and today_high > prior_high and today_low < prior_low
    )


def _higher_high_and_higher_low(high: np.ndarray, low: np.ndarray, index: int) -> bool:
    """当天同时创出更高的最高价和更高的最低价。任一相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today_high = float(high[index])
    today_low = float(low[index])
    prior_high = float(high[index - 1])
    prior_low = float(low[index - 1])
    return bool(
        np.isfinite(today_high) and np.isfinite(today_low)
        and np.isfinite(prior_high) and np.isfinite(prior_low)
        and today_high > prior_high and today_low > prior_low
    )


def _lower_high_and_lower_low(high: np.ndarray, low: np.ndarray, index: int) -> bool:
    """当天同时创出更低的最高价和更低的最低价。任一相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today_high = float(high[index])
    today_low = float(low[index])
    prior_high = float(high[index - 1])
    prior_low = float(low[index - 1])
    return bool(
        np.isfinite(today_high) and np.isfinite(today_low)
        and np.isfinite(prior_high) and np.isfinite(prior_low)
        and today_high < prior_high and today_low < prior_low
    )


def _body_above_prior(open_: np.ndarray, close: np.ndarray, index: int) -> bool:
    """当天实体必须严格大于前一日实体。实体是开盘与收盘之差的绝对值。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = abs(float(close[index]) - float(open_[index]))
    prior = abs(float(close[index - 1]) - float(open_[index - 1]))
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _body_below_prior(open_: np.ndarray, close: np.ndarray, index: int) -> bool:
    """当天实体必须严格小于前一日实体。实体是开盘与收盘之差的绝对值。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = abs(float(close[index]) - float(open_[index]))
    prior = abs(float(close[index - 1]) - float(open_[index - 1]))
    return bool(np.isfinite(today) and np.isfinite(prior) and today < prior)


def _body_at_least_1_5x_prior(open_: np.ndarray, close: np.ndarray, index: int) -> bool:
    """当天实体至少达到前一日实体的 1.5 倍。恰好 1.5 倍算通过。前一日实体为 0 时，只有当天实体严格大于 0 才通过。"""
    if index < 1:
        return False
    today = abs(float(close[index]) - float(open_[index]))
    prior = abs(float(close[index - 1]) - float(open_[index - 1]))
    if not (np.isfinite(today) and np.isfinite(prior)):
        return False
    if prior == 0:
        return bool(today > 0)
    return bool(today >= 1.5 * prior)


def _close_above_prior_mid(high: np.ndarray, low: np.ndarray, close: np.ndarray, index: int) -> bool:
    """当天收盘必须严格高于前一日最高价与最低价的中点。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(close[index])
    prior_high = float(high[index - 1])
    prior_low = float(low[index - 1])
    if not (np.isfinite(today) and np.isfinite(prior_high) and np.isfinite(prior_low)):
        return False
    return bool(today > (prior_high + prior_low) / 2)


def _close_below_prior_mid(high: np.ndarray, low: np.ndarray, close: np.ndarray, index: int) -> bool:
    """当天收盘必须严格低于前一日最高价与最低价的中点。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(close[index])
    prior_high = float(high[index - 1])
    prior_low = float(low[index - 1])
    if not (np.isfinite(today) and np.isfinite(prior_high) and np.isfinite(prior_low)):
        return False
    return bool(today < (prior_high + prior_low) / 2)


def _body_at_least_half_range(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, index: int) -> bool:
    """当天实体至少达到当天振幅的一半。恰好一半算通过。振幅为 0、为负或价格缺失都不通过。"""
    opened = float(open_[index])
    today_high = float(high[index])
    today_low = float(low[index])
    today_close = float(close[index])
    if not all(np.isfinite(value) for value in (opened, today_high, today_low, today_close)):
        return False
    span = today_high - today_low
    if span <= 0:
        return False
    return bool(abs(today_close - opened) >= span / 2)


def _lower_shadow_above_upper(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, index: int) -> bool:
    """当天下影线必须严格大于上影线。相等、影线为负或价格缺失都不通过。"""
    opened = float(open_[index])
    today_high = float(high[index])
    today_low = float(low[index])
    today_close = float(close[index])
    if not all(np.isfinite(value) for value in (opened, today_high, today_low, today_close)):
        return False
    upper = today_high - max(opened, today_close)
    lower = min(opened, today_close) - today_low
    if upper < 0 or lower < 0:
        return False
    return bool(lower > upper)


def _upper_shadow_above_lower(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, index: int) -> bool:
    """当天上影线必须严格大于下影线。相等、影线为负或价格缺失都不通过。"""
    opened = float(open_[index])
    today_high = float(high[index])
    today_low = float(low[index])
    today_close = float(close[index])
    if not all(np.isfinite(value) for value in (opened, today_high, today_low, today_close)):
        return False
    upper = today_high - max(opened, today_close)
    lower = min(opened, today_close) - today_low
    if upper < 0 or lower < 0:
        return False
    return bool(upper > lower)


def _close_equals_high(high: np.ndarray, close: np.ndarray, index: int) -> bool:
    """当天收盘必须等于当天最高价。收盘低于最高价、收盘高于最高价或价格缺失都不通过。"""
    today_close = float(close[index])
    today_high = float(high[index])
    return bool(np.isfinite(today_close) and np.isfinite(today_high) and today_close == today_high)


def _low_above_prior_low(low: np.ndarray, index: int) -> bool:
    """最低价高于前一根最低价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(low[index])
    prior = float(low[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _low_not_below_prior(low: np.ndarray, index: int) -> bool:
    """最低价不得低于前一根最低价。相等算守住。缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(low[index])
    prior = float(low[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today + 1e-12 >= prior)


def _open_above_prior_high(open_: np.ndarray, high: np.ndarray, index: int) -> bool:
    """开盘高于前一根最高价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(open_[index])
    prior = float(high[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _open_below_prior_high(open_: np.ndarray, high: np.ndarray, index: int) -> bool:
    """开盘严格低于前一根最高价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(open_[index])
    prior = float(high[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today < prior)


def _open_below_prior_mid(open_: np.ndarray, high: np.ndarray, low: np.ndarray, index: int) -> bool:
    """开盘严格低于前一根最高价与最低价的中点。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(open_[index])
    prior_high = float(high[index - 1])
    prior_low = float(low[index - 1])
    if not (np.isfinite(today) and np.isfinite(prior_high) and np.isfinite(prior_low)):
        return False
    return bool(today < (prior_high + prior_low) / 2)


def _high_above_prior_close(high: np.ndarray, close: np.ndarray, index: int) -> bool:
    """最高价高于前一根收盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(high[index])
    prior = float(close[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _high_below_prior_close(high: np.ndarray, close: np.ndarray, index: int) -> bool:
    """最高价严格低于前一根收盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(high[index])
    prior = float(close[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today < prior)


def _high_above_prior_low(high: np.ndarray, low: np.ndarray, index: int) -> bool:
    """最高价高于前一根最低价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(high[index])
    prior = float(low[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _close_above_prior_low(close: np.ndarray, low: np.ndarray, index: int) -> bool:
    """收盘高于前一根最低价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(close[index])
    prior = float(low[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _close_below_prior_low(close: np.ndarray, low: np.ndarray, index: int) -> bool:
    """收盘严格低于前一根最低价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(close[index])
    prior = float(low[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today < prior)


def _open_above_prior_low(open_: np.ndarray, low: np.ndarray, index: int) -> bool:
    """开盘高于前一根最低价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(open_[index])
    prior = float(low[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _open_below_prior_low(open_: np.ndarray, low: np.ndarray, index: int) -> bool:
    """开盘严格低于前一根最低价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(open_[index])
    prior = float(low[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today < prior)


def _high_above_prior_open(high: np.ndarray, open_: np.ndarray, index: int) -> bool:
    """最高价高于前一根开盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(high[index])
    prior = float(open_[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _high_below_prior_open(high: np.ndarray, open_: np.ndarray, index: int) -> bool:
    """最高价严格低于前一根开盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(high[index])
    prior = float(open_[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today < prior)


def _low_above_prior_open(low: np.ndarray, open_: np.ndarray, index: int) -> bool:
    """最低价高于前一根开盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(low[index])
    prior = float(open_[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _open_above_prior_open(open_: np.ndarray, index: int) -> bool:
    """开盘高于前一根开盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(open_[index])
    prior = float(open_[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _open_below_prior_open(open_: np.ndarray, index: int) -> bool:
    """开盘严格低于前一根开盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(open_[index])
    prior = float(open_[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today < prior)


def _close_above_prior_open(open_: np.ndarray, close: np.ndarray, index: int) -> bool:
    """收盘高于前一根开盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    spot = float(close[index])
    prior = float(open_[index - 1])
    return bool(np.isfinite(spot) and np.isfinite(prior) and spot > prior)


def _close_below_prior_open(open_: np.ndarray, close: np.ndarray, index: int) -> bool:
    """收盘严格低于前一根开盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    spot = float(close[index])
    prior = float(open_[index - 1])
    return bool(np.isfinite(spot) and np.isfinite(prior) and spot < prior)


def _low_above_prior_close(low: np.ndarray, close: np.ndarray, index: int) -> bool:
    """最低价高于前一根收盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(low[index])
    prior = float(close[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _open_above_prior_close(open_: np.ndarray, close: np.ndarray, index: int) -> bool:
    """开盘高于前一根收盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    opened = float(open_[index])
    prior = float(close[index - 1])
    return bool(np.isfinite(opened) and np.isfinite(prior) and opened > prior)


def _open_below_prior_close(open_: np.ndarray, close: np.ndarray, index: int) -> bool:
    """开盘严格低于前一根收盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    opened = float(open_[index])
    prior = float(close[index - 1])
    return bool(np.isfinite(opened) and np.isfinite(prior) and opened < prior)


def _high_above_prior_high(high: np.ndarray, index: int) -> bool:
    """最高价高于前一根最高价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(high[index])
    prior = float(high[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today > prior)


def _high_below_prior_high(high: np.ndarray, index: int) -> bool:
    """最高价严格低于前一根最高价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    today = float(high[index])
    prior = float(high[index - 1])
    return bool(np.isfinite(today) and np.isfinite(prior) and today < prior)


def _close_above_prior_high(high: np.ndarray, close: np.ndarray, index: int) -> bool:
    """收盘高于前一根最高价。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    spot = float(close[index])
    prior = float(high[index - 1])
    return bool(np.isfinite(spot) and np.isfinite(prior) and spot > prior)


def _close_above_prior(close: np.ndarray, index: int) -> bool:
    """收盘高于前一根收盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    closed = float(close[index])
    prior = float(close[index - 1])
    return bool(np.isfinite(closed) and np.isfinite(prior) and closed > prior)


def _close_below_prior(close: np.ndarray, index: int) -> bool:
    """收盘严格低于前一根收盘。相等、缺失或没有前一根都不通过。"""
    if index < 1:
        return False
    closed = float(close[index])
    prior = float(close[index - 1])
    return bool(np.isfinite(closed) and np.isfinite(prior) and closed < prior)


def _close_above_open(opened: np.ndarray, close: np.ndarray, index: int) -> bool:
    """收盘高于开盘才算阳线。相等或缺失都不通过。"""
    if index < 0 or index >= len(opened) or index >= len(close):
        return False
    opening = float(opened[index])
    closing = float(close[index])
    return bool(np.isfinite(opening) and np.isfinite(closing) and closing > opening)


def _close_below_open(opened: np.ndarray, close: np.ndarray, index: int) -> bool:
    """收盘严格低于开盘才算阴线。相等或缺失都不通过。"""
    if index < 0 or index >= len(opened) or index >= len(close):
        return False
    opening = float(opened[index])
    closing = float(close[index])
    return bool(np.isfinite(opening) and np.isfinite(closing) and closing < opening)


def _moving_averages_rising(close: np.ndarray, index: int, lag: int = 5) -> bool:
    """5、10、20 日均线都高于各自 lag 根之前。只用截至当天的收盘。不够或没有抬高时不放行。"""
    if lag < 1 or index < 19 + lag:
        return False
    for period in (5, 10, 20):
        now = close[index - period + 1:index + 1]
        before = close[index - period - lag + 1:index - lag + 1]
        if len(now) != period or len(before) != period:
            return False
        if np.any(~np.isfinite(now)) or np.any(~np.isfinite(before)):
            return False
        if not float(now.mean()) > float(before.mean()):
            return False
    return True


def _moving_averages_stacked(close: np.ndarray, index: int) -> bool:
    """5 日均线高于 10 日、10 日高于 20 日。只用截至当天的收盘。不够或缺失时不放行。"""
    if index < 19:
        return False
    window = close[index - 19:index + 1]
    if np.any(~np.isfinite(window)):
        return False
    short = float(window[-5:].mean())
    middle = float(window[-10:].mean())
    long = float(window.mean())
    return bool(
        np.isfinite(short) and np.isfinite(middle) and np.isfinite(long)
        and short > 0 and short > middle > long
    )


def _close_within_ma(close: np.ndarray, index: int, limit: float) -> bool:
    """收盘不超过截至当天的 20 日均线乘以 (1 + limit)。历史不足或价格缺失时不放行。"""
    if index < 19:
        return False
    window = close[index - 19:index + 1]
    if np.any(~np.isfinite(window)):
        return False
    average = float(window.mean())
    spot = float(close[index])
    return bool(np.isfinite(spot) and average > 0 and spot <= average * (1 + limit) + 1e-9)


def find_triangles(
    piv: list[dict[str, Any]],
    close: np.ndarray,
    edge_slack: float = TRIANGLE_EDGE_SLACK,
    max_rail_deviation_pct: float | None = None,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
    min_span_bars: int = 0,
    max_span_bars: int = TRIANGLE_MAX_SPAN_BARS,
    max_slope_balance: float | None = None,
    min_bars_to_apex: int | None = None,
    ascending_flat_pct: float | None = None,
    descending_flat_pct: float | None = None,
    min_height_pct: float | None = None,
    max_height_pct: float | None = None,
    volume: np.ndarray | None = None,
    max_formation_volume_ratio: float | None = None,
    max_formation_half_volume_ratio: float | None = None,
    max_close_above_ma_pct: float | None = None,
    max_close_range_position: float | None = None,
    min_breakout_volume_ratio: float | None = None,
    min_breakout_formation_volume_ratio: float | None = None,
    require_breakout_ma_stack: bool = False,
    require_breakout_ma_slopes: bool = False,
    min_up_break_pct: float | None = None,
    open_: np.ndarray | None = None,
    require_bullish_breakout: bool = False,
    require_bearish_breakout: bool = False,
    require_higher_breakout_close: bool = False,
    require_lower_breakout_close: bool = False,
    require_breakout_low_hold: bool = False,
    require_breakout_close_upper_half: bool = False,
    require_breakout_upper_shadow_within_body: bool = False,
    require_breakout_lower_shadow_covers_body: bool = False,
    require_breakout_volume_above_prior: bool = False,
    require_breakout_volume_below_prior: bool = False,
    require_breakout_close_above_prior_high: bool = False,
    require_breakout_high_above_prior_high: bool = False,
    require_breakout_high_below_prior_high: bool = False,
    require_breakout_open_above_prior_close: bool = False,
    require_breakout_open_below_prior_close: bool = False,
    require_breakout_low_above_prior_close: bool = False,
    require_breakout_close_above_prior_open: bool = False,
    require_breakout_close_below_prior_open: bool = False,
    require_breakout_open_above_prior_open: bool = False,
    require_breakout_open_below_prior_open: bool = False,
    require_breakout_low_above_prior_open: bool = False,
    require_breakout_high_above_prior_open: bool = False,
    require_breakout_high_below_prior_open: bool = False,
    require_breakout_open_above_prior_low: bool = False,
    require_breakout_open_below_prior_low: bool = False,
    require_breakout_close_above_prior_low: bool = False,
    require_breakout_close_below_prior_low: bool = False,
    require_breakout_high_above_prior_low: bool = False,
    require_breakout_high_above_prior_close: bool = False,
    require_breakout_high_below_prior_close: bool = False,
    require_breakout_open_above_prior_high: bool = False,
    require_breakout_open_below_prior_high: bool = False,
    require_breakout_open_below_prior_mid: bool = False,
    require_breakout_low_above_prior_low: bool = False,
    require_breakout_range_below_prior: bool = False,
    require_breakout_range_above_prior: bool = False,
    require_breakout_inside_bar: bool = False,
    require_breakout_outside_bar: bool = False,
    require_breakout_higher_high_and_higher_low: bool = False,
    require_breakout_lower_high_and_lower_low: bool = False,
    require_breakout_body_above_prior: bool = False,
    require_breakout_body_below_prior: bool = False,
    require_breakout_close_above_prior_mid: bool = False,
    require_breakout_close_below_prior_mid: bool = False,
    require_breakout_body_at_least_half_range: bool = False,
    require_breakout_lower_shadow_above_upper: bool = False,
    require_breakout_upper_shadow_above_lower: bool = False,
    require_breakout_close_equals_high: bool = False,
    require_breakout_body_at_least_1_5x_prior: bool = False,
    min_anchor_gap_bars: int | None = None,
) -> list[dict[str, Any]]:
    if min_span_bars < 0 or max_span_bars < min_span_bars:
        raise ValueError("整理跨度窗口不成立")
    if max_slope_balance is not None and (not np.isfinite(max_slope_balance) or max_slope_balance < 1):
        raise ValueError("对称倍数不能小于 1")
    if min_bars_to_apex is not None and (isinstance(min_bars_to_apex, bool) or not isinstance(min_bars_to_apex, int) or min_bars_to_apex < 1):
        raise ValueError("到顶点的剩余根数必须是正整数")
    if ascending_flat_pct is not None and (not np.isfinite(ascending_flat_pct) or ascending_flat_pct < 0 or ascending_flat_pct >= 1):
        raise ValueError("上升三角的上沿走平幅度必须在 [0, 1)")
    if descending_flat_pct is not None and (not np.isfinite(descending_flat_pct) or descending_flat_pct < 0 or descending_flat_pct >= 1):
        raise ValueError("下降三角的下沿走平幅度必须在 [0, 1)")
    for name, value in (("min_height_pct", min_height_pct), ("max_height_pct", max_height_pct)):
        if value is not None and (not np.isfinite(value) or value < 0 or value >= 1):
            raise ValueError("形态高度必须在 [0, 1)")
    if min_height_pct is not None and max_height_pct is not None and min_height_pct > max_height_pct:
        raise ValueError("形态高度下限不能大于上限")
    if max_formation_volume_ratio is not None and (
        not np.isfinite(max_formation_volume_ratio) or max_formation_volume_ratio <= 0
    ):
        raise ValueError("形成期量相对前一段的上限必须是正数")
    if max_formation_volume_ratio is not None and (volume is None or len(volume) != len(close)):
        raise ValueError("限制形成期缩量时必须提供与收盘等长的成交量")
    if max_formation_half_volume_ratio is not None and (
        not np.isfinite(max_formation_half_volume_ratio) or max_formation_half_volume_ratio <= 0
    ):
        raise ValueError("形成期后半段相对前半段的上限必须是正数")
    if max_formation_half_volume_ratio is not None and (volume is None or len(volume) != len(close)):
        raise ValueError("限制形成期后半段缩量时必须提供与收盘等长的成交量")
    if max_close_above_ma_pct is not None and (
        not np.isfinite(max_close_above_ma_pct) or max_close_above_ma_pct <= 0 or max_close_above_ma_pct >= 1
    ):
        raise ValueError("确认日高出均线的上限必须在 (0, 1)")
    if max_close_range_position is not None and (
        not np.isfinite(max_close_range_position) or not 0 < max_close_range_position < 1
    ):
        raise ValueError("确认日在近期区间中的位置上限必须在 (0, 1)")
    if max_close_range_position is not None and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("限制确认日区间位置时必须提供与收盘等长的最高价和最低价")
    if min_breakout_volume_ratio is not None and (
        not np.isfinite(min_breakout_volume_ratio) or min_breakout_volume_ratio <= 0
    ):
        raise ValueError("确认日量相对前均量的下限必须是正数")
    if min_breakout_volume_ratio is not None and (volume is None or len(volume) != len(close)):
        raise ValueError("限制确认日量能时必须提供与收盘等长的成交量")
    if min_breakout_formation_volume_ratio is not None and (
        not np.isfinite(min_breakout_formation_volume_ratio) or min_breakout_formation_volume_ratio <= 0
    ):
        raise ValueError("确认日量相对形成期均量的下限必须是正数")
    if min_breakout_formation_volume_ratio is not None and (volume is None or len(volume) != len(close)):
        raise ValueError("限制确认日相对形成期放量时必须提供与收盘等长的成交量")
    if not isinstance(require_breakout_ma_stack, bool):
        raise ValueError("确认日均线排列必须是布尔值")
    if not isinstance(require_breakout_ma_slopes, bool):
        raise ValueError("确认日均线抬高必须是布尔值")
    if min_up_break_pct is not None and (
        not np.isfinite(min_up_break_pct) or not 0 < min_up_break_pct < 1
    ):
        raise ValueError("向上突破的最小越过幅度必须在 (0, 1)")
    if not isinstance(require_bullish_breakout, bool):
        raise ValueError("确认日阳线必须是布尔值")
    if not isinstance(require_higher_breakout_close, bool):
        raise ValueError("确认日收盘高于前一日必须是布尔值")
    if not isinstance(require_lower_breakout_close, bool):
        raise ValueError("确认日收盘低于前一日必须是布尔值")
    if not isinstance(require_breakout_low_hold, bool):
        raise ValueError("确认日最低价守住前一日必须是布尔值")
    if require_breakout_low_hold and (low is None or len(low) != len(close)):
        raise ValueError("要求确认日最低价不破前一日时必须提供与收盘等长的最低价")
    if not isinstance(require_breakout_close_upper_half, bool):
        raise ValueError("确认日收盘位于振幅上半部必须是布尔值")
    if require_breakout_close_upper_half and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日收盘位于振幅上半部时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_upper_shadow_within_body, bool):
        raise ValueError("确认日上影线不得超过实体必须是布尔值")
    if require_breakout_upper_shadow_within_body and (
        open_ is None or high is None or len(open_) != len(close) or len(high) != len(close)
    ):
        raise ValueError("要求确认日上影线不超过实体时必须提供与收盘等长的开盘价和最高价")
    if not isinstance(require_breakout_lower_shadow_covers_body, bool):
        raise ValueError("确认日下影线至少等于实体必须是布尔值")
    if require_breakout_lower_shadow_covers_body and (
        open_ is None or low is None or len(open_) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日下影线至少等于实体时必须提供与收盘等长的开盘价和最低价")
    if not isinstance(require_breakout_volume_above_prior, bool):
        raise ValueError("确认日成交量高于前一日必须是布尔值")
    if require_breakout_volume_above_prior and (volume is None or len(volume) != len(close)):
        raise ValueError("要求确认日成交量高于前一日时必须提供与收盘等长的成交量")
    if not isinstance(require_breakout_volume_below_prior, bool):
        raise ValueError("确认日成交量低于前一日必须是布尔值")
    if require_breakout_volume_below_prior and (volume is None or len(volume) != len(close)):
        raise ValueError("要求确认日成交量低于前一日时必须提供与收盘等长的成交量")
    if not isinstance(require_breakout_close_above_prior_high, bool):
        raise ValueError("确认日收盘高于前一日最高价必须是布尔值")
    if require_breakout_close_above_prior_high and (high is None or len(high) != len(close)):
        raise ValueError("要求确认日收盘高于前一日最高价时必须提供与收盘等长的最高价")
    if not isinstance(require_breakout_high_above_prior_high, bool):
        raise ValueError("确认日最高价高于前一日最高价必须是布尔值")
    if require_breakout_high_above_prior_high and (high is None or len(high) != len(close)):
        raise ValueError("要求确认日最高价高于前一日最高价时必须提供与收盘等长的最高价")
    if not isinstance(require_breakout_high_below_prior_high, bool):
        raise ValueError("确认日最高价低于前一日最高价必须是布尔值")
    if require_breakout_high_below_prior_high and (high is None or len(high) != len(close)):
        raise ValueError("要求确认日最高价低于前一日最高价时必须提供与收盘等长的最高价")
    if not isinstance(require_breakout_open_above_prior_close, bool):
        raise ValueError("确认日开盘高于前一日收盘必须是布尔值")
    if require_breakout_open_above_prior_close and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日开盘高于前一日收盘时必须提供与收盘等长的开盘价")
    if not isinstance(require_breakout_open_below_prior_close, bool):
        raise ValueError("确认日开盘低于前一日收盘必须是布尔值")
    if require_breakout_open_below_prior_close and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日开盘低于前一日收盘时必须提供与收盘等长的开盘价")
    if not isinstance(require_breakout_low_above_prior_close, bool):
        raise ValueError("确认日最低价高于前一日收盘必须是布尔值")
    if require_breakout_low_above_prior_close and (low is None or len(low) != len(close)):
        raise ValueError("要求确认日最低价高于前一日收盘时必须提供与收盘等长的最低价")
    if not isinstance(require_breakout_close_above_prior_open, bool):
        raise ValueError("确认日收盘高于前一日开盘必须是布尔值")
    if require_breakout_close_above_prior_open and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日收盘高于前一日开盘时必须提供与收盘等长的开盘价")
    if not isinstance(require_breakout_close_below_prior_open, bool):
        raise ValueError("确认日收盘低于前一日开盘必须是布尔值")
    if require_breakout_close_below_prior_open and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日收盘低于前一日开盘时必须提供与收盘等长的开盘价")
    if not isinstance(require_breakout_open_above_prior_open, bool):
        raise ValueError("确认日开盘高于前一日开盘必须是布尔值")
    if require_breakout_open_above_prior_open and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日开盘高于前一日开盘时必须提供与收盘等长的开盘价")
    if not isinstance(require_breakout_open_below_prior_open, bool):
        raise ValueError("确认日开盘低于前一日开盘必须是布尔值")
    if require_breakout_open_below_prior_open and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日开盘低于前一日开盘时必须提供与收盘等长的开盘价")
    if not isinstance(require_breakout_low_above_prior_open, bool):
        raise ValueError("确认日最低价高于前一日开盘必须是布尔值")
    if require_breakout_low_above_prior_open and (
        open_ is None or low is None or len(open_) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日最低价高于前一日开盘时必须提供与收盘等长的开盘价和最低价")
    if not isinstance(require_breakout_high_above_prior_open, bool):
        raise ValueError("确认日最高价高于前一日开盘必须是布尔值")
    if require_breakout_high_above_prior_open and (
        open_ is None or high is None or len(open_) != len(close) or len(high) != len(close)
    ):
        raise ValueError("要求确认日最高价高于前一日开盘时必须提供与收盘等长的开盘价和最高价")
    if not isinstance(require_breakout_high_below_prior_open, bool):
        raise ValueError("确认日最高价低于前一日开盘必须是布尔值")
    if require_breakout_high_below_prior_open and (
        open_ is None or high is None or len(open_) != len(close) or len(high) != len(close)
    ):
        raise ValueError("要求确认日最高价低于前一日开盘时必须提供与收盘等长的开盘价和最高价")
    if not isinstance(require_breakout_open_above_prior_low, bool):
        raise ValueError("确认日开盘高于前一日最低价必须是布尔值")
    if require_breakout_open_above_prior_low and (
        open_ is None or low is None or len(open_) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日开盘高于前一日最低价时必须提供与收盘等长的开盘价和最低价")
    if not isinstance(require_breakout_open_below_prior_low, bool):
        raise ValueError("确认日开盘低于前一日最低价必须是布尔值")
    if require_breakout_open_below_prior_low and (
        open_ is None or low is None or len(open_) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日开盘低于前一日最低价时必须提供与收盘等长的开盘价和最低价")
    if not isinstance(require_breakout_close_above_prior_low, bool):
        raise ValueError("确认日收盘高于前一日最低价必须是布尔值")
    if require_breakout_close_above_prior_low and (low is None or len(low) != len(close)):
        raise ValueError("要求确认日收盘高于前一日最低价时必须提供与收盘等长的最低价")
    if not isinstance(require_breakout_close_below_prior_low, bool):
        raise ValueError("确认日收盘低于前一日最低价必须是布尔值")
    if require_breakout_close_below_prior_low and (low is None or len(low) != len(close)):
        raise ValueError("要求确认日收盘低于前一日最低价时必须提供与收盘等长的最低价")
    if not isinstance(require_breakout_high_above_prior_low, bool):
        raise ValueError("确认日最高价高于前一日最低价必须是布尔值")
    if require_breakout_high_above_prior_low and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日最高价高于前一日最低价时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_high_above_prior_close, bool):
        raise ValueError("确认日最高价高于前一日收盘必须是布尔值")
    if require_breakout_high_above_prior_close and (high is None or len(high) != len(close)):
        raise ValueError("要求确认日最高价高于前一日收盘时必须提供与收盘等长的最高价")
    if not isinstance(require_breakout_high_below_prior_close, bool):
        raise ValueError("确认日最高价低于前一日收盘必须是布尔值")
    if require_breakout_high_below_prior_close and (high is None or len(high) != len(close)):
        raise ValueError("要求确认日最高价低于前一日收盘时必须提供与收盘等长的最高价")
    if not isinstance(require_breakout_open_above_prior_high, bool):
        raise ValueError("确认日开盘高于前一日最高价必须是布尔值")
    if require_breakout_open_above_prior_high and (
        open_ is None or high is None or len(open_) != len(close) or len(high) != len(close)
    ):
        raise ValueError("要求确认日开盘高于前一日最高价时必须提供与收盘等长的开盘价和最高价")
    if not isinstance(require_breakout_open_below_prior_high, bool):
        raise ValueError("确认日开盘低于前一日最高价必须是布尔值")
    if require_breakout_open_below_prior_high and (
        open_ is None or high is None or len(open_) != len(close) or len(high) != len(close)
    ):
        raise ValueError("要求确认日开盘低于前一日最高价时必须提供与收盘等长的开盘价和最高价")
    if not isinstance(require_breakout_open_below_prior_mid, bool):
        raise ValueError("确认日开盘低于前一日中点必须是布尔值")
    if require_breakout_open_below_prior_mid and (
        open_ is None or high is None or low is None
        or len(open_) != len(close) or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日开盘低于前一日中点时必须提供与收盘等长的开盘价、最高价和最低价")
    if not isinstance(require_breakout_low_above_prior_low, bool):
        raise ValueError("确认日最低价高于前一日最低价必须是布尔值")
    if require_breakout_low_above_prior_low and (low is None or len(low) != len(close)):
        raise ValueError("要求确认日最低价高于前一日最低价时必须提供与收盘等长的最低价")
    if not isinstance(require_breakout_range_below_prior, bool):
        raise ValueError("确认日振幅小于前一日必须是布尔值")
    if require_breakout_range_below_prior and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日振幅小于前一日时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_range_above_prior, bool):
        raise ValueError("确认日振幅大于前一日必须是布尔值")
    if require_breakout_range_above_prior and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日振幅大于前一日时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_inside_bar, bool):
        raise ValueError("确认日内包线必须是布尔值")
    if require_breakout_inside_bar and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日是前一日内包线时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_outside_bar, bool):
        raise ValueError("确认日外包线必须是布尔值")
    if require_breakout_outside_bar and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日是前一日外包线时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_higher_high_and_higher_low, bool):
        raise ValueError("确认日同时抬高最高价和最低价必须是布尔值")
    if require_breakout_higher_high_and_higher_low and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日同时抬高最高价和最低价时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_lower_high_and_lower_low, bool):
        raise ValueError("确认日同时降低最高价和最低价必须是布尔值")
    if require_breakout_lower_high_and_lower_low and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日同时降低最高价和最低价时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_body_above_prior, bool):
        raise ValueError("确认日实体大于前一日必须是布尔值")
    if require_breakout_body_above_prior and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日实体大于前一日时必须提供与收盘等长的开盘价")
    if not isinstance(require_breakout_body_below_prior, bool):
        raise ValueError("确认日实体小于前一日必须是布尔值")
    if require_breakout_body_below_prior and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日实体小于前一日时必须提供与收盘等长的开盘价")
    if not isinstance(require_breakout_close_above_prior_mid, bool):
        raise ValueError("确认日收盘高于前一日中点必须是布尔值")
    if require_breakout_close_above_prior_mid and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日收盘高于前一日中点时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_close_below_prior_mid, bool):
        raise ValueError("确认日收盘低于前一日中点必须是布尔值")
    if require_breakout_close_below_prior_mid and (
        high is None or low is None or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日收盘低于前一日中点时必须提供与收盘等长的最高价和最低价")
    if not isinstance(require_breakout_body_at_least_half_range, bool):
        raise ValueError("确认日实体至少达到当天振幅一半必须是布尔值")
    if require_breakout_body_at_least_half_range and (
        open_ is None or high is None or low is None
        or len(open_) != len(close) or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日实体至少达到当天振幅一半时必须提供与收盘等长的开盘价、最高价和最低价")
    if not isinstance(require_breakout_lower_shadow_above_upper, bool):
        raise ValueError("确认日下影线大于上影线必须是布尔值")
    if require_breakout_lower_shadow_above_upper and (
        open_ is None or high is None or low is None
        or len(open_) != len(close) or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日下影线大于上影线时必须提供与收盘等长的开盘价、最高价和最低价")
    if not isinstance(require_breakout_upper_shadow_above_lower, bool):
        raise ValueError("确认日上影线大于下影线必须是布尔值")
    if require_breakout_upper_shadow_above_lower and (
        open_ is None or high is None or low is None
        or len(open_) != len(close) or len(high) != len(close) or len(low) != len(close)
    ):
        raise ValueError("要求确认日上影线大于下影线时必须提供与收盘等长的开盘价、最高价和最低价")
    if not isinstance(require_breakout_close_equals_high, bool):
        raise ValueError("确认日收盘等于最高价必须是布尔值")
    if require_breakout_close_equals_high and (high is None or len(high) != len(close)):
        raise ValueError("要求确认日收盘等于最高价时必须提供与收盘等长的最高价")
    if not isinstance(require_breakout_body_at_least_1_5x_prior, bool):
        raise ValueError("确认日实体至少达到前一日 1.5 倍必须是布尔值")
    if require_breakout_body_at_least_1_5x_prior and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日实体至少达到前一日 1.5 倍时必须提供与收盘等长的开盘价")
    if require_bullish_breakout and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日收阳时必须提供与收盘等长的开盘价")
    if not isinstance(require_bearish_breakout, bool):
        raise ValueError("确认日阴线确认必须是布尔值")
    if require_bearish_breakout and (open_ is None or len(open_) != len(close)):
        raise ValueError("要求确认日收阴时必须提供与收盘等长的开盘价")
    if min_anchor_gap_bars is not None and (
        isinstance(min_anchor_gap_bars, bool) or not isinstance(min_anchor_gap_bars, int) or min_anchor_gap_bars < 1
    ):
        raise ValueError("相邻锚点至少隔开的根数必须是正整数")
    n, out = len(close), []
    for j in range(3, len(piv)):
        four = piv[j - 3:j + 1]
        if min_anchor_gap_bars is not None:
            idxs = [int(p["idx"]) for p in four]
            if any(idxs[i + 1] - idxs[i] < min_anchor_gap_bars for i in range(3)):
                continue
        x0, x1 = four[0]["idx"], four[-1]["idx"]
        t0 = four[-1]["conf"]
        if out and t0 <= out[-1]["end"]:
            # 活跃形态已有边界时，后续峰谷用来验证这组边界。形态作废当天可建立新形态。
            previous = out[-1]
            if t0 < previous["end"] or previous["outcome"] != "changed":
                continue
        if x1 - x0 < min_span_bars or x1 - x0 > max_span_bars:
            continue
        a, b = [p for p in four if p["kind"] == "P"]
        d, e = [p for p in four if p["kind"] == "V"]
        shared_start = max(a["idx"], d["idx"])
        shared_span = x1 - shared_start
        if shared_span < TRIANGLE_MIN_SHARED_BARS or 2 * shared_span < x1 - x0:
            continue
        if edge_slack < 0:
            raise ValueError("边界容差不能为负")
        if not (b["price"] <= a["price"] * (1 + edge_slack) and e["price"] >= d["price"] * (1 - edge_slack)):
            continue
        up_slope = (b["price"] - a["price"]) / (b["idx"] - a["idx"])
        lo_slope = (e["price"] - d["price"]) / (e["idx"] - d["idx"])
        # 默认不分类。打开后只留上升三角：下沿抬高，上沿跌幅不超过给定百分比。
        # 后峰仍不得高出前峰超过边界容差。不够的四点组合不成立，后面的峰谷可以另组。
        if ascending_flat_pct is not None and not (
            e["price"] > d["price"] and b["price"] + 1e-12 >= a["price"] * (1 - ascending_flat_pct)
        ):
            continue
        # 打开后只留下降三角：上沿下降，下沿涨幅不超过给定百分比。
        # 后谷仍不得低于前谷超过边界容差。
        if descending_flat_pct is not None and not (
            b["price"] < a["price"] and e["price"] <= d["price"] * (1 + descending_flat_pct) + 1e-12
        ):
            continue
        # 默认不区分对称、上升、下降。打开后，较陡一边的斜率绝对值不得超过较缓一边的该倍数。
        # 一边几乎走平就不算对称，这组边界不成立，后面的峰谷可以另组三角形。
        if max_slope_balance is not None:
            steep = max(abs(up_slope), abs(lo_slope))
            flat = min(abs(up_slope), abs(lo_slope))
            if flat <= 0 or steep / flat > max_slope_balance + 1e-12:
                continue
        upper = lambda x, a=a, s=up_slope: a["price"] + s * (x - a["idx"])  # noqa: E731
        lower = lambda x, d=d, s=lo_slope: d["price"] + s * (x - d["idx"])  # noqa: E731
        w0, w1 = upper(shared_start) - lower(shared_start), upper(x1) - lower(x1)
        if not (w0 > 0 and 0 < w1 <= 0.6 * w0):
            continue
        # 首峰到首谷的波幅远超两边形成后的宽度，说明更早的锚点可能属于前一段行情。
        first_swing = abs(a["price"] - d["price"])
        if first_swing > TRIANGLE_MAX_FIRST_SWING_RATIO * w0:
            continue
        apex = x1 + w1 / (lo_slope - up_slope)
        if t0 >= apex:
            continue
        # 默认只要确认日还没到顶点。打开后，两轨相交至少还要这么多根，马上收口的不算。
        if min_bars_to_apex is not None and apex - t0 < min_bars_to_apex:
            continue
        # 打开后，第四个锚点确认时上下沿高度占收盘的比例必须落在给定区间。太扁或太高都不成立。
        if min_height_pct is not None or max_height_pct is not None:
            spot = float(close[t0])
            gap = float(upper(t0) - lower(t0))
            height = gap / spot if spot > 0 else -1.0
            if not np.isfinite(height) or (min_height_pct is not None and height < min_height_pct) or (
                max_height_pct is not None and height > max_height_pct
            ):
                continue
        forming_days = np.arange(shared_start, t0 + 1)
        forming_closes = close[shared_start:t0 + 1]
        if (np.any(forming_closes > upper(forming_days) * (1 + TRIANGLE_BREAK_PCT))
                or np.any(forming_closes < lower(forming_days) * (1 - TRIANGLE_BREAK_PCT))):
            continue
        # 默认只约束收盘。打开后，形成期内最高价和最低价也不得偏离上下沿超过同一百分比。
        # 超限的四点组合不成立，后面的峰谷可以组成另一个三角形。突破日本身不在这段里。
        if max_rail_deviation_pct is not None:
            if max_rail_deviation_pct < 0:
                raise ValueError("价格偏离上下沿的上限不能为负")
            if high is None or low is None or len(high) != n or len(low) != n:
                raise ValueError("限制价格偏离上下沿时必须提供与收盘等长的最高价和最低价")
            forming_high = high[shared_start:t0 + 1]
            forming_low = low[shared_start:t0 + 1]
            if (np.any(~np.isfinite(forming_high)) or np.any(~np.isfinite(forming_low))
                    or np.any(forming_high > upper(forming_days) * (1 + max_rail_deviation_pct))
                    or np.any(forming_low < lower(forming_days) * (1 - max_rail_deviation_pct))):
                continue
        # 默认不看量。打开后，两边重叠到第四个锚点确认的这段均量，不得超过紧挨在前面、等长的一段均量乘以该倍数。
        # 只用到确认日为止的成交量，不含之后的突破日。历史不够、量缺失或更响的组合不成立，后面的峰谷可以另组。
        if max_formation_volume_ratio is not None:
            length = t0 - shared_start + 1
            if length < 2 or shared_start < length:
                continue
            forming_volume = volume[shared_start:t0 + 1]
            prior_volume = volume[shared_start - length:shared_start]
            if (np.any(~np.isfinite(forming_volume)) or np.any(~np.isfinite(prior_volume))
                    or np.any(forming_volume < 0) or np.any(prior_volume < 0)):
                continue
            prior_mean = float(prior_volume.mean())
            if prior_mean <= 0 or float(forming_volume.mean()) > max_formation_volume_ratio * prior_mean + 1e-9:
                continue
        # 默认不比前后半段。打开后，形成期后半段均量不得超过前半段均量乘以该倍数。
        # 只用到第四个锚点确认，不含突破日。后半段更响的组合不成立，后面的峰谷可以另组。
        if max_formation_half_volume_ratio is not None:
            length = t0 - shared_start + 1
            if length < 2:
                continue
            forming_volume = volume[shared_start:t0 + 1]
            if np.any(~np.isfinite(forming_volume)) or np.any(forming_volume < 0):
                continue
            midpoint = length // 2
            first_mean = float(forming_volume[:midpoint].mean())
            second_mean = float(forming_volume[midpoint:].mean())
            if first_mean <= 0 or second_mean > max_formation_half_volume_ratio * first_mean + 1e-9:
                continue
        formation_mean = None
        if min_breakout_formation_volume_ratio is not None:
            # 形成期到第四个锚点确认为止，不含之后的突破确认日。
            length = t0 - shared_start + 1
            if length < 2:
                continue
            forming_volume = volume[shared_start:t0 + 1]
            if np.any(~np.isfinite(forming_volume)) or np.any(forming_volume < 0):
                continue
            formation_mean = float(forming_volume.mean())
            if formation_mean <= 0:
                continue
        item = {"pivots": four, "start": x0, "upper_start": a["idx"], "lower_start": d["idx"],
                "detected": t0, "stop": e["price"] * (1 - BREAK_PCT),
                "upper": upper, "lower": lower, "width_ratio": w1 / w0, "direction": None, "entry": None}
        next_pivot, bound = j + 1, min(t0 + WAIT_BARS, int(apex))
        last = min(bound, n - 1)
        up_break = TRIANGLE_BREAK_PCT if min_up_break_pct is None else min_up_break_pct
        for t in range(t0 + 1, last + 1):
            # 默认收盘越过上沿 0.5% 就确认。打开后只抬高这一档，形成期约束和向下跌破仍用 0.5%。
            if close[t] > upper(t) * (1 + up_break):
                # 默认不看均线。打开后，这天收盘高出此前 20 根（含当天）均线太多，就不当确认，继续等后面的一天。
                if max_close_above_ma_pct is not None and not _close_within_ma(close, t, max_close_above_ma_pct):
                    continue
                # 默认不看区间位置。打开后，收盘已经落在近 20 日高低区间的过高处，就不当确认，继续等。
                if max_close_range_position is not None and not _close_inside_recent_range(
                    high, low, close, t, max_close_range_position
                ):
                    continue
                # 默认不看确认日量。打开后，成交量低于此前 10 根均量的该倍数，就不当确认，继续等。
                if min_breakout_volume_ratio is not None and not _breakout_not_below_average(
                    volume, t, min_breakout_volume_ratio
                ):
                    continue
                # 默认不和形成期比量。打开后，这一天低于形成期均量的该倍数，就不当确认，继续等。
                if formation_mean is not None:
                    current = float(volume[t])
                    if (not np.isfinite(current) or current < 0
                            or current + 1e-9 < min_breakout_formation_volume_ratio * formation_mean):
                        continue
                # 默认不看均线排列。打开后，5 日不高于 10 日或 10 日不高于 20 日，就不当确认，继续等。
                if require_breakout_ma_stack and not _moving_averages_stacked(close, t):
                    continue
                # 默认不看均线方向。打开后，5、10、20 日任一条没有高于 5 根之前，就不当确认，继续等。
                if require_breakout_ma_slopes and not _moving_averages_rising(close, t):
                    continue
                # 默认不看阴阳。打开后，收盘不高于开盘的当天不算确认，继续等。
                if require_bullish_breakout and not _close_above_open(open_, close, t):
                    continue
                # 默认不要求阴线。打开后，收盘不低于开盘的当天不算确认，继续等。相等也不算通过。
                if require_bearish_breakout and not _close_below_open(open_, close, t):
                    continue
                # 默认不和前一日收盘比。打开后，收盘不高于前一日的当天不算确认，继续等。
                if require_higher_breakout_close and not _close_above_prior(close, t):
                    continue
                # 默认不要求收低。打开后，收盘不低于前一日的当天不算确认，继续等。相等也不算通过。
                if require_lower_breakout_close and not _close_below_prior(close, t):
                    continue
                # 默认不和前一日最低价比。打开后，最低价跌破前一日的当天不算确认，继续等。
                if require_breakout_low_hold and not _low_not_below_prior(low, t):
                    continue
                # 默认不看收盘在当天振幅里的位置。打开后，收在下半部的当天不算确认，继续等。
                if require_breakout_close_upper_half and not _close_in_upper_half(high, low, close, t):
                    continue
                # 默认不看上影线。打开后，上影线长于实体的当天不算确认，继续等。
                if require_breakout_upper_shadow_within_body and not _upper_shadow_within_body(open_, high, close, t):
                    continue
                # 默认不看下影线。打开后，下影线短于实体的当天不算确认，继续等。
                if require_breakout_lower_shadow_covers_body and not _lower_shadow_covers_body(open_, low, close, t):
                    continue
                # 默认不和前一日成交量比。打开后，成交量不高于前一日的当天不算确认，继续等。
                if require_breakout_volume_above_prior and not _volume_above_prior(volume, t):
                    continue
                # 默认不要求缩于前一日。打开后，成交量不低于前一日的当天不算确认，继续等。
                if require_breakout_volume_below_prior and not _volume_below_prior(volume, t):
                    continue
                # 默认不和前一日最高价比。打开后，收盘不高于前一日最高价的当天不算确认，继续等。
                if require_breakout_close_above_prior_high and not _close_above_prior_high(high, close, t):
                    continue
                # 默认不比前后两日最高价。打开后，最高价不高于前一日的当天不算确认，继续等。
                if require_breakout_high_above_prior_high and not _high_above_prior_high(high, t):
                    continue
                # 默认不要求最高价低于前一日最高价。打开后，最高价不低于前一日的当天不算确认，继续等。相等也不算通过。
                if require_breakout_high_below_prior_high and not _high_below_prior_high(high, t):
                    continue
                # 默认不要求向上跳空。打开后，开盘不高于前一日收盘的当天不算确认，继续等。
                if require_breakout_open_above_prior_close and not _open_above_prior_close(open_, close, t):
                    continue
                # 默认不要求向下跳空。打开后，开盘不低于前一日收盘的当天不算确认，继续等。相等也不算通过。
                if require_breakout_open_below_prior_close and not _open_below_prior_close(open_, close, t):
                    continue
                # 默认不要求缺口不回补。打开后，最低价不高于前一日收盘的当天不算确认，继续等。
                if require_breakout_low_above_prior_close and not _low_above_prior_close(low, close, t):
                    continue
                # 默认不和前一日开盘比。打开后，收盘不高于前一日开盘的当天不算确认，继续等。
                if require_breakout_close_above_prior_open and not _close_above_prior_open(open_, close, t):
                    continue
                # 默认不要求收盘低于前一日开盘。打开后，收盘不低于前一日开盘的当天不算确认，继续等。相等也不算通过。
                if require_breakout_close_below_prior_open and not _close_below_prior_open(open_, close, t):
                    continue
                # 默认不比前后两日开盘。打开后，开盘不高于前一日开盘的当天不算确认，继续等。
                if require_breakout_open_above_prior_open and not _open_above_prior_open(open_, t):
                    continue
                # 默认不要求开盘低于前一日开盘。打开后，开盘不低于前一日开盘的当天不算确认，继续等。相等也不算通过。
                if require_breakout_open_below_prior_open and not _open_below_prior_open(open_, t):
                    continue
                # 默认不和前一日开盘比最低价。打开后，最低价不高于前一日开盘的当天不算确认，继续等。
                if require_breakout_low_above_prior_open and not _low_above_prior_open(low, open_, t):
                    continue
                # 默认不和前一日开盘比最高价。打开后，最高价不高于前一日开盘的当天不算确认，继续等。
                if require_breakout_high_above_prior_open and not _high_above_prior_open(high, open_, t):
                    continue
                # 默认不要求最高价低于前一日开盘。打开后，最高价不低于前一日开盘的当天不算确认，继续等。相等也不算通过。
                if require_breakout_high_below_prior_open and not _high_below_prior_open(high, open_, t):
                    continue
                # 默认不和前一日最低价比开盘。打开后，开盘不高于前一日最低价的当天不算确认，继续等。
                if require_breakout_open_above_prior_low and not _open_above_prior_low(open_, low, t):
                    continue
                # 默认不要求开盘低于前一日最低价。打开后，开盘不低于前一日最低价的当天不算确认，继续等。相等也不算通过。
                if require_breakout_open_below_prior_low and not _open_below_prior_low(open_, low, t):
                    continue
                # 默认不和前一日最低价比收盘。打开后，收盘不高于前一日最低价的当天不算确认，继续等。
                if require_breakout_close_above_prior_low and not _close_above_prior_low(close, low, t):
                    continue
                # 默认不要求收盘低于前一日最低价。打开后，收盘不低于前一日最低价的当天不算确认，继续等。相等也不算通过。
                if require_breakout_close_below_prior_low and not _close_below_prior_low(close, low, t):
                    continue
                # 默认不和前一日最低价比最高价。打开后，最高价不高于前一日最低价的当天不算确认，继续等。
                if require_breakout_high_above_prior_low and not _high_above_prior_low(high, low, t):
                    continue
                # 默认不和前一日收盘比最高价。打开后，最高价不高于前一日收盘的当天不算确认，继续等。
                if require_breakout_high_above_prior_close and not _high_above_prior_close(high, close, t):
                    continue
                # 默认不要求最高价低于前一日收盘。打开后，最高价不低于前一日收盘的当天不算确认，继续等。相等也不算通过。
                if require_breakout_high_below_prior_close and not _high_below_prior_close(high, close, t):
                    continue
                # 默认不和前一日最高价比开盘。打开后，开盘不高于前一日最高价的当天不算确认，继续等。
                if require_breakout_open_above_prior_high and not _open_above_prior_high(open_, high, t):
                    continue
                # 默认不要求开盘低于前一日最高价。打开后，开盘不低于前一日最高价的当天不算确认，继续等。相等也不算通过。
                if require_breakout_open_below_prior_high and not _open_below_prior_high(open_, high, t):
                    continue
                # 默认不要求开盘低于前一日中点。打开后，开盘不低于前一日中点的当天不算确认，继续等。相等也不算通过。
                if require_breakout_open_below_prior_mid and not _open_below_prior_mid(open_, high, low, t):
                    continue
                # 默认不比前后两日最低价谁更高。打开后，最低价不高于前一日最低价的当天不算确认，继续等。相等不算通过。
                if require_breakout_low_above_prior_low and not _low_above_prior_low(low, t):
                    continue
                # 默认不比前后两日振幅。打开后，振幅不小于前一日的当天不算确认，继续等。相等不算通过。
                if require_breakout_range_below_prior and not _range_below_prior(high, low, t):
                    continue
                # 默认不比前后两日振幅谁更大。打开后，振幅不大于前一日的当天不算确认，继续等。相等不算通过。
                if require_breakout_range_above_prior and not _range_above_prior(high, low, t):
                    continue
                # 默认不要求内包。打开后，不是前一日内包线的当天不算确认，继续等。最高价或最低价任一相等都不算通过。
                if require_breakout_inside_bar and not _inside_bar(high, low, t):
                    continue
                # 默认不要求外包。打开后，不是前一日外包线的当天不算确认，继续等。最高价或最低价任一相等都不算通过。
                if require_breakout_outside_bar and not _outside_bar(high, low, t):
                    continue
                # 默认不要求同时抬高。打开后，最高价或最低价没有同时严格高于前一日的当天不算确认，继续等。
                if require_breakout_higher_high_and_higher_low and not _higher_high_and_higher_low(high, low, t):
                    continue
                # 默认不要求同时降低。打开后，最高价或最低价没有同时严格低于前一日的当天不算确认，继续等。
                if require_breakout_lower_high_and_lower_low and not _lower_high_and_lower_low(high, low, t):
                    continue
                # 默认不比前后两日实体。打开后，实体不大于前一日的当天不算确认，继续等。相等不算通过。阴线按绝对值计算。
                if require_breakout_body_above_prior and not _body_above_prior(open_, close, t):
                    continue
                # 默认不比前后两日实体谁更小。打开后，实体不小于前一日的当天不算确认，继续等。相等不算通过。阴线按绝对值计算。
                if require_breakout_body_below_prior and not _body_below_prior(open_, close, t):
                    continue
                # 默认不比前一日高低点中点。打开后，收盘不高于该中点的当天不算确认，继续等。相等不算通过。
                if require_breakout_close_above_prior_mid and not _close_above_prior_mid(high, low, close, t):
                    continue
                # 默认不要求收盘低于前一日中点。打开后，收盘不低于该中点的当天不算确认，继续等。相等也不算通过。
                if require_breakout_close_below_prior_mid and not _close_below_prior_mid(high, low, close, t):
                    continue
                # 默认不比当天实体和振幅。打开后，实体不到当天振幅一半的当天不算确认，继续等。恰好一半算通过。振幅为 0 不通过。
                if require_breakout_body_at_least_half_range and not _body_at_least_half_range(open_, high, low, close, t):
                    continue
                # 默认不比上下影线谁更长。打开后，下影线不大于上影线的当天不算确认，继续等。相等不算通过。
                if require_breakout_lower_shadow_above_upper and not _lower_shadow_above_upper(open_, high, low, close, t):
                    continue
                # 默认不比上影线是否长于下影线。打开后，上影线不大于下影线的当天不算确认，继续等。相等不算通过。
                if require_breakout_upper_shadow_above_lower and not _upper_shadow_above_lower(open_, high, low, close, t):
                    continue
                # 默认不要求收在最高价。打开后，收盘低于最高价的当天不算确认，继续等。
                if require_breakout_close_equals_high and not _close_equals_high(high, close, t):
                    continue
                # 默认不收紧到 1.5 倍。打开后，实体不到前一日 1.5 倍的当天不算确认，继续等。恰好 1.5 倍算通过。
                if require_breakout_body_at_least_1_5x_prior and not _body_at_least_1_5x_prior(open_, close, t):
                    continue
                item.update(outcome="up", end=t, direction="up", entry=t if close[t] >= item["stop"] else None)
                break
            if close[t] < lower(t) * (1 - TRIANGLE_BREAK_PCT):
                item.update(outcome="down", end=t, direction="down")
                break
            while next_pivot < len(piv) and piv[next_pivot]["conf"] <= t:
                p = piv[next_pivot]
                is_peak = p["kind"] == "P"
                edge = (upper if is_peak else lower)(p["idx"])
                gap = (p["price"] - edge) / edge
                if (gap if is_peak else -gap) > TRIANGLE_BREAK_PCT:
                    item.update(outcome="changed", end=t)
                    break
                if abs(gap) <= TRIANGLE_BREAK_PCT:
                    item["pivots"].append(p)
                next_pivot += 1
            if item.get("outcome") == "changed":
                break
        else:
            item.update(outcome="active" if bound > n - 1 else "expired", end=last)
        out.append(item)
    return out


def _non_overlapping(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从最近的开始，保留区间互不重叠的形态：相邻的四点组合大量共用峰谷点，全画出来会叠成一团。"""
    kept: list[dict[str, Any]] = []
    for item in sorted(items, key=lambda x: (x["end"], x["start"]), reverse=True):
        if all(item["end"] < k["start"] or item["start"] > k["end"] for k in kept):
            kept.append(item)
        if len(kept) >= MAX_DRAWN:
            break
    return sorted(kept, key=lambda x: x["start"])


def detect_chart_patterns(bars: pd.DataFrame, dates: list[str]) -> dict[str, Any]:
    """图上标注用：bars 为已清洗、只含已收盘 K 线的行情，dates 与其逐根对应。"""
    empty = {"version": PATTERN_VERSION, "note": PATTERN_NOTE, "w_bottoms": [], "triangles": []}
    if len(bars) < 30:
        return empty
    close = bars["close"].to_numpy(dtype=float)
    piv = pattern_pivots(bars)

    def point(p: dict[str, Any], role: str) -> dict[str, Any]:
        return {"date": dates[p["idx"]], "price": round(float(p["price"]), 3), "role": role}

    w_items = []
    for w in _non_overlapping(find_w_bottoms(piv, close)):
        p0, v1, p1, v2 = w["pivots"]
        points = [point(p0, "前高"), point(v1, "第一底"), point(p1, "颈线"), point(v2, "第二底")]
        if w["b_signal"] is not None:
            points.append({"date": dates[w["b_signal"]], "price": round(float(close[w["b_signal"]]), 3), "role": "突破"})
        w_items.append({
            "points": points,
            "neckline": {"price": round(float(w["neck"]), 3), "start_date": dates[p1["idx"]], "end_date": dates[w["end"]]},
            "stop": round(float(w["stop"]), 3),
            "confirmed_date": dates[w["confirm"]],
            "breakout_date": dates[w["b_signal"]] if w["b_signal"] is not None else None,
            "status": w["outcome"], "status_label": W_STATUS[w["outcome"]],
        })

    t_items = []
    for t in _non_overlapping(find_triangles(piv, close)):
        upper_start, lower_start, end = t["upper_start"], t["lower_start"], t["end"]
        t_items.append({
            "upper": [{"date": dates[upper_start], "price": round(float(t["upper"](upper_start)), 3)},
                      {"date": dates[end], "price": round(float(t["upper"](end)), 3)}],
            "lower": [{"date": dates[lower_start], "price": round(float(t["lower"](lower_start)), 3)},
                      {"date": dates[end], "price": round(float(t["lower"](end)), 3)}],
            "points": [point(p, "峰" if p["kind"] == "P" else "谷") for p in t["pivots"]],
            "detected_date": dates[t["detected"]],
            "breakout_date": dates[end] if t["direction"] else None,
            "direction": t["direction"],
            "stop": round(float(t["stop"]), 3),
            "width_ratio": round(float(t["width_ratio"]), 3),
            "status": t["outcome"], "status_label": TRIANGLE_STATUS[t["outcome"]],
        })
    return {**empty, "w_bottoms": w_items, "triangles": t_items,
            "as_of": dates[len(bars) - 1] if dates else None}


def _breakout_not_below_average(volume: np.ndarray, index: int, minimum: float, lookback: int = 10) -> bool:
    """确认日成交量不得低于此前 lookback 根均量的 minimum 倍。均量不含当天。不够或缺失时不放行。"""
    if lookback < 1 or index < 1:
        return False
    history = volume[max(0, index - lookback):index]
    if len(history) < min(5, lookback):
        return False
    if np.any(~np.isfinite(history)) or np.any(history < 0):
        return False
    average = float(history.mean())
    current = float(volume[index])
    if not np.isfinite(current) or current < 0 or average <= 0:
        return False
    return current + 1e-9 >= minimum * average


def confirmation_volume_ratio(bars: pd.DataFrame, index: int, lookback: int = 10) -> float | None:
    """确认日成交量除以确认日之前 lookback 根的均量。

    均量不含确认日本身，与精准线突破量比同一口径。历史不足、成交量缺失或均量为 0 时返回 None，
    调用方不得把缺失当成放量通过。
    """
    if lookback < 1 or index < 1 or index >= len(bars):
        return None
    volume = bars["volume"].astype(float)
    history = volume.iloc[max(0, index - lookback):index]
    if len(history) < min(5, lookback):
        return None
    current = float(volume.iloc[index])
    average = float(history.mean())
    if not np.isfinite(current) or current < 0 or not np.isfinite(average) or average <= 0:
        return None
    return current / average


def _rail_touches(pivots: list[dict[str, Any]]) -> tuple[int, int]:
    """突破前已经被收进边界的峰、谷个数。确认日当天才确认的新点还不在这张表里。"""
    peaks = sum(1 for pivot in pivots if pivot["kind"] == "P")
    valleys = sum(1 for pivot in pivots if pivot["kind"] == "V")
    return peaks, valleys


def triangle_up_breakouts(
    bars: pd.DataFrame,
    min_touches_per_side: int = TRIANGLE_MIN_TOUCHES_PER_SIDE,
    edge_slack: float = TRIANGLE_EDGE_SLACK,
    max_rail_deviation_pct: float | None = None,
    min_span_bars: int = 0,
    max_span_bars: int = TRIANGLE_MAX_SPAN_BARS,
    max_slope_balance: float | None = None,
    min_bars_to_apex: int | None = None,
    ascending_flat_pct: float | None = None,
    descending_flat_pct: float | None = None,
    min_height_pct: float | None = None,
    max_height_pct: float | None = None,
    max_formation_volume_ratio: float | None = None,
    max_formation_half_volume_ratio: float | None = None,
    max_close_above_ma_pct: float | None = None,
    max_close_range_position: float | None = None,
    min_breakout_volume_ratio: float | None = None,
    min_breakout_formation_volume_ratio: float | None = None,
    require_breakout_ma_stack: bool = False,
    require_breakout_ma_slopes: bool = False,
    min_up_break_pct: float | None = None,
    require_bullish_breakout: bool = False,
    require_bearish_breakout: bool = False,
    require_higher_breakout_close: bool = False,
    require_lower_breakout_close: bool = False,
    require_breakout_low_hold: bool = False,
    require_breakout_close_upper_half: bool = False,
    require_breakout_upper_shadow_within_body: bool = False,
    require_breakout_lower_shadow_covers_body: bool = False,
    require_breakout_volume_above_prior: bool = False,
    require_breakout_volume_below_prior: bool = False,
    require_breakout_close_above_prior_high: bool = False,
    require_breakout_high_above_prior_high: bool = False,
    require_breakout_high_below_prior_high: bool = False,
    require_breakout_open_above_prior_close: bool = False,
    require_breakout_open_below_prior_close: bool = False,
    require_breakout_low_above_prior_close: bool = False,
    require_breakout_close_above_prior_open: bool = False,
    require_breakout_close_below_prior_open: bool = False,
    require_breakout_open_above_prior_open: bool = False,
    require_breakout_open_below_prior_open: bool = False,
    require_breakout_low_above_prior_open: bool = False,
    require_breakout_high_above_prior_open: bool = False,
    require_breakout_high_below_prior_open: bool = False,
    require_breakout_open_above_prior_low: bool = False,
    require_breakout_open_below_prior_low: bool = False,
    require_breakout_close_above_prior_low: bool = False,
    require_breakout_close_below_prior_low: bool = False,
    require_breakout_high_above_prior_low: bool = False,
    require_breakout_high_above_prior_close: bool = False,
    require_breakout_high_below_prior_close: bool = False,
    require_breakout_open_above_prior_high: bool = False,
    require_breakout_open_below_prior_high: bool = False,
    require_breakout_open_below_prior_mid: bool = False,
    require_breakout_low_above_prior_low: bool = False,
    require_breakout_range_below_prior: bool = False,
    require_breakout_range_above_prior: bool = False,
    require_breakout_inside_bar: bool = False,
    require_breakout_outside_bar: bool = False,
    require_breakout_higher_high_and_higher_low: bool = False,
    require_breakout_lower_high_and_lower_low: bool = False,
    require_breakout_body_above_prior: bool = False,
    require_breakout_body_below_prior: bool = False,
    require_breakout_close_above_prior_mid: bool = False,
    require_breakout_close_below_prior_mid: bool = False,
    require_breakout_body_at_least_half_range: bool = False,
    require_breakout_lower_shadow_above_upper: bool = False,
    require_breakout_upper_shadow_above_lower: bool = False,
    require_breakout_close_equals_high: bool = False,
    require_breakout_body_at_least_1_5x_prior: bool = False,
    min_anchor_gap_bars: int | None = None,
) -> list[dict[str, Any]]:
    """向上突破的确认日。每个形态最多一笔，确认日是收盘越过上沿的那一根。

    默认上下沿各 2 个触点就够，与现行扫描一致。`min_touches_per_side=3` 时，
    突破之前上沿至少还要被一个峰、下沿至少还要被一个谷确认贴住，否则这次收盘突破不算这个形态。
    触点只计确认日早于突破检查的点，不看突破日之后的峰谷。
    `max_rail_deviation_pct` 默认关闭。打开后，形成期内最高价高出上沿、最低价低于下沿
    不得超过这个百分比，否则这组边界不成立。
    四个锚点的跨度默认不超过 100 根。`min_span_bars` / `max_span_bars` 用来改这个窗口。
    `max_slope_balance` 默认关闭。打开后只保留两边斜率绝对值相差不超过该倍数的对称三角。
    `min_bars_to_apex` 默认关闭。打开后，第四个锚点确认时，两轨相交至少还要这么多根。
    `ascending_flat_pct` 默认关闭。打开后只留上升三角：下沿抬高，上沿跌幅不超过该比例。
    `descending_flat_pct` 默认关闭。打开后只留下降三角：上沿下降，下沿涨幅不超过该比例。
    `min_height_pct` / `max_height_pct` 默认关闭。打开后，第四个锚点确认时上下沿高度占收盘的比例必须落在这个区间。
    `max_formation_volume_ratio` 默认关闭。打开后，形成期均量不得超过前一段等长均量的该倍数。这不是确认日放量。
    `max_formation_half_volume_ratio` 默认关闭。打开后，形成期后半段均量不得超过前半段均量的该倍数。这不是和突破前一段比。
    `max_close_above_ma_pct` 默认关闭。打开后，突破确认日收盘不得高出截至当天的 20 日均线超过该比例。更高的当天继续等。
    `max_close_range_position` 默认关闭。打开后，确认日收盘在近 20 日高低区间中的位置不得超过该值。0.80 表示不得落在上 20%。
    `min_breakout_volume_ratio` 默认关闭。打开后，确认日成交量不得低于此前 10 根均量的该倍数。1.0 表示不得低于均量。这不是 1.5 倍放量。
    `min_breakout_formation_volume_ratio` 默认关闭。打开后，确认日成交量不得低于形成期均量的该倍数。形成期到第四个锚点确认为止，不含突破日。1.2 表示至少是形成期均量的 1.2 倍。
    `require_breakout_ma_stack` 默认关闭。打开后，确认日 5 日均线必须高于 10 日、10 日高于 20 日。三条都只用截至当天的收盘。排不好的当天继续等。这不是收盘不得高出 20 日均线 10%。
    `require_breakout_ma_slopes` 默认关闭。打开后，确认日 5、10、20 日均线都要高于各自 5 根之前。三条都只用截至当天的收盘。有一条没抬高的当天继续等。这不是短均线在上。
    `min_up_break_pct` 默认关闭，向上确认仍是收盘越过上沿 0.5%。打开后只抬高这一档最小越过幅度。不够的当天继续等。形成期是否守在轨道内、向下跌破仍用 0.5%。这不是收盘不得高于上沿 3.5%。
    `require_bullish_breakout` 默认关闭。打开后，确认日收盘必须高于开盘。收盘不高于开盘的当天继续等。相等也不算通过。
    `require_bearish_breakout` 默认关闭。打开后，确认日收盘必须严格低于开盘。收盘不低于开盘的当天继续等。相等也不算通过。这是阳线确认的反向。
    `require_higher_breakout_close` 默认关闭。打开后，确认日收盘必须高于前一日收盘。不高于的当天继续等。相等也不算通过。这不是阳线确认。
    `require_lower_breakout_close` 默认关闭。打开后，确认日收盘必须严格低于前一日收盘。不低于的当天继续等。相等也不算通过。这是收盘高于前一日的反向，不是阴线确认。
    `require_breakout_low_hold` 默认关闭。打开后，确认日最低价不得低于前一日最低价。相等算守住。跌破的当天继续等。这不是收盘高于前一日。
    `require_breakout_close_upper_half` 默认关闭。打开后，确认日收盘不得低于最低价加上高低差的一半。中点算上半部。收在下半部的当天继续等。这不是阳线，也不是越过上沿的幅度。
    `require_breakout_upper_shadow_within_body` 默认关闭。打开后，确认日上影线不得超过实体。上影线是最高价减去开盘和收盘里较高的那个，实体是收盘与开盘之差的绝对值。实体为 0 时只有上影线也为 0 才通过。不满足的当天继续等。这不是阳线。
    `require_breakout_lower_shadow_covers_body` 默认关闭。打开后，确认日下影线至少等于实体。下影线是开盘和收盘里较低的那个减去最低价。实体为 0 时下影线不为负即可。短于实体的当天继续等。这不是阳线，也不是上影线。
    `require_breakout_volume_above_prior` 默认关闭。打开后，确认日成交量必须高于前一日。相等也不算通过。不高于的当天继续等。只用确认日及前一日的成交量。这不是相对前 10 日均量，也不是相对形成期均量。
    `require_breakout_volume_below_prior` 默认关闭。打开后，确认日成交量必须低于前一日。相等也不算通过。不低于的当天继续等。只用确认日及前一日的成交量。这不是高于前一日，也不是相对前 10 日均量或形成期均量。
    `require_breakout_close_above_prior_high` 默认关闭。打开后，确认日收盘必须高于前一日最高价。相等也不算通过。不高于的当天继续等。只用确认日收盘和前一日最高价。这不是收盘高于前一日收盘，也不是越过上沿的幅度。
    `require_breakout_high_above_prior_high` 默认关闭。打开后，确认日最高价必须高于前一日最高价。相等也不算通过。不高于的当天继续等。只用确认日及前一日的最高价。这不是收盘高于前一日最高价。
    `require_breakout_high_below_prior_high` 默认关闭。打开后，确认日最高价必须严格低于前一日最高价。相等也不算通过。不低于的当天继续等。只用确认日及前一日的最高价。这是最高价高于前一日最高价的反向，不是同时降低最高价和最低价，也不是开盘低于前一日最高价。
    `require_breakout_open_above_prior_close` 默认关闭。打开后，确认日开盘必须高于前一日收盘。相等也不算通过。不高于的当天继续等。只用确认日开盘和前一日收盘。这不是阳线，也不是收盘高于前一日收盘。
    `require_breakout_open_below_prior_close` 默认关闭。打开后，确认日开盘必须严格低于前一日收盘。相等也不算通过。不低于的当天继续等。只用确认日开盘和前一日收盘。这是开盘高于前一日收盘的反向，不是阴线确认，也不是收盘低于前一日收盘、前一日开盘、前一日最低价或前一日中点。
    `require_breakout_low_above_prior_close` 默认关闭。打开后，确认日最低价必须高于前一日收盘。相等也不算通过。不高于的当天继续等。只用确认日最低价和前一日收盘。这不是开盘跳空，也不是最低价守住前一日最低价。
    `require_breakout_close_above_prior_open` 默认关闭。打开后，确认日收盘必须高于前一日开盘。相等也不算通过。不高于的当天继续等。只用确认日收盘和前一日开盘。这不是收盘高于前一日收盘，也不是阳线。
    `require_breakout_close_below_prior_open` 默认关闭。打开后，确认日收盘必须严格低于前一日开盘。相等也不算通过。不低于的当天继续等。只用确认日收盘和前一日开盘。这是收盘高于前一日开盘的反向，不是阴线确认，也不是收盘低于前一日收盘。
    `require_breakout_open_above_prior_open` 默认关闭。打开后，确认日开盘必须高于前一日开盘。相等也不算通过。不高于的当天继续等。只用确认日及前一日的开盘。这不是开盘高于前一日收盘，也不是收盘高于前一日开盘。
    `require_breakout_open_below_prior_open` 默认关闭。打开后，确认日开盘必须严格低于前一日开盘。相等也不算通过。不低于的当天继续等。只用确认日开盘和前一日开盘。这是开盘高于前一日开盘的反向，不是开盘低于前一日收盘，也不是收盘低于前一日开盘，也不是阴线确认。
    `require_breakout_low_above_prior_open` 默认关闭。打开后，确认日最低价必须高于前一日开盘。相等也不算通过。不高于的当天继续等。只用确认日最低价和前一日开盘。这不是开盘高于前一日开盘，也不是最低价高于前一日收盘。
    `require_breakout_high_above_prior_open` 默认关闭。打开后，确认日最高价必须高于前一日开盘。相等也不算通过。不高于的当天继续等。只用确认日最高价和前一日开盘。这不是最高价高于前一日最高价，也不是最低价高于前一日开盘。
    `require_breakout_high_below_prior_open` 默认关闭。打开后，确认日最高价必须严格低于前一日开盘。相等也不算通过。不低于的当天继续等。只用确认日最高价和前一日开盘。这是最高价高于前一日开盘的反向，不是最高价低于前一日最高价，也不是最高价低于前一日收盘，也不是收盘低于前一日开盘，也不是开盘低于前一日开盘。
    `require_breakout_open_above_prior_low` 默认关闭。打开后，确认日开盘必须高于前一日最低价。相等也不算通过。不高于的当天继续等。只用确认日开盘和前一日最低价。这不是开盘高于前一日开盘，也不是开盘高于前一日收盘。
    `require_breakout_open_below_prior_low` 默认关闭。打开后，确认日开盘必须严格低于前一日最低价。相等也不算通过。不低于的当天继续等。只用确认日开盘和前一日最低价。这是开盘高于前一日最低价的反向，不是开盘低于前一日收盘，也不是开盘低于前一日开盘，也不是收盘低于前一日最低价，也不是阴线确认。
    `require_breakout_close_above_prior_low` 默认关闭。打开后，确认日收盘必须高于前一日最低价。相等也不算通过。不高于的当天继续等。只用确认日收盘和前一日最低价。这不是收盘高于前一日收盘，也不是开盘高于前一日最低价。
    `require_breakout_close_below_prior_low` 默认关闭。打开后，确认日收盘必须严格低于前一日最低价。相等也不算通过。不低于的当天继续等。只用确认日收盘和前一日最低价。这是收盘高于前一日最低价的反向，不是阴线确认，也不是收盘低于前一日收盘或前一日开盘。
    `require_breakout_high_above_prior_low` 默认关闭。打开后，确认日最高价必须高于前一日最低价。相等也不算通过。不高于的当天继续等。只用确认日最高价和前一日最低价。这不是最高价高于前一日最高价，也不是收盘高于前一日最低价。
    `require_breakout_high_above_prior_close` 默认关闭。打开后，确认日最高价必须高于前一日收盘。相等也不算通过。不高于的当天继续等。只用确认日最高价和前一日收盘。这不是最高价高于前一日最高价，也不是最高价高于前一日最低价。
    `require_breakout_high_below_prior_close` 默认关闭。打开后，确认日最高价必须严格低于前一日收盘。相等也不算通过。不低于的当天继续等。只用确认日最高价和前一日收盘。这是最高价高于前一日收盘的反向，不是最高价低于前一日最高价，也不是收盘低于前一日收盘，也不是开盘低于前一日收盘。
    `require_breakout_open_above_prior_high` 默认关闭。打开后，确认日开盘必须高于前一日最高价。相等也不算通过。不高于的当天继续等。只用确认日开盘和前一日最高价。这不是开盘高于前一日收盘，也不是收盘高于前一日最高价。
    `require_breakout_open_below_prior_high` 默认关闭。打开后，确认日开盘必须严格低于前一日最高价。相等也不算通过。不低于的当天继续等。只用确认日开盘和前一日最高价。这是开盘高于前一日最高价的反向，不是开盘低于前一日收盘、前一日开盘或前一日最低价，也不是收盘低于前一日最高价。
    `require_breakout_open_below_prior_mid` 默认关闭。打开后，确认日开盘必须严格低于前一日最高价与最低价的中点。相等也不算通过。中点是（前一日最高价 + 前一日最低价）/ 2。不低于的当天继续等。只用确认日开盘和前一日最高价、最低价。这不是开盘低于前一日收盘、前一日开盘、前一日最低价或前一日最高价，也不是收盘低于前一日中点。
    `require_breakout_low_above_prior_low` 默认关闭。打开后，确认日最低价必须高于前一日最低价。相等也不算通过。不高于的当天继续等。只用确认日最低价和前一日最低价。这不是最低价不得低于前一日，也不是最低价高于前一日收盘。
    `require_breakout_range_below_prior` 默认关闭。打开后，确认日振幅必须小于前一日振幅。相等也不算通过。不小于的当天继续等。只用确认日和前一日的最高价、最低价。这不是成交量低于前一日，也不是收盘位于当天振幅上半部。
    `require_breakout_range_above_prior` 默认关闭。打开后，确认日振幅必须大于前一日振幅。相等也不算通过。不大于的当天继续等。只用确认日和前一日的最高价、最低价。这不是成交量高于前一日，也不是收盘位于当天振幅上半部，也不是振幅小于前一日。
    `require_breakout_inside_bar` 默认关闭。打开后，确认日必须是前一日的内包线：最高价严格低于前一日最高价，并且最低价严格高于前一日最低价。任一相等也不算通过。不满足的当天继续等。只用确认日和前一日的最高价、最低价。这不是振幅小于前一日，也不是最高价高于前一日最高价，也不是最低价高于前一日最低价。
    `require_breakout_outside_bar` 默认关闭。打开后，确认日必须是前一日的外包线：最高价严格高于前一日最高价，并且最低价严格低于前一日最低价。任一相等也不算通过。不满足的当天继续等。只用确认日和前一日的最高价、最低价。这不是振幅大于前一日，也不是只要求最高价高于前一日最高价，也不是只要求最低价低于前一日最低价。
    `require_breakout_higher_high_and_higher_low` 默认关闭。打开后，确认日最高价必须严格高于前一日最高价，并且最低价必须严格高于前一日最低价。任一相等也不算通过。不满足的当天继续等。只用确认日和前一日的最高价、最低价。这不是外包线，也不是内包线，也不是只要求最高价更高，也不是只要求最低价更高。
    `require_breakout_lower_high_and_lower_low` 默认关闭。打开后，确认日最高价必须严格低于前一日最高价，并且最低价必须严格低于前一日最低价。任一相等也不算通过。不满足的当天继续等。只用确认日和前一日的最高价、最低价。这不是内包线，也不是外包线，也不是同时抬高，也不是只要求最高价更低，也不是只要求最低价更低，也不是振幅小于前一日。
    `require_breakout_body_above_prior` 默认关闭。打开后，确认日实体必须严格大于前一日实体。实体是收盘与开盘之差的绝对值，不含上下影线。阴线同样按绝对值计算。相等也不算通过。不满足的当天继续等。只用确认日和前一日的开盘、收盘。这不是振幅大于前一日，也不是阳线确认。
    `require_breakout_body_below_prior` 默认关闭。打开后，确认日实体必须严格小于前一日实体。实体是收盘与开盘之差的绝对值，不含上下影线。阴线同样按绝对值计算。相等也不算通过。不满足的当天继续等。只用确认日和前一日的开盘、收盘。这不是振幅小于前一日，也不是成交量低于前一日，也不是阳线确认，也不是实体大于前一日。
    `require_breakout_close_above_prior_mid` 默认关闭。打开后，确认日收盘必须严格高于前一日最高价与最低价的中点。相等也不算通过。不满足的当天继续等。只用确认日收盘和前一日最高价、最低价。这不是收盘高于前一日收盘，也不是收盘高于前一日最高价，也不是收盘位于当天振幅上半部。
    `require_breakout_close_below_prior_mid` 默认关闭。打开后，确认日收盘必须严格低于前一日最高价与最低价的中点。相等也不算通过。不低于的当天继续等。只用确认日收盘和前一日最高价、最低价。这是收盘高于前一日中点的反向，不是阴线确认，也不是收盘低于前一日收盘、前一日开盘或前一日最低价。
    `require_breakout_body_at_least_half_range` 默认关闭。打开后，确认日实体至少达到当天振幅的一半。实体是收盘与开盘之差的绝对值，振幅是最高价减最低价。恰好一半算通过。当天振幅为 0 时不通过。不满足的当天继续等。只用确认日当天的开高低收。这不是收盘位于当天振幅上半部，也不是上影线不超过实体，也不是阳线确认，也不是实体大于前一日。
    `require_breakout_lower_shadow_above_upper` 默认关闭。打开后，确认日下影线必须严格大于上影线。上影线是最高价减去开盘和收盘里较高的那个，下影线是开盘和收盘里较低的那个减去最低价。相等也不算通过。不满足的当天继续等。只用确认日当天的开高低收。这不是上影线不超过实体，也不是下影线至少等于实体，也不是收盘位于当天振幅上半部，也不是阳线确认。
    `require_breakout_upper_shadow_above_lower` 默认关闭。打开后，确认日上影线必须严格大于下影线。上影线是最高价减去开盘和收盘里较高的那个，下影线是开盘和收盘里较低的那个减去最低价。相等也不算通过。不满足的当天继续等。只用确认日当天的开高低收。这不是上影线不超过实体，也不是下影线至少等于实体，也不是阳线确认，也不是下影线大于上影线。
    `require_breakout_close_equals_high` 默认关闭。打开后，确认日收盘必须等于当天最高价，也就是没有上影线。收盘低于最高价的当天继续等。只用确认日当天的收盘和最高价。这不是上影线不超过实体，也不是收盘位于当天振幅上半部，也不是上影线大于下影线，也不是阳线确认。
    `require_breakout_body_at_least_1_5x_prior` 默认关闭。打开后，确认日实体至少达到前一日实体的 1.5 倍。实体是收盘与开盘之差的绝对值，不含上下影线。阴线同样按绝对值计算。恰好 1.5 倍算通过。前一日实体为 0 时，只有当天实体严格大于 0 才通过。不满足的当天继续等。只用确认日和前一日的开盘、收盘。这不是实体大于前一日，也不是实体小于前一日，也不是振幅比较，也不是阳线确认。
    `min_anchor_gap_bars` 默认关闭。打开后，四个锚点里相邻两个的下标至少相差该根数。3 表示第 1 根和第 4 根可以，第 1 根和第 3 根不行。不够的四点组合不成立，后面的峰谷可以另组。
    """
    if min_touches_per_side < 2:
        raise ValueError("每边触点至少为 2")
    if len(bars) < 30:
        return []
    close = bars["close"].to_numpy(dtype=float)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    needs_volume = (
        max_formation_volume_ratio is not None
        or max_formation_half_volume_ratio is not None
        or min_breakout_volume_ratio is not None
        or min_breakout_formation_volume_ratio is not None
        or require_breakout_volume_above_prior
        or require_breakout_volume_below_prior
    )
    volume = bars["volume"].to_numpy(dtype=float) if needs_volume else None
    opened = bars["open"].to_numpy(dtype=float) if (
        require_bullish_breakout or require_bearish_breakout or require_breakout_upper_shadow_within_body
        or require_breakout_lower_shadow_covers_body
        or require_breakout_open_above_prior_close
        or require_breakout_open_below_prior_close
        or require_breakout_close_above_prior_open
        or require_breakout_close_below_prior_open
        or require_breakout_open_above_prior_open
        or require_breakout_open_below_prior_open
        or require_breakout_low_above_prior_open
        or require_breakout_high_above_prior_open
        or require_breakout_high_below_prior_open
        or require_breakout_open_above_prior_low
        or require_breakout_open_below_prior_low
        or require_breakout_open_above_prior_high
        or require_breakout_open_below_prior_high
        or require_breakout_open_below_prior_mid
        or require_breakout_body_above_prior
        or require_breakout_body_below_prior
        or require_breakout_body_at_least_1_5x_prior
        or require_breakout_body_at_least_half_range
        or require_breakout_lower_shadow_above_upper
        or require_breakout_upper_shadow_above_lower
    ) else None
    events = []
    for triangle in find_triangles(
        pattern_pivots(bars), close, edge_slack=edge_slack,
        max_rail_deviation_pct=max_rail_deviation_pct, high=high, low=low,
        min_span_bars=min_span_bars, max_span_bars=max_span_bars,
        max_slope_balance=max_slope_balance,
        min_bars_to_apex=min_bars_to_apex,
        ascending_flat_pct=ascending_flat_pct,
        descending_flat_pct=descending_flat_pct,
        min_height_pct=min_height_pct,
        max_height_pct=max_height_pct,
        volume=volume,
        max_formation_volume_ratio=max_formation_volume_ratio,
        max_formation_half_volume_ratio=max_formation_half_volume_ratio,
        max_close_above_ma_pct=max_close_above_ma_pct,
        max_close_range_position=max_close_range_position,
        min_breakout_volume_ratio=min_breakout_volume_ratio,
        min_breakout_formation_volume_ratio=min_breakout_formation_volume_ratio,
        require_breakout_ma_stack=require_breakout_ma_stack,
        require_breakout_ma_slopes=require_breakout_ma_slopes,
        min_up_break_pct=min_up_break_pct,
        open_=opened,
        require_bullish_breakout=require_bullish_breakout,
        require_bearish_breakout=require_bearish_breakout,
        require_higher_breakout_close=require_higher_breakout_close,
        require_lower_breakout_close=require_lower_breakout_close,
        require_breakout_low_hold=require_breakout_low_hold,
        require_breakout_close_upper_half=require_breakout_close_upper_half,
        require_breakout_upper_shadow_within_body=require_breakout_upper_shadow_within_body,
        require_breakout_lower_shadow_covers_body=require_breakout_lower_shadow_covers_body,
        require_breakout_volume_above_prior=require_breakout_volume_above_prior,
        require_breakout_volume_below_prior=require_breakout_volume_below_prior,
        require_breakout_close_above_prior_high=require_breakout_close_above_prior_high,
        require_breakout_high_above_prior_high=require_breakout_high_above_prior_high,
        require_breakout_high_below_prior_high=require_breakout_high_below_prior_high,
        require_breakout_open_above_prior_close=require_breakout_open_above_prior_close,
        require_breakout_open_below_prior_close=require_breakout_open_below_prior_close,
        require_breakout_low_above_prior_close=require_breakout_low_above_prior_close,
        require_breakout_close_above_prior_open=require_breakout_close_above_prior_open,
        require_breakout_close_below_prior_open=require_breakout_close_below_prior_open,
        require_breakout_open_above_prior_open=require_breakout_open_above_prior_open,
        require_breakout_open_below_prior_open=require_breakout_open_below_prior_open,
        require_breakout_low_above_prior_open=require_breakout_low_above_prior_open,
        require_breakout_high_above_prior_open=require_breakout_high_above_prior_open,
        require_breakout_high_below_prior_open=require_breakout_high_below_prior_open,
        require_breakout_open_above_prior_low=require_breakout_open_above_prior_low,
        require_breakout_open_below_prior_low=require_breakout_open_below_prior_low,
        require_breakout_close_above_prior_low=require_breakout_close_above_prior_low,
        require_breakout_close_below_prior_low=require_breakout_close_below_prior_low,
        require_breakout_high_above_prior_low=require_breakout_high_above_prior_low,
        require_breakout_high_above_prior_close=require_breakout_high_above_prior_close,
        require_breakout_high_below_prior_close=require_breakout_high_below_prior_close,
        require_breakout_open_above_prior_high=require_breakout_open_above_prior_high,
        require_breakout_open_below_prior_high=require_breakout_open_below_prior_high,
        require_breakout_open_below_prior_mid=require_breakout_open_below_prior_mid,
        require_breakout_low_above_prior_low=require_breakout_low_above_prior_low,
        require_breakout_range_below_prior=require_breakout_range_below_prior,
        require_breakout_range_above_prior=require_breakout_range_above_prior,
        require_breakout_inside_bar=require_breakout_inside_bar,
        require_breakout_outside_bar=require_breakout_outside_bar,
        require_breakout_higher_high_and_higher_low=require_breakout_higher_high_and_higher_low,
        require_breakout_lower_high_and_lower_low=require_breakout_lower_high_and_lower_low,
        require_breakout_body_above_prior=require_breakout_body_above_prior,
        require_breakout_body_below_prior=require_breakout_body_below_prior,
        require_breakout_close_above_prior_mid=require_breakout_close_above_prior_mid,
        require_breakout_close_below_prior_mid=require_breakout_close_below_prior_mid,
        require_breakout_body_at_least_half_range=require_breakout_body_at_least_half_range,
        require_breakout_lower_shadow_above_upper=require_breakout_lower_shadow_above_upper,
        require_breakout_upper_shadow_above_lower=require_breakout_upper_shadow_above_lower,
        require_breakout_close_equals_high=require_breakout_close_equals_high,
        require_breakout_body_at_least_1_5x_prior=require_breakout_body_at_least_1_5x_prior,
        min_anchor_gap_bars=min_anchor_gap_bars,
    ):
        entry = triangle.get("entry")
        if entry is None:
            continue
        peaks, valleys = _rail_touches(triangle["pivots"])
        if peaks < min_touches_per_side or valleys < min_touches_per_side:
            continue
        upper = float(triangle["upper"](entry))
        events.append({
            "signal_index": int(entry),
            "detected_index": int(triangle["detected"]),
            "start_index": int(triangle["start"]),
            "upper": upper,
            "stop": float(triangle["stop"]),
            "width_ratio": float(triangle["width_ratio"]),
            "peak_touches": peaks,
            "valley_touches": valleys,
            "event_id": f"triangle:{int(triangle['start'])}:{int(entry)}",
        })
    return events


def active_triangle(bars: pd.DataFrame) -> dict[str, Any] | None:
    """最后一根仍落在尚未突破的三角形里时，返回该形态，供扫描标成观察而不是买入。"""
    if len(bars) < 30:
        return None
    close = bars["close"].to_numpy(dtype=float)
    last = len(close) - 1
    found = None
    for triangle in find_triangles(pattern_pivots(bars), close):
        if triangle.get("outcome") == "active" and triangle["detected"] <= last <= triangle["end"]:
            found = triangle
    return found
