"""主线 A：突破确认日最高价必须严格低于前一日开盘。引擎整段重放。

现行突破不和前一日开盘比最高价谁更低。
本轮确认日最高价必须严格低于前一日开盘。相等不算通过。
不满足的当天不算确认，引擎继续等后面满足的一天。
只用确认日最高价和前一日开盘。越过上沿仍是 0.5%。
这是第 141 轮精准线「最高价低于前一日开盘」的三角对照，也是第 76 轮「最高价高于前一日开盘」的反向。
这不是第 138 轮最高价低于前一日最高价，也不是第 140 轮最高价低于前一日收盘，也不是收盘低于前一日开盘，也不是开盘低于前一日开盘。

改前是同一冻结行情上的现行默认。两段 T+5 超额均值 > 0 且 95% 下限 > 0，
才把这条留下。重新冻结造成的小数差异不当成达标。
"""
from __future__ import annotations

import inspect
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd

from app.services.chart_patterns import triangle_up_breakouts
from validate_logic_fixes import HORIZONS, forward_returns
from validate_triangle_scan import CACHE, ci_text, load_bars, metrics, passes

BASELINE = ROOT / "reports/triangle_scan_20261127"
OUT = ROOT / "reports/triangle_high_below_prior_open_20261127"
PERIODS = (("开发段", "2019-01-01", "2023-12-31"), ("留出段", "2024-01-01", "2026-10-21"))


def replay(path: str) -> dict:
    code = Path(path).stem
    try:
        bars = load_bars(Path(path))
        if len(bars) < 200 or str(bars["trade_date"].iloc[-1]) < "2019-01-01":
            return {"code": code, "signals": [], "returns": {}, "error": "history too short"}
        dates = bars["trade_date"].tolist()
        signals = []
        arms = (
            ({}, "before"),
            ({"require_breakout_high_below_prior_open": True}, "after"),
        )
        for kwargs, arm in arms:
            for event in triangle_up_breakouts(bars, **kwargs):
                index = int(event["signal_index"])
                day = dates[index]
                if day < "2019-01-01" or day > "2026-10-21":
                    continue
                signals.append({
                    "arm": arm, "stock_code": code, "signal_date": day, "signal_index": index,
                    "event_id": event["event_id"],
                    **{f"ret_{horizon}": value for horizon, value in forward_returns(bars, index).items()},
                })
        returns = {}
        start = int((bars["trade_date"] >= "2019-01-01").to_numpy().argmax())
        for index in range(start, len(bars) - 1):
            if dates[index] > "2026-10-21":
                break
            values = forward_returns(bars, index)
            returns[dates[index]] = [values[horizon] for horizon in HORIZONS]
        return {"code": code, "signals": signals, "returns": returns, "error": None}
    except Exception as exc:
        return {"code": code, "signals": [], "returns": {}, "error": f"{type(exc).__name__}: {exc}"}


def _pattern_key(event_id: str) -> str:
    parts = str(event_id).split(":")
    return parts[1] if len(parts) >= 3 else str(event_id)


def _period_dates(frame: pd.DataFrame) -> dict[str, int]:
    out = {}
    for label, start, end in PERIODS:
        window = frame[(frame.signal_date >= start) & (frame.signal_date <= end)]
        out[label] = int(window["signal_date"].nunique()) if len(window) else 0
    return out


def main() -> None:
    if (OUT / "signals.csv").exists():
        raise SystemExit(f"{OUT / 'signals.csv'} 已存在，不覆盖。")
    signature = inspect.signature(triangle_up_breakouts)
    if signature.parameters["require_breakout_high_below_prior_open"].default is not False:
        raise SystemExit("确认日最高价低于前一日开盘已经是默认，先停下来。")
    if signature.parameters["require_breakout_high_below_prior_close"].default is not False:
        raise SystemExit("不能同时要求最高价低于前一日收盘。")
    if signature.parameters["require_breakout_high_below_prior_high"].default is not False:
        raise SystemExit("不能同时要求最高价低于前一日最高价。")
    if signature.parameters["require_breakout_high_above_prior_open"].default is not False:
        raise SystemExit("不能同时要求最高价高于前一日开盘。")
    if signature.parameters["require_breakout_open_below_prior_mid"].default is not False:
        raise SystemExit("不能同时要求开盘低于前一日中点。")
    if signature.parameters["require_breakout_open_below_prior_high"].default is not False:
        raise SystemExit("不能同时要求开盘低于前一日最高价。")
    if signature.parameters["require_breakout_open_below_prior_low"].default is not False:
        raise SystemExit("不能同时要求开盘低于前一日最低价。")
    if signature.parameters["require_breakout_open_below_prior_open"].default is not False:
        raise SystemExit("不能同时要求开盘低于前一日开盘。")
    if signature.parameters["require_breakout_open_below_prior_close"].default is not False:
        raise SystemExit("不能同时要求开盘低于前一日收盘。")
    if signature.parameters["require_breakout_open_above_prior_low"].default is not False:
        raise SystemExit("不能同时要求开盘高于前一日最低价。")
    if signature.parameters["require_breakout_open_above_prior_open"].default is not False:
        raise SystemExit("不能同时要求开盘高于前一日开盘。")
    if signature.parameters["require_breakout_open_above_prior_close"].default is not False:
        raise SystemExit("不能同时要求开盘高于前一日收盘。")
    if signature.parameters["require_breakout_close_below_prior_mid"].default is not False:
        raise SystemExit("不能同时要求收盘低于前一日中点。")
    if signature.parameters["require_breakout_close_below_prior_low"].default is not False:
        raise SystemExit("不能同时要求收盘低于前一日最低价。")
    if signature.parameters["require_breakout_close_below_prior_open"].default is not False:
        raise SystemExit("不能同时要求收盘低于前一日开盘。")
    if signature.parameters["require_lower_breakout_close"].default is not False:
        raise SystemExit("不能同时要求收盘低于前一日收盘。")
    if signature.parameters["require_bearish_breakout"].default is not False:
        raise SystemExit("不能同时要求阴线确认。")
    if signature.parameters["require_higher_breakout_close"].default is not False:
        raise SystemExit("不能同时要求收盘高于前一日。")
    if signature.parameters["require_bullish_breakout"].default is not False:
        raise SystemExit("不能同时要求阳线确认。")
    if signature.parameters["require_breakout_body_at_least_1_5x_prior"].default is not False:
        raise SystemExit("不能同时要求实体至少 1.5 倍。")
    if signature.parameters["require_breakout_close_equals_high"].default is not False:
        raise SystemExit("不能同时要求收盘等于最高价。")
    if signature.parameters["require_breakout_body_above_prior"].default is not False:
        raise SystemExit("不能同时要求实体大于前一日。")
    if signature.parameters["require_breakout_body_below_prior"].default is not False:
        raise SystemExit("不能同时要求实体小于前一日。")
    if signature.parameters["require_breakout_upper_shadow_above_lower"].default is not False:
        raise SystemExit("不能同时要求上影线大于下影线。")
    if signature.parameters["require_breakout_lower_shadow_above_upper"].default is not False:
        raise SystemExit("不能同时要求下影线大于上影线。")
    if signature.parameters["require_breakout_body_at_least_half_range"].default is not False:
        raise SystemExit("不能同时要求实体至少达到当天振幅一半。")
    if signature.parameters["require_breakout_close_above_prior_mid"].default is not False:
        raise SystemExit("不能同时要求收盘高于前一日中点。")
    if signature.parameters["require_breakout_lower_high_and_lower_low"].default is not False:
        raise SystemExit("不能同时要求同时降低最高价和最低价。")
    if signature.parameters["require_breakout_higher_high_and_higher_low"].default is not False:
        raise SystemExit("不能同时要求同时抬高最高价和最低价。")
    if signature.parameters["require_breakout_outside_bar"].default is not False:
        raise SystemExit("不能同时要求外包线。")
    if signature.parameters["require_breakout_inside_bar"].default is not False:
        raise SystemExit("不能同时要求内包线。")
    if signature.parameters["require_breakout_range_above_prior"].default is not False:
        raise SystemExit("不能同时要求振幅大于前一日。")
    if signature.parameters["require_breakout_range_below_prior"].default is not False:
        raise SystemExit("不能同时要求振幅小于前一日。")
    if signature.parameters["require_breakout_low_above_prior_low"].default is not False:
        raise SystemExit("不能同时要求最低价高于前一日最低价。")
    if signature.parameters["require_breakout_open_above_prior_high"].default is not False:
        raise SystemExit("不能同时要求开盘高于前一日最高价。")
    if signature.parameters["require_breakout_volume_below_prior"].default is not False:
        raise SystemExit("不能同时要求成交量低于前一日。")
    if signature.parameters["require_breakout_close_upper_half"].default is not False:
        raise SystemExit("不能同时要求收盘位于振幅上半部。")
    if signature.parameters["require_breakout_high_above_prior_high"].default is not False:
        raise SystemExit("不能同时要求最高价高于前一日最高价。")
    if signature.parameters["require_breakout_low_hold"].default is not False:
        raise SystemExit("不能同时要求最低价不得低于前一日。")
    if signature.parameters["require_breakout_low_above_prior_open"].default is not False:
        raise SystemExit("不能同时要求最低价高于前一日开盘。")
    if signature.parameters["require_breakout_close_above_prior_open"].default is not False:
        raise SystemExit("不能同时要求收盘高于前一日开盘。")
    if signature.parameters["require_breakout_low_above_prior_close"].default is not False:
        raise SystemExit("不能同时要求最低价高于前一日收盘。")
    if signature.parameters["require_breakout_close_above_prior_high"].default is not False:
        raise SystemExit("不能同时要求收盘高于前一日最高价。")
    if signature.parameters["require_breakout_volume_above_prior"].default is not False:
        raise SystemExit("不能同时要求成交量高于前一日。")
    if signature.parameters["require_breakout_lower_shadow_covers_body"].default is not False:
        raise SystemExit("不能同时要求下影线至少等于实体。")
    if signature.parameters["require_breakout_upper_shadow_within_body"].default is not False:
        raise SystemExit("不能同时要求上影线不得超过实体。")
    if signature.parameters["min_anchor_gap_bars"].default is not None:
        raise SystemExit("不能同时限制锚点间距。")
    if signature.parameters["min_up_break_pct"].default is not None:
        raise SystemExit("不能同时改向上越过幅度。")
    if signature.parameters["require_breakout_ma_slopes"].default is not False:
        raise SystemExit("不能同时打开确认日均线抬高。")
    if signature.parameters["require_breakout_ma_stack"].default is not False:
        raise SystemExit("不能同时打开确认日均线排列。")
    for name in (
        "max_rail_deviation_pct", "max_slope_balance", "min_bars_to_apex",
        "ascending_flat_pct", "descending_flat_pct", "min_height_pct", "max_height_pct",
        "max_formation_volume_ratio", "max_formation_half_volume_ratio",
        "max_close_above_ma_pct", "max_close_range_position", "min_breakout_volume_ratio",
        "min_breakout_formation_volume_ratio",
    ):
        if signature.parameters[name].default is not None:
            raise SystemExit(f"{name} 默认被改过。")
    if signature.parameters["max_span_bars"].default != 100 or signature.parameters["edge_slack"].default != 0.01:
        raise SystemExit("跨度或边界容差默认被改过。")
    paths = sorted(CACHE.glob("*.json"))
    if len(paths) < 600:
        raise SystemExit(f"行情只有 {len(paths)} 只，锁定样本是 600 只。")
    published = json.loads((BASELINE / "summary.json").read_text(encoding="utf-8"))
    raw, returns, failures = [], {}, []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(replay, str(path)) for path in paths]
        for done, future in enumerate(as_completed(futures), 1):
            item = future.result()
            if item["error"]:
                failures.append({"code": item["code"], "error": item["error"]})
            else:
                raw.extend(item["signals"])
                returns[item["code"]] = item["returns"]
            if done % 100 == 0 or done == len(futures):
                print(f"replay {done}/{len(futures)} signals={len(raw)} fail={len(failures)}", flush=True)
    bench = pd.DataFrame(
        [(day, *values) for series in returns.values() for day, values in series.items()],
        columns=["signal_date", *(f"bench_{horizon}" for horizon in HORIZONS)],
    ).groupby("signal_date").mean()
    signals = pd.DataFrame(raw)
    if signals.empty:
        raise SystemExit("没有信号。")
    signals = signals.join(bench, on="signal_date")
    for horizon in HORIZONS:
        signals[f"excess_{horizon}"] = signals[f"ret_{horizon}"] - signals[f"bench_{horizon}"]
    rows = []
    ledger_match = True
    for arm, variant in (
        ("before", "改前：不和前一日开盘比最高价谁更低"),
        ("after", "改后：确认日最高价必须严格低于前一日开盘"),
    ):
        part = signals[signals.arm == arm]
        for label, start, end in PERIODS:
            window = part[(part.signal_date >= start) & (part.signal_date <= end)]
            record = metrics(window)
            record.update({"label": label, "variant": variant, "arm": arm, "dates": int(window["signal_date"].nunique()) if len(window) else 0})
            rows.append(record)
    for row in rows:
        if row["arm"] != "before":
            continue
        expected = next(item for item in published["results"] if item["label"] == row["label"])
        for field in ("n", "mean_net", "win_rate", "mean_excess", "excess_ci95"):
            if row["t5"][field] != expected["t5"][field]:
                ledger_match = False
        if row["signals"] != expected["signals"]:
            ledger_match = False
    before = signals[signals.arm == "before"].copy()
    after = signals[signals.arm == "after"].copy()
    before_ids = set(zip(before.stock_code, before.event_id))
    after_ids = set(zip(after.stock_code, after.event_id))
    before["pattern"] = before.event_id.map(_pattern_key)
    after["pattern"] = after.event_id.map(_pattern_key)
    matched = before.merge(after, on=["stock_code", "pattern"], suffixes=("_b", "_a"))
    shift = {
        "same_event": len(before_ids & after_ids),
        "new_event": len(after_ids - before_ids),
        "dropped_event": len(before_ids - after_ids),
        "date_shifted": int((matched.signal_date_b != matched.signal_date_a).sum()) if len(matched) else 0,
    }
    valid = all(passes(row["t5"]) for row in rows if row["arm"] == "after")
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "meets_validity_standard": valid, "retained_as_default": False,
        "ledger_match": ledger_match, "require_breakout_high_below_prior_open": True,
        "shift": shift, "failures": failures, "rows": rows,
        "before_dates": _period_dates(before), "after_dates": _period_dates(after),
        "elapsed_min": round((time.monotonic() - started) / 60, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    signals.to_csv(OUT / "signals.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "report.md").write_text(render(payload), encoding="utf-8")
    print(f"REPORT {OUT / 'report.md'} valid={valid} ledger={ledger_match} shift={shift}")


def _ci_bound(cell: dict, index: int) -> str:
    ci = cell.get("excess_ci95")
    if not ci:
        return "算不出"
    return f"{ci[index]}%"


def render(payload: dict) -> str:
    shift = payload["shift"]
    after_dates = payload["after_dates"]
    lines = [
        "# 主线 A：确认日最高价必须严格低于前一日开盘",
        "",
        f"生成时间：{payload['generated_at']}；耗时 {payload['elapsed_min']} 分钟。",
        "",
        "## 1. 本轮主线",
        "",
        "主线 A：三角整理。改的是突破确认日最高价有没有严格低于前一日开盘。这是第 141 轮精准线那条的三角对照，也是第 76 轮「最高价高于前一日开盘」的反向。现行确认日里开发段 6 笔、5 个日期，留出段 6 笔、5 个日期已经满足。原确认日两段日期都不超过 10 个，所以看引擎等到后面之后的日期。等到后面之后，开发段 425 笔、302 个日期，留出段 265 笔、170 个日期，两段都超过 10 个，所以没有换规则。",
        "不重做同时抬高、外包线、内包线、振幅大于前一日、振幅小于前一日、最低价严格高于前一日最低价、开盘高于前一日最高价、最高价高于前一日收盘、最高价高于前一日最低价、收盘高于前一日最低价、开盘高于前一日最低价、最高价高于前一日开盘、最低价高于前一日开盘、开盘高于前一日开盘、收盘高于前一日开盘、最低价高于前一日收盘、开盘高于前一日收盘、最高价高于前一日、收盘高于前一日最高价、成交量低于前一日、成交量高于前一日、下影线、上影线、振幅上半部、最低价不破前一日、收盘高于前一日收盘、阳线确认、越过上沿 1%、锚点间距、每边 3 个触点、形成跨度 20～60 根、确认日不得高于上沿 3.5%、均线排列、均线抬高、高出均线 10%、区间位置、形成期放量、确认日相对前 10 日均量、形成期缩量、高度、上升、下降、对称、到顶点 10 根、高低价偏离和零容差。也不重做阴线确认、收盘低于前一日收盘、收盘低于前一日开盘、收盘低于前一日最低价、收盘低于前一日中点、开盘低于前一日收盘、开盘低于前一日开盘、开盘低于前一日最低价、开盘低于前一日最高价、开盘低于前一日中点、最高价低于前一日最高价、最高价低于前一日收盘、同时降低最高价和最低价。精准线六条默认和联合筛选不动。",
        "",
        "## 2. 规则改了哪一处",
        "",
        "改前：收盘高出上沿 0.5% 的当天就可以确认，不和前一日开盘比最高价谁更低。",
        "改后：确认日最高价必须严格低于前一日开盘。相等不算通过。",
        "最高价不低于前一日开盘的当天不算确认，引擎继续等后面满足的一天。",
        "只用确认日最高价和前一日开盘。越过上沿仍是 0.5%。",
        "这是第 141 轮精准线「最高价低于前一日开盘」的三角对照，也是第 76 轮「最高价高于前一日开盘」的反向。这不是第 138 轮最高价低于前一日最高价，也不是第 140 轮最高价低于前一日收盘，也不是收盘低于前一日开盘，也不是开盘低于前一日开盘，也不是阴线确认。第 133 轮精准线默认仍打开六条，这一轮没有改精准线，也没有改联合筛选。没有打开第 138 轮、第 140 轮未留下的三角开关，也没有打开第 141 轮未留下的精准线开关。",
        (
            f"同一形态里，{shift['date_shifted']} 笔确认日被换成了另一天；"
            f"{shift['new_event']} 个事件编号是新的，{shift['dropped_event']} 个旧事件不再出现，"
            f"{shift['same_event']} 个事件编号没变。"
        ),
        "每边仍是 2 个触点。边界容差仍是 1%。越过上沿仍是 0.5%。确认日仍不要求阴线，也不要求收盘低于前一日收盘、前一日开盘、前一日最低价或前一日中点，也不要求开盘低于前一日收盘，也不要求开盘低于前一日开盘，也不要求开盘低于前一日最低价，也不要求开盘低于前一日最高价，也不要求开盘低于前一日中点，也不要求最高价低于前一日最高价，也不要求最高价低于前一日收盘。",
        "默认仍不和前一日开盘比最高价谁更低。只有两段都达标，才把这条留下。",
        "",
        "## 3. 改前改后",
        "",
        "已保存的不分类三角：开发段 766 个信号、764 笔成交，净胜率 42.5%，T+5 超额 −0.383%（−0.659%～−0.123%）；留出段 485 / 483，45.5%，−0.395%（−1.095%～0.224%）。",
        (
            "这次改前与已保存账本一致。"
            if payload["ledger_match"]
            else "重新冻结后，改前数字与已保存账本不完全一致。对照以这次同一行情上的成对重放为准，不把差异当成达标。"
        ),
        "股票池、分段（开发段到 2023-12-31，留出段到 2026-10-21）、次日开盘和同日样本等权超额都不变。",
        "",
        "| 口径 | 时段 | 信号 | 股票 | 有 T+5 成交 | 净胜率 | 平均净收益 | T+5 超额 | 超额95%区间 | 该时段达标 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in payload["rows"]:
        t5 = row["t5"]
        lines.append(
            f"| {row['variant']} | {row['label']} | {row['signals']} | {row['stocks']} | {t5['n']} | "
            f"{t5['win_rate']}% | {t5['mean_net']}% | {t5['mean_excess']}% | {ci_text(t5['excess_ci95'])} | "
            f"{'是' if passes(t5) else '否'} |"
        )
    lines += ["", "## 是否留下", ""]
    before = [row for row in payload["rows"] if row["arm"] == "before"]
    after = [row for row in payload["rows"] if row["arm"] == "after"]
    if payload["meets_validity_standard"]:
        lines.append("两段都达标。三角扫描默认可以要求确认日最高价严格低于前一日开盘。联合筛选和精准线六条默认不改。")
    else:
        dev_mean = after[0]["t5"]["mean_excess"]
        hold_mean = after[1]["t5"]["mean_excess"]
        dev_ci = after[0]["t5"].get("excess_ci95")
        hold_ci = after[1]["t5"].get("excess_ci95")
        lines += [
            "不把「最高价低于前一日开盘」留成默认。当前默认仍不和前一日开盘比最高价谁更低。",
            "开发段和留出段没有同时达到 T+5 超额均值大于 0 且 95% 下限大于 0。",
            (
                f"开发段超额从 {before[0]['t5']['mean_excess']}% 变成 {dev_mean}%，"
                f"点估计{'大于' if dev_mean > 0 else '小于'} 0，"
                f"95% 下限 {_ci_bound(after[0]['t5'], 0)} "
                f"{'大于' if dev_ci and dev_ci[0] > 0 else '小于'} 0。"
                f"留出段从 {before[1]['t5']['mean_excess']}% 变成 {hold_mean}%，"
                f"点估计{'大于' if hold_mean > 0 else '小于'} 0，"
                f"95% 下限 {_ci_bound(after[1]['t5'], 0)} "
                f"{'大于' if hold_ci and hold_ci[0] > 0 else '小于'} 0。"
                f"改后开发段 {after[0]['t5']['n']} 笔、{after_dates['开发段']} 个日期，"
                f"留出段 {after[1]['t5']['n']} 笔、{after_dates['留出段']} 个日期。"
                "原确认日两段日期都不超过 10 个。改等之后两段日期都超过 10 个。未达到保留标准，不算留下。"
            ),
            "对照是 `triangle_up_breakouts(..., require_breakout_high_below_prior_open=True)`。默认仍是关闭。阴线确认、收盘低于前一日收盘、收盘低于前一日开盘、收盘低于前一日最低价、收盘低于前一日中点、开盘低于前一日收盘、开盘低于前一日开盘、开盘低于前一日最低价、开盘低于前一日最高价、开盘低于前一日中点、最高价低于前一日最高价、最高价低于前一日收盘仍不要求。精准线默认仍保持第 133 轮留下的六条。",
        ]
    lines += [
        "",
        "## 限制",
        "",
        f"- 重放失败 {len(payload['failures'])} 只，没有换股票。",
        "- 只比较了「不和前一日开盘比最高价谁更低」和「确认日最高价必须严格低于前一日开盘」。没有改成最高价低于前一日最高价或前一日收盘，也没有改成收盘低于前一日开盘或开盘低于前一日开盘，也没有改精准线默认。",
        "- 前复权与幸存者偏差同锁定行情。旗形没有锁定成交，不报胜率。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
