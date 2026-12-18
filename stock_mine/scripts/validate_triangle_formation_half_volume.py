"""主线 A：形成期后半段均量不得超过前半段。引擎整段重放。

现行认定不比较形成期内部的前后半段。本轮在第四个锚点确认时，
后半段均量不得高于前半段。更响的四点组合不成立，后面的峰谷可以另组。
这不是形成期整段相对前一段等长均量，也不是确认日 1.5 倍放量。

改前是同一冻结行情上的现行默认。两段 T+5 超额均值 > 0 且 95% 下限 > 0，
才把这个上限留成默认。重新冻结造成的小数差异不当成达标。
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
OUT = ROOT / "reports/triangle_formation_half_volume_20261127"
PERIODS = (("开发段", "2019-01-01", "2023-12-31"), ("留出段", "2024-01-01", "2026-10-21"))
HALF_RATIO = 1.0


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
            ({"max_formation_half_volume_ratio": HALF_RATIO}, "after"),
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


def main() -> None:
    if (OUT / "signals.csv").exists():
        raise SystemExit(f"{OUT / 'signals.csv'} 已存在，不覆盖。")
    signature = inspect.signature(triangle_up_breakouts)
    if signature.parameters["max_formation_half_volume_ratio"].default is not None:
        raise SystemExit("形成期后半段缩量已经是默认，先停下来。")
    for name in (
        "max_rail_deviation_pct", "max_slope_balance", "min_bars_to_apex",
        "ascending_flat_pct", "descending_flat_pct", "min_height_pct", "max_height_pct",
        "max_formation_volume_ratio", "max_close_above_ma_pct", "max_close_range_position",
    ):
        if signature.parameters[name].default is not None:
            raise SystemExit(f"{name} 默认被改过。")
    if signature.parameters["max_span_bars"].default != 100 or signature.parameters["edge_slack"].default != 0.01:
        raise SystemExit("跨度或边界容差默认被改过。")
    if abs(HALF_RATIO - 1.0) > 1e-12:
        raise SystemExit("本轮只试后半段均量不超过前半段。")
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
        ("before", "改前：不比较形成期前后半段"),
        ("after", "改后：后半段均量不超过前半段"),
    ):
        part = signals[signals.arm == arm]
        for label, start, end in PERIODS:
            window = part[(part.signal_date >= start) & (part.signal_date <= end)]
            record = metrics(window)
            record.update({"label": label, "variant": variant, "arm": arm})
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
        "ledger_match": ledger_match, "max_formation_half_volume_ratio": HALF_RATIO,
        "shift": shift, "failures": failures, "rows": rows,
        "elapsed_min": round((time.monotonic() - started) / 60, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    signals.to_csv(OUT / "signals.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "report.md").write_text(render(payload), encoding="utf-8")
    print(f"REPORT {OUT / 'report.md'} valid={valid} ledger={ledger_match} shift={shift}")


def render(payload: dict) -> str:
    shift = payload["shift"]
    lines = [
        "# 主线 A：形成期后半段均量不得超过前半段",
        "",
        f"生成时间：{payload['generated_at']}；耗时 {payload['elapsed_min']} 分钟。",
        "",
        "## 1. 本轮主线",
        "",
        "主线 A：三角整理。改的是形成期内部前后半段的成交量，不是整段相对前一段。",
        "不重做形成期整段缩量、确认日放量、高出均线、区间位置、高度、上升、下降、对称、到顶点 10 根、20～60 根跨度、高低价偏离、零容差和每边 3 个触点。精准线默认和联合筛选不动。",
        "",
        "## 2. 规则改了哪一处",
        "",
        "改前：三角形只要两边收敛，就不比较形成过程里前半段和后半段谁更响。",
        "改后：两边重叠、直到第四个锚点确认的这段，后半段均量不得超过前半段均量。",
        "后半段更响的组合不成立。成交量缺失也不算通过。只用到确认日为止，不含突破日。",
        "这不是形成期整段均量不得超过前一段等长均量，也不是确认日成交量达到前 10 日均量的 1.5 倍。",
        (
            f"同一形态里，{shift['date_shifted']} 笔确认日被换成了另一天；"
            f"{shift['new_event']} 个事件编号是新的，{shift['dropped_event']} 个旧事件不再出现，"
            f"{shift['same_event']} 个事件编号没变。"
        ),
        "每边仍是 2 个触点。边界容差仍是 1%。形成期仍只限制收盘。跨度仍不超过 100 根。仍不分类。整段相对前一段的缩量仍关闭。确认日放量仍不要求。",
        "默认仍不比较前后半段。只有两段都达标，才把「后半段不超过前半段」留成默认。",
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
    if payload["meets_validity_standard"]:
        lines.append("两段都达标。三角扫描默认可以要求形成期后半段均量不超过前半段。联合筛选和精准线默认不改。")
    else:
        before = [row for row in payload["rows"] if row["arm"] == "before"]
        after = [row for row in payload["rows"] if row["arm"] == "after"]
        lines += [
            "不把「后半段均量不超过前半段」留成默认。当前默认仍不比较形成期前后半段。",
            "开发段和留出段没有同时达到 T+5 超额均值大于 0 且 95% 下限大于 0。",
            (
                f"开发段超额从 {before[0]['t5']['mean_excess']}% 变成 {after[0]['t5']['mean_excess']}%，"
                f"留出段从 {before[1]['t5']['mean_excess']}% 变成 {after[1]['t5']['mean_excess']}%。"
            ),
            "对照是 `triangle_up_breakouts(..., max_formation_half_volume_ratio=1.0)`。默认仍是关闭。",
        ]
    lines += [
        "",
        "## 限制",
        "",
        f"- 重放失败 {len(payload['failures'])} 只，没有换股票。",
        "- 只比较了「不比较」和「后半段不超过前半段」，没有再试 0.85 倍，也没有改成确认日放量。",
        "- 前复权与幸存者偏差同锁定行情。旗形没有锁定成交，不报胜率。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
