"""主线 B：突破确认之后，收盘再跌破线超过 0.5% 则这次突破作废。引擎整段重放。

现行规则是观察期间收盘跌破线超过 1.5% 才作废。
本轮只在突破已经确认之后，把这条线收到 0.5%。
跌破的这次突破结束，之后可以再等下一次上穿。
这不是确认日收盘必须站回线，也不是回踩最低价穿线深度，也不是画成后禁止加点。

改前是同一冻结行情上的现行默认。两段 T+5 超额均值 > 0 且 95% 下限 > 0，
才把 0.5% 留成默认。重新冻结造成的小数差异不当成达标。
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd

from app.schemas import production_strategy_config
from app.services.backtest import evaluate_bars
from validate_logic_fixes import COST_PCT, HORIZONS, forward_returns
from validate_triangle_scan import CACHE, ci_text, load_bars, metrics, passes

OUT = ROOT / "reports/precision_post_breakout_close_20261127"
PRIOR = ROOT / "reports/precision_breakout_volume_20261127"
AS_OF = "2026-11-26"
PERIODS = (("开发段", "2019-01-01", "2023-12-31"), ("留出段", "2024-01-01", "2026-10-21"))


def configs():
    base = production_strategy_config(strategy_mode="precision_pullback", include_chart=False)
    return base, replace(base, max_post_breakout_close_break_pct=0.005)


def replay(path: str) -> dict:
    code = Path(path).stem
    try:
        bars = load_bars(Path(path))
        if len(bars) < 200 or bars["trade_date"].iloc[-1] < "2019-01-01":
            return {"code": code, "signals": [], "returns": {}, "error": "history too short"}
        before, after = configs()
        dates = bars["trade_date"].tolist()
        signals = []
        for config, arm in ((before, "before"), (after, "after")):
            report = evaluate_bars(code, code, bars, lookback_days=0, config=config, as_of=AS_OF, calendar=dates)
            for record in report["signals"]:
                index = int(record["signal_index"])
                if dates[index] != record["signal_date"]:
                    raise AssertionError(f"{code} {index} {dates[index]} != {record['signal_date']}")
                if record["signal_date"] < "2019-01-01" or record["signal_date"] > "2026-10-21":
                    continue
                signals.append({
                    "arm": arm, "stock_code": code, "signal_date": record["signal_date"], "signal_index": index,
                    "event_id": record.get("signal_event_id"),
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


def main() -> None:
    if (OUT / "signals.csv").exists():
        raise SystemExit(f"{OUT / 'signals.csv'} 已存在，不覆盖。")
    before, after = configs()
    if before.max_post_breakout_close_break_pct is not None or abs(after.max_post_breakout_close_break_pct - 0.005) > 1e-12:
        raise SystemExit("突破后跌破线不是「1.5%」对「0.5%」。先停下来。")
    if before.freeze_line_after_draw or after.freeze_line_after_draw:
        raise SystemExit("不能同时打开画成后固定。")
    if abs(before.max_intervening_close_break_pct - 0.015) > 1e-12 or abs(after.max_intervening_close_break_pct - 0.015) > 1e-12:
        raise SystemExit("突破前的 1.5% 跌破线必须仍在。")
    if abs(before.event_min_reversal_pct - 0.01) > 1e-12 or abs(after.event_min_reversal_pct - 0.01) > 1e-12:
        raise SystemExit("不能同时改入线反转下限。")
    if abs(before.event_reversal_atr - 1.0) > 1e-12 or abs(after.event_reversal_atr - 1.0) > 1e-12:
        raise SystemExit("ATR 倍数必须仍是 1。")
    if before.require_ma_slopes or after.require_ma_slopes or before.require_ma_stack or after.require_ma_stack:
        raise SystemExit("不能同时改均线斜率或均线排列。")
    if before.max_line_staleness_bars is not None or after.max_line_staleness_bars is not None:
        raise SystemExit("不能同时限制线的有效期。")
    if before.max_close_range_position is not None or after.max_close_range_position is not None:
        raise SystemExit("不能同时限制收盘在近期区间的位置。")
    if abs(before.pullback_vol_max_ratio - 0.75) > 1e-12 or abs(after.pullback_vol_max_ratio - 0.75) > 1e-12:
        raise SystemExit("不能同时改回踩量相对突破日的上限。")
    if before.pullback_max_normal_volume_ratio != 1.0 or after.pullback_max_normal_volume_ratio != 1.0:
        raise SystemExit("不能同时改相对突破前均量的上限。")
    if before.require_breakout_volume or after.require_breakout_volume:
        raise SystemExit("不能同时打开突破日放量。")
    if before.error_margin_pct != 0.02 or after.error_margin_pct != 0.02:
        raise SystemExit("画线容差必须仍是 2%。")
    if before.max_close_above_ma_pct is not None or after.max_close_above_ma_pct is not None:
        raise SystemExit("不能同时限制高出均线。")
    if before.min_pullback_depth_pct is not None or after.min_pullback_depth_pct is not None:
        raise SystemExit("不能同时打开回落下限。")
    paths = sorted(CACHE.glob("*.json"))
    if len(paths) < 600:
        raise SystemExit(f"行情只有 {len(paths)} 只，锁定样本是 600 只。")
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
            if done % 25 == 0 or done == len(futures):
                print(f"replay {done}/{len(futures)} signals={len(raw)} fail={len(failures)} "
                      f"elapsed={time.monotonic() - started:.0f}s", flush=True)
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
    published = json.loads((PRIOR / "summary.json").read_text(encoding="utf-8"))
    rows = []
    ledger_match = True
    for arm, variant in (
        ("before", "改前：突破后收盘跌破线 1.5% 才作废"),
        ("after", "改后：突破后收盘跌破线 0.5% 就作废"),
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
        expected = next(item for item in published["rows"] if item["arm"] == "before" and item["label"] == row["label"])
        for field in ("n", "mean_net", "win_rate", "mean_excess", "excess_ci95"):
            if row["t5"][field] != expected["t5"][field]:
                ledger_match = False
        if row["signals"] != expected["signals"]:
            ledger_match = False
    before_part = signals[signals.arm == "before"]
    after_part = signals[signals.arm == "after"]
    before_ids = set(zip(before_part.stock_code, before_part.event_id))
    after_ids = set(zip(after_part.stock_code, after_part.event_id))
    matched = before_part.merge(after_part, on=["stock_code", "event_id"], suffixes=("_b", "_a"))
    shift = {
        "same_event": len(before_ids & after_ids),
        "new_event": len(after_ids - before_ids),
        "dropped_event": len(before_ids - after_ids),
        "date_shifted": int((matched.signal_date_b != matched.signal_date_a).sum()) if len(matched) else 0,
    }
    valid = all(passes(row["t5"]) for row in rows if row["arm"] == "after")
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "as_of": AS_OF, "cost_pct": COST_PCT,
        "codes": len(paths), "replayed": len(returns), "failures": failures,
        "meets_validity_standard": valid, "retained_as_default": False,
        "ledger_match": ledger_match, "shift": shift, "rows": rows,
        "max_post_breakout_close_break_pct": 0.005,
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
        "# 主线 B：突破后收盘跌破线 0.5% 则这次突破作废",
        "",
        f"生成时间：{payload['generated_at']}；行情截止 {payload['as_of']}；耗时 {payload['elapsed_min']} 分钟。",
        "",
        "## 1. 本轮主线",
        "",
        "主线 B：精准线回踩。改的是突破确认之后、回踩确认之前，收盘还能离线多远。三角默认和联合筛选不改。",
        "",
        "## 2. 规则改了哪一处",
        "",
        "改前：观察期间收盘低于线超过 1.5%，这次尝试才作废。突破确认之后也用这一档。",
        "改后：突破已经确认之后，收盘低于线超过 0.5%，这次突破就作废，改等下一次上穿。",
        "突破还没确认的那段仍用 1.5%。确认日当天收盘是否站回线仍是原来的 0.3% 容差。回踩最低价仍允许穿到线下 3%。",
        "这不是确认日收盘必须站回线，也不是穿线深度，也不是画成后禁止加点。",
        (
            f"同一事件里，{shift['date_shifted']} 笔确认日被换成了另一天；"
            f"{shift['new_event']} 个事件是新的，{shift['dropped_event']} 个旧事件不再给出买入，"
            f"{shift['same_event']} 个事件仍在。"
        ),
        "画线容差仍是 2%。入线反转下限仍是 1% 或 1 倍 ATR。画成之后仍可加点。回踩量相对突破日仍是 0.75 倍。均线斜率和排列仍不要求。线的有效期仍关闭。",
        "默认仍是突破后跌破 1.5% 才作废。只有两段都达标，才把 0.5% 留成默认。",
        "",
        "## 3. 改前改后",
        "",
        "已保存的现行默认：开发段 3286 笔成交，净胜率 46.3%，T+5 超额 0.167%（−0.058%～0.404%）；留出段 2047 个信号、2046 笔成交，47.8%，0.222%（−0.178%～0.563%）。",
        "行情是同一 600 只代码、截止 2026-11-26 的重新冻结。原缓存没有入库。",
        (
            "改前与已保存的现行默认账本一致。"
            if payload["ledger_match"]
            else "重新冻结后，改前数字与已保存账本不完全一致。对照以这次同一行情上的成对重放为准，不把差异当成达标。"
        ),
        "分段仍是开发段 2019-01-01～2023-12-31、留出段 2024-01-01～2026-10-21。",
        "成交是次日开盘买入，一字涨停买不到，第 5 个交易日收盘卖出，双边 20bps。超额相对同日样本等权。",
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
        lines.append("两段都达标。新扫描可以在突破确认之后，把收盘跌破线的作废线收到 0.5%。旧批次不追溯。三角默认和联合筛选不改。")
    else:
        before = [row for row in payload["rows"] if row["arm"] == "before"]
        after = [row for row in payload["rows"] if row["arm"] == "after"]
        lines += [
            "不把 0.5% 留成默认。当前默认仍是突破后收盘跌破线 1.5% 才作废。三角扫描默认和联合筛选也不改。",
            "开发段和留出段没有同时达到 T+5 超额均值大于 0 且 95% 下限大于 0。",
            (
                f"开发段超额从 {before[0]['t5']['mean_excess']}% 变成 {after[0]['t5']['mean_excess']}%，"
                f"留出段从 {before[1]['t5']['mean_excess']}% 变成 {after[1]['t5']['mean_excess']}%。"
            ),
            "对照配置是 `max_post_breakout_close_break_pct=0.005`。默认仍是关闭，沿用 1.5%。画成后固定仍关闭。",
        ]
    lines += [
        "",
        "## 限制",
        "",
        f"- 重放失败 {len(payload['failures'])} 只，没有换股票。",
        "- 只比较了 1.5% 和 0.5%。没有再试 1.0%，也没有改确认日站回线的 0.3%，也没有打开画成后固定。",
        "- 前复权与幸存者偏差同锁定行情。旗形没有锁定成交，不报胜率。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
