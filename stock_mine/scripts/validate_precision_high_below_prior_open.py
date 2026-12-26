"""主线 B：在第 133 轮默认之上，回踩确认日最高价必须严格低于前一日开盘。引擎整段重放。

现行精准线默认已经要求确认日实体严格大于前一日、收盘严格低于开盘、收盘严格低于前一日收盘、收盘严格低于前一日开盘、收盘严格低于前一日中点，并且开盘严格低于前一日最高价。
本轮在这个默认之上，要求确认日最高价严格低于前一日开盘。相等不算通过。
不满足的当天不算确认，引擎可以改等窗口里后面满足的一天。
只用确认日最高价和前一日开盘。
这是第 75 轮「最高价高于前一日开盘」的反向。
这不是第 137 轮最高价低于前一日最高价，也不是第 139 轮最高价低于前一日收盘，也不是收盘低于前一日开盘，也不是开盘低于前一日开盘。

改前是同一冻结行情上的现行默认。两段 T+5 超额均值 > 0 且 95% 下限 > 0，
才把这条留下。重新冻结造成的小数差异不当成达标。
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

OUT = ROOT / "reports/precision_high_below_prior_open_20261127"
PRIOR = ROOT / "reports/precision_open_below_prior_high_20261127"
AS_OF = "2026-11-26"
PERIODS = (("开发段", "2019-01-01", "2023-12-31"), ("留出段", "2024-01-01", "2026-10-21"))


def configs():
    base = production_strategy_config(strategy_mode="precision_pullback", include_chart=False)
    return base, replace(base, require_high_below_prior_open=True)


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


def _period_dates(frame: pd.DataFrame) -> dict[str, int]:
    out = {}
    for label, start, end in PERIODS:
        window = frame[(frame.signal_date >= start) & (frame.signal_date <= end)]
        out[label] = int(window["signal_date"].nunique()) if len(window) else 0
    return out


def _ci_low(t5: dict):
    ci = t5.get("excess_ci95")
    return None if not ci else ci[0]


def main() -> None:
    if (OUT / "signals.csv").exists():
        raise SystemExit(f"{OUT / 'signals.csv'} 已存在，不覆盖。")
    before, after = configs()
    if not before.require_body_above_prior or not after.require_body_above_prior:
        raise SystemExit("改前必须保持第 101 轮的实体大于前一日。先停下来。")
    if not before.require_bearish_confirm or not after.require_bearish_confirm:
        raise SystemExit("改前必须保持第 117 轮的阴线确认。先停下来。")
    if not before.require_lower_close or not after.require_lower_close:
        raise SystemExit("改前必须保持第 119 轮的收盘低于前一日。先停下来。")
    if not before.require_close_below_prior_open or not after.require_close_below_prior_open:
        raise SystemExit("改前必须保持第 121 轮的收盘低于前一日开盘。先停下来。")
    if not before.require_close_below_prior_mid or not after.require_close_below_prior_mid:
        raise SystemExit("改前必须保持第 125 轮的收盘低于前一日中点。先停下来。")
    if not before.require_open_below_prior_high or not after.require_open_below_prior_high:
        raise SystemExit("改前必须保持第 133 轮的开盘低于前一日最高价。先停下来。")
    if before.require_body_at_least_1_5x_prior or after.require_body_at_least_1_5x_prior:
        raise SystemExit("不能同时打开实体 1.5 倍。")
    if before.require_close_above_prior_mid or after.require_close_above_prior_mid:
        raise SystemExit("不能同时要求收盘高于前一日中点。")
    if before.require_body_at_least_half_range or after.require_body_at_least_half_range:
        raise SystemExit("不能同时要求实体至少达到当天振幅一半。")
    if before.require_lower_shadow_above_upper or after.require_lower_shadow_above_upper:
        raise SystemExit("不能同时要求下影线大于上影线。")
    if before.require_upper_shadow_above_lower or after.require_upper_shadow_above_lower:
        raise SystemExit("不能同时要求上影线大于下影线。")
    if before.require_close_equals_high or after.require_close_equals_high:
        raise SystemExit("不能同时要求收盘等于最高价。")
    if before.require_close_equals_low or after.require_close_equals_low:
        raise SystemExit("不能同时要求收盘等于最低价。")
    if before.require_high_below_prior_open or not after.require_high_below_prior_open:
        raise SystemExit("最高价低于前一日开盘不是「关闭」对「打开」。先停下来。")
    if before.require_high_below_prior_close or after.require_high_below_prior_close:
        raise SystemExit("不能同时要求最高价低于前一日收盘。")
    if before.require_high_below_prior_high or after.require_high_below_prior_high:
        raise SystemExit("不能同时要求最高价低于前一日最高价。")
    if before.require_open_below_prior_mid or after.require_open_below_prior_mid:
        raise SystemExit("不能同时要求开盘低于前一日中点。")
    if before.require_open_below_prior_low or after.require_open_below_prior_low:
        raise SystemExit("不能同时要求开盘低于前一日最低价。")
    if before.require_open_below_prior_open or after.require_open_below_prior_open:
        raise SystemExit("不能同时要求开盘低于前一日开盘。")
    if before.require_open_below_prior_close or after.require_open_below_prior_close:
        raise SystemExit("不能同时要求开盘低于前一日收盘。")
    if before.require_open_above_prior_high or after.require_open_above_prior_high:
        raise SystemExit("不能同时要求开盘高于前一日最高价。")
    if before.require_open_above_prior_low or after.require_open_above_prior_low:
        raise SystemExit("不能同时要求开盘高于前一日最低价。")
    if before.require_open_above_prior_open or after.require_open_above_prior_open:
        raise SystemExit("不能同时要求开盘高于前一日开盘。")
    if before.require_open_above_prior_close or after.require_open_above_prior_close:
        raise SystemExit("不能同时要求开盘高于前一日收盘。")
    if before.require_close_below_prior_low or after.require_close_below_prior_low:
        raise SystemExit("不能同时要求收盘低于前一日最低价。")
    if before.require_close_above_prior_low or after.require_close_above_prior_low:
        raise SystemExit("不能同时要求收盘高于前一日最低价。")
    if before.require_close_above_prior_open or after.require_close_above_prior_open:
        raise SystemExit("不能同时要求收盘高于前一日开盘。")
    if before.require_higher_close or after.require_higher_close:
        raise SystemExit("不能同时要求收盘高于前一日。")
    if before.require_lower_high_and_lower_low or after.require_lower_high_and_lower_low:
        raise SystemExit("不能同时要求更低的最高价和更低的最低价。")
    if before.require_higher_high_and_higher_low or after.require_higher_high_and_higher_low:
        raise SystemExit("不能同时要求更高的最高价和更高的最低价。")
    if before.require_bullish_confirm or after.require_bullish_confirm:
        raise SystemExit("不能同时要求阳线确认。")
    if before.require_outside_bar or after.require_outside_bar:
        raise SystemExit("不能同时要求外包线。")
    if before.require_inside_bar or after.require_inside_bar:
        raise SystemExit("不能同时要求内包线。")
    if before.require_range_below_prior or after.require_range_below_prior:
        raise SystemExit("不能同时要求振幅小于前一日。")
    if before.require_range_above_prior or after.require_range_above_prior:
        raise SystemExit("不能同时要求振幅大于前一日。")
    if before.require_high_above_prior_high or after.require_high_above_prior_high:
        raise SystemExit("不能同时要求最高价高于前一日最高价。")
    if before.require_high_above_prior_close or after.require_high_above_prior_close:
        raise SystemExit("不能同时要求最高价高于前一日收盘。")
    if before.require_high_above_prior_open or after.require_high_above_prior_open:
        raise SystemExit("不能同时要求最高价高于前一日开盘。")
    if before.require_low_above_prior_low or after.require_low_above_prior_low:
        raise SystemExit("不能同时要求最低价高于前一日最低价。")
    if before.require_volume_above_prior or after.require_volume_above_prior:
        raise SystemExit("不能同时要求成交量高于前一日。")
    if before.require_close_upper_half or after.require_close_upper_half:
        raise SystemExit("不能同时要求收盘位于振幅上半部。")
    if before.require_low_not_below_prior or after.require_low_not_below_prior:
        raise SystemExit("不能同时打开允许相等的最低价不破前一日。")
    if before.require_low_above_prior_close or after.require_low_above_prior_close:
        raise SystemExit("不能同时要求最低价高于前一日收盘。")
    if before.require_low_above_prior_open or after.require_low_above_prior_open:
        raise SystemExit("不能同时要求最低价高于前一日开盘。")
    if before.require_close_above_prior_high or after.require_close_above_prior_high:
        raise SystemExit("不能同时要求收盘高于前一日最高价。")
    if before.require_volume_below_prior or after.require_volume_below_prior:
        raise SystemExit("不能同时要求成交量低于前一日。")
    if before.require_lower_shadow_covers_body or after.require_lower_shadow_covers_body:
        raise SystemExit("不能同时要求下影线至少等于实体。")
    if before.require_upper_shadow_within_body or after.require_upper_shadow_within_body:
        raise SystemExit("不能同时要求上影线不得超过实体。")
    if before.min_point_gap_bars is not None or after.min_point_gap_bars is not None:
        raise SystemExit("不能同时限制触点间距。")
    if before.max_pullback_days != 10 or after.max_pullback_days != 10:
        raise SystemExit("不能同时改回踩窗口。")
    if before.min_pullback_days != 1 or after.min_pullback_days != 1:
        raise SystemExit("回踩最短仍须是 1 日。")
    if abs(before.allow_undercut_pct - 0.003) > 1e-12 or abs(after.allow_undercut_pct - 0.003) > 1e-12:
        raise SystemExit("不能同时改确认日站回线的容差。")
    if before.max_post_breakout_close_break_pct is not None or after.max_post_breakout_close_break_pct is not None:
        raise SystemExit("不能同时收紧突破后跌破线。")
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
        ("before", "改前：第 133 轮默认，六条都打开"),
        ("after", "改后：确认日最高价必须严格低于前一日开盘"),
    ):
        part = signals[signals.arm == arm]
        for label, start, end in PERIODS:
            window = part[(part.signal_date >= start) & (part.signal_date <= end)]
            record = metrics(window)
            record.update({
                "label": label, "variant": variant, "arm": arm,
                "dates": int(window["signal_date"].nunique()) if len(window) else 0,
            })
            rows.append(record)
    for row in rows:
        if row["arm"] != "before":
            continue
        expected = next(item for item in published["rows"] if item["arm"] == "after" and item["label"] == row["label"])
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
        "meets_validity_standard": valid, "retained_as_default": valid,
        "ledger_match": ledger_match, "shift": shift, "rows": rows,
        "before_dates": _period_dates(before_part), "after_dates": _period_dates(after_part),
        "require_body_above_prior": True, "require_bearish_confirm": True, "require_lower_close": True,
        "require_close_below_prior_open": True, "require_close_below_prior_mid": True,
        "require_open_below_prior_high": True, "require_high_below_prior_open": True,
        "elapsed_min": round((time.monotonic() - started) / 60, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    signals.to_csv(OUT / "signals.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "report.md").write_text(render(payload), encoding="utf-8")
    print(f"REPORT {OUT / 'report.md'} valid={valid} ledger={ledger_match} shift={shift}")


def render(payload: dict) -> str:
    shift = payload["shift"]
    after_dates = payload["after_dates"]
    lines = [
        "# 主线 B：确认日最高价必须严格低于前一日开盘",
        "",
        f"生成时间：{payload['generated_at']}；行情截止 {payload['as_of']}；耗时 {payload['elapsed_min']} 分钟。",
        "",
        "## 1. 本轮主线",
        "",
        "主线 B：精准线回踩。改前是第 133 轮留下的默认：确认日实体必须严格大于前一日，收盘严格低于开盘，收盘严格低于前一日收盘，收盘严格低于前一日开盘，收盘严格低于前一日中点，并且开盘严格低于前一日最高价。本轮在这个默认之上，要求确认日最高价严格低于前一日开盘。三角默认和联合筛选不改。",
        "当前默认确认日里，开发段 230 笔、169 个日期，留出段 135 笔、101 个日期已经满足最高价低于前一日开盘，两段日期都超过 10 个，所以没有换规则。没有改试收盘严格低于前一日最高价。",
        "",
        "## 2. 规则改了哪一处",
        "",
        "改前：第 133 轮默认。确认日实体必须严格大于前一日，收盘严格低于开盘，收盘严格低于前一日收盘，收盘严格低于前一日开盘，收盘严格低于前一日中点，并且开盘严格低于前一日最高价。",
        "改后：确认日最高价必须严格低于前一日开盘。相等不算通过。",
        "最高价不低于前一日开盘的当天不算确认，引擎可以改等窗口里后面满足的一天。",
        "只用确认日最高价和前一日开盘，不含之后的 K 线。",
        "这是第 75 轮「最高价高于前一日开盘」的反向，叠在当前默认上。这不是第 137 轮最高价低于前一日最高价，也不是第 139 轮最高价低于前一日收盘，也不是收盘低于前一日开盘，也不是开盘低于前一日开盘，也不是阴线确认，也不是关掉第 133 轮留下的六条。1.5 倍、收盘高于前一日中点、实体至少达到当天振幅一半、下影线大于上影线、上影线大于下影线、收盘等于最高价、收盘等于最低价、收盘低于前一日最低价、开盘低于前一日收盘、开盘低于前一日开盘、开盘低于前一日最低价、开盘低于前一日中点、最高价低于前一日最高价、最高价低于前一日收盘都没有打开。",
        (
            f"同一事件里，{shift['date_shifted']} 笔确认日被换成了另一天；"
            f"{shift['new_event']} 个事件是新的，{shift['dropped_event']} 个旧事件不再给出买入，"
            f"{shift['same_event']} 个事件仍在。"
        ),
        "回踩窗口仍是 1～10 日。确认日仍要求实体大于前一日、阴线确认、收盘低于前一日、收盘低于前一日开盘、收盘低于前一日中点和开盘低于前一日最高价。仍不要求收盘低于前一日最低价，也不要求开盘低于前一日收盘，也不要求开盘低于前一日开盘，也不要求开盘低于前一日最低价，也不要求开盘低于前一日中点，也不要求最高价低于前一日最高价，也不要求最高价低于前一日收盘，也不要求实体 1.5 倍，也不要求收盘高于前一日中点，也不要求实体达到当天振幅一半，也不要求收盘等于最高价或最低价。",
        (
            "两段都达标后，新精准线扫描默认改为要求最高价低于前一日开盘。旧批次没有这个字段时仍关闭。"
            if payload["retained_as_default"]
            else "默认仍是第 133 轮的六条，不要求最高价低于前一日开盘。只有两段都达标，才把这条留下。"
        ),
        "",
        "## 3. 改前改后",
        "",
        "已保存的第 133 轮默认：开发段 1032 个信号、1032 笔成交，净胜率 48.8%，T+5 超额 0.492%（0.095%～0.919%）；留出段 582 个信号、582 笔成交，51.2%，0.457%（0.063%～0.835%）。改前不应退回第 125 轮的 0.491% 和 0.607%。",
        "行情是同一 600 只代码、截止 2026-11-26 的重新冻结。原缓存没有入库。",
        (
            "改前与第 133 轮留下的默认账本一致。"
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
    before = [row for row in payload["rows"] if row["arm"] == "before"]
    after = [row for row in payload["rows"] if row["arm"] == "after"]
    if payload["meets_validity_standard"]:
        lines.append("两段都达标。新精准线扫描默认改为要求确认日最高价严格低于前一日开盘。第 133 轮留下的六条仍保持打开。旧批次没有这个字段时仍关闭。三角默认和联合筛选不改。")
    else:
        dev_ci = _ci_low(after[0]["t5"])
        hold_ci = _ci_low(after[1]["t5"])
        lines += [
            "不把「最高价低于前一日开盘」留成默认。新精准线默认仍保持第 133 轮留下的六条。三角扫描默认和联合筛选也不改。",
            "开发段和留出段没有同时达到 T+5 超额均值大于 0 且 95% 下限大于 0。",
            (
                f"开发段超额从 {before[0]['t5']['mean_excess']}% 变成 {after[0]['t5']['mean_excess']}%，"
                f"点估计{'大于' if after[0]['t5']['mean_excess'] > 0 else '小于'} 0，"
                f"95% 下限 {dev_ci if dev_ci is not None else '算不出'}% "
                f"{'大于' if dev_ci is not None and dev_ci > 0 else '小于'} 0。"
                f"留出段从 {before[1]['t5']['mean_excess']}% 变成 {after[1]['t5']['mean_excess']}%，"
                f"点估计{'大于' if after[1]['t5']['mean_excess'] > 0 else '小于'} 0，"
                f"95% 下限 {hold_ci if hold_ci is not None else '算不出'}% "
                f"{'大于' if hold_ci is not None and hold_ci > 0 else '小于'} 0。"
                f"改后开发段 {after[0]['t5']['n']} 笔、{after_dates['开发段']} 个日期，"
                f"留出段 {after[1]['t5']['n']} 笔、{after_dates['留出段']} 个日期。"
                "当前默认确认日两段日期都超过 10 个。未达到保留标准，不算留下。"
            ),
            "对照配置是在第 133 轮默认之上打开 `require_high_below_prior_open=True`。这条默认仍关闭。第 133 轮留下的六条仍打开。1.5 倍、收盘高于前一日中点、实体至少达到当天振幅一半、下影线大于上影线、上影线大于下影线、收盘等于最高价、收盘等于最低价、收盘低于前一日最低价、开盘低于前一日收盘、开盘低于前一日开盘、开盘低于前一日最低价、开盘低于前一日中点、最高价低于前一日最高价、最高价低于前一日收盘仍关闭。",
        ]
    lines += [
        "",
        "## 限制",
        "",
        f"- 重放失败 {len(payload['failures'])} 只，没有换股票。",
        "- 只比较了「第 133 轮默认」和「最高价严格低于前一日开盘」。没有关掉第 133 轮留下的六条，也没有打开 1.5 倍、收盘高于前一日中点、实体达到当天振幅一半、下影线大于上影线、上影线大于下影线、收盘等于最高价、收盘等于最低价、收盘低于前一日最低价、开盘低于前一日收盘、开盘低于前一日开盘、开盘低于前一日最低价、开盘低于前一日中点、最高价低于前一日最高价或最高价低于前一日收盘。",
        "- 前复权与幸存者偏差同锁定行情。旗形没有锁定成交，不报胜率。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
