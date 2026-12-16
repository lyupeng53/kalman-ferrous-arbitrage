"""构建换月调整后的主力连续行情。

新浪的 CU0 / AL0 / ZN0 / RB0 / HC0 / I0 是「主力连续」，主力切换当天价格会跳空；
跨品种价差在这些日子会出现假信号。严格做法是逐合约取数，按持仓量选出每日主力，
在切换日做后复权（ratio back-adjustment），并把换月日记下来，回测时单独计提换月成本。

本脚本做三件事：

1. 按交易日历拉取窗口内所有交割月的合约日线（结果缓存到 contracts/，可重复运行）；
2. 每日选持仓量最大的合约为当日主力，切换日按新旧合约在前一日的收盘价差做后复权；
3. 输出 ``<组合>_main_daily.csv``（调整后收盘价 + 原口径的量/持仓 + 换月标记）
   和 ``<组合>_rolls.csv``（换月明细，便于人工核对）。

用法：
    python build_main_contracts.py --set base_metals --start 2021-12-01
    python build_main_contracts.py --set ferrous --start 2021-12-01
    python build_main_contracts.py --set base_metals --start 2021-12-01 --no-cache

注意：合约级数据同样来自新浪，只抓取不随仓库分发；contracts/ 已在 .gitignore 中。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import get_instrument_set, load_market_data

CACHE_DIR = Path("contracts")


def contract_code(symbol: str, year: int, month: int) -> str:
    """CU0 -> CU2501（新浪的合约代码是品种前缀 + YYMM）。"""
    prefix = symbol.rstrip("0")
    return f"{prefix}{year % 100:02d}{month:02d}"


def month_range(start: pd.Timestamp, end: pd.Timestamp, ahead: int = 8):
    """从 start 前 1 个月到 end 后 ahead 个月的全部交割月。"""
    cur = pd.Timestamp(year=start.year, month=start.month, day=1) - pd.DateOffset(months=1)
    stop = pd.Timestamp(year=end.year, month=end.month, day=1) + pd.DateOffset(months=ahead)
    while cur <= stop:
        yield cur.year, cur.month
        cur += pd.DateOffset(months=1)


def fetch_contract(code: str, use_cache: bool = True) -> pd.DataFrame | None:
    cache = CACHE_DIR / f"{code}.csv"
    if use_cache and cache.exists() and cache.stat().st_size > 100:
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        return df if not df.empty else None

    import akshare as ak

    try:
        raw = ak.futures_zh_daily_sina(symbol=code)
    except Exception as exc:  # 未上市 / 已退市 / 接口抖动都按缺失处理
        print(f"  [skip] {code}: {exc}")
        return None
    if raw is None or raw.empty:
        return None
    raw["date"] = pd.to_datetime(raw["date"])
    df = raw.set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    for col in ("open", "high", "low", "close", "volume", "hold"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["close"])
    CACHE_DIR.mkdir(exist_ok=True)
    df.to_csv(cache, encoding="utf-8-sig")
    return df


def build_leg(
    inst: dict,
    key: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    use_cache: bool,
) -> tuple[pd.Series, pd.DataFrame]:
    """返回调整后收盘价与换月明细。"""
    symbol = inst["symbols"][key]
    frames: dict[str, pd.DataFrame] = {}
    months = list(month_range(start, end))

    for i, (year, month) in enumerate(months):
        code = contract_code(symbol, year, month)
        df = fetch_contract(code, use_cache)
        if df is not None and not df.empty:
            frames[code] = df
        if i % 12 == 0:
            print(f"  {key}: {i + 1}/{len(months)} 个交割月，已拿到 {len(frames)} 个合约")

    if not frames:
        raise SystemExit(f"{key}: 没有取到任何合约数据")

    close_panel = pd.DataFrame({c: d["close"] for c, d in frames.items()})
    hold_panel = pd.DataFrame({c: d.get("hold") for c, d in frames.items()})
    vol_panel = pd.DataFrame({c: d.get("volume") for c, d in frames.items()})

    # 只在原连续行情的交易日上选主力，避免合约自己的停牌日制造空洞
    base = load_market_data(inst["data_file"], inst)
    idx = base.loc[(base.index >= start) & (base.index <= end)].index
    close_panel = close_panel.reindex(idx).ffill(limit=3)
    hold_panel = hold_panel.reindex(idx).ffill(limit=3)
    vol_panel = vol_panel.reindex(idx).ffill(limit=3)

    main_codes: list[str | None] = []
    main_close: list[float] = []
    for dt in idx:
        h = hold_panel.loc[dt].dropna()
        v = vol_panel.loc[dt, h.index].fillna(0.0)
        h = h[(h > 0) & (v > 0)]
        if h.empty:
            main_codes.append(None)
            main_close.append(np.nan)
            continue
        top = h[h == h.max()].index
        if len(top) > 1:
            code = v[top].idxmax()
        else:
            code = top[0]
        main_codes.append(code)
        main_close.append(float(close_panel.loc[dt, code]))

    main_code_s = pd.Series(main_codes, index=idx)
    main_close_s = pd.Series(main_close, index=idx)

    # 换月：主合约变化，且新旧合约在前一日都有收盘价
    rolls = []
    switches = idx[1:][main_code_s.iloc[1:].to_numpy() != main_code_s.iloc[:-1].to_numpy()]
    for dt in switches:
        prev = idx[idx.get_loc(dt) - 1]
        old = main_code_s.loc[prev]
        new = main_code_s.loc[dt]
        if old is None or new is None:
            continue
        p_old = close_panel.loc[prev, old]
        p_new = close_panel.loc[prev, new]
        if not (np.isfinite(p_old) and np.isfinite(p_new) and p_old > 0 and p_new > 0):
            continue
        rolls.append(
            {
                "date": dt,
                "leg": key,
                "old_contract": old,
                "new_contract": new,
                "old_close_prev": float(p_old),
                "new_close_prev": float(p_new),
                "gap_log": float(np.log(p_new) - np.log(p_old)),
            }
        )

    # 后复权：offset[s] = 发生在 s 之后（不含 s 当天）的所有换月 gap 之和。
    # 换月当天的价格已经是新合约，不能用含当天 gap 的偏移再去缩一次——
    # 否则跳空会原样留在序列里（铁矿曾在换月日出现 ±14% 的假收益）。
    gap_by_date = {r["date"]: r["gap_log"] for r in rolls}
    offset = np.zeros(len(idx))
    cum = 0.0
    for i in range(len(idx) - 1, -1, -1):
        offset[i] = cum
        if idx[i] in gap_by_date:
            cum += gap_by_date[idx[i]]
    adj_close = np.exp(np.log(main_close_s.to_numpy()) + offset)
    adj = pd.Series(adj_close, index=idx, name=f"{key}_close")

    roll_df = pd.DataFrame(rolls)
    return adj, roll_df


def main() -> None:
    parser = argparse.ArgumentParser(description="构建换月调整后的主力连续行情")
    parser.add_argument("--set", default="base_metals", help="品种组合，见 common.INSTRUMENT_SETS")
    parser.add_argument("--start", default="2021-12-01", help="起始日期（默认近五年窗口前）")
    parser.add_argument("--end", default=None, help="结束日期，默认取原行情最后一根")
    parser.add_argument("--out", default=None, help="输出 CSV，默认 <组合>_main_daily.csv")
    parser.add_argument("--no-cache", action="store_true", help="忽略 contracts/ 缓存重新抓取")
    args = parser.parse_args()

    inst = get_instrument_set(args.set)
    base = load_market_data(inst["data_file"], inst)
    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else base.index.max()
    out = args.out or f"{'_'.join(inst['keys'])}_main_daily.csv"

    print(f"品种组合：{inst['label']}")
    print(f"窗口：{start.date()} ~ {end.date()}，输出 {out}")

    adjusted = {}
    all_rolls = []
    for key in inst["keys"]:
        print(f"构建 {key} ...")
        adj, rolls = build_leg(inst, key, start, end, use_cache=not args.no_cache)
        adjusted[key] = adj
        if not rolls.empty:
            all_rolls.append(rolls)
            print(f"  {key}: 换月 {len(rolls)} 次，最大单次跳空 {rolls['gap_log'].abs().max() * 100:.2f}%")

    out_df = base.loc[(base.index >= start) & (base.index <= end)].copy()
    for key, adj in adjusted.items():
        out_df[f"{key}_close_raw"] = out_df[f"{key}_close"]
        out_df[f"{key}_close"] = adj.reindex(out_df.index).fillna(out_df[f"{key}_close"])
        if all_rolls:
            flags = pd.Series(0, index=out_df.index, dtype=int)
            for r in all_rolls:
                rr = r[r["leg"] == key]
                flags.loc[flags.index.intersection(pd.Index(rr["date"]))] = 1
            out_df[f"{key}_roll"] = flags
        else:
            out_df[f"{key}_roll"] = 0

    out_df.to_csv(out, encoding="utf-8-sig")
    print(f"\n已写入 {out}（{len(out_df)} 行）")

    if all_rolls:
        roll_df = pd.concat(all_rolls, ignore_index=True).sort_values(["date", "leg"])
        roll_file = out.replace("_daily.csv", "_rolls.csv")
        roll_df.to_csv(roll_file, index=False, encoding="utf-8-sig")
        print(f"换月明细已写入 {roll_file}（{len(roll_df)} 条）")

        # 残余跳空检查：调整后单日 |log return| 超过 5% 的日期仍然列出来
        print("\n调整后残余大幅跳空（|日收益| > 5%）：")
        for key in inst["keys"]:
            r = np.log(out_df[f"{key}_close"]).diff().abs()
            big = r[r > 0.05]
            print(f"  {key}: {len(big)} 天" + (f"，最大 {big.max() * 100:.2f}%" if len(big) else ""))


if __name__ == "__main__":
    main()
