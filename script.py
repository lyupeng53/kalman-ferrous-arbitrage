"""行情数据获取与预处理。

数据来源：akshare 的 ``futures_zh_daily_sina``（新浪财经期货日线，连续合约）。
品种组合由 ``--set`` 指定，见 common.INSTRUMENT_SETS；默认是有色金属
CU0 / AL0 / ZN0，黑色系用 ``--set ferrous``。

默认抓取接口返回的**全部历史**，不按日期裁剪；需要限定区间时用 --start / --end
显式传入。

用法：
    python script.py                       # 全历史
    python script.py --set ferrous         # 黑色系 RB0 / HC0 / I0
    python script.py --start 2026-06-03 --end 2026-12-03   # 限定区间
"""

from __future__ import annotations

import argparse

import akshare as ak
import pandas as pd

from common import DEFAULT_SET, get_instrument_set

# 持仓量字段在不同接口版本里的常见命名
OI_COLUMN_CANDIDATES = ("hold", "open_interest", "position")


def fetch(
    start: str | None, end: str | None, out_path: str, inst: dict
) -> pd.DataFrame:
    start_ts = pd.Timestamp(start) if start else None
    end_ts = pd.Timestamp(end) if end else None

    merged: pd.DataFrame | None = None

    for prefix, code in inst["symbols"].items():
        print(f"正在拉取 {inst['names'][prefix]} {prefix.upper()} ({code}) ...")
        df = ak.futures_zh_daily_sina(symbol=code)

        date_col = "date" if "date" in df.columns else df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).drop_duplicates(subset=[date_col]).set_index(date_col)

        if start_ts is not None:
            df = df[df.index >= start_ts]
        if end_ts is not None:
            df = df[df.index <= end_ts]

        oi_col = next((c for c in OI_COLUMN_CANDIDATES if c in df.columns), None)
        if oi_col is None:
            # 持仓量缺失时不能静默填 0：那会让开仓过滤器恒为真且无人察觉。
            raise ValueError(
                f"{code} 返回的字段里没有持仓量列（当前列：{list(df.columns)}）。"
                "持仓量是开仓过滤条件的输入，缺失时不能静默填 0，"
                "请检查 akshare 版本或接口返回。"
            )

        sub = pd.DataFrame(index=df.index)
        sub[f"{prefix}_open"] = pd.to_numeric(df["open"], errors="coerce")
        sub[f"{prefix}_high"] = pd.to_numeric(df["high"], errors="coerce")
        sub[f"{prefix}_low"] = pd.to_numeric(df["low"], errors="coerce")
        sub[f"{prefix}_close"] = pd.to_numeric(df["close"], errors="coerce")
        sub[f"{prefix}_vol"] = pd.to_numeric(df["volume"], errors="coerce")
        sub[f"{prefix}_oi"] = pd.to_numeric(df[oi_col], errors="coerce")

        merged = sub if merged is None else merged.join(sub, how="inner")

    if merged is None or merged.empty:
        raise ValueError("没有取到任何数据，请检查 --start / --end 区间或网络。")

    merged = merged.dropna()
    merged.to_csv(out_path, encoding="utf-8-sig")

    print(f"拉取完成！总交易日数：{len(merged)}")
    print(f"样本区间：{merged.index.min().date()} ~ {merged.index.max().date()}")
    print(f"已保存至：{out_path}")
    print(merged.tail())
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="抓取三品种日线行情并对齐保存")
    parser.add_argument("--set", default=DEFAULT_SET, help="品种组合，见 common.INSTRUMENT_SETS")
    parser.add_argument("--start", default=None, help="起始日期，如 2026-06-03；不传则不限")
    parser.add_argument("--end", default=None, help="结束日期，如 2026-12-03；不传则不限")
    parser.add_argument("--out", default=None, help="输出 CSV 路径，默认按品种组合取名")
    args = parser.parse_args()

    inst = get_instrument_set(args.set)
    fetch(args.start, args.end, args.out or inst["data_file"], inst)


if __name__ == "__main__":
    main()
