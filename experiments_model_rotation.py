"""模型与组合方式对比：截距 + 似然调参、等资金组合 vs 最强信号轮动。

口径与 run_backtest.py 默认一致：最后一根日线往前五年，前三年样本内、后两年样本外；
z 规则固定在 W=10 / z_open=0.65 / z_close=0 / z_stop=2.8，只改模型或组合方式，
这样表里的差异只来自被检验的那一项。

用法：
    python experiments_model_rotation.py
    python experiments_model_rotation.py --train-years 3 --capital-metals 12000000

资本：有色 1200 万、黑色系 300 万。门槛来自对冲腿的整数手：有色金属 AL/ZN 做目标腿
时要建 CU 对冲腿（一手名义约 46 万），12M 下每份 300 万才够按模型的 β 建起一整套；
低于这个档，CU 取向会被资金闸门挡到 0 笔、AL/ZN 取向的对冲腿被取整为 0，比较退化成
单腿方向性持仓而不是三腿价差。探测见 README「轮动资金门槛」。

输出两张表：
1. 模型对比：raw / 截距 × fixed / MLE，各给出样本内与样本外；
2. 组合方式对比：等资金独立子账户 vs 单账户最强信号轮动。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import get_instrument_set, get_portfolio, load_market_data
from run_backtest import (
    fit_kalman_mle,
    run_backtest,
    run_portfolio,
    run_rotation,
)

Z_PARAMS = dict(z_window=10, z_open=0.65, z_close=0.0, z_stop=2.8)
SETS = ("base_metals", "ferrous")
PORTFOLIOS = {"base_metals": "metals", "ferrous": "ferrous"}
CAPITAL = {"base_metals": 12_000_000.0, "ferrous": 3_000_000.0}


def slice_five_years(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.index >= df.index.max() - pd.Timedelta(days=1826)]


def split_train_test(df: pd.DataFrame, train_years: int):
    cutoff = df.index.min() + pd.DateOffset(years=train_years)
    return df[df.index < cutoff], df[df.index >= cutoff]


def run_arm(df, inst, capital, intercept, delta, ve):
    _, s = run_backtest(
        df,
        inst,
        initial_capital=capital,
        intercept=intercept,
        delta=delta,
        ve=ve,
        **Z_PARAMS,
    )
    return s


def model_table(train_years: int) -> pd.DataFrame:
    rows = []
    for name in SETS:
        inst = get_instrument_set(name)
        df = slice_five_years(load_market_data(inst["data_file"], inst))
        train, test = split_train_test(df, train_years)
        cap = CAPITAL[name]

        raw_mle = fit_kalman_mle(train, inst, intercept=False)
        int_mle = fit_kalman_mle(train, inst, intercept=True)
        arms = [
            ("raw + fixed", False, 1e-4, 1e-3, None),
            ("intercept + fixed", True, 1e-4, 1e-3, None),
            ("raw + MLE", False, raw_mle[0], raw_mle[1], raw_mle),
            ("intercept + MLE", True, int_mle[0], int_mle[1], int_mle),
        ]
        for label, ic, d, v, mle in arms:
            ins = run_arm(train, inst, cap, ic, d, v)
            oos = run_arm(test, inst, cap, ic, d, v)
            rows.append(
                {
                    "组合": inst["label"],
                    "模型": label,
                    "δ": f"{d:g}",
                    "V_e": f"{v:g}",
                    "样本内收益": ins["累计收益率"],
                    "样本内Sharpe": ins["年化Sharpe"],
                    "样本内盈亏比": ins["盈亏比"],
                    "样本内笔数": ins["有效成交笔数"],
                    "样本外收益": oos["累计收益率"],
                    "样本外Sharpe": oos["年化Sharpe"],
                    "样本外盈亏比": oos["盈亏比"],
                    "样本外笔数": oos["有效成交笔数"],
                    "样本外毛收益": round(oos["_gross_pnl"]),
                    "样本外成本": round(oos["_cost_sum"]),
                }
            )
    return pd.DataFrame(rows)


def rotation_table(train_years: int) -> pd.DataFrame:
    rows = []
    for name in SETS:
        inst = get_instrument_set(name)
        df = slice_five_years(load_market_data(inst["data_file"], inst))
        train, test = split_train_test(df, train_years)
        cap = CAPITAL[name]
        sets = get_portfolio(PORTFOLIOS[name])

        for label, part in (("样本内", train), ("样本外", test)):
            _, _, agg, _ = run_portfolio(part, sets, cap, **Z_PARAMS)
            _, rot, _ = run_rotation(
                part, sets, cap, size_fraction=0.25 / len(sets), **Z_PARAMS
            )
            rows.append(
                {
                    "组合": inst["label"],
                    "区间": label,
                    "方式": "等资金组合",
                    "收益": agg["累计收益率"],
                    "Sharpe": agg["年化Sharpe"],
                    "盈亏比": agg["盈亏比"],
                    "笔数": agg["有效成交笔数"],
                    "毛收益": round(agg["_gross_pnl"]),
                    "成本": round(agg["_cost_sum"]),
                }
            )
            rows.append(
                {
                    "组合": inst["label"],
                    "区间": label,
                    "方式": "最强信号轮动",
                    "收益": rot["累计收益率"],
                    "Sharpe": rot["年化Sharpe"],
                    "盈亏比": rot["盈亏比"],
                    "笔数": rot["有效成交笔数"],
                    "毛收益": round(rot["_gross_pnl"]),
                    "成本": round(rot["_cost_sum"]),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="截距/似然调参与最强信号轮动的样本外对比")
    parser.add_argument("--train-years", type=int, default=3)
    parser.add_argument(
        "--capital-metals", type=float, default=CAPITAL["base_metals"],
        help="有色金属组合初始资金，默认与 README 口径一致",
    )
    parser.add_argument(
        "--capital-ferrous", type=float, default=CAPITAL["ferrous"],
        help="黑色系组合初始资金，默认与 README 口径一致",
    )
    args = parser.parse_args()
    CAPITAL["base_metals"] = args.capital_metals
    CAPITAL["ferrous"] = args.capital_ferrous

    print("=" * 78)
    print("实验一：截距 + 似然调参（z 规则固定 W=10 / 0.65 / 0 / 2.8）")
    print(
        "MLE 只在各组合的样本内前 "
        f"{args.train_years} 年上选 δ 与 V_e，样本外沿用同一组参数。"
    )
    print(f"资本：有色 {CAPITAL['base_metals']:,.0f}，黑色系 {CAPITAL['ferrous']:,.0f}")
    print("=" * 78)
    t1 = model_table(args.train_years)
    print(t1.to_string(index=False))

    print()
    print("=" * 78)
    print("实验二：最强信号轮动 vs 等资金独立子账户（默认无截距模型）")
    print("轮动单笔名义 = 25%/3 × 权益，与组合里每个子账户相同；持仓期内不切换。")
    print("=" * 78)
    t2 = rotation_table(args.train_years)
    print(t2.to_string(index=False))


if __name__ == "__main__":
    main()
