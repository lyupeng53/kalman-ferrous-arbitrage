"""执行 / 风控开关的样本内 / 样本外对比。

开关：
1. 回复性过滤：开仓前要求滚动静态 OLS 残差的 AR(1) 半衰期不超过 6 个交易日；
2. 两腿低价差退出：整数手把一条对冲腿截成 0 时，按「目标腿 vs 实际对冲腿」的
   两腿 z 出场，而不是仍盯三腿模型 z；
3. Maker 队列模型：前收挂单，价格穿透 1 / 3 跳才按限价成交，未成交按 taker
   追单（替代 maker_ratio 的零滑点乐观上界）；
4. 波动率目标：按 spread 日变化的滚动年化波动反推名义，使平均名义与基准一致；
5. 叠加：回复 + 两腿 + 队列 1 跳，以及再叠加波动率目标。

每个开关各跑一遍，再跑两种叠加，单品种与轮动各一张表。

口径与 run_backtest.py 默认一致：最后一根日线往前五年，前三年样本内、后两年
样本外；z 规则固定 W=10 / z_open=0.65 / z_close=0 / z_stop=2.8，只改被检验的
那一项，这样表里的差异只来自该实验。

资金：单品种有色 300 万、黑色 300 万（100 万时 25% 计划名义买不起一手沪铜，会退化成
0 笔成交）；轮动有色 900 万、黑色 300 万（单笔名义 25%/3，与组合里每个子账户相同）。
轮动档位取「plan 与 legacy 结果一致」的最低档：有色低于 900 万时 AL/ZN 取向的成套规模
买不起对冲腿，黑色从 300 万起两个模式就重合。

用法：
    python experiments_execution.py
    python experiments_execution.py --train-years 3

注意：样本外重跑时状态空间滤波与回复性门都会在样本外起点重新预热（门需要 60
个交易日），这与 experiments_model_rotation.py 的样本外协议一致，表里的样本外
结果包含预热期空仓。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import get_instrument_set, get_portfolio, load_market_data
from run_backtest import (
    compute_spread_vol,
    prepare_features,
    run_backtest,
    run_rotation,
)

Z_PARAMS = dict(z_window=10, z_open=0.65, z_close=0.0, z_stop=2.8)
SETS = ("base_metals", "ferrous")
PORTFOLIOS = {"base_metals": "metals", "ferrous": "ferrous"}
# 单品种资金沿用主实验默认档；轮动资金是「三个取向都能真正建仓」的最低档
SINGLE_CAPITAL = {"base_metals": 3_000_000.0, "ferrous": 3_000_000.0}
ROTATION_CAPITAL = {"base_metals": 9_000_000.0, "ferrous": 3_000_000.0}


def slice_five_years(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.index >= df.index.max() - pd.Timedelta(days=1826)]


def split_train_test(df: pd.DataFrame, train_years: int):
    cutoff = df.index.min() + pd.DateOffset(years=train_years)
    return df[df.index < cutoff], df[df.index >= cutoff]


def risk_matched_target(df: pd.DataFrame, inst: dict, base_fraction: float) -> float:
    """让平均名义等于 base_fraction 的目标波动。

    基线单笔名义是 base_fraction × 权益；波动率目标的平均名义约等于
    target × E[1/σ_ann]。取 E[σ_ann] 的中位数作代表，目标 = base × 中位 σ。
    """
    data, _ = prepare_features(df, inst)
    sig = compute_spread_vol(data)
    typ = float(np.nanmedian(sig))
    return base_fraction * typ if np.isfinite(typ) and typ > 0 else 0.0


def _fmt_ratio(x) -> str:
    return f"{x:.2f}" if isinstance(x, (int, float)) and np.isfinite(x) else "—"


def _fmt_pct(x) -> str:
    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) and np.isfinite(x) else "—"


def summary_row(label: str, period: str, s: dict) -> dict:
    gross = float(s["_gross_pnl"])
    cost = float(s["_cost_sum"])
    return {
        "实验": label,
        "区间": period,
        "收益": s["累计收益率"],
        "Sharpe": f"{s['年化Sharpe']:.2f}",
        "盈亏比": _fmt_ratio(s["盈亏比"]) if s["盈亏比"] != "N/A" else "—",
        "笔数": int(s["有效成交笔数"]),
        "毛收益": f"{gross:+,.0f}",
        "成本": f"{cost:,.0f}",
        "净收益": f"{gross - cost:+,.0f}",
        "回复挡单": int(s["_rev_blocked_days"]),
        "两腿出场": int(s["_two_leg_exits"]),
        "挂单成交率": _fmt_pct(s["_maker_fill_ratio"]),
        "平均名义": _fmt_pct(s["_avg_entry_fraction"]),
    }


def arm_defs(vol_target: float) -> list[tuple[str, dict]]:
    combined = dict(
        reversion_filter=True,
        two_leg_exit=True,
        maker_queue=True,
        queue_ticks=1,
    )
    return [
        ("基准", {}),
        ("回复性过滤 HL≤6", dict(reversion_filter=True)),
        ("两腿低价差退出", dict(two_leg_exit=True)),
        ("Maker 队列 1 跳", dict(maker_queue=True, queue_ticks=1)),
        ("Maker 队列 3 跳", dict(maker_queue=True, queue_ticks=3)),
        ("波动率目标（风险匹配）", dict(vol_target=vol_target) if vol_target > 0 else {}),
        ("回复+两腿+队列1", dict(combined)),
        (
            "三项叠加+波动目标",
            dict(combined, vol_target=vol_target) if vol_target > 0 else dict(combined),
        ),
    ]


def run_single_table(train_years: int) -> tuple[pd.DataFrame, dict]:
    rows = []
    targets = {}
    for name in SETS:
        inst = get_instrument_set(name)
        df = slice_five_years(load_market_data(inst["data_file"], inst))
        train, test = split_train_test(df, train_years)
        cap = SINGLE_CAPITAL[name]
        tgt = risk_matched_target(df, inst, 0.25)
        targets[name] = tgt
        for label, over in arm_defs(tgt):
            kw = dict(Z_PARAMS, initial_capital=cap, **over)
            _, ins = run_backtest(train, inst, **kw)
            _, oos = run_backtest(test, inst, **kw)
            rows.append({"组合": inst["label"], **summary_row(label, "样本内", ins)})
            rows.append({"组合": inst["label"], **summary_row(label, "样本外", oos)})
    return pd.DataFrame(rows), targets


def run_rotation_table(train_years: int) -> tuple[pd.DataFrame, dict]:
    rows = []
    targets = {}
    for name in SETS:
        inst = get_instrument_set(name)
        df = slice_five_years(load_market_data(inst["data_file"], inst))
        train, test = split_train_test(df, train_years)
        cap = ROTATION_CAPITAL[name]
        sets = get_portfolio(PORTFOLIOS[name])
        size_fraction = 0.25 / len(sets)
        tgt = risk_matched_target(df, inst, size_fraction)
        targets[name] = tgt
        for label, over in arm_defs(tgt):
            kw = dict(
                Z_PARAMS,
                initial_capital=cap,
                size_fraction=size_fraction,
                **over,
            )
            _, ins, _ = run_rotation(train, sets, **kw)
            _, oos, _ = run_rotation(test, sets, **kw)
            rows.append({"组合": inst["label"], **summary_row(label, "样本内", ins)})
            rows.append({"组合": inst["label"], **summary_row(label, "样本外", oos)})
    return pd.DataFrame(rows), targets


def main() -> None:
    parser = argparse.ArgumentParser(description="执行/风控开关的样本内外对比")
    parser.add_argument("--train-years", type=int, default=3)
    args = parser.parse_args()

    print("=" * 118)
    print("执行 / 风控开关：样本内 / 样本外（z 规则固定 W=10 / 0.65 / 0 / 2.8）")
    print(f"前 {args.train_years} 年样本内，后 2 年样本外；样本外滤波与回复性门重新预热。")
    print(
        f"单品种资金 有色 {SINGLE_CAPITAL['base_metals']:,.0f} / 黑色 "
        f"{SINGLE_CAPITAL['ferrous']:,.0f}；轮动资金 有色 "
        f"{ROTATION_CAPITAL['base_metals']:,.0f} / 黑色 {ROTATION_CAPITAL['ferrous']:,.0f}"
    )
    print("=" * 118)

    t_single, tg_single = run_single_table(args.train_years)
    print(
        "\n表 1  单品种策略（目标腿名义 25%；波动目标 "
        f"有色 {tg_single['base_metals'] * 100:.2f}% / 黑色 {tg_single['ferrous'] * 100:.2f}%）"
    )
    print(t_single.to_string(index=False))

    t_rot, tg_rot = run_rotation_table(args.train_years)
    print(
        "\n表 2  单账户最强信号轮动（单笔名义 25%/3；波动目标 "
        f"有色 {tg_rot['base_metals'] * 100:.2f}% / 黑色 {tg_rot['ferrous'] * 100:.2f}%）"
    )
    print(t_rot.to_string(index=False))

    print(
        "\n口径提示：毛收益 = 期末权益 − 初始资金 + 全部成本（逐日盯市，含期末浮盈亏）；"
        "净收益 = 毛收益 − 成本。挂单成交率只在 Maker 队列行有意义。"
    )


if __name__ == "__main__":
    main()
