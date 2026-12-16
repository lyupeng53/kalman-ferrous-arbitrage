"""绩效图表生成。

读取 script.py 产出的行情 CSV 与 run_backtest.py 产出的逐日风控台账，生成 4 张绩效图表。

用法：
    python generate_report_charts.py
    python generate_report_charts.py --set ferrous --data rb_hc_i_daily.csv
    python generate_report_charts.py --z-open 1.5 --z-stop 2.8 --outdir figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面后端：无人值守时也不会阻塞在 plt.show()

import matplotlib.pyplot as plt
import pandas as pd

from common import (
    DEFAULT_LEDGER_FILE,
    DEFAULT_SET,
    buy_and_hold_equity,
    get_instrument_set,
    load_market_data,
)

# 贴合中文文档排版规范的字体设置：中文宋体/黑体，英文数字 Times New Roman
plt.rcParams["font.sans-serif"] = ["SimSun", "Microsoft YaHei", "SimHei"]
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5

LINE_STYLES = [
    {"linestyle": "-", "color": "#1f77b4"},
    {"linestyle": "--", "color": "#2ca02c"},
    {"linestyle": "-.", "color": "#d62728"},
]


def make_figures(
    df: pd.DataFrame,
    ledger: pd.DataFrame,
    inst: dict,
    outdir: Path,
    z_open: float = 0.65,
    z_close: float = 0.0,
    z_stop: float = 2.8,
) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)

    common_idx = ledger.index.intersection(df.index)
    df = df.loc[common_idx]
    ledger = ledger.loc[common_idx]

    keys = inst["keys"]
    names = inst["names"]
    h1, h2 = inst["hedges"]
    tk = inst["target"]
    outputs: list[Path] = []

    # ==========================================
    # 图 1：三品种标准化价格走势对比
    # ==========================================
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for k, style in zip(keys, LINE_STYLES):
        norm = df[f"{k}_close"] / df[f"{k}_close"].iloc[0]
        ax.plot(
            df.index,
            norm,
            label=f"{names[k]}主力 ({k.upper()})",
            linewidth=1.6,
            **style,
        )
    ax.set_ylabel("标准化价格 (基期=1.0)")
    ax.set_xlabel("交易日期")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", frameon=True)
    plt.tight_layout()
    p = outdir / "fig1_normalized_prices.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    outputs.append(p)

    # ==========================================
    # 图 2：Kalman Filter 动态对冲比例 beta 时变轨迹
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.2), sharex=True)
    for ax, h, color in ((ax1, h1, "#1f77b4"), (ax2, h2, "#ff7f0e")):
        ax.plot(
            ledger.index,
            ledger[f"beta_{h}"],
            label=rf"{names[h]}动态对冲系数 ($\beta_{{{h.upper()}}}$)",
            color=color,
            linewidth=1.6,
        )
        ax.set_ylabel(rf"$\beta_{{{h.upper()}}}$ 估计值")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", frameon=True)
    ax2.set_xlabel("交易日期")
    plt.tight_layout()
    p = outdir / "fig2_kalman_betas.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    outputs.append(p)

    # ==========================================
    # 图 3：价差 Z-score 序列与开平仓/止损阈值触发示意图
    # ==========================================
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    z = ledger["zscore"]
    ax.plot(ledger.index, z, label="残差价差 Z-score", color="#333333", linewidth=1.4)
    ax.axhline(z_open, color="#d62728", linestyle="--", linewidth=1.1, label=f"做空价差开仓阈值 (+{z_open})")
    ax.axhline(-z_open, color="#2ca02c", linestyle="--", linewidth=1.1, label=f"做多价差开仓阈值 (-{z_open})")
    ax.axhline(z_close, color="#1f77b4", linestyle="-.", linewidth=1.0, label=f"均值回归平仓线 ({z_close:.2f})")
    ax.axhline(z_stop, color="#9467bd", linestyle=":", linewidth=1.1, label=f"极端偏离止损线 (±{z_stop})")
    ax.axhline(-z_stop, color="#9467bd", linestyle=":", linewidth=1.1)

    # 标注持仓变化点（建仓与平仓），用目标腿的持仓判断
    pos_col = ledger[f"pos_{tk}"]
    pos_change = pos_col.diff().fillna(pos_col)
    open_idx = ledger.index[(pos_col != 0) & (pos_change != 0)]
    close_idx = ledger.index[(pos_col == 0) & (pos_change != 0)]
    ax.scatter(open_idx, z.loc[open_idx], color="#d62728", marker="^", s=38, zorder=5, label="建仓执行点")
    ax.scatter(close_idx, z.loc[close_idx], color="#1f77b4", marker="v", s=38, zorder=5, label="平仓/止损点")

    ax.set_ylabel("标准化价差 (Z-score)")
    ax.set_xlabel("交易日期")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)
    plt.tight_layout()
    p = outdir / "fig3_zscore_signals.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    outputs.append(p)

    # ==========================================
    # 图 4：账户权益与动态回撤对比图
    # ==========================================
    bh_eq, _ = buy_and_hold_equity(df, inst)
    strat_eq = ledger["equity"]
    strat_dd = (strat_eq - strat_eq.cummax()) / strat_eq.cummax() * 100.0
    bh_dd = (bh_eq - bh_eq.cummax()) / bh_eq.cummax() * 100.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]}
    )
    ax1.plot(common_idx, strat_eq / 1e4, label="Kalman统计套利策略（基线）", linewidth=1.8, color="#1f77b4")
    ax1.plot(common_idx, bh_eq / 1e4, label="等权买入持有策略（对照）", linewidth=1.5, linestyle="--", color="#ff7f0e")
    ax1.set_ylabel("账户权益（万元）")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="best", frameon=True)

    ax2.plot(common_idx, strat_dd, label="Kalman统计套利动态回撤 (%)", linewidth=1.6, color="#1f77b4")
    ax2.fill_between(common_idx, strat_dd, 0, color="#1f77b4", alpha=0.15)
    ax2.plot(common_idx, bh_dd, label="等权买入持有动态回撤 (%)", linewidth=1.4, linestyle="--", color="#d62728")
    ax2.fill_between(common_idx, bh_dd, 0, color="#d62728", alpha=0.10)
    ax2.set_ylabel("动态回撤（%）")
    ax2.set_xlabel("交易日期")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    p = outdir / "fig4_equity_drawdown.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    outputs.append(p)

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 4 张绩效图表")
    parser.add_argument("--set", default=DEFAULT_SET, help="品种组合，见 common.INSTRUMENT_SETS")
    parser.add_argument("--data", default=None, help="行情 CSV 路径，默认按品种组合取名")
    parser.add_argument("--ledger", default=DEFAULT_LEDGER_FILE, help="逐日风控台账路径")
    parser.add_argument("--outdir", default="figures", help="图片输出目录")
    # 阈值线要跟回测实际用的参数一致，否则图上的线是错的
    parser.add_argument("--z-open", type=float, default=0.65)
    parser.add_argument("--z-close", type=float, default=0.0)
    parser.add_argument("--z-stop", type=float, default=2.8)
    args = parser.parse_args()

    inst = get_instrument_set(args.set)
    df = load_market_data(args.data or inst["data_file"], inst)
    ledger = pd.read_csv(args.ledger, index_col=0, parse_dates=True).sort_index()

    outputs = make_figures(
        df, ledger, inst, Path(args.outdir), args.z_open, args.z_close, args.z_stop
    )
    print(f"品种组合：{inst['label']}")
    print("全部 4 张绩效图表已生成完毕：")
    for p in outputs:
        print(f"  {p}")


if __name__ == "__main__":
    main()
