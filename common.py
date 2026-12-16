"""共享常量与工具函数。

script.py / run_backtest.py / generate_report_charts.py / signal_today.py 共用的
品种规格、默认参数与买入持有基准实现：乘数、最小变动价位和买入持有权益序列
只在这里定义一次，四个脚本共用，避免改一处漏一处。

品种组合用 ``INSTRUMENT_SETS`` 配置，``target`` 是被对冲的目标腿，``hedges`` 是
两条对冲腿。默认组合是有色金属 CU/AL/ZN，黑色系 RB/HC/I 记作 ``ferrous``。
两组的合约名义与资金门槛差别很大，绩效数字不能混用。

合约规格（multiplier 吨/手、tick 元/吨）会直接进滑点和盈亏计算，改动前请核对
交易所合约文本。滑点成本 = |手数| × 跳数 × tick × multiplier。
"""

from __future__ import annotations

import pandas as pd

_METALS_LEGS = {
    # 上期所：铜、铝、锌均为 5 吨/手；最小变动价位 10 / 5 / 5 元/吨。
    # 最小变动价位另用行情数据实测校验过（收盘价最小非零增量 10.0 / 5.0 / 5.0）。
    "cu": {"name": "沪铜", "symbol": "CU0", "multiplier": 5.0, "tick": 10.0},
    "al": {"name": "沪铝", "symbol": "AL0", "multiplier": 5.0, "tick": 5.0},
    "zn": {"name": "沪锌", "symbol": "ZN0", "multiplier": 5.0, "tick": 5.0},
}

_FERROUS_LEGS = {
    "rb": {"name": "螺纹钢", "symbol": "RB0", "multiplier": 10.0, "tick": 1.0},
    "hc": {"name": "热轧卷板", "symbol": "HC0", "multiplier": 10.0, "tick": 1.0},
    "i": {"name": "铁矿石", "symbol": "I0", "multiplier": 100.0, "tick": 0.5},
}

INSTRUMENT_SETS = {
    "base_metals": {
        "label": "有色金属 CU/AL/ZN",
        "target": "cu",
        "hedges": ("al", "zn"),
        "legs": _METALS_LEGS,
        "data_file": "cu_al_zn_daily.csv",
    },
    "ferrous": {
        "label": "黑色系 RB/HC/I",
        "target": "rb",
        "hedges": ("hc", "i"),
        "legs": _FERROUS_LEGS,
        "data_file": "rb_hc_i_daily.csv",
    },
    # 多品种组合模式：三个品种轮流做目标腿，各自独立跑同一套规则，再按等资金聚合。
    "metals_al": {
        "label": "有色金属 AL/CU/ZN（AL 为目标）",
        "target": "al",
        "hedges": ("cu", "zn"),
        "legs": _METALS_LEGS,
        "data_file": "cu_al_zn_daily.csv",
    },
    "metals_zn": {
        "label": "有色金属 ZN/CU/AL（ZN 为目标）",
        "target": "zn",
        "hedges": ("cu", "al"),
        "legs": _METALS_LEGS,
        "data_file": "cu_al_zn_daily.csv",
    },
    "ferrous_hc": {
        "label": "黑色系 HC/RB/I（HC 为目标）",
        "target": "hc",
        "hedges": ("rb", "i"),
        "legs": _FERROUS_LEGS,
        "data_file": "rb_hc_i_daily.csv",
    },
    "ferrous_i": {
        "label": "黑色系 I/RB/HC（I 为目标）",
        "target": "i",
        "hedges": ("rb", "hc"),
        "legs": _FERROUS_LEGS,
        "data_file": "rb_hc_i_daily.csv",
    },
}

# 组合模式：每个元素是一组互为替代的「目标腿」，等资金独立运行后聚合。
PORTFOLIO_SETS = {
    "metals": ("base_metals", "metals_al", "metals_zn"),
    "ferrous": ("ferrous", "ferrous_hc", "ferrous_i"),
}

DEFAULT_SET = "base_metals"

# 年化无风险利率，用于 Sharpe 计算。
# Sharpe 按超额收益定义：(年化收益率 - 年化无风险利率) / 年化波动率。
# 无风险利率默认 1.5%，可用 --risk-free 覆盖。
DEFAULT_RISK_FREE = 0.015

# 年化交易日数
TRADING_DAYS = 252

DEFAULT_LEDGER_FILE = "daily_risk_ledger.csv"


def get_instrument_set(name: str = DEFAULT_SET) -> dict:
    """返回指定品种组合的规格字典。

    keys 顺序固定为 [target, hedge1, hedge2]，其余字段都按这个顺序展开。
    """
    if name not in INSTRUMENT_SETS:
        raise KeyError(f"未知品种组合 {name!r}，可选：{sorted(INSTRUMENT_SETS)}")

    cfg = INSTRUMENT_SETS[name]
    keys = [cfg["target"], *cfg["hedges"]]
    legs = cfg["legs"]
    return {
        "name": name,
        "label": cfg["label"],
        "target": cfg["target"],
        "hedges": tuple(cfg["hedges"]),
        "keys": keys,
        "names": {k: legs[k]["name"] for k in keys},
        "symbols": {k: legs[k]["symbol"] for k in keys},
        "multiplier": {k: legs[k]["multiplier"] for k in keys},
        "tick": {k: legs[k]["tick"] for k in keys},
        "close_cols": [f"{k}_close" for k in keys],
        "data_file": cfg.get("data_file") or "_".join(keys) + "_daily.csv",
    }


def get_portfolio(name: str) -> tuple[str, ...]:
    """返回组合名对应的品种组合列表，供多品种组合回测使用。"""
    if name not in PORTFOLIO_SETS:
        raise KeyError(f"未知组合 {name!r}，可选：{sorted(PORTFOLIO_SETS)}")
    return PORTFOLIO_SETS[name]


def load_market_data(path: str, inst: dict) -> pd.DataFrame:
    """读取行情 CSV 并校验必需列。"""
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    missing = [c for c in inst["close_cols"] if c not in df.columns]
    if missing:
        raise ValueError(
            f"数据文件 {path} 缺少品种组合 {inst['label']} 需要的列: {missing}。"
            f"现有列：{list(df.columns)}"
        )
    return df


def buy_and_hold_equity(
    df: pd.DataFrame,
    inst: dict,
    initial_capital: float = 3_000_000.0,
    margin_rate: float = 0.12,
    fee_rate: float = 0.0002,
) -> tuple[pd.Series, float]:
    """等权买入持有三条腿的逐日权益序列。

    三个品种按 1/3 名义资金分配，保证金比例 12%，即合计约 8.33 倍杠杆。

    注意：这里只扣初始建仓手续费并按收盘价逐日盯市，**没有**保证金追缴与强平约束。
    所以在单边下跌行情中权益可以跌穿维持保证金，这是刻意保留的「理想化基准」，
    用来和带强平保护的策略做对照，详见 README 的「基准的已知局限」。
    """
    mult = inst["multiplier"]
    keys = inst["keys"]
    alloc_per_leg = (initial_capital / margin_rate) / len(keys)

    # 换月调整后的数据里 {k}_close 是后复权价，{k}_close_raw 是原始价：
    # 定手数与手续费按原始名义价值，盈亏按复权价（换月跳空已抹平）。
    has_raw = all(f"{k}_close_raw" in df.columns for k in keys)
    p0 = {
        k: float(df[f"{k}_close_raw" if has_raw else f"{k}_close"].iloc[0])
        for k in keys
    }
    p0_adj = {k: float(df[f"{k}_close"].iloc[0]) for k in keys}
    lots = {k: max(1, int(alloc_per_leg / (p0[k] * mult[k]))) for k in keys}

    init_notional = sum(lots[k] * p0[k] * mult[k] for k in keys)
    equity = initial_capital - init_notional * fee_rate
    for k in keys:
        equity = equity + lots[k] * (df[f"{k}_close"] - p0_adj[k]) * mult[k]

    return pd.Series(equity, index=df.index, name="bh_equity"), init_notional
