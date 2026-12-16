"""资金闸门与风控阶梯的回归测试：约束必须可达，并且必须真的改变行为。

夹具用 conftest 的合成行情（不联网、不依赖被 gitignore 的真实 CSV）。夹具价格是量纲
化的玩具价，因此测试一律用「多少倍目标腿一手名义」表示本金，并把保证金率放大到极端
值来让风控阶梯可判定——测的是规则的逻辑，不是某个历史价位。
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from run_backtest import (
    MIN_RUNNABLE_CAPITAL,
    affordable_base_notional,
    fit_baskets_within_margin,
    hedge_deviation,
    leg_lots,
    run_backtest,
)


def _lot_notional(df, inst) -> float:
    """样本末日的目标腿一手名义价值。"""
    k = inst["target"]
    return float(df[f"{k}_close"].iloc[-1]) * inst["multiplier"][k]


def _run(df, inst, **kwargs):
    return run_backtest(df, inst, **kwargs)


def _expensive_target(inst):
    """把目标腿乘数放大 10 倍：目标腿一手远贵于对冲腿，制造「计划不足一手」的窗口。"""
    big = copy.deepcopy(inst)
    big["multiplier"] = {
        **inst["multiplier"],
        inst["target"]: inst["multiplier"][inst["target"]] * 10,
    }
    return big


def test_min_runnable_capital_is_four_target_lots():
    """常量语义：25% 权益刚好买得起一手目标腿，即本金 ≥ 4 倍一手名义。

    92,180 元/吨是 README 记录的 2026-12-11 沪铜收盘，乘数 5 吨/手来自合约表。
    """
    from common import get_instrument_set

    cu_lot = 92_180.0 * get_instrument_set("base_metals")["multiplier"]["cu"]
    assert MIN_RUNNABLE_CAPITAL == pytest.approx(4.0 * cu_lot, rel=0.01)


def test_plan_mode_blocks_unaffordable_target_leg(market):
    """目标腿买不起一手时：plan 不开仓，legacy 用 max(1,·) 强开并顶高杠杆。"""
    df, inst = market
    big = _expensive_target(inst)
    capital = 3.0 * _lot_notional(df, big)  # 25% 计划名义 = 0.75 手 < 1 手

    _, plan = _run(df, big, initial_capital=capital, min_lot_mode="plan")
    _, legacy = _run(df, big, initial_capital=capital, min_lot_mode="legacy")

    assert plan["_plan_below_one_lot_days"] > 0
    assert plan["有效成交笔数"] == 0
    assert legacy["有效成交笔数"] > 0
    # legacy 的一手下限把名义推到权益之上，这正是旧口径的隐性杠杆
    assert legacy["_notional_ratio_peak"] > 1.0
    assert legacy["_notional_ratio_peak"] > plan["_notional_ratio_peak"]


def test_entry_gate_lowers_leverage(market):
    """建仓闸门沿单调方向压低杠杆：闸门越紧，名义/权益峰值越低、成交越少。

    夹具的保证金率是默认 12%，目标腿放大 10 倍后一手名义远大于权益，所以
    ratio=1（只在权益亏光后才追缴）时名义峰值实测 3.69 倍权益，正好是修复前
    「仓位与本金无关」的形态。`_avg_entry_fraction` 记的是计划比例，闸门靠挡单
    生效时它不变，因此断言只看成交笔数与真实名义峰值。
    """
    df, inst = market
    big = _expensive_target(inst)
    capital = 3.0 * _lot_notional(df, big)

    _, loose = _run(
        df,
        big,
        initial_capital=capital,
        min_lot_mode="legacy",
        entry_margin_ratio=1.0,
        margin_call_ratio=1.0,
    )
    _, tight = _run(
        df,
        big,
        initial_capital=capital,
        min_lot_mode="legacy",
        entry_margin_ratio=8.0,
        margin_call_ratio=1.0,
    )
    assert loose["_notional_ratio_peak"] > 1.0
    assert tight["_notional_ratio_peak"] < 1.0
    assert tight["_notional_ratio_peak"] < loose["_notional_ratio_peak"]
    assert tight["有效成交笔数"] < loose["有效成交笔数"]
    assert tight["_capital_blocked_days"] > 0
    # 闸门缩的是套数，不是某条腿：三腿名义比例不随闸门变化
    assert np.isfinite(tight["_hedge_dev_mean"]) and np.isfinite(loose["_hedge_dev_mean"])
    assert abs(tight["_hedge_dev_mean"] - loose["_hedge_dev_mean"]) < 0.05


def test_ladder_closes_book_below_call_line(market):
    """追缴线可达：跌破当天整组平仓，台账里不留「持仓但已在线下」的行。

    保证金率取 5.0 是把名义压到权益量级的极端参数，只用于让阶梯可判定；
    默认 12% 下这套定仓规则（名义 ≤ 25% 权益）本来就到不了追缴线。
    """
    df, inst = market
    call = 1.6
    log, summary = _run(
        df,
        inst,
        initial_capital=3_000_000.0,
        min_lot_mode="legacy",
        margin_rate=5.0,
        entry_margin_ratio=1.0,
        margin_call_ratio=call,
        liquidation_ratio=1.0,
    )
    assert summary["_margin_calls"] + summary["强平次数"] > 0
    held = log["margin_used"] > 0
    assert held.any()
    ratio = log.loc[held, "equity"] / log.loc[held, "margin_used"]
    assert ratio.min() >= call - 1e-9


def test_default_margin_rate_leaves_ladder_slack(market):
    """默认口径（12% 保证金、25% 名义）下阶梯不会触发，必须报告而不是假装它在跑。"""
    df, inst = market
    log, summary = _run(df, inst, initial_capital=3_000_000.0)
    held = log["margin_used"] > 0
    assert held.any()
    assert summary["_margin_calls"] == 0
    assert summary["强平次数"] == 0
    assert log.loc[held, "risk_ratio"].min() > summary["_margin_call_ratio"]
    assert np.allclose(
        log.loc[held, "risk_ratio"], log.loc[held, "equity"] / log.loc[held, "margin_used"]
    )


def test_affordable_base_notional_algebra():
    """闸门反解：equity = notional × (ratio × margin_rate + cost_buffer_rate)。"""
    equity, rate, ratio = 3_000_000.0, 0.12, 1.5
    gross = 1.0 + 0.4 + 0.3
    base = affordable_base_notional(equity, gross, rate, ratio)
    assert base * gross * rate == pytest.approx(equity / ratio)
    # 带上双边成本后同一笔名义更贵，可用名义必须变小
    with_cost = affordable_base_notional(equity, gross, rate, ratio, 0.001)
    assert with_cost < base
    n = with_cost * gross
    assert (equity - n * 0.001) / (n * rate) == pytest.approx(ratio)
    assert affordable_base_notional(0.0, gross, rate, ratio) == 0.0
    assert affordable_base_notional(equity, 0.0, rate, ratio) == 0.0


def test_fit_baskets_within_margin_is_whole_group():
    """缩手数只能整组增减：每档对冲腿按该档名义重算，压不出缺腿仓位。"""
    cu_lot, al_lot, zn_lot = 450_000.0, 100_000.0, 120_000.0
    legs = ((-0.6, al_lot), (0.5, zn_lot))
    equity = 30_000_000.0
    rate = 0.12

    def max_dev(n: int) -> float:
        h1, h2 = leg_lots(n, cu_lot, *legs)
        worst = 0.0
        for lots, lot, weight in ((h1, al_lot, 0.6), (h2, zn_lot, 0.5)):
            want = weight * n * cu_lot
            worst = max(worst, abs(lots * lot - want) / want)
        return worst

    # 宽松闸门：计划手数原样通过
    assert fit_baskets_within_margin(8, cu_lot, legs, equity, rate, 25.0) == 8
    n = fit_baskets_within_margin(8, cu_lot, legs, equity, rate, 40.0)
    assert 0 < n < 8
    # 选中档必须真的达标，且高一档不达标（取的是第一档而不是任意档）
    def ratio(k: int) -> float:
        h1, h2 = leg_lots(k, cu_lot, *legs)
        gross = k * cu_lot + h1 * al_lot + h2 * zn_lot
        return equity / (gross * rate)

    assert ratio(n) >= 40.0
    assert all(ratio(k) < 40.0 for k in range(n + 1, 9))
    # 取整偏差随规模收敛：一手粒度是小额本金下的主要误差来源
    assert max_dev(8) < max_dev(1)
    # 权益盖不住最小成套仓位时返回 0（挡单），而不是留下半套
    assert fit_baskets_within_margin(8, cu_lot, legs, 100_000.0, rate, 1.0) == 0
    assert fit_baskets_within_margin(0, cu_lot, legs, equity, rate, 1.0) == 0


def test_leg_lots_pins_hedge_to_one_target_lot():
    """成套单位锚定「一手目标腿」的名义，取整用 round 而不是 floor。"""
    cu_lot, al_lot, zn_lot = 471_000.0, 98_900.0, 120_000.0
    b_al, b_zn = 0.59, 0.558
    unit_al, unit_zn = leg_lots(1, cu_lot, (b_al, al_lot), (b_zn, zn_lot))
    assert (unit_al, unit_zn) == (3, 2)
    # β 为 0 的腿不参与建仓；目标腿 0 手时整套都是 0
    assert leg_lots(0, cu_lot, (b_al, al_lot), (b_zn, zn_lot)) == (0, 0)
    assert leg_lots(1, cu_lot, (0.0, al_lot), (b_zn, zn_lot)) == (0, 2)
    # 多手仓位按当档名义重算对冲，偏差应低于一手粒度的水平
    dev = hedge_deviation(
        {"cu": 4, "al": -12, "zn": -8}, "cu", "al", "zn",
        {"cu": 94_200.0, "al": 19_780.0, "zn": 24_000.0},
        {"cu": 5.0, "al": 5.0, "zn": 5.0}, b_al, b_zn,
    )
    assert dev < 0.10
