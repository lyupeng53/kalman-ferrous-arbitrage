"""signal_today 的定仓必须与回测走同一条路径。

回测里 F1/F4 之后，手数由 affordable_base_notional → int() → fit_baskets_within_margin
→ leg_lots 四步得出；signal_today 如果留着自己的 max(1, int(...)) 与「按计划名义算对冲腿」，
收盘后给出的手数和回测口径就不是同一个策略。这里锁三件事：

1. 建仓后的 权益/保证金 不低于建仓线（旧实现完全不看保证金）；
2. 目标腿计划不足一手时，plan 拒绝开仓并给出资金门槛，legacy 才强开一手；
3. 给出的手数等于用同一套 helper 重算的结果，缺一条腿就如实说明。
"""

from __future__ import annotations

import numpy as np
import pytest

from run_backtest import leg_lots
from signal_today import compute_next_signal, empty_state, report


def _open_gate(market):
    """把夹具的持仓量改成平滑增长、成交量改成常数，绕开量仓过滤。

    夹具里 OI 是独立同分布的对数正态，日变化率本来就常超过 0.25，会让
    can_open 直接为假；本文件只检查定仓，不想被过滤器拦住。
    """
    df, inst = market
    out = df.copy()
    n = len(out)
    for k in inst["keys"]:
        out[f"{k}_vol"] = 100_000.0
        out[f"{k}_oi"] = 50_000.0 * (1.001 ** np.arange(n))
    return out, inst


def _sig(market, equity, **kw):
    df, inst = _open_gate(market)
    args = dict(
        z_window=10,
        z_open=-1e9,  # 强制触发开仓分支，让测试与当日 z 无关
        z_close=0.0,
        z_stop=2.8,
        margin_rate=0.12,
    )
    args.update(kw)
    return compute_next_signal(df, inst, empty_state(inst), equity, **args)


def test_entry_margin_gate_is_enforced(market):
    """把建仓线抬到一定会让闸门收紧的倍数，检查输出真的落在门槛之上。"""
    tight = _sig(market, 200_000.0, entry_margin_ratio=40.0)
    assert tight["can_open"], "合成夹具应当通过量仓过滤，否则这条测试没在检查建仓"
    assert tight["target_regime"] != 0, "闸门应当先缩容，而不是把这次开仓直接清零"
    assert tight["risk_ratio"] >= 40.0 - 1e-6

    loose = _sig(market, 200_000.0)
    assert abs(loose["target_pos"]["cu"]) > abs(tight["target_pos"]["cu"]), "放宽建仓线后能建更多套"
    assert loose["risk_ratio"] < tight["risk_ratio"], "仓位变大，权益/保证金 应当下降"


def test_plan_refuses_when_target_leg_is_unaffordable(market):
    df, inst = market
    unit = float(df["cu_close"].iloc[-1]) * inst["multiplier"]["cu"]
    # 25% 权益买不起一手沪铜，但一整组套位的保证金仍然建得起
    equity = 3.0 * unit
    plan = _sig(market, equity, min_lot_mode="plan")
    assert plan["target_regime"] == 0
    assert plan["target_pos"] == {k: 0 for k in inst["keys"]}
    assert any("资金门槛" in n for n in plan["notes"])
    assert any(f"{unit / 0.25:,.0f}" in n for n in plan["notes"]), "应算出所需最低权益"

    legacy = _sig(market, equity, min_lot_mode="legacy")
    assert legacy["target_regime"] != 0
    assert abs(legacy["target_pos"]["cu"]) == 1
    assert any("敞口被 1 手下限放大" in n for n in legacy["notes"])


def test_lots_match_the_shared_helpers(market):
    df, inst = market
    sig = _sig(market, 200_000.0)
    tk, h1, h2 = inst["target"], inst["hedges"][0], inst["hedges"][1]
    cap = 2.0
    w = {h: max(-cap, min(cap, sig["betas"][h])) for h in (h1, h2)}
    t_lot = float(df[f"{tk}_close"].iloc[-1]) * inst["multiplier"][tk]
    legs = (
        (w[h1], float(df[f"{h1}_close"].iloc[-1]) * inst["multiplier"][h1]),
        (w[h2], float(df[f"{h2}_close"].iloc[-1]) * inst["multiplier"][h2]),
    )
    baskets = abs(sig["target_pos"][tk])
    expected = leg_lots(baskets, t_lot, *legs)
    assert (abs(sig["target_pos"][h1]), abs(sig["target_pos"][h2])) == expected
    # 对冲腿方向按 β 符号取反
    assert sig["target_pos"][h1] == -sig["target_regime"] * int(
        (w[h1] > 0) - (w[h1] < 0)
    ) * expected[0]


def test_unknown_min_lot_mode_raises(market):
    with pytest.raises(ValueError):
        _sig(market, 200_000.0, min_lot_mode="whatever")


def test_report_prints_the_capital_ladder(market, capsys):
    df, inst = market
    sig = _sig(market, 200_000.0)
    params = {
        "z_window": 10,
        "z_open": 0.65,
        "z_close": 0.0,
        "z_stop": 2.8,
        "size_fraction": 0.25,
        "min_lot_mode": "plan",
    }
    report(sig, params, inst)
    out = capsys.readouterr().out
    assert "定仓" in out and "plan" in out
    assert "权益/保证金" in out
