"""F4 回归测试：取向不能因为「一套仓位的对冲腿取整为 0」被永久挡死。

对冲腿手数按可负担的成套规模推导，而不是先看一手。测试用放大的对冲腿乘数制造
「一套仓位里两条对冲腿都不足一手，但八套以上就有」的形状，检查：

1. 引擎照样建仓（旧的一手预闸门会在同一天直接放弃，且与权益无关地永久停摆）；
2. 挡单天数随权益增大而减少（说明挡的是「当下这套买不起对冲腿」，不是无条件拒绝）；
3. 任何一天都不会出现只有目标腿、两条对冲腿全为 0 的裸仓位；
4. 被挡的日期归入「取整粒度不够」而不是「资金不足」，两类计数互不串。

夹具价格是量纲化的玩具价，断言只看规则的逻辑与单调方向。
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from run_backtest import leg_lots, run_backtest


def _chunky_hedges(inst):
    """把两条对冲腿的乘数放大到目标腿的四倍量级：一套仓位建不起任何对冲手。"""
    out = copy.deepcopy(inst)
    out["multiplier"] = {**inst["multiplier"], "al": 20.0, "zn": 25.0}
    return out


def test_hedge_lots_come_from_the_whole_basket_set(market):
    df, inst = market
    big = _chunky_hedges(inst)
    cu_lot = float(df["cu_close"].iloc[-1]) * big["multiplier"]["cu"]
    al_lot = float(df["al_close"].iloc[-1]) * big["multiplier"]["al"]
    zn_lot = float(df["zn_close"].iloc[-1]) * big["multiplier"]["zn"]
    legs = ((0.55, al_lot), (0.45, zn_lot))

    # 前置条件：单套仓位的两条对冲腿都取整为 0，多套才不为 0
    assert leg_lots(1, cu_lot, *legs) == (0, 0)
    assert leg_lots(8, cu_lot, *legs) == (1, 1)

    results = {}
    for capital in (200_000.0, 2_000_000.0, 20_000_000.0):
        log, s = run_backtest(df, big, initial_capital=capital)
        results[capital] = s
        naked = (
            (log["pos_cu"].abs() > 0)
            & (log["pos_al"].abs() + log["pos_zn"].abs() == 0)
        )
        assert int(naked.sum()) == 0, "目标腿单独持仓说明预闸门被绕过成了裸方向敞口"

    small, large = results[200_000.0], results[20_000_000.0]
    # 引擎照样成交，而不是全样本 0 笔
    assert small["有效成交笔数"] > 0
    # 权益越大，「这套买不起对冲腿」的日子越少；资金闸门本身一次都没拦
    assert large["_blocked_open_days"] < small["_blocked_open_days"]
    assert large["有效成交笔数"] > small["有效成交笔数"]
    for s in results.values():
        assert s["_capital_blocked_days"] == 0
    # 成套规模变大后取整偏差收敛，这是「按整组推导对冲腿」的直接结果
    assert large["_hedge_dev_mean"] < small["_hedge_dev_mean"]
    assert np.isfinite(large["_hedge_dev_mean"])
