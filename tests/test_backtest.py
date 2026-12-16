"""回测引擎的冒烟测试：只验证契约（长度、索引、会计恒等式、互斥开关）。"""

from __future__ import annotations

import numpy as np
import pytest

from run_backtest import run_backtest


def test_backtest_smoke(market):
    df, inst = market
    initial = 1_000_000.0
    log, summary = run_backtest(df, inst, initial_capital=initial)

    assert len(log) == len(df)
    assert log.index.equals(df.index)
    assert np.isfinite(log["equity"]).all()
    assert log["equity"].iloc[0] == pytest.approx(initial)
    assert summary["_final_equity"] == pytest.approx(log["equity"].iloc[-1])

    # 毛收益 - 成本 = 净收益，三者必须闭合
    gross_minus_cost = summary["_gross_pnl"] - summary["_cost_sum"]
    assert gross_minus_cost == pytest.approx(
        summary["_final_equity"] - initial, abs=0.05
    )

    # 持仓必须是整数手
    for key in inst["keys"]:
        assert log[f"pos_{key}"].dtype.kind in "iu"


def test_maker_queue_conflicts_with_maker_ratio(market):
    df, inst = market
    with pytest.raises(ValueError, match="maker_queue"):
        run_backtest(df, inst, maker_queue=True, maker_ratio=0.5)


def test_reversion_gate_blocks_all_entries(market):
    df, inst = market
    blocked = np.zeros(len(df), dtype=bool)
    log, summary = run_backtest(
        df, inst, initial_capital=1_000_000.0, reversion_filter=True, reversion_ok=blocked
    )

    assert summary["有效成交笔数"] == 0
    assert np.allclose(log["equity"], 1_000_000.0)
    for key in inst["keys"]:
        assert (log[f"pos_{key}"] == 0).all()


def test_maker_queue_fill_ratio_is_a_ratio(market):
    df, inst = market
    _, summary = run_backtest(df, inst, maker_queue=True, queue_ticks=1)

    filled = summary["_maker_legs"]
    total = summary["_maker_legs_total"]
    assert 0 <= filled <= total
    if total:
        assert 0.0 <= summary["_maker_fill_ratio"] <= 1.0
    else:
        assert np.isnan(summary["_maker_fill_ratio"])
