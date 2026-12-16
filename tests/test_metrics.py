from __future__ import annotations

import numpy as np
import pandas as pd

from run_backtest import summarize_performance


def test_summary_basic():
    equity = pd.Series([100.0, 110.0, 105.0, 120.0])
    summary = summarize_performance(
        equity,
        initial_capital=100.0,
        trade_pnls=[10.0, -5.0, 20.0],
        traded_notional_sum=1000.0,
        liquidations=0,
        risk_free_rate=0.015,
    )

    assert summary["累计收益率"] == "20.00%"
    assert summary["有效成交笔数"] == 3
    assert summary["胜率"] == "66.67%"
    assert np.isclose(summary["盈亏比"], 6.0)
    assert summary["最大回撤"] == "-4.55%"


def test_summary_handles_no_trades():
    equity = pd.Series([100.0, 100.0, 100.0])
    summary = summarize_performance(
        equity,
        initial_capital=100.0,
        trade_pnls=[],
        traded_notional_sum=0.0,
        liquidations=0,
        risk_free_rate=0.015,
    )

    assert summary["有效成交笔数"] == 0
    assert summary["胜率"] == "N/A"
    assert summary["盈亏比"] == "N/A"
