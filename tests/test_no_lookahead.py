"""前视偏差回归测试：篡改未来行情，历史决策与权益必须逐行不变。"""

from __future__ import annotations

import numpy as np
import pytest

from run_backtest import (
    compute_reversion_gate,
    compute_zscore,
    prepare_features,
    run_backtest,
)

CUT = 300


@pytest.fixture(scope="module")
def pair(market):
    df, inst = market
    tampered = df.copy()
    price_cols = [
        f"{key}_{field}"
        for key in inst["keys"]
        for field in ("open", "high", "low", "close", "close_raw")
    ]
    # 第 CUT 行起把价格整体抬高 50%。CUT 之前的任何输出都不允许改变；
    # CUT 当行本身已用到篡改后的价格，因此只比较到 CUT-1。
    tampered.loc[tampered.index[CUT]:, price_cols] *= 1.5
    return df, tampered, inst


def test_features_are_causal(pair):
    df, tampered, inst = pair
    data_a, _ = prepare_features(df, inst)
    data_b, _ = prepare_features(tampered, inst)

    for column in (
        "spread",
        "alpha",
        f"beta_{inst['hedges'][0]}",
        f"beta_{inst['hedges'][1]}",
    ):
        assert np.allclose(
            data_a[column].iloc[:CUT],
            data_b[column].iloc[:CUT],
            equal_nan=True,
        ), column

    z_a = compute_zscore(data_a, inst, 10, "raw")
    z_b = compute_zscore(data_b, inst, 10, "raw")
    assert np.allclose(z_a.iloc[:CUT], z_b.iloc[:CUT], equal_nan=True)


def test_reversion_gate_is_causal(pair):
    df, tampered, inst = pair
    ok_a, hl_a = compute_reversion_gate(df, inst)
    ok_b, hl_b = compute_reversion_gate(tampered, inst)

    assert np.array_equal(ok_a[:CUT], ok_b[:CUT])
    assert np.allclose(hl_a[:CUT], hl_b[:CUT], equal_nan=True)


def test_backtest_path_is_causal(pair):
    df, tampered, inst = pair
    log_a, _ = run_backtest(df, inst)
    log_b, _ = run_backtest(tampered, inst)

    for key in inst["keys"]:
        assert np.array_equal(
            log_a[f"pos_{key}"].iloc[:CUT],
            log_b[f"pos_{key}"].iloc[:CUT],
        ), key
    assert np.allclose(
        log_a["equity"].iloc[:CUT], log_b["equity"].iloc[:CUT]
    )
