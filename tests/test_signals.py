"""信号与仓位缩放的单元测试：全部使用合成行情，不依赖 CSV。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from run_backtest import (
    compute_reversion_gate,
    compute_two_leg_zscore,
    compute_zscore,
    prepare_features,
    vol_target_notional,
)


@pytest.fixture(scope="module")
def features(market):
    df, inst = market
    data, _ = prepare_features(df, inst)
    return data, inst


def test_raw_zscore_uses_lagged_spread(features):
    data, inst = features
    window = 10
    z = compute_zscore(data, inst, window, "raw")
    spread = data["spread"]

    # spread[0] 是卡尔曼首期残差，已置为 NaN；rolling(10) 需要 10 个非空值，
    # 所以第一个有效 z 出现在第 window+1 行，用 spread[t-1] 与 [t-window, t) 的统计量。
    assert z.iloc[: window + 1].isna().all()
    window_slice = spread.iloc[1 : window + 1]
    expected = (spread.iloc[window] - window_slice.mean()) / window_slice.std(ddof=1)
    assert np.isclose(z.iloc[window + 1], expected)
    assert np.isfinite(z.iloc[window + 1 :]).all()


def test_two_leg_zscore_matches_definition(features):
    data, inst = features
    hedge = inst["hedges"][0]
    window = 10
    z = compute_two_leg_zscore(data, inst, hedge, window, "raw")

    r = data["y_log"] - data[f"beta_{hedge}"] * data[f"x_{hedge}"]
    mu = r.rolling(window).mean().shift(1)
    sigma = r.rolling(window).std(ddof=1).shift(1)
    expected = ((r.shift(1) - mu) / sigma.replace(0, np.nan)).to_numpy()

    assert z.shape == (len(data),)
    assert np.allclose(z, expected, equal_nan=True)


def test_vol_target_notional_scales_and_clips():
    equity = 1_000_000.0
    # 目标 5% / 实测 20% = 25% 名义，刚好等于基准
    assert np.isclose(vol_target_notional(equity, 0.20, 0.05), 250_000.0)
    # 1% 波动会算出 5 倍名义，被 0.25 × max_leverage(2.0) = 0.5 截断
    assert np.isclose(vol_target_notional(equity, 0.01, 0.05), 500_000.0)
    # 波动估计缺失或目标为 0 时退回 25% 基准
    assert np.isclose(vol_target_notional(equity, np.nan, 0.05), 250_000.0)
    assert np.isclose(vol_target_notional(equity, 0.20, 0.0), 250_000.0)
    # base_fraction 只影响兜底路径，不放大正常缩放结果
    assert np.isclose(
        vol_target_notional(equity, np.nan, 0.05, base_fraction=0.40), 400_000.0
    )
    assert np.isclose(vol_target_notional(equity, 0.20, 0.05, base_fraction=0.40), 250_000.0)


def test_reversion_gate_marks_linear_relationship(market):
    df, inst = market
    window = 60
    ok, half_life = compute_reversion_gate(df, inst, window, max_half_life=6.0)

    assert ok.shape == (len(df),)
    assert half_life.shape == (len(df),)
    # 前 window+1 行没有完整窗口
    assert np.isnan(half_life[: window + 1]).all()
    assert np.isfinite(half_life[window + 1 :]).any()

    finite = np.isfinite(half_life)
    assert (half_life[finite] >= 0.0).all()
    assert np.array_equal(ok, finite & (half_life <= 6.0))
