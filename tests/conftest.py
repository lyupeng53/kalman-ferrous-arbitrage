"""合成行情夹具：测试不依赖仓库里被 gitignore 的真实 CSV。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from common import get_instrument_set


@pytest.fixture(scope="session")
def market():
    """构造一组三腿对数价格，使 y 与 x1、x2 在构造上协整。

    共同因子负责长期同向，OU 残差负责均值回复；这样既能让卡尔曼估出
    接近 0.55 / 0.45 的 β，也能稳定触发 z 开仓，便于做冒烟与前视测试。
    """
    inst = get_instrument_set("base_metals")
    rng = np.random.default_rng(20261214)
    n = 420
    index = pd.bdate_range("2023-01-02", periods=n)

    common = np.cumsum(rng.normal(0.0002, 0.008, n))
    x_al = 4.60 + common + np.cumsum(rng.normal(0.0, 0.006, n))
    x_zn = 4.25 + common + np.cumsum(rng.normal(0.0, 0.007, n))

    ou = np.zeros(n)
    for t in range(1, n):
        ou[t] = 0.90 * ou[t - 1] + rng.normal(0.0, 0.006)
    y_cu = 0.55 * x_al + 0.45 * x_zn + ou

    logs = {"cu": y_cu, "al": x_al, "zn": x_zn}
    df = pd.DataFrame(index=index)
    for key, log_price in logs.items():
        close = np.exp(log_price)
        gap = rng.normal(0.0, 0.003, n)
        open_ = close * np.exp(gap)
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 0.004, n)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 0.004, n)))
        df[f"{key}_open"] = open_
        df[f"{key}_high"] = high
        df[f"{key}_low"] = low
        df[f"{key}_close"] = close
        df[f"{key}_close_raw"] = close
        df[f"{key}_vol"] = rng.lognormal(10.0, 0.25, n)
        df[f"{key}_oi"] = rng.lognormal(11.0, 0.15, n)
        df[f"{key}_roll"] = 0

    return df, inst
