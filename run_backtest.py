"""卡尔曼滤波动态对冲与回测仿真。

回测口径：

1. Sharpe = (年化收益率 − 年化无风险利率) / 年化波动率，默认 rf=1.5%。
2. 当日定仓只用 t-1 期已估计出的对冲系数，不用当日收盘价更新后的系数下单。
3. 首期残差置为 NaN：初始状态 β_{0|0}=0 时 e_0 等于对数价格本身，不是价差。
4. 强平按次数统计，强平之后允许重新开仓。
5. 找不到持仓量列时显式报错，不静默填 0。
6. 对冲权重不设下限、只保留 ±2.0 上限，方向按 β 的符号定。
7. 开仓成本计入该笔交易的盈亏，每笔成交自带自己的开仓费用。
8. 品种组合可配置，见 common.INSTRUMENT_SETS。
9. 资金与保证金是硬约束：建仓前要求「权益 / 建仓后占用保证金 ≥ entry_margin_ratio」，
   权益/保证金跌破 margin_call_ratio 追缴、跌破 liquidation_ratio 强平；对冲腿按
   目标腿实际成交名义成套取整（--min-lot-mode plan），两条腿都为 0 时不下单。
10. 回测结束打印「交易诊断」：成交区间、持仓日占比、缺失对冲腿的笔数、被挡开仓日数
    （区分「取整粒度不够」与「资金不足」）、偏离 β、权益/保证金比区间、名义峰值。

用法：
    python run_backtest.py                          # 最近五年回测（默认）
    python run_backtest.py --years 0                # 全样本回测
    python run_backtest.py --set ferrous            # 黑色系 RB/HC/I
    python run_backtest.py --sweep --train-years 3  # 近五年：前三年选参，后两年样本外
    python run_backtest.py --years 0 --sweep --train-years 5  # 全历史口径的选参

成本与数据口径开关（可叠加）：
    python run_backtest.py --cost-scenarios         # 挂单/返佣成本情景表
    python run_backtest.py --roll-adjust            # 换月调整连续合约 + 换月成本
    python run_backtest.py --residual-mode beta_fixed  # β 固定残差
    python run_backtest.py --portfolio metals --capital 3000000  # 三品种轮换做目标腿

模型与组合方式开关：
    python run_backtest.py --intercept --kalman-fit mle      # 截距 + 似然调参
    python run_backtest.py --rotation metals --capital 5000000  # 单账户最强信号轮动
    python experiments_model_rotation.py                     # 模型/组合对比（3 年选参 / 2 年验证）
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import (
    DEFAULT_LEDGER_FILE,
    DEFAULT_RISK_FREE,
    DEFAULT_SET,
    TRADING_DAYS,
    buy_and_hold_equity,
    get_instrument_set,
    get_portfolio,
    load_market_data,
)

# 对冲权重只保留防杠杆失控的上限，不设下限：下限会把模型判定为无需对冲的腿
# 强行顶到某个固定比例，实际对冲与 β 估计不一致（铁矿石腿在约 90% 的交易日 β<0.2）。
HEDGE_WEIGHT_CAP = 2.0

# 截距 α 的状态噪声占总状态噪声 δ 的比例。α 是价差的长期水平，应当比 β 漂移得更慢，
# 否则模型会把每一次价差偏离都吸收进截距，z 值永远回不到阈值。
INTERCEPT_Q_RATIO = 0.01

# 回复性过滤：滚动静态 OLS 残差的 AR(1) 半衰期上限（交易日）。
# 卡尔曼 spread 是「一步预测误差」，天然接近白噪声（φ≈-1），拿它做半衰期没有区分度；
# 这里改用过去 N 日静态 OLS 残差，衡量价格关系本身的回复速度。
DEFAULT_REVERSION_WINDOW = 60
DEFAULT_MAX_HALF_LIFE = 6.0

# Maker 队列模型：挂单放在前一日收盘价，只有当日价格穿透该价位 1 跳才视为排到队成交。
DEFAULT_QUEUE_TICKS = 1

# 波动率目标：按 spread 日变化的滚动年化波动缩放名义仓位，默认只在显式开启时生效。
DEFAULT_VOL_WINDOW = 20
DEFAULT_VOL_MAX_LEVERAGE = 2.0
DEFAULT_VOL_MIN_LEVERAGE = 0.25


def kalman_fit(
    y: np.ndarray,
    x: np.ndarray,
    delta: float = 1e-4,
    ve: float = 1e-3,
    intercept: bool = False,
    ll_skip: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """逐期递推估计状态与残差，返回 (betas, spreads, alpha, loglik)。

    状态 theta = [beta1, beta2]；``intercept=True`` 时扩展为 [alpha, beta1, beta2]，
    观测方程 y_t = alpha + beta1·x1 + beta2·x2 + e_t。状态噪声 Q 的对角为
    [r·delta, delta, delta]（r = INTERCEPT_Q_RATIO），截距只允许缓慢漂移。

    初始状态：beta_{0|0}=0、P_{0|0}=I。无截距时首期残差 e_0 等于目标腿对数价格本身
    （沪铜约 11），不是价差，置为 NaN；有截距时用首日 y_0 初始化 alpha，
    e_0 为 0，同样不进入价差序列。

    loglik 是高斯新息似然 -0.5·Σ[log(2πF_t) + e_t²/F_t]，前 ll_skip 期不计入，
    用于 δ / V_e 的极大似然选择。
    """
    T, k = x.shape
    m = k + (1 if intercept else 0)
    betas = np.zeros((T, k))
    alpha = np.zeros(T)
    spreads = np.full(T, np.nan)
    ll = 0.0

    theta = np.zeros(m)
    if intercept:
        # 截距从首日水平起步。若从 0 起步，要花上百期才能收敛到 log 价格量级，
        # 这段时间的 β 会被共线性带偏。
        theta[0] = y[0]
    P = np.eye(m)
    q = np.full(m, delta)
    if intercept:
        q[0] = INTERCEPT_Q_RATIO * delta
    Q = np.diag(q)

    for t in range(T):
        theta_pred = theta.copy()
        P_pred = P + Q if t > 0 else P.copy()

        zt = np.concatenate(([1.0], x[t])) if intercept else x[t]
        y_hat = float(zt @ theta_pred)
        e_t = float(y[t] - y_hat)
        if t > 0:
            spreads[t] = e_t

        F_t = float(zt @ P_pred @ zt.T) + ve
        K_t = (P_pred @ zt) / F_t
        theta = theta_pred + K_t * e_t
        P = (np.eye(m) - np.outer(K_t, zt)) @ P_pred

        if intercept:
            alpha[t] = theta[0]
            betas[t] = theta[1:]
        else:
            betas[t] = theta
        if t >= ll_skip:
            ll += -0.5 * (np.log(2.0 * np.pi * F_t) + e_t * e_t / F_t)

    return betas, spreads, alpha, ll


def kalman_hedge_ratios(
    y: np.ndarray,
    x: np.ndarray,
    delta: float = 1e-4,
    ve: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """无截距口径的状态空间滤波（三腿价差的默认口径）。

    初始状态取 β_{0|0}=0、P_{0|0}=I_2，此时首期残差 e_0 = y_0 - 0 等于目标腿的对数
    价格本身（沪铜约 11、螺纹钢约 8 的量级），并不是价差，会把第一个滚动窗口的均值
    和标准差带偏，因此 spreads[0] 置为 NaN 剔除。
    """
    betas, spreads, _, _ = kalman_fit(y, x, delta, ve, intercept=False)
    return betas, spreads


def prepare_features(
    df: pd.DataFrame,
    inst: dict,
    exclude_extreme_pct: float = 0.0,
    intercept: bool = False,
    delta: float = 1e-4,
    ve: float = 1e-3,
) -> tuple[pd.DataFrame, pd.Series]:
    """计算与 Z 阈值参数无关的特征，供参数扫描时复用。

    卡尔曼滤波、量比、持仓变化率都不依赖 z_window / z_open / z_stop，
    扫描时只算一次可以省掉大量重复计算。``intercept`` / ``delta`` / ``ve``
    属于模型设定，改它们必须重算特征。
    """
    data = df.copy()
    tgt, h1, h2 = inst["target"], inst["hedges"][0], inst["hedges"][1]

    if exclude_extreme_pct > 0:
        # 分位数在全样本上计算，用到了未来信息。这只用于稳健性检验（不构成可交易规则），
        # 属于刻意保留的敏感性分析口径，不是策略信号的一部分。
        ret_mat = data[inst["close_cols"]].pct_change().abs().mean(axis=1)
        thresh = ret_mat.quantile(1.0 - exclude_extreme_pct)
        data = data[ret_mat <= thresh].copy()

    y = np.log(data[f"{tgt}_close"].to_numpy())
    x = np.column_stack(
        [np.log(data[f"{h1}_close"].to_numpy()), np.log(data[f"{h2}_close"].to_numpy())]
    )

    betas, spreads, alpha, _ = kalman_fit(y, x, delta, ve, intercept)
    data["spread"] = spreads
    data["alpha"] = alpha
    data[f"beta_{h1}"] = betas[:, 0]
    data[f"beta_{h2}"] = betas[:, 1]
    # 保留对数价格，供 beta_fixed 残差口径按「当前 β」重算整个滚动窗口。
    data["y_log"] = y
    data[f"x_{h1}"] = x[:, 0]
    data[f"x_{h2}"] = x[:, 1]
    # 当日定仓只能使用 t-1 期已经估计出的系数：当日行里的 beta 已经用当日
    # 收盘价做过测量更新，直接拿来下单等于用当日信息定当日仓位。
    data[f"beta_{h1}_lag1"] = data[f"beta_{h1}"].shift(1)
    data[f"beta_{h2}_lag1"] = data[f"beta_{h2}"].shift(1)
    data["alpha_lag1"] = data["alpha"].shift(1)

    # 多维特征过滤：量比与持仓变化率（均严格使用 shift(1) 避免未来信息）
    keys = inst["keys"]
    vol_ratio = (
        sum(
            data[f"{k}_vol"] / data[f"{k}_vol"].rolling(20).mean().replace(0, np.nan)
            for k in keys
        )
        / len(keys)
    ).shift(1)
    # 持仓变化率按 0.4 / 0.3 / 0.3 加权，目标腿权重最高
    weights = {tgt: 0.4, h1: 0.3, h2: 0.3}
    oi_chg = (
        sum(data[f"{k}_oi"].pct_change().fillna(0.0) * weights[k] for k in keys)
    ).shift(1)

    data["can_open"] = (vol_ratio.fillna(1.0) < 3.0) & (oi_chg.fillna(0.0).abs() < 0.25)

    return data, oi_chg


def beta_fixed_zscore(data: pd.DataFrame, inst: dict, window: int) -> pd.Series:
    """用「当前 β」重算滚动窗口，剔除 β 漂移对残差统计量的污染。

    原始口径的 spread_t = y_t - β_t·x_t 每天都换 β，滚动均值 μ 和标准差 σ 里混进了
    β 自身的漂移；于是残差的「回复」有一部分只是 β 在动，固定手数的仓位吃不到。

    这里对第 t 行的决策使用 β_{t-1}（与定仓同一期，不含未来信息），把窗口内每一期
    都按同一个 β_{t-1} 重算残差，再算 μ、σ 与 z。价格关系没动时，z 不会被 β 漂移
    推着走；真的偏离时才给信号。有截距时同样用 α_{t-1} 重算。
    """
    tgt, h1, h2 = inst["target"], inst["hedges"][0], inst["hedges"][1]
    y = data["y_log"].to_numpy(dtype=float)
    x1 = data[f"x_{h1}"].to_numpy(dtype=float)
    x2 = data[f"x_{h2}"].to_numpy(dtype=float)
    b1 = data[f"beta_{h1}"].to_numpy(dtype=float)
    b2 = data[f"beta_{h2}"].to_numpy(dtype=float)
    alpha = (
        data["alpha"].to_numpy(dtype=float)
        if "alpha" in data.columns
        else np.zeros(len(data))
    )

    z = np.full(len(data), np.nan)
    for t in range(window, len(data)):
        if not (np.isfinite(b1[t - 1]) and np.isfinite(b2[t - 1])
                and np.isfinite(alpha[t - 1])):
            continue
        lo = t - window
        r = y[lo:t] - alpha[t - 1] - b1[t - 1] * x1[lo:t] - b2[t - 1] * x2[lo:t]
        mu = float(r.mean())
        sd = float(r.std(ddof=1))
        if sd <= 1e-12:
            continue
        z[t] = (r[-1] - mu) / sd
    return pd.Series(z, index=data.index)


def compute_zscore(
    data: pd.DataFrame, inst: dict, z_window: int, residual_mode: str
) -> pd.Series:
    """按残差口径计算 z 序列，供回测、轮动与样本外复用。"""
    if residual_mode == "raw":
        spread_s = data["spread"]
        mu = spread_s.rolling(z_window).mean().shift(1)
        sigma = spread_s.rolling(z_window).std(ddof=1).shift(1)
        return (spread_s.shift(1) - mu) / sigma.replace(0, np.nan)
    if residual_mode == "beta_fixed":
        return beta_fixed_zscore(data, inst, z_window)
    raise ValueError(f"未知 residual_mode: {residual_mode}")


def compute_reversion_gate(
    df: pd.DataFrame,
    inst: dict,
    window: int = DEFAULT_REVERSION_WINDOW,
    max_half_life: float = DEFAULT_MAX_HALF_LIFE,
) -> tuple[np.ndarray, np.ndarray]:
    """滚动静态 OLS 残差的 AR(1) 半衰期，作为开仓前的回复性门。

    为什么不用卡尔曼 spread：它是「一步预测误差」，在 δ=1e-4 下几乎就是白噪声
    （实测滚动 AR(1) 系数中位数约 -0.9），半衰期恒为 1 天，过滤不起作用。这里改用
    过去 ``window`` 日对数价格的静态 OLS 残差，衡量这段价格关系自身是否在回复。

    第 t 行只使用 t-1 及之前的数据（窗口 [t-window, t)），返回：
      - ``ok``：半衰期有限且不超过 ``max_half_life``，且 AR(1) 系数在 (0, 1)；
      - ``half_life``：对应半衰期（交易日），φ<=0 记为 0，φ>=1 记为 inf。
    """
    tgt, h1, h2 = inst["target"], inst["hedges"][0], inst["hedges"][1]
    y = np.log(df[f"{tgt}_close"].to_numpy(dtype=float))
    x = np.column_stack(
        [
            np.ones(len(df)),
            np.log(df[f"{h1}_close"].to_numpy(dtype=float)),
            np.log(df[f"{h2}_close"].to_numpy(dtype=float)),
        ]
    )
    n = len(df)
    half_life = np.full(n, np.nan)
    if window < 5 or n <= window + 2:
        return np.zeros(n, dtype=bool), half_life

    for t in range(window + 1, n):
        lo = t - window
        ys = y[lo:t]
        xs = x[lo:t]
        try:
            coef, *_ = np.linalg.lstsq(xs, ys, rcond=None)
        except np.linalg.LinAlgError:
            continue
        r = ys - xs @ coef
        prev, nxt = r[:-1], r[1:]
        den = float(prev @ prev)
        if den <= 1e-18:
            continue
        phi = float(prev @ nxt / den)
        if phi <= 0.0:
            half_life[t] = 0.0
        elif phi < 1.0:
            half_life[t] = -np.log(2.0) / np.log(phi)
        else:
            half_life[t] = np.inf

    ok = np.isfinite(half_life) & (half_life <= max_half_life)
    return ok, half_life


def compute_two_leg_zscore(
    data: pd.DataFrame,
    inst: dict,
    hedge: str,
    z_window: int,
    residual_mode: str = "raw",
) -> np.ndarray:
    """目标腿对单条对冲腿的两腿价差 z。

    整数手取整有时会把一条对冲腿截成 0，实际持仓只剩「目标腿 + 另一条腿」。
    这时仍用三腿 z 出场，会让出场条件停留在模型里的价差，而不是账户真实持有的
    两腿价差。这里按 ``hedge`` 给出的那条腿计算两腿残差及其滚动 z，供出场使用。

    raw 口径用逐期 β，beta_fixed 口径用 β_{t-1} 重算整个窗口，与主 z 保持一致。
    """
    y = data["y_log"].to_numpy(dtype=float)
    xh = data[f"x_{hedge}"].to_numpy(dtype=float)
    bh = data[f"beta_{hedge}"].to_numpy(dtype=float)
    n = len(y)
    z = np.full(n, np.nan)

    if residual_mode == "raw":
        r = pd.Series(y - bh * xh, index=data.index)
        mu = r.rolling(z_window).mean().shift(1)
        sigma = r.rolling(z_window).std(ddof=1).shift(1)
        return ((r.shift(1) - mu) / sigma.replace(0, np.nan)).to_numpy()

    if residual_mode == "beta_fixed":
        for t in range(z_window, n):
            if not np.isfinite(bh[t - 1]):
                continue
            lo = t - z_window
            rr = y[lo:t] - bh[t - 1] * xh[lo:t]
            mu = float(rr.mean())
            sd = float(rr.std(ddof=1))
            if sd > 1e-12:
                z[t] = (rr[-1] - mu) / sd
        return z

    raise ValueError(f"未知 residual_mode: {residual_mode}")


def compute_spread_vol(
    data: pd.DataFrame, window: int = DEFAULT_VOL_WINDOW
) -> np.ndarray:
    """spread 日变化的滚动年化波动，供波动率目标缩放仓位。

    价差 P&L ≈ 名义 × Δspread，因此 ``target_vol / sig_ann`` 就是「让仓位年化波动
    等于目标」的名义/权益比例。严格使用 shift(1)，避免用当日变化定当日仓位。
    """
    ds = data["spread"].diff()
    return (
        ds.rolling(window).std(ddof=1).shift(1).to_numpy(dtype=float)
        * np.sqrt(252.0)
    )


def vol_target_notional(
    equity: float,
    sig_ann: float,
    target_vol: float,
    min_leverage: float = DEFAULT_VOL_MIN_LEVERAGE,
    max_leverage: float = DEFAULT_VOL_MAX_LEVERAGE,
    base_fraction: float = 0.25,
) -> float:
    """按目标年化波动反推目标腿名义；上下限相对 25% 基准，而不是相对传入的基准。

    用 0.25×min/max 做边界，是为了让轮动（单笔基准 25%/N）与单品种（25%）在同一
    风险尺度上比较：目标波动相同，名义就相同，不因账户模式不同而缩小。
    """
    if (
        target_vol <= 0.0
        or not np.isfinite(sig_ann)
        or sig_ann <= 1e-9
    ):
        return base_fraction * max(equity, 0.0)
    frac = float(
        np.clip(
            target_vol / sig_ann,
            0.25 * min_leverage,
            0.25 * max_leverage,
        )
    )
    return frac * max(equity, 0.0)


# ---------------------------------------------------------------------------
# 资金与保证金约束：开仓前先确认本金真的盖得住这三条腿
# ---------------------------------------------------------------------------

# 期货公司的风控比 = 账户权益 / 占用保证金。低于 1 意味着保证金已经穿掉本金，
# 交易所会在盘中结算时强行平仓；1.0~1.3 之间是追缴区，客户被要求补钱或自行减仓。
# 沪铜一手名义约 46 万元，按 25%×权益 的计划名义反推：低于这个本金，
# 计划仓位买不起一手，只能靠取整放大杠杆或者干脆不建仓。
MIN_RUNNABLE_CAPITAL = 1_850_000.0
DEFAULT_ENTRY_MARGIN_RATIO = 1.50
DEFAULT_MARGIN_CALL_RATIO = 1.30
DEFAULT_LIQUIDATION_RATIO = 1.00


def notional_of(
    positions: dict[str, int], size_price: dict[str, float], mult: dict[str, float]
) -> float:
    """持仓的合计名义价值（元）。"""
    return sum(abs(v) * size_price[k] * mult[k] for k, v in positions.items() if v)


def margin_of(
    positions: dict[str, int],
    size_price: dict[str, float],
    mult: dict[str, float],
    margin_rate: float,
) -> float:
    """持仓占用的保证金（元），按三腿名义分别乘以保证金率后合计。"""
    return notional_of(positions, size_price, mult) * margin_rate


def risk_ratio(equity: float, margin_used: float) -> float:
    """账户权益对占用保证金的倍数；空仓时为 inf，不参与风控判定。"""
    if margin_used <= 0.0:
        return np.inf
    return equity / margin_used


def affordable_base_notional(
    equity: float,
    gross_weight: float,
    margin_rate: float,
    entry_margin_ratio: float,
    cost_buffer_rate: float = 0.0,
) -> float:
    """在建仓风控比与双边成本约束下，一组三腿最多能占用多少「每腿基准名义」。

    三腿合计名义 ≈ base × (1 + |w1| + |w2|)。要求扣完开仓成本之后
    权益 / 保证金 仍 ≥ entry_margin_ratio，即
    equity ≥ notional × (ratio × margin_rate + cost_buffer_rate)，反解 base。
    cost_buffer_rate 是「每单位名义的开平仓费用 + 滑点」比例。
    """
    denom = entry_margin_ratio * margin_rate + cost_buffer_rate
    if equity <= 0.0 or gross_weight <= 0.0 or denom <= 0.0:
        return 0.0
    return equity / denom / gross_weight


def leg_lots(
    target_lots: int,
    target_lot_notional: float,
    *legs: tuple[float, float],
) -> tuple[int, ...]:
    """按目标腿「实际拿到的名义」推导对冲腿手数，四舍五入取整。

    ``legs`` 为 ``(β 权重, 该腿一手名义)`` 的序列。价差建在对数价上，β 就是名义
    权重，因此对冲比例应当锚定目标腿真实占用的名义，而不是建仓前的计划名义。
    取整用 round：小手数区间里 int() 会把对冲比例单向压向 0，等于给组合留下
    一段没有被模型解释的方向性敞口。
    """
    realized = max(0, int(target_lots)) * float(target_lot_notional)
    out: list[int] = []
    for weight, lot_notional in legs:
        if realized <= 0.0 or float(lot_notional) <= 0.0:
            out.append(0)
            continue
        lots = int(round(realized * abs(float(weight)) / float(lot_notional)))
        out.append(max(0, lots))
    return tuple(out)


def hedge_deviation(
    positions: dict,
    target: str,
    h1: str,
    h2: str,
    size_price,
    mult,
    w_h1: float,
    w_h2: float,
) -> float:
    """建仓当刻，两条对冲腿偏离 β 要求名义的最大相对偏差。"""
    t_notional = abs(int(positions.get(target, 0))) * float(size_price[target]) * float(mult[target])
    if t_notional <= 0.0:
        return float("nan")
    worst = 0.0
    for key, weight in ((h1, w_h1), (h2, w_h2)):
        want = abs(float(weight)) * t_notional
        if want <= 0.0:
            continue
        got = abs(int(positions.get(key, 0))) * float(size_price[key]) * float(mult[key])
        worst = max(worst, abs(got - want) / want)
    return worst

def fit_baskets_within_margin(
    target_lots: int,
    target_lot_notional: float,
    legs: tuple[tuple[float, float], ...],
    equity: float,
    margin_rate: float,
    min_ratio: float,
    cost_buffer_rate: float = 0.0,
) -> int:
    """从计划目标腿手数往下，返回本金盖得住的第一档，0 表示成套仓位建不起来。

    每一档的手数都由 leg_lots 按「该档目标腿名义」重新推导，所以缩手数不会把
    某条腿单独压成 0（那是缺腿的方向性敞口），也不会让对冲比例锁死在一手粒度上
    ——规模越大，取整偏离 β 的比例越小。三腿共用一张保证金表，故按合计名义判定。
    """
    for n in range(max(0, int(target_lots)), 0, -1):
        hedge_lots = leg_lots(n, target_lot_notional, *legs)
        gross = n * target_lot_notional + sum(
            lots * lot_notional for lots, (_, lot_notional) in zip(hedge_lots, legs)
        )
        if gross <= 0.0:
            return n
        used = gross * margin_rate
        if (equity - gross * cost_buffer_rate) / used >= min_ratio:
            return n
    return 0


def fit_kalman_mle(
    df: pd.DataFrame,
    inst: dict,
    intercept: bool = False,
    delta_grid: list[float] | None = None,
    ve_grid: list[float] | None = None,
    ll_skip: int = 0,
) -> tuple[float, float, float]:
    """在给定样本上用极大似然选 δ 与 V_e，返回 (delta, ve, loglik)。

    只在训练段上调用，再把选出的参数原样用到样本外，避免用样本外数据调模型。
    前 ll_skip 期不计入似然（默认 min(60, T/20)），避开滤波收敛期。
    """
    delta_grid = delta_grid or [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    ve_grid = ve_grid or [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

    tgt, h1, h2 = inst["target"], inst["hedges"][0], inst["hedges"][1]
    y = np.log(df[f"{tgt}_close"].to_numpy(dtype=float))
    x = np.column_stack(
        [
            np.log(df[f"{h1}_close"].to_numpy(dtype=float)),
            np.log(df[f"{h2}_close"].to_numpy(dtype=float)),
        ]
    )
    if ll_skip <= 0:
        ll_skip = min(60, max(10, len(df) // 20))

    best = (-np.inf, delta_grid[0], ve_grid[0])
    for d in delta_grid:
        for v in ve_grid:
            _, _, _, ll = kalman_fit(y, x, d, v, intercept, ll_skip=ll_skip)
            if ll > best[0]:
                best = (ll, d, v)
    return best[1], best[2], best[0]


def summarize_performance(
    equity_series: pd.Series,
    initial_capital: float,
    trade_pnls: list[float],
    traded_notional_sum: float,
    liquidations: int,
    risk_free_rate: float = DEFAULT_RISK_FREE,
) -> dict:
    """十项绩效指标。

    Sharpe = (年化收益率 - 年化无风险利率) / 年化波动率。
    波动率按完整权益序列计算，空仓日（权益不变、收益为 0）也计入，因此会低估
    持仓期的真实波动，这是原口径的固有性质，未改动。

    带 _ 前缀的键是给参数扫描排序用的数值，不进展示表格。
    """
    ret = equity_series.pct_change().fillna(0.0)
    ann_factor = np.sqrt(TRADING_DAYS)

    total_ret = equity_series.iloc[-1] / initial_capital - 1.0
    ann_ret = ret.mean() * TRADING_DAYS
    ann_vol = ret.std(ddof=1) * ann_factor
    max_dd = ((equity_series - equity_series.cummax()) / equity_series.cummax()).min()
    sharpe = (ann_ret - risk_free_rate) / ann_vol if ann_vol > 1e-12 else 0.0

    wins = [p for p in trade_pnls if p > 0]
    losses = [p for p in trade_pnls if p < 0]
    win_rate = (len(wins) / len(trade_pnls)) if trade_pnls else np.nan
    gross_win = sum(wins) if wins else 0.0
    gross_loss = abs(sum(losses)) if losses else 0.0
    profit_factor = (
        (gross_win / gross_loss)
        if gross_loss > 1e-12
        else (np.inf if gross_win > 0 else np.nan)
    )

    # 平均权益非正时换手率无意义，直接返回 N/A：买入持有基准没有强平约束，
    # 权益可以跌成负数，用小数兜底会得到天文数字。
    avg_equity = float(equity_series.mean())
    turnover = traded_notional_sum / avg_equity if avg_equity > 0 else np.nan

    return {
        "期末权益": round(float(equity_series.iloc[-1]), 2),
        "累计收益率": f"{total_ret * 100:.2f}%",
        "年化波动率": f"{ann_vol * 100:.2f}%",
        "最大回撤": f"{max_dd * 100:.2f}%",
        "年化Sharpe": round(float(sharpe), 2),
        "胜率": f"{win_rate * 100:.2f}%" if pd.notna(win_rate) else "N/A",
        "盈亏比": (
            round(float(profit_factor), 2)
            if pd.notna(profit_factor) and np.isfinite(profit_factor)
            else "N/A"
        ),
        "换手率": round(float(turnover), 2) if pd.notna(turnover) else "N/A",
        "有效成交笔数": int(len(trade_pnls)),
        "强平次数": int(liquidations),
        "_total_ret": float(total_ret),
        "_sharpe": float(sharpe),
        "_profit_factor": float(profit_factor) if pd.notna(profit_factor) else np.nan,
        "_win_rate": float(win_rate) if pd.notna(win_rate) else np.nan,
        "_max_dd": float(max_dd),
        "_ann_ret": float(ann_ret),
    }


def run_backtest(
    df: pd.DataFrame,
    inst: dict,
    initial_capital: float = 3_000_000.0,
    z_window: int = 10,
    z_open: float = 0.65,
    z_close: float = 0.0,
    z_stop: float = 2.8,
    margin_rate: float = 0.12,
    fee_rate: float = 0.0002,
    slippage_ticks: int = 1,
    exclude_extreme_pct: float = 0.0,
    risk_free_rate: float = DEFAULT_RISK_FREE,
    features: tuple[pd.DataFrame, pd.Series] | None = None,
    hedge_cap: float = HEDGE_WEIGHT_CAP,
    maker_ratio: float = 0.0,
    rebate: float = 0.0,
    residual_mode: str = "raw",
    use_roll_cost: bool = False,
    keep_trades: bool = False,
    intercept: bool = False,
    delta: float = 1e-4,
    ve: float = 1e-3,
    reversion_filter: bool = False,
    reversion_window: int = DEFAULT_REVERSION_WINDOW,
    max_half_life: float = DEFAULT_MAX_HALF_LIFE,
    reversion_ok: np.ndarray | None = None,
    two_leg_exit: bool = False,
    maker_queue: bool = False,
    queue_ticks: int = DEFAULT_QUEUE_TICKS,
    vol_target: float = 0.0,
    vol_window: int = DEFAULT_VOL_WINDOW,
    vol_max_leverage: float = DEFAULT_VOL_MAX_LEVERAGE,
    vol_min_leverage: float = DEFAULT_VOL_MIN_LEVERAGE,
    entry_margin_ratio: float = DEFAULT_ENTRY_MARGIN_RATIO,
    margin_call_ratio: float = DEFAULT_MARGIN_CALL_RATIO,
    liquidation_ratio: float = DEFAULT_LIQUIDATION_RATIO,
    min_lot_mode: str = "plan",
) -> tuple[pd.DataFrame, dict]:
    if min_lot_mode not in ("plan", "legacy"):
        raise ValueError(f"未知 min_lot_mode: {min_lot_mode}")
    # 建仓后要同时高于建仓闸门与追缴线，否则会出现「刚平完又建一个
    # 收盘就跌破追缴线的仓位」，风控阶梯当天就成了摆设。
    eff_entry_ratio = max(entry_margin_ratio, margin_call_ratio)
    if features is None:
        features = prepare_features(df, inst, exclude_extreme_pct, intercept, delta, ve)
    data, oi_chg = features

    if not 0.0 <= maker_ratio <= 1.0:
        raise ValueError("maker_ratio 必须在 [0, 1] 之间")
    if maker_queue and maker_ratio > 0.0:
        raise ValueError("maker_queue 与 maker_ratio 不能同时使用：前者是排队模型，后者是乐观上界")
    # 挂单只减滑点：按 maker_ratio 的比例按零滑点成交，其余仍按 taker 计。
    # 未建模挂单未成交/排队风险，因此这是乐观上界，不是可直接复制的实盘假设。
    eff_slip = slippage_ticks * (1.0 - maker_ratio)
    # 换月必须实际成交，不能按挂单免滑点；队列模型下统一按 taker 计换月。
    roll_slip = slippage_ticks if maker_queue else eff_slip
    eff_fee = max(0.0, fee_rate - rebate)

    keys = inst["keys"]
    # 注意目标腿的键用 tk 而不是 tgt：主循环里 tgt 是「目标持仓」字典，不能被覆盖
    tk, h1, h2 = inst["target"], inst["hedges"][0], inst["hedges"][1]
    mult = inst["multiplier"]
    tick = inst["tick"]

    if residual_mode == "raw":
        zscore = compute_zscore(data, inst, z_window, "raw")
    elif residual_mode == "beta_fixed":
        zscore = compute_zscore(data, inst, z_window, "beta_fixed")
    else:
        raise ValueError(f"未知 residual_mode: {residual_mode}")

    if reversion_filter and reversion_ok is None:
        reversion_ok, _ = compute_reversion_gate(
            data, inst, reversion_window, max_half_life
        )
    rev_ok_arr = (
        np.asarray(reversion_ok, dtype=bool)
        if reversion_filter and reversion_ok is not None
        else np.ones(len(data), dtype=bool)
    )
    z_two_leg = (
        {
            h: compute_two_leg_zscore(data, inst, h, z_window, residual_mode)
            for h in (h1, h2)
        }
        if two_leg_exit
        else {}
    )
    sig_ann_arr = (
        compute_spread_vol(data, vol_window) if vol_target > 0.0 else np.full(len(data), np.nan)
    )

    if use_roll_cost:
        missing = [f"{k}_roll" for k in keys if f"{k}_roll" not in data.columns]
        if missing:
            raise ValueError(
                f"数据缺少换月标记列 {missing}。请先运行 build_main_contracts.py 生成 "
                "换月调整后的行情，或用 --data 指向该文件。"
            )
        roll_flags = {
            k: data[f"{k}_roll"].fillna(0).to_numpy(dtype=int) for k in keys
        }
    else:
        roll_flags = {k: np.zeros(len(data), dtype=int) for k in keys}

    # 主循环里全部用 numpy 数组取数，参数扫描要跑上百组，逐行 .iloc 太慢
    close = {k: data[f"{k}_close"].to_numpy(dtype=float) for k in keys}
    # 后复权序列用于盈亏（换月跳空已抹平），但定手数、计手续费和保证金要用原始价格：
    # 复权价在早期被累计换月价差缩放（CU 约 -10%），拿它算名义价值会系统性放大仓位。
    has_raw = all(f"{k}_close_raw" in data.columns for k in keys)
    size_px = {
        k: (data[f"{k}_close_raw"].to_numpy(dtype=float) if has_raw else close[k])
        for k in keys
    }
    # 队列模型判断「有没有排到队」需要当日高低开；换月复权行情里这些列是复权价，
    # 与前一日收盘在同一价格空间，可以直接比较。
    open_arr = {k: data[f"{k}_open"].to_numpy(dtype=float) for k in keys}
    high_arr = {k: data[f"{k}_high"].to_numpy(dtype=float) for k in keys}
    low_arr = {k: data[f"{k}_low"].to_numpy(dtype=float) for k in keys}
    z_arr = zscore.to_numpy(dtype=float)
    can_open_arr = data["can_open"].to_numpy(dtype=bool)
    beta_h1_arr = data[f"beta_{h1}"].to_numpy(dtype=float)
    beta_h2_arr = data[f"beta_{h2}"].to_numpy(dtype=float)
    beta_h1_lag = data[f"beta_{h1}_lag1"].to_numpy(dtype=float)
    beta_h2_lag = data[f"beta_{h2}_lag1"].to_numpy(dtype=float)
    alpha_arr = (
        data["alpha"].to_numpy(dtype=float)
        if "alpha" in data.columns
        else np.zeros(len(data))
    )
    oi_chg_arr = oi_chg.to_numpy(dtype=float)
    index = data.index

    cash = initial_capital
    pos = {k: 0 for k in keys}
    regime = 0
    entry_equity = initial_capital
    trade_pnls: list[float] = []
    traded_notional_sum = 0.0
    liquidations = 0
    records = []
    # 诊断计数：整数手截断会让对冲腿在权益下降时取整为 0，进而触发「两腿都为 0
    # 不开仓」。有色金属 100 万本金下这会从某一时点起把策略永久停摆，必须显式报告。
    trade_dates: list[pd.Timestamp] = []
    trade_costs: list[float] = []
    open_trade_cost = 0.0
    held_days = 0
    blocked_open_days = 0
    partial_hedges = 0
    cost_sum = 0.0
    roll_cost_sum = 0.0
    roll_events = 0
    rev_blocked_days = 0
    maker_legs_filled = 0
    maker_legs_total = 0
    two_leg_exit_uses = 0
    # 资金约束诊断：挡单天数、缩容建仓次数、追缴平仓次数、持仓期的风控比与杠杆峰值
    margin_calls = 0
    capital_blocked_days = 0
    margin_scaled_entries = 0
    plan_below_one_lot_days = 0
    risk_ratio_min_held = np.inf
    notional_ratio_peak = 0.0
    entry_hedge: str | None = None
    entry_fractions: list[float] = []
    hedge_devs: list[float] = []

    for t in range(len(index)):
        price = {k: close[k][t] for k in pos}
        size_price = {k: size_px[k][t] for k in pos}
        z_val = z_arr[t]
        can_open = bool(can_open_arr[t])

        if t > 0:
            pnl_step = sum(
                pos[k] * (price[k] - close[k][t - 1]) * mult[k] for k in pos
            )
            cash += pnl_step

        # 换月成本：后复权后的价格序列已经不含跳空，但实际持仓要在新旧合约间换一次，
        # 按「平旧 + 开新」两个单边计费。只在换月日持有该腿时计提。
        if use_roll_cost and t > 0:
            for k in keys:
                if roll_flags[k][t] and pos[k] != 0:
                    rc = abs(pos[k]) * (
                        2.0 * roll_slip * tick[k] * mult[k]
                        + 2.0 * eff_fee * size_price[k] * mult[k]
                    )
                    cash -= rc
                    cost_sum += rc
                    open_trade_cost += rc
                    roll_cost_sum += rc
                    roll_events += 1

        margin_used = margin_of(pos, size_price, mult, margin_rate)
        equity = cash

        # 风控阶梯：权益 / 占用保证金 跌破追缴线或强平线时整组平仓。
        # 平仓作用于三条腿而不是其中一条：砍对冲腿会把套利变成单边方向敞口，
        # 砍目标腿会让剩下的两腿不再是原策略的价差。追缴与强平在回测里做同一件
        # 事（清仓），但分开计数，读者能看出是哪一档被触发。
        rr = risk_ratio(equity, margin_used)
        hit_liq = margin_used > 0.0 and rr < liquidation_ratio
        hit_call = margin_used > 0.0 and rr < margin_call_ratio
        if hit_liq or hit_call:
            if hit_liq:
                liquidations += 1
            else:
                margin_calls += 1
            close_notional = notional_of(pos, size_price, mult)
            liq_fee = close_notional * eff_fee
            cash -= liq_fee
            cost_sum += liq_fee
            open_trade_cost += liq_fee
            traded_notional_sum += close_notional
            trade_pnls.append(cash - entry_equity)
            trade_costs.append(open_trade_cost)
            open_trade_cost = 0.0
            trade_dates.append(index[t])
            pos = {k: 0 for k in pos}
            regime = 0
            entry_hedge = None
            equity = cash
            margin_used = 0.0

        # 回复性门只拦开仓，不拦平仓：已持有的仓位仍需按原规则退出。
        gate_ok = bool(rev_ok_arr[t])
        z_exit = z_val
        used_two_leg = False
        if two_leg_exit and entry_hedge is not None and z_two_leg:
            zv2 = z_two_leg[entry_hedge][t]
            if np.isfinite(zv2):
                z_exit = zv2
                used_two_leg = True

        target_regime = regime
        if np.isfinite(z_val):
            if regime == 0:
                if can_open and gate_ok and z_val > z_open:
                    target_regime = -1
                elif can_open and gate_ok and z_val < -z_open:
                    target_regime = 1
                elif can_open and not gate_ok and abs(z_val) > z_open:
                    rev_blocked_days += 1
            elif regime == -1:
                if abs(z_exit) >= z_stop or z_exit <= z_close:
                    target_regime = 0
                    if used_two_leg:
                        two_leg_exit_uses += 1
            elif regime == 1:
                if abs(z_exit) >= z_stop or z_exit >= -z_close:
                    target_regime = 0
                    if used_two_leg:
                        two_leg_exit_uses += 1

        if target_regime != regime:
            tgt = None
            planned_fraction = np.nan
            new_entry_hedge: str | None = None
            if target_regime == 0:
                tgt = {k: 0 for k in pos}
            else:
                w_h1 = beta_h1_lag[t]
                w_h2 = beta_h2_lag[t]
                if np.isfinite(w_h1) and np.isfinite(w_h2):
                    base_notional = vol_target_notional(
                        equity,
                        sig_ann_arr[t],
                        vol_target,
                        vol_min_leverage,
                        vol_max_leverage,
                        0.25,
                    )
                    # 不设下限：模型估计的对冲比例就是 β，权重接近 0 说明该腿对价差
                    # 没有解释力，不下单比强行顶到某个固定比例更诚实。
                    # 方向按 β 的符号定：价差 S = y - β1·x1 - β2·x2，做多价差时 x 腿取 -β 方向。
                    w_h1 = float(np.clip(w_h1, -hedge_cap, hedge_cap))
                    w_h2 = float(np.clip(w_h2, -hedge_cap, hedge_cap))
                    # 建仓前的本金闸门：三腿合计名义要占用保证金，占用额必须让
                    # 权益/保证金 留在 entry_margin_ratio 之上。盖不住就把基准名义
                    # 缩到闸门内，而不是让仓位超出本金。
                    gross_weight = 1.0 + abs(w_h1) + abs(w_h2)
                    # 双边成本率：手续费按名义计，滑点按「跳数 × 一跳 / 价格」折算成名义比例
                    slip_leg = slippage_ticks if maker_queue else eff_slip
                    cost_buffer_rate = 2.0 * (
                        eff_fee
                        + slip_leg * tick[tk] / max(size_price[tk], 1e-9)
                    )
                    cap_base = affordable_base_notional(
                        equity,
                        gross_weight,
                        margin_rate,
                        eff_entry_ratio,
                        cost_buffer_rate,
                    )
                    if base_notional > cap_base:
                        margin_scaled_entries += 1
                        base_notional = cap_base
                    planned_fraction = (
                        base_notional / equity if equity > 0 else np.nan
                    )
                    lots_t = int(base_notional / (size_price[tk] * mult[tk]))
                    if lots_t == 0:
                        # 目标腿连一手都盖不住。legacy 沿用旧口径的 max(1, ·)，把名义
                        # 强行顶到一手，实际杠杆高于计划仓位；plan 选择不开仓，让
                        # 「本金不够一个最小成套单位」成为看得见的挡单而非隐性加杠杆。
                        plan_below_one_lot_days += 1
                        if min_lot_mode == "legacy":
                            lots_t = 1
                    # 手数只能整组增减：目标腿先定档，对冲腿按该档实际名义推导，
                    # 不会出现「目标腿被一手粒度砍掉、对冲腿仍按计划名义配置」的
                    # 系统性超额对冲，也不会在缩容时留下缺腿的单边敞口。
                    lot_specs = (
                        (w_h1, size_price[h1] * mult[h1]),
                        (w_h2, size_price[h2] * mult[h2]),
                    )
                    baskets = (
                        fit_baskets_within_margin(
                            lots_t,
                            size_price[tk] * mult[tk],
                            lot_specs,
                            equity,
                            margin_rate,
                            eff_entry_ratio,
                            cost_buffer_rate,
                        )
                        if lots_t > 0
                        else 0
                    )
                    lots_h1, lots_h2 = leg_lots(
                        baskets, size_price[tk] * mult[tk], *lot_specs
                    )
                    if baskets > 0 and (lots_h1 > 0 or lots_h2 > 0):
                        tgt = {k: 0 for k in pos}
                        tgt[tk] = target_regime * baskets
                        tgt[h1] = -target_regime * int(np.sign(w_h1)) * lots_h1
                        tgt[h2] = -target_regime * int(np.sign(w_h2)) * lots_h2
                        hedge_devs.append(
                            hedge_deviation(
                                tgt, tk, h1, h2, size_price, mult, w_h1, w_h2
                            )
                        )
                        if lots_h1 == 0 or lots_h2 == 0:
                            partial_hedges += 1
                            if lots_h1 == 0 and lots_h2 > 0:
                                new_entry_hedge = h2
                            elif lots_h2 == 0 and lots_h1 > 0:
                                new_entry_hedge = h1
                    elif baskets > 0:
                        # 可负担的成套规模里两条对冲腿都取整为 0：只剩目标腿单腿就不是
                        # 套利，而是方向性押注，本期不开仓。这是取整粒度不够，不是没钱。
                        blocked_open_days += 1
                    else:
                        # 本金盖不住最小成套仓位（plan 下目标腿不足一手也落在这里）。
                        capital_blocked_days += 1

            if tgt is not None:
                delta_pos = {k: tgt[k] - pos[k] for k in pos}
                if any(v != 0 for v in delta_pos.values()):
                    if regime == 0 and target_regime != 0:
                        entry_fractions.append(planned_fraction)
                    slip_ticks_leg = slippage_ticks if maker_queue else eff_slip
                    slip_cost = 0.0
                    fill_adj = 0.0
                    legs_total = 0
                    legs_maker = 0
                    for k in keys:
                        dpos = delta_pos[k]
                        if dpos == 0:
                            continue
                        legs_total += 1
                        filled = False
                        if maker_queue and t > 0:
                            # 挂单放在前一日收盘：买入要跌破挂单价 queue_ticks 跳才算排到队，
                            # 卖出要涨破。没排到就按 taker 在收盘追单。
                            ref = close[k][t - 1]
                            if dpos > 0:
                                filled = (
                                    min(open_arr[k][t], low_arr[k][t])
                                    <= ref - queue_ticks * tick[k]
                                )
                            else:
                                filled = (
                                    max(open_arr[k][t], high_arr[k][t])
                                    >= ref + queue_ticks * tick[k]
                                )
                        if filled:
                            legs_maker += 1
                            # 限价单成交价：跳空穿过挂单价时按开盘价成交（买用 min、
                            # 卖用 max），否则按挂单价。买入后若收盘更低，这段浮亏
                            # 照实计入，避免把「排队成交」当成免费滑点。
                            exec_px = (
                                min(open_arr[k][t], ref)
                                if dpos > 0
                                else max(open_arr[k][t], ref)
                            )
                            fill_adj += dpos * (price[k] - exec_px) * mult[k]
                        else:
                            slip_cost += (
                                abs(dpos) * slip_ticks_leg * tick[k] * mult[k]
                            )
                    maker_legs_filled += legs_maker
                    maker_legs_total += legs_total
                    step_notional = sum(
                        abs(delta_pos[k]) * size_price[k] * mult[k] for k in pos
                    )
                    # 开仓成本计入该笔交易：entry_equity 记录在扣费之前，
                    # 否则每笔成交的盈亏漏掉自己的开仓费用，会系统性高估胜率与盈亏比。
                    # 校验方式：全部成交盈亏之和 = 权益变动 − 未平仓浮盈亏 − 成本合计。
                    cash_before_costs = cash
                    cash += fill_adj
                    step_cost = slip_cost + step_notional * eff_fee
                    cash -= step_cost
                    cost_sum += step_cost
                    open_trade_cost += step_cost
                    traded_notional_sum += step_notional

                    if regime != 0 and target_regime == 0:
                        trade_pnls.append(cash - entry_equity)
                        trade_costs.append(open_trade_cost)
                        open_trade_cost = 0.0
                        entry_hedge = None
                    if regime == 0 and target_regime != 0:
                        entry_equity = cash_before_costs
                        entry_hedge = new_entry_hedge

                    pos = tgt
                    regime = target_regime
                    equity = cash
                    trade_dates.append(index[t])

        margin_used = margin_of(pos, size_price, mult, margin_rate)
        margin_ratio = margin_used / equity if equity > 0 else np.nan
        if margin_used > 0.0:
            if equity > 0:
                risk_ratio_min_held = min(risk_ratio_min_held, equity / margin_used)
            notional_ratio_peak = max(
                notional_ratio_peak, margin_used / margin_rate / equity
            )

        row = {
            "date": index[t],
            "equity": equity,
            "margin_used": margin_used,
            "margin_ratio": margin_ratio,
            "risk_ratio": (equity / margin_used) if margin_used > 0.0 else np.nan,
            f"beta_{h1}": beta_h1_arr[t],
            f"beta_{h2}": beta_h2_arr[t],
            "zscore": z_val,
            "oi_chg_lag1": oi_chg_arr[t],
        }
        if intercept:
            row["alpha"] = alpha_arr[t]
        for k in keys:
            row[f"pos_{k}"] = pos[k]
        records.append(row)
        if any(pos[k] != 0 for k in keys):
            held_days += 1

    log_df = pd.DataFrame(records).set_index("date")
    summary = summarize_performance(
        log_df["equity"],
        initial_capital,
        trade_pnls,
        traded_notional_sum,
        liquidations,
        risk_free_rate,
    )
    summary["_first_trade"] = trade_dates[0] if trade_dates else pd.NaT
    summary["_last_trade"] = trade_dates[-1] if trade_dates else pd.NaT
    summary["_idle_days"] = (
        len(index) - 1 - index.get_loc(trade_dates[-1]) if trade_dates else len(index)
    )
    summary["_held_ratio"] = held_days / len(index)
    summary["_blocked_open_days"] = int(blocked_open_days)
    summary["_margin_calls"] = int(margin_calls)
    summary["_capital_blocked_days"] = int(capital_blocked_days)
    summary["_margin_scaled_entries"] = int(margin_scaled_entries)
    summary["_plan_below_one_lot_days"] = int(plan_below_one_lot_days)
    finite_devs = [d for d in hedge_devs if np.isfinite(d)]
    summary["_hedge_dev_mean"] = (
        round(float(np.mean(finite_devs)), 4) if finite_devs else float("nan")
    )
    summary["_hedge_dev_p95"] = (
        round(float(np.quantile(finite_devs, 0.95)), 4) if finite_devs else float("nan")
    )
    summary["_risk_ratio_min_held"] = (
        float(risk_ratio_min_held) if np.isfinite(risk_ratio_min_held) else np.nan
    )
    summary["_notional_ratio_peak"] = float(notional_ratio_peak)
    summary["_min_lot_mode"] = min_lot_mode
    summary["_entry_margin_ratio"] = float(eff_entry_ratio)
    summary["_margin_call_ratio"] = float(margin_call_ratio)
    summary["_liquidation_ratio"] = float(liquidation_ratio)
    summary["_partial_hedges"] = int(partial_hedges)
    summary["_rev_blocked_days"] = int(rev_blocked_days)
    summary["_two_leg_exits"] = int(two_leg_exit_uses)
    summary["_maker_legs"] = int(maker_legs_filled)
    summary["_maker_legs_total"] = int(maker_legs_total)
    summary["_maker_fill_ratio"] = (
        maker_legs_filled / maker_legs_total if maker_legs_total else np.nan
    )
    summary["_avg_entry_fraction"] = (
        float(np.nanmean(entry_fractions)) if entry_fractions else np.nan
    )
    summary["_vol_target"] = float(vol_target)
    final_equity = float(log_df["equity"].iloc[-1])
    # 毛收益 = 权益变动 + 全部成本。这是逐日盯市口径，包含期末未平仓浮盈亏，
    # 与「已平仓交易盈亏」不同，但和成本分解的恒等式严格一致。
    summary["_final_equity"] = final_equity
    summary["_cost_sum"] = round(cost_sum, 2)
    summary["_gross_pnl"] = round(final_equity - initial_capital + cost_sum, 2)
    summary["_traded_notional"] = traded_notional_sum
    summary["_liquidations"] = int(liquidations)
    summary["_roll_cost"] = round(roll_cost_sum, 2)
    summary["_roll_events"] = int(roll_events)
    summary["_intercept"] = bool(intercept)
    summary["_delta"] = float(delta)
    summary["_ve"] = float(ve)
    if keep_trades:
        summary["_trade_pnls"] = list(trade_pnls)
        summary["_trade_costs"] = [round(c, 2) for c in trade_costs]
    return log_df, summary


def calc_buy_and_hold(
    df: pd.DataFrame,
    inst: dict,
    initial_capital: float = 3_000_000.0,
    margin_rate: float = 0.12,
    fee_rate: float = 0.0002,
    risk_free_rate: float = DEFAULT_RISK_FREE,
) -> dict:
    """等权买入持有基准（无强平约束，见 common.buy_and_hold_equity 的说明）。"""
    eq, init_notional = buy_and_hold_equity(
        df, inst, initial_capital, margin_rate, fee_rate
    )
    return summarize_performance(
        eq, initial_capital, [], init_notional, 0, risk_free_rate
    )


def sweep(
    df: pd.DataFrame,
    inst: dict,
    grid: dict[str, list],
    risk_free_rate: float,
    slippage_ticks: int = 1,
    initial_capital: float = 3_000_000.0,
    maker_ratio: float = 0.0,
    rebate: float = 0.0,
    residual_mode: str = "raw",
    use_roll_cost: bool = False,
    fee_rate: float = 0.0002,
    intercept: bool = False,
    delta: float = 1e-4,
    ve: float = 1e-3,
    reversion_filter: bool = False,
    reversion_window: int = DEFAULT_REVERSION_WINDOW,
    max_half_life: float = DEFAULT_MAX_HALF_LIFE,
    two_leg_exit: bool = False,
    maker_queue: bool = False,
    queue_ticks: int = DEFAULT_QUEUE_TICKS,
    vol_target: float = 0.0,
    vol_window: int = DEFAULT_VOL_WINDOW,
    vol_max_leverage: float = DEFAULT_VOL_MAX_LEVERAGE,
    vol_min_leverage: float = DEFAULT_VOL_MIN_LEVERAGE,
    margin_rate: float = 0.12,
    entry_margin_ratio: float = DEFAULT_ENTRY_MARGIN_RATIO,
    margin_call_ratio: float = DEFAULT_MARGIN_CALL_RATIO,
    liquidation_ratio: float = DEFAULT_LIQUIDATION_RATIO,
    min_lot_mode: str = "plan",
) -> pd.DataFrame:
    """在给定网格上逐组回测，返回带参数列的结果表。"""
    features = prepare_features(df, inst, intercept=intercept, delta=delta, ve=ve)
    reversion_ok = None
    if reversion_filter:
        reversion_ok, _ = compute_reversion_gate(
            features[0], inst, reversion_window, max_half_life
        )
    rows = []
    for z_window in grid["z_window"]:
        for z_open in grid["z_open"]:
            for z_close in grid["z_close"]:
                for z_stop in grid["z_stop"]:
                    _, s = run_backtest(
                        df,
                        inst,
                        initial_capital=initial_capital,
                        z_window=z_window,
                        z_open=z_open,
                        z_close=z_close,
                        z_stop=z_stop,
                        slippage_ticks=slippage_ticks,
                        fee_rate=fee_rate,
                        risk_free_rate=risk_free_rate,
                        features=features,
                        maker_ratio=maker_ratio,
                        rebate=rebate,
                        residual_mode=residual_mode,
                        use_roll_cost=use_roll_cost,
                        intercept=intercept,
                        delta=delta,
                        ve=ve,
                        reversion_filter=reversion_filter,
                        reversion_window=reversion_window,
                        max_half_life=max_half_life,
                        reversion_ok=reversion_ok,
                        two_leg_exit=two_leg_exit,
                        maker_queue=maker_queue,
                        queue_ticks=queue_ticks,
                        vol_target=vol_target,
                        vol_window=vol_window,
                        vol_max_leverage=vol_max_leverage,
                        vol_min_leverage=vol_min_leverage,
                        margin_rate=margin_rate,
                        entry_margin_ratio=entry_margin_ratio,
                        margin_call_ratio=margin_call_ratio,
                        liquidation_ratio=liquidation_ratio,
                        min_lot_mode=min_lot_mode,
                    )
                    rows.append(
                        {
                            "z_window": z_window,
                            "z_open": z_open,
                            "z_close": z_close,
                            "z_stop": z_stop,
                            **s,
                        }
                    )
    return pd.DataFrame(rows)


def run_portfolio(
    df: pd.DataFrame,
    set_names: tuple[str, ...],
    initial_capital: float,
    **kwargs,
) -> tuple[dict, dict, dict, pd.Series]:
    """多品种组合：每个品种轮流做目标腿，等资金独立运行后聚合。

    子账户各自独立占用保证金、独立强平，聚合时只把权益逐日相加。这样做是保守的：
    没有跨品种保证金净额，也没有组合层风控；换来的是各子策略的规则完全一致、可逐项核对。
    """
    sub_capital = initial_capital / len(set_names)
    if (
        kwargs.get("min_lot_mode", "plan") != "legacy"
        and sub_capital < MIN_RUNNABLE_CAPITAL
    ):
        print(
            f"[!] 组合子账户本金 {sub_capital:,.0f} 元低于单个成套价差的最小可建仓本金 "
            f"{MIN_RUNNABLE_CAPITAL:,.0f} 元：25% 计划名义买不起一手沪铜，"
            "该子策略可能整段无成交。这是资金门槛，不是没有信号。"
        )
    logs: dict[str, pd.DataFrame] = {}
    sums: dict[str, dict] = {}

    for name in set_names:
        inst = get_instrument_set(name)
        log, s = run_backtest(
            df, inst, initial_capital=sub_capital, keep_trades=True, **kwargs
        )
        logs[name] = log
        sums[name] = s

    equity = sum(log["equity"] for log in logs.values())
    pooled_pnls: list[float] = []
    pooled_costs: list[float] = []
    for s in sums.values():
        pooled_pnls.extend(s["_trade_pnls"])
        pooled_costs.extend(s.get("_trade_costs", []))
    agg = summarize_performance(
        equity,
        initial_capital,
        pooled_pnls,
        sum(s["_traded_notional"] for s in sums.values()),
        sum(s["_liquidations"] for s in sums.values()),
        kwargs.get("risk_free_rate", DEFAULT_RISK_FREE),
    )
    agg["_final_equity"] = float(equity.iloc[-1])
    agg["_cost_sum"] = round(sum(s["_cost_sum"] for s in sums.values()), 2)
    agg["_gross_pnl"] = round(sum(s["_gross_pnl"] for s in sums.values()), 2)
    agg["_traded_notional"] = sum(s["_traded_notional"] for s in sums.values())
    agg["_liquidations"] = sum(s["_liquidations"] for s in sums.values())
    agg["_roll_cost"] = round(sum(s["_roll_cost"] for s in sums.values()), 2)
    agg["_roll_events"] = sum(s["_roll_events"] for s in sums.values())
    agg["_trade_pnls"] = pooled_pnls
    agg["_trade_costs"] = pooled_costs
    return logs, sums, agg, equity


def report_portfolio(
    logs: dict[str, pd.DataFrame],
    sums: dict[str, dict],
    agg: dict,
    equity: pd.Series,
    initial_capital: float,
) -> None:
    labels = {name: get_instrument_set(name)["label"] for name in logs}
    cols = list(logs)
    metric_rows = [
        "期末权益",
        "累计收益率",
        "年化波动率",
        "最大回撤",
        "年化Sharpe",
        "胜率",
        "盈亏比",
        "换手率",
        "有效成交笔数",
        "强平次数",
    ]
    table = pd.DataFrame(
        {
            **{labels[n]: {k: sums[n][k] for k in metric_rows} for n in cols},
            "组合": {k: agg[k] for k in metric_rows},
        }
    )
    print(table.to_string())

    print("\n组合成本分解（逐日盯市）：")
    print(
        f"  毛收益 {agg['_gross_pnl']:,.2f}   成本 {agg['_cost_sum']:,.2f}   "
        f"净额 {agg['_final_equity'] - initial_capital:,.2f}"
    )
    if agg["_roll_events"]:
        print(f"  其中换月成本 {agg['_roll_cost']:,.2f}（{agg['_roll_events']} 次持有腿换月）")

    print("\n子策略交易诊断：")
    for name in cols:
        s = sums[name]
        first, last = s["_first_trade"], s["_last_trade"]
        span = (
            f"{first.date()} ~ {last.date()}" if first is not None and not pd.isna(first) else "无成交"
        )
        print(
            f"  {labels[name]}: 成交 {span}  持仓 {s['_held_ratio'] * 100:.1f}%  "
            f"缺一腿 {s['_partial_hedges']} 笔  被挡 {s['_blocked_open_days']} 日"
        )

    ret = pd.DataFrame({n: logs[n]["equity"].pct_change() for n in cols}).dropna()
    if len(ret) > 2:
        print("\n子策略日收益相关系数：")
        print(ret.corr().round(3).to_string())

    idle = [n for n in cols if sums[n]["有效成交笔数"] == 0]
    if idle:
        print(
            "\n[!] 有子策略完全没有成交（"
            + "、".join(labels[n] for n in idle)
            + "）：子账户资金不足，对冲腿被整数手截成 0 手。"
            "有色金属里 CU 一手名义约 46 万，AL/ZN 做目标腿时仍要建 CU 对冲腿，"
            "按 25%×权益×β 估算每份至少要 330 万才能买得起一手 CU；"
            "黑色系铁矿石一手约 7.5 万，1M 拆三份时 I 方向的资金门槛也更高。"
        )


def run_rotation(
    df: pd.DataFrame,
    set_names: tuple[str, ...],
    initial_capital: float,
    z_window: int = 10,
    z_open: float = 0.65,
    z_close: float = 0.0,
    z_stop: float = 2.8,
    margin_rate: float = 0.12,
    fee_rate: float = 0.0002,
    slippage_ticks: int = 1,
    risk_free_rate: float = DEFAULT_RISK_FREE,
    hedge_cap: float = HEDGE_WEIGHT_CAP,
    maker_ratio: float = 0.0,
    rebate: float = 0.0,
    residual_mode: str = "raw",
    use_roll_cost: bool = False,
    intercept: bool = False,
    delta: float = 1e-4,
    ve: float = 1e-3,
    size_fraction: float = 0.25,
    reversion_filter: bool = False,
    reversion_window: int = DEFAULT_REVERSION_WINDOW,
    max_half_life: float = DEFAULT_MAX_HALF_LIFE,
    two_leg_exit: bool = False,
    maker_queue: bool = False,
    queue_ticks: int = DEFAULT_QUEUE_TICKS,
    vol_target: float = 0.0,
    vol_window: int = DEFAULT_VOL_WINDOW,
    vol_max_leverage: float = DEFAULT_VOL_MAX_LEVERAGE,
    vol_min_leverage: float = DEFAULT_VOL_MIN_LEVERAGE,
    entry_margin_ratio: float = DEFAULT_ENTRY_MARGIN_RATIO,
    margin_call_ratio: float = DEFAULT_MARGIN_CALL_RATIO,
    liquidation_ratio: float = DEFAULT_LIQUIDATION_RATIO,
    min_lot_mode: str = "plan",
) -> tuple[pd.DataFrame, dict, dict]:
    """最强信号轮动：一个账户、同一时间只持有一个价差。

    与 run_portfolio 的「等资金独立子账户」不同，这里所有品种共用一份资金和一张
    保证金表。空仓时把各品种的 |z| 放在一起比较，只做绝对值最大的那个；持有期内
    只按该品种自己的 z_close / z_stop 出场，不因为别的品种出现更强信号而切换，
    避免换手成本和「追着信号跑」的隐性过拟合。

    候选必须能真正建仓（两条对冲腿至少一条手数 > 0），否则顺延到下一个品种；
    全部建不起来时记为「被挡」，不静默空转。

    单笔目标腿名义按 ``size_fraction × 权益`` 计算。默认 0.25，与单品种回测一致；
    与组合对比时传 0.25/N，让单笔名义与组合里每个子账户相同，避免把「仓位放大
    三倍带来的成本」误当成「轮动择时」的差别。
    """
    if min_lot_mode not in ("plan", "legacy"):
        raise ValueError(f"未知 min_lot_mode: {min_lot_mode}")
    eff_entry_ratio = max(entry_margin_ratio, margin_call_ratio)
    if not 0.0 <= maker_ratio <= 1.0:
        raise ValueError("maker_ratio 必须在 [0, 1] 之间")
    if maker_queue and maker_ratio > 0.0:
        raise ValueError("maker_queue 与 maker_ratio 不能同时使用")
    eff_slip = slippage_ticks * (1.0 - maker_ratio)
    roll_slip = slippage_ticks if maker_queue else eff_slip
    eff_fee = max(0.0, fee_rate - rebate)

    oris: dict[str, dict] = {}
    keys_ref: list[str] | None = None
    mult: dict[str, float] = {}
    tick: dict[str, float] = {}
    for name in set_names:
        inst = get_instrument_set(name)
        keys = list(inst["keys"])
        if keys_ref is None:
            keys_ref = keys
            mult = dict(inst["multiplier"])
            tick = dict(inst["tick"])
        elif set(keys) != set(keys_ref):
            raise ValueError("轮动要求各品种组合的合约腿一致")
        data, _ = prepare_features(df, inst, intercept=intercept, delta=delta, ve=ve)
        if len(data) != len(df):
            raise ValueError("轮动特征与行情长度不一致")
        h1, h2 = inst["hedges"]
        rev_ok = (
            compute_reversion_gate(data, inst, reversion_window, max_half_life)[0]
            if reversion_filter
            else np.ones(len(data), dtype=bool)
        )
        oris[name] = {
            "inst": inst,
            "z": compute_zscore(data, inst, z_window, residual_mode).to_numpy(dtype=float),
            "can_open": data["can_open"].to_numpy(dtype=bool),
            "b1": data[f"beta_{h1}_lag1"].to_numpy(dtype=float),
            "b2": data[f"beta_{h2}_lag1"].to_numpy(dtype=float),
            "rev_ok": rev_ok,
            "sig_ann": (
                compute_spread_vol(data, vol_window)
                if vol_target > 0.0
                else np.full(len(data), np.nan)
            ),
            "z2": (
                {
                    h: compute_two_leg_zscore(data, inst, h, z_window, residual_mode)
                    for h in (h1, h2)
                }
                if two_leg_exit
                else {}
            ),
        }

    keys = keys_ref or []
    close = {k: df[f"{k}_close"].to_numpy(dtype=float) for k in keys}
    has_raw = all(f"{k}_close_raw" in df.columns for k in keys)
    size_px = {
        k: (df[f"{k}_close_raw"].to_numpy(dtype=float) if has_raw else close[k])
        for k in keys
    }
    open_arr = {k: df[f"{k}_open"].to_numpy(dtype=float) for k in keys}
    high_arr = {k: df[f"{k}_high"].to_numpy(dtype=float) for k in keys}
    low_arr = {k: df[f"{k}_low"].to_numpy(dtype=float) for k in keys}
    if use_roll_cost:
        missing = [f"{k}_roll" for k in keys if f"{k}_roll" not in df.columns]
        if missing:
            raise ValueError(f"数据缺少换月标记列 {missing}，请先生成换月调整行情。")
        roll_flags = {k: df[f"{k}_roll"].fillna(0).to_numpy(dtype=int) for k in keys}
    else:
        roll_flags = {k: np.zeros(len(df), dtype=int) for k in keys}

    def build(name: str, t: int, reg: int, equity: float):
        """按该品种的滞后 β 建目标仓位；两腿都为 0 手时返回 None。"""
        o = oris[name]
        inst = o["inst"]
        tk, h1, h2 = inst["target"], inst["hedges"][0], inst["hedges"][1]
        w1, w2 = o["b1"][t], o["b2"][t]
        if not (np.isfinite(w1) and np.isfinite(w2)):
            return None
        base = vol_target_notional(
            equity,
            o["sig_ann"][t],
            vol_target,
            vol_min_leverage,
            vol_max_leverage,
            size_fraction,
        )
        w1 = float(np.clip(w1, -hedge_cap, hedge_cap))
        w2 = float(np.clip(w2, -hedge_cap, hedge_cap))
        sp = {k: size_px[k][t] for k in keys}
        nonlocal margin_scaled_entries, plan_below_one_lot_days
        nonlocal capital_blocked_days
        gross_weight = 1.0 + abs(w1) + abs(w2)
        slip_leg = slippage_ticks if maker_queue else eff_slip
        cost_buffer_rate = 2.0 * (
            eff_fee
            + slip_leg * inst["tick"][tk] / max(size_px[tk][t], 1e-9)
        )
        cap_base = affordable_base_notional(
            equity,
            gross_weight,
            margin_rate,
            eff_entry_ratio,
            cost_buffer_rate,
        )
        if base > cap_base:
            margin_scaled_entries += 1
            base = cap_base
        lots_t = int(base / (size_px[tk][t] * mult[tk]))
        if lots_t == 0:
            plan_below_one_lot_days += 1
            if min_lot_mode == "legacy":
                lots_t = 1
        lot_specs = (
            (w1, size_px[h1][t] * mult[h1]),
            (w2, size_px[h2][t] * mult[h2]),
        )
        t_lot = size_px[tk][t] * mult[tk]
        if lots_t <= 0:
            return None
        baskets = fit_baskets_within_margin(
            lots_t, t_lot, lot_specs, equity, margin_rate, eff_entry_ratio, cost_buffer_rate
        )
        if baskets <= 0:
            capital_blocked_days += 1
            return None
        lots_h1, lots_h2 = leg_lots(baskets, t_lot, *lot_specs)
        if lots_h1 <= 0 and lots_h2 <= 0:
            # 与单品种口径一致：能负担、但这个规模凑不出任何对冲腿，宁可放弃开仓。
            return None
        entry_fractions.append(base / equity if equity > 0 else np.nan)
        tgt = {k: 0 for k in keys}
        tgt[tk] = reg * baskets
        tgt[h1] = -reg * int(np.sign(w1)) * lots_h1
        tgt[h2] = -reg * int(np.sign(w2)) * lots_h2
        hedge_devs.append(hedge_deviation(tgt, tk, h1, h2, sp, mult, w1, w2))
        hedge = None
        if lots_h1 == 0 and lots_h2 > 0:
            hedge = h2
        elif lots_h2 == 0 and lots_h1 > 0:
            hedge = h1
        return tgt, (lots_h1 == 0 or lots_h2 == 0), hedge

    cash = initial_capital
    pos = {k: 0 for k in keys}
    cur: str | None = None
    regime = 0
    entry_equity = initial_capital
    trade_pnls: list[float] = []
    trade_dates: list[pd.Timestamp] = []
    trade_costs: list[float] = []
    open_trade_cost = 0.0
    traded_notional_sum = 0.0
    liquidations = 0
    cost_sum = 0.0
    roll_cost_sum = 0.0
    roll_events = 0
    held_days = 0
    blocked_days = 0
    margin_calls = 0
    capital_blocked_days = 0
    margin_scaled_entries = 0
    plan_below_one_lot_days = 0
    risk_ratio_min_held = np.inf
    notional_ratio_peak = 0.0
    partial_hedges = 0
    switches = 0
    rev_blocked_days = 0
    maker_legs_filled = 0
    maker_legs_total = 0
    two_leg_exit_uses = 0
    entry_fractions: list[float] = []
    hedge_devs: list[float] = []
    cur_hedge: str | None = None
    per_ori = {
        name: {"opens": 0, "pnls": [], "blocked": 0, "held": 0} for name in set_names
    }
    records = []
    index = df.index

    for t in range(len(index)):
        price = {k: close[k][t] for k in keys}
        size_price = {k: size_px[k][t] for k in keys}

        if t > 0:
            cash += sum(pos[k] * (price[k] - close[k][t - 1]) * mult[k] for k in keys)

        if use_roll_cost and t > 0:
            for k in keys:
                if roll_flags[k][t] and pos[k] != 0:
                    rc = abs(pos[k]) * (
                        2.0 * roll_slip * tick[k] * mult[k]
                        + 2.0 * eff_fee * size_price[k] * mult[k]
                    )
                    cash -= rc
                    cost_sum += rc
                    open_trade_cost += rc
                    roll_cost_sum += rc
                    roll_events += 1

        margin_used = (
            sum(abs(pos[k]) * size_price[k] * mult[k] for k in keys) * margin_rate
        )
        equity = cash

        rr = risk_ratio(equity, margin_used)
        hit_liq = margin_used > 0.0 and rr < liquidation_ratio
        hit_call = margin_used > 0.0 and rr < margin_call_ratio
        if hit_liq or hit_call:
            if hit_liq:
                liquidations += 1
            else:
                margin_calls += 1
            close_notional = sum(abs(pos[k]) * size_price[k] * mult[k] for k in keys)
            close_cost = close_notional * eff_fee
            cash -= close_cost
            cost_sum += close_cost
            open_trade_cost += close_cost
            traded_notional_sum += close_notional
            trade_pnls.append(cash - entry_equity)
            trade_costs.append(open_trade_cost)
            open_trade_cost = 0.0
            if cur is not None:
                per_ori[cur]["pnls"].append(cash - entry_equity)
            trade_dates.append(index[t])
            pos = {k: 0 for k in keys}
            regime = 0
            cur = None
            cur_hedge = None
            equity = cash
            margin_used = 0.0

        target = None
        new_cur = cur
        new_regime = regime
        new_hedge = cur_hedge

        if cur is not None:
            zv = oris[cur]["z"][t]
            z_exit = zv
            used_two_leg = False
            if two_leg_exit and cur_hedge is not None:
                zv2 = oris[cur]["z2"].get(cur_hedge, np.full(len(index), np.nan))[t]
                if np.isfinite(zv2):
                    z_exit = zv2
                    used_two_leg = True
            if np.isfinite(zv) and (
                abs(z_exit) >= z_stop
                or (regime == -1 and z_exit <= z_close)
                or (regime == 1 and z_exit >= -z_close)
            ):
                target = {k: 0 for k in keys}
                new_cur = None
                new_regime = 0
                if used_two_leg:
                    two_leg_exit_uses += 1
        else:
            # 空仓：把所有通过过滤条件的品种按 |z| 从大到小排队，取第一个能建仓的
            cands = []
            rev_gated = False
            for name in set_names:
                o = oris[name]
                zv = o["z"][t]
                if np.isfinite(zv) and bool(o["can_open"][t]) and abs(zv) > z_open:
                    if reversion_filter and not bool(o["rev_ok"][t]):
                        rev_gated = True
                        continue
                    cands.append((abs(zv), name, zv))
            if rev_gated and not cands:
                rev_blocked_days += 1
            cands.sort(reverse=True)
            for _, name, zv in cands:
                reg = -1 if zv > 0 else 1
                built = build(name, t, reg, equity)
                if built is None:
                    per_ori[name]["blocked"] += 1
                    continue
                target, partial, hedge = built
                if partial:
                    partial_hedges += 1
                new_cur = name
                new_regime = reg
                new_hedge = hedge
                break
            if target is None and cands:
                blocked_days += 1

        if target is not None:
            delta_pos = {k: target[k] - pos[k] for k in keys}
            if any(v != 0 for v in delta_pos.values()):
                slip_ticks_leg = slippage_ticks if maker_queue else eff_slip
                slip_cost = 0.0
                fill_adj = 0.0
                legs_total = 0
                legs_maker = 0
                for k in keys:
                    dpos = delta_pos[k]
                    if dpos == 0:
                        continue
                    legs_total += 1
                    filled = False
                    if maker_queue and t > 0:
                        ref = close[k][t - 1]
                        if dpos > 0:
                            filled = (
                                min(open_arr[k][t], low_arr[k][t])
                                <= ref - queue_ticks * tick[k]
                            )
                        else:
                            filled = (
                                max(open_arr[k][t], high_arr[k][t])
                                >= ref + queue_ticks * tick[k]
                            )
                    if filled:
                        legs_maker += 1
                        exec_px = (
                            min(open_arr[k][t], ref)
                            if dpos > 0
                            else max(open_arr[k][t], ref)
                        )
                        fill_adj += dpos * (price[k] - exec_px) * mult[k]
                    else:
                        slip_cost += abs(dpos) * slip_ticks_leg * tick[k] * mult[k]
                maker_legs_filled += legs_maker
                maker_legs_total += legs_total
                step_notional = sum(
                    abs(delta_pos[k]) * size_price[k] * mult[k] for k in keys
                )
                cash_before = cash
                cash += fill_adj
                step_cost = slip_cost + step_notional * eff_fee
                cash -= step_cost
                cost_sum += step_cost
                open_trade_cost += step_cost
                traded_notional_sum += step_notional

                if regime != 0 and new_regime == 0:
                    pnl = cash - entry_equity
                    trade_pnls.append(pnl)
                    trade_costs.append(open_trade_cost)
                    open_trade_cost = 0.0
                    trade_dates.append(index[t])
                    if cur is not None:
                        per_ori[cur]["pnls"].append(pnl)
                if regime == 0 and new_regime != 0:
                    entry_equity = cash_before
                    switches += 1
                    if new_cur is not None:
                        per_ori[new_cur]["opens"] += 1

                pos = dict(target)
                regime = new_regime
                cur = new_cur
                cur_hedge = new_hedge

        margin_used = (
            sum(abs(pos[k]) * size_price[k] * mult[k] for k in keys) * margin_rate
        )
        margin_ratio = margin_used / equity if equity > 0 else np.nan
        if margin_used > 0.0:
            if equity > 0:
                risk_ratio_min_held = min(risk_ratio_min_held, equity / margin_used)
            notional_ratio_peak = max(
                notional_ratio_peak, margin_used / margin_rate / equity
            )

        row = {
            "date": index[t],
            "equity": equity,
            "margin_used": margin_used,
            "margin_ratio": margin_ratio,
            "risk_ratio": (equity / margin_used) if margin_used > 0.0 else np.nan,
            "active": cur or "",
            "z": oris[cur]["z"][t] if cur is not None else np.nan,
        }
        for k in keys:
            row[f"pos_{k}"] = pos[k]
        records.append(row)
        if any(pos[k] != 0 for k in keys):
            held_days += 1
            if cur is not None:
                per_ori[cur]["held"] += 1

    log_df = pd.DataFrame(records).set_index("date")
    summary = summarize_performance(
        log_df["equity"],
        initial_capital,
        trade_pnls,
        traded_notional_sum,
        liquidations,
        risk_free_rate,
    )
    final_equity = float(log_df["equity"].iloc[-1])
    summary["_final_equity"] = final_equity
    summary["_cost_sum"] = round(cost_sum, 2)
    summary["_gross_pnl"] = round(final_equity - initial_capital + cost_sum, 2)
    summary["_traded_notional"] = traded_notional_sum
    summary["_liquidations"] = int(liquidations)
    summary["_roll_cost"] = round(roll_cost_sum, 2)
    summary["_roll_events"] = int(roll_events)
    summary["_trade_pnls"] = list(trade_pnls)
    summary["_trade_costs"] = [round(c, 2) for c in trade_costs]
    summary["_held_ratio"] = held_days / len(index)
    summary["_blocked_open_days"] = int(blocked_days)
    summary["_margin_calls"] = int(margin_calls)
    summary["_capital_blocked_days"] = int(capital_blocked_days)
    summary["_margin_scaled_entries"] = int(margin_scaled_entries)
    summary["_plan_below_one_lot_days"] = int(plan_below_one_lot_days)
    finite_devs = [d for d in hedge_devs if np.isfinite(d)]
    summary["_hedge_dev_mean"] = (
        round(float(np.mean(finite_devs)), 4) if finite_devs else float("nan")
    )
    summary["_hedge_dev_p95"] = (
        round(float(np.quantile(finite_devs, 0.95)), 4) if finite_devs else float("nan")
    )
    summary["_risk_ratio_min_held"] = (
        float(risk_ratio_min_held) if np.isfinite(risk_ratio_min_held) else np.nan
    )
    summary["_notional_ratio_peak"] = float(notional_ratio_peak)
    summary["_min_lot_mode"] = min_lot_mode
    summary["_entry_margin_ratio"] = float(eff_entry_ratio)
    summary["_margin_call_ratio"] = float(margin_call_ratio)
    summary["_liquidation_ratio"] = float(liquidation_ratio)
    summary["_partial_hedges"] = int(partial_hedges)
    summary["_switches"] = int(switches)
    summary["_rev_blocked_days"] = int(rev_blocked_days)
    summary["_two_leg_exits"] = int(two_leg_exit_uses)
    summary["_maker_legs"] = int(maker_legs_filled)
    summary["_maker_legs_total"] = int(maker_legs_total)
    summary["_maker_fill_ratio"] = (
        maker_legs_filled / maker_legs_total if maker_legs_total else np.nan
    )
    summary["_avg_entry_fraction"] = (
        float(np.nanmean(entry_fractions)) if entry_fractions else np.nan
    )
    summary["_vol_target"] = float(vol_target)
    summary["_first_trade"] = trade_dates[0] if trade_dates else pd.NaT
    summary["_last_trade"] = trade_dates[-1] if trade_dates else pd.NaT
    summary["_idle_days"] = (
        len(index) - 1 - index.get_loc(trade_dates[-1]) if trade_dates else len(index)
    )
    diag = {"per_ori": per_ori, "switches": switches}
    return log_df, summary, diag


def report_rotation(
    log: pd.DataFrame,
    summary: dict,
    diag: dict,
    set_names: tuple[str, ...],
    initial_capital: float,
) -> None:
    labels = {n: get_instrument_set(n)["label"] for n in set_names}
    metric_rows = [
        "期末权益",
        "累计收益率",
        "年化波动率",
        "最大回撤",
        "年化Sharpe",
        "胜率",
        "盈亏比",
        "换手率",
        "有效成交笔数",
        "强平次数",
    ]
    print("最强信号轮动（单账户）：")
    print(pd.DataFrame({"轮动组合": {k: summary[k] for k in metric_rows}}).to_string())

    print("\n成本分解（逐日盯市）：")
    print(
        f"  毛收益 {summary['_gross_pnl']:,.2f}   成本 {summary['_cost_sum']:,.2f}   "
        f"净额 {summary['_final_equity'] - initial_capital:,.2f}"
    )
    if summary["_roll_events"]:
        print(
            f"  其中换月成本 {summary['_roll_cost']:,.2f}"
            f"（{summary['_roll_events']} 次持有腿换月）"
        )

    print("\n各方向使用情况：")
    for name in set_names:
        d = diag["per_ori"][name]
        pnls = d["pnls"]
        wins = sum(1 for p in pnls if p > 0)
        wr = f"{wins / len(pnls) * 100:.1f}%" if pnls else "N/A"
        print(
            f"  {labels[name]}: 开仓 {d['opens']} 次，平仓 {len(pnls)} 次，"
            f"胜率 {wr}，累计交易盈亏 {sum(pnls):,.0f} 元，"
            f"持仓 {d['held']} 日，建仓被挡 {d['blocked']} 日"
        )
    print(
        f"  持仓日占比 {summary['_held_ratio'] * 100:.1f}%，方向切换 {diag['switches']} 次，"
        f"缺一条对冲腿 {summary['_partial_hedges']} 笔，"
        f"全部候选都建不起 {summary['_blocked_open_days']} 个交易日"
    )
    extra = []
    extra.append(
        f"资金闸门挡单 {summary['_capital_blocked_days']} 日，"
        f"缩容建仓 {summary['_margin_scaled_entries']} 次，"
        f"追缴平仓 {summary['_margin_calls']} 次，"
        f"对冲偏离 β 均值 {summary['_hedge_dev_mean']:.1%}"
    )
    if summary.get("_plan_below_one_lot_days"):
        extra.append(
            f"计划名义不足一手 {summary['_plan_below_one_lot_days']} 次"
            "（plan 模式跳过：本金盖不住该品种的最小成套单位，轮动候选因此退化）"
        )
    if summary["_risk_ratio_min_held"] == summary["_risk_ratio_min_held"]:
        extra.append(
            f"持仓期权益/保证金最低 "
            f"{summary['_risk_ratio_min_held']:.2f}，"
            f"名义/权益峰值 {summary['_notional_ratio_peak']:.2f}"
        )
    if summary.get("_rev_blocked_days"):
        extra.append(f"回复性过滤挡掉 {summary['_rev_blocked_days']} 日")
    if summary.get("_two_leg_exits"):
        extra.append(f"两腿价差出场 {summary['_two_leg_exits']} 次")
    if summary.get("_maker_legs_total"):
        extra.append(
            f"Maker 成交 {summary['_maker_legs']}/{summary['_maker_legs_total']} 条腿"
            f"（{summary['_maker_fill_ratio'] * 100:.1f}%）"
        )
    if summary.get("_vol_target"):
        avg_frac = summary.get("_avg_entry_fraction")
        if avg_frac is not None and np.isfinite(avg_frac):
            extra.append(
                f"波动率目标 {summary['_vol_target']:.1%}，"
                f"开仓名义平均 {avg_frac:.1%} 权益"
            )
    if extra:
        print("  " + "；".join(extra))
    first, last = summary["_first_trade"], summary["_last_trade"]
    span = (
        f"{first.date()} ~ {last.date()}"
        if first is not None and not pd.isna(first)
        else "无成交"
    )
    print(f"  成交区间 {span}，最后一笔距样本末 {summary['_idle_days']} 个交易日")


def _run_rotation_main(args) -> None:
    if args.sweep:
        raise SystemExit("[!] --rotation 与 --sweep 暂不支持同时使用。")
    set_names = get_portfolio(args.rotation)
    base = get_instrument_set(set_names[0])
    data_path = args.data or (
        "_".join(base["keys"]) + "_main_daily.csv"
        if args.roll_adjust
        else base["data_file"]
    )
    df = load_market_data(data_path, base)
    df = _slice_sample(df, args)
    if df.empty:
        raise SystemExit("[!] 截取后的样本为空，请检查 --years / --start / --end。")

    print(f"轮动模式：{args.rotation}，{len(set_names)} 个候选取向，单账户共用 {args.capital:,.0f} 元")
    print(f"数据文件：{data_path}")
    print(
        f"样本区间：{df.index.min().date()} ~ {df.index.max().date()}，"
        f"共 {len(df)} 个交易日"
    )
    _print_cost_header(args)
    _print_roll_header(df, base, args)
    delta, ve, fit_note = _resolve_model_params(df, base, args)
    _print_model_header(args, delta, ve, fit_note)
    size_fraction = 0.25 / len(set_names)
    print(
        f"仓位口径：单笔目标腿名义 = 25% / {len(set_names)} × 权益 = "
        f"{size_fraction:.2%}（与组合模式每个子账户一致，避免轮动把仓位放大）"
    )
    print()

    base_kwargs = dict(
        z_window=args.z_window,
        z_open=args.z_open,
        z_close=args.z_close,
        z_stop=args.z_stop,
        slippage_ticks=args.slippage,
        fee_rate=args.fee_rate,
        maker_ratio=args.maker_ratio,
        rebate=args.rebate,
        residual_mode=args.residual_mode,
        use_roll_cost=args.roll_adjust,
        risk_free_rate=args.risk_free,
        intercept=args.intercept,
        delta=delta,
        ve=ve,
        size_fraction=size_fraction,
        **_experiment_kwargs(args),
    )
    log, summary, diag = run_rotation(
        df, set_names, args.capital, **base_kwargs
    )
    report_rotation(log, summary, diag, set_names, args.capital)

    if args.cost_scenarios:
        scenarios = [
            ("基线 taker 1 跳", 0.0, 0.0),
            ("挂单 50%（0.5 跳）", 0.5, 0.0),
            ("挂单 100%（0 滑点）", 1.0, 0.0),
            ("挂单 100% + 返佣覆盖费率", 1.0, args.fee_rate),
        ]
        rows = []
        for label, mk, rb in scenarios:
            _, s, _ = run_rotation(
                df,
                set_names,
                args.capital,
                **{**base_kwargs, "maker_ratio": mk, "rebate": rb, "maker_queue": False},
            )
            rows.append(
                {
                    "成本情景": label,
                    "毛收益": round(s["_gross_pnl"]),
                    "成本": round(s["_cost_sum"]),
                    "净额": round(s["_final_equity"] - args.capital),
                    "累计收益率": s["累计收益率"],
                    "年化Sharpe": s["年化Sharpe"],
                    "盈亏比": s["盈亏比"],
                    "笔数": s["有效成交笔数"],
                }
            )
        print("\n轮动成本情景对比（其余参数一致）：")
        print(pd.DataFrame(rows).to_string(index=False))
        print(
            "  说明：挂单只减滑点，未建模未成交与排队风险，是乐观上界；"
            "「返佣覆盖费率」把手续费压到 0。"
        )

    out = (
        args.ledger
        if args.ledger != DEFAULT_LEDGER_FILE
        else f"rotation_{args.rotation}_ledger.csv"
    )
    log.to_csv(out, encoding="utf-8-sig")
    print(f"\n轮动逐日台账已保存至 {out}")
    print(f"年化无风险利率：{args.risk_free:.2%}（已从 Sharpe 中扣除）")


def _parse_grid(text: str, cast=float) -> list:
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def report_trade_diagnostics(
    summary: dict, df: pd.DataFrame, inst: dict, ledger: pd.DataFrame
) -> None:
    """把整数手粒度与本金门槛造成的挡单摆到明面上。

    对冲腿按目标腿实际名义推导后取整，可能出现两种「建不出仓」：本金盖不住最小成套
    仓位（capital_blocked_days），以及可负担的规模里两条对冲腿都被取整成 0
    （blocked_open_days）。两者都不开仓、也都必须报出来，否则读者会把负收益当成覆盖
    了整个样本，或者把取整粒度问题读成资金不足。
    """
    h1, h2 = inst["hedges"]
    first, last = summary.get("_first_trade"), summary.get("_last_trade")

    print("\n交易诊断：")
    if first is None or pd.isna(first):
        print("  [!] 整个样本内没有发生任何成交，策略从未建仓。")
        return

    print(f"  实际成交区间  {first.date()} ~ {last.date()}")
    print(f"  持仓日占比    {summary['_held_ratio'] * 100:.1f}%")
    print(f"  只有一条对冲腿建成的开仓  {summary['_partial_hedges']} 笔")
    print(
        f"  可负担规模内两腿对冲都为 0、放弃开仓  {summary['_blocked_open_days']} 个交易日"
    )
    print(
        f"  本金闸门挡掉的开仓  {summary['_capital_blocked_days']} 个交易日"
        f"（要求建仓后 权益/保证金 ≥ {summary['_entry_margin_ratio']:g}）"
    )
    print(
        f"  建仓对冲比例偏离 β  均值 {summary['_hedge_dev_mean']:.1%}"
        f"  P95 {summary['_hedge_dev_p95']:.1%}（对冲腿跟随目标腿实际名义）\n"
        f"  计划名义不足一手的信号  {summary['_plan_below_one_lot_days']} 次"
        f"（一手下限模式 {summary['_min_lot_mode']}：plan=不开，legacy=max(1,·) 强开）"
    )
    print(
        f"  被保证金闸门缩容的建仓  {summary['_margin_scaled_entries']} 次"
        f"  追缴平仓 {summary['_margin_calls']} 次"
    )
    if summary["_risk_ratio_min_held"] == summary["_risk_ratio_min_held"]:
        print(
            f"  持仓期 权益/保证金 最低 {summary['_risk_ratio_min_held']:.2f}"
            f"  名义/权益 峰值 {summary['_notional_ratio_peak']:.2f}"
        )
    if summary.get("_rev_blocked_days"):
        print(f"  回复性过滤挡掉的开仓信号  {summary['_rev_blocked_days']} 个交易日")
    if summary.get("_two_leg_exits"):
        print(f"  按两腿价差出场  {summary['_two_leg_exits']} 次")
    if summary.get("_maker_legs_total"):
        print(
            f"  Maker 队列成交  {summary['_maker_legs']}/{summary['_maker_legs_total']} 条腿"
            f"（{summary['_maker_fill_ratio'] * 100:.1f}%）"
        )
    if summary.get("_vol_target"):
        avg_frac = summary.get("_avg_entry_fraction")
        if avg_frac is not None and np.isfinite(avg_frac):
            print(
                f"  波动率目标 {summary['_vol_target']:.1%}，"
                f"开仓目标腿名义平均 {avg_frac:.1%} 权益"
            )

    idle = int(summary["_idle_days"])
    if idle > 250:
        price = {k: float(df[f"{k}_close"].iloc[-1]) for k in inst["keys"]}
        mult = inst["multiplier"]
        need = []
        for h in (h1, h2):
            w = abs(float(ledger[f"beta_{h}"].iloc[-1]))
            if np.isfinite(w) and w > 1e-9:
                need.append(price[h] * mult[h] / (0.25 * w))
        need_eq = max(need) if need else float("nan")
        equity = float(ledger["equity"].iloc[-1])
        print(
            f"  [!] 最后一笔成交距样本末 {idle} 个交易日，之后没有再开仓。"
            f"按最后一行 β 与价格，两条对冲腿各建 1 手至少需要权益约 "
            f"{need_eq:,.0f} 元（当前 {equity:,.0f} 元）。\n"
            "      这类区间不是没有信号：β×25% 名义买不起一手对冲腿时，成套规模取整后"
            "两腿为 0，按规则放弃开仓。plan 模式把它记成挡单，legacy 模式会强开目标腿"
            "一手，等于用单腿敞口冒充套利。"
        )


def _slice_sample(df: pd.DataFrame, args) -> pd.DataFrame:
    """按 --start / --years / --end 截取样本；--start 优先于 --years。"""
    if args.start:
        df = df[df.index >= pd.Timestamp(args.start)]
    elif args.years and args.years > 0:
        # 按日历倒推：5 年 ≈ 1826 天，不受闰年和交易日数量影响
        cutoff = df.index.max() - pd.Timedelta(days=int(round(365.25 * args.years)))
        df = df[df.index >= cutoff]
    if args.end:
        df = df[df.index <= pd.Timestamp(args.end)]
    return df


def _resolve_data_path(inst: dict, args) -> str:
    if args.data:
        return args.data
    if args.roll_adjust:
        return "_".join(inst["keys"]) + "_main_daily.csv"
    return inst["data_file"]


def _experiment_kwargs(args) -> dict:
    """把执行 / 风控开关集中成一个字典，供各回测入口复用。"""
    return dict(
        reversion_filter=args.reversion_filter,
        reversion_window=args.reversion_window,
        max_half_life=args.max_half_life,
        two_leg_exit=args.two_leg_exit,
        maker_queue=args.maker_queue,
        queue_ticks=args.queue_ticks,
        vol_target=args.vol_target,
        vol_window=args.vol_window,
        vol_max_leverage=args.vol_max_leverage,
        vol_min_leverage=args.vol_min_leverage,
        margin_rate=args.margin_rate,
        entry_margin_ratio=args.entry_margin_ratio,
        margin_call_ratio=args.margin_call_ratio,
        liquidation_ratio=args.liquidation_ratio,
        min_lot_mode=args.min_lot_mode,
    )


def _print_cost_header(args) -> None:
    eff_slip = args.slippage * (1.0 - args.maker_ratio)
    eff_fee = max(0.0, args.fee_rate - args.rebate)
    if args.maker_queue:
        print(
            f"成本口径：Maker 队列模型（前收挂单，穿透 {args.queue_ticks} 跳才成交；"
            f"未成交按 {args.slippage} 跳 taker 追单），单边手续费 {eff_fee * 100:.4f}%"
        )
    else:
        print(
            f"成本口径：单边滑点 {eff_slip:g} 跳（{args.slippage} 跳 × 挂单零滑点比例 "
            f"{args.maker_ratio:.0%}），单边手续费 {eff_fee * 100:.4f}%"
            f"（费率 {args.fee_rate * 100:.4f}% − 返佣 {args.rebate * 100:.4f}%，下限 0）"
        )
    print(
        "残差口径："
        + (
            "beta_fixed（按最近一期 β 重算整个滚动窗口）"
            if args.residual_mode == "beta_fixed"
            else "raw（逐期 β）"
        )
    )


def _print_roll_header(df: pd.DataFrame, inst: dict, args) -> None:
    if not args.roll_adjust:
        return
    counts = "、".join(f"{k.upper()} {int(df[f'{k}_roll'].sum())} 次" for k in inst["keys"])
    print(f"换月调整：调整后连续合约，样本内换月 {counts}；换月成本按平旧+开新双边计提")
    if df.index.min() > pd.Timestamp("2015-01-01") and (args.years == 0 or args.years > 7):
        print(
            f"  [!] 换月数据只建到 {df.index.min().date()} 之后；你要的更长窗口"
            "实际只回测这一段，不能当作全历史结果。"
        )


def _print_model_header(args, delta: float, ve: float, fit_note: str | None) -> None:
    print(
        f"模型口径：{'含截距 α' if args.intercept else '无截距'}，"
        f"δ={delta:g}，V_e={ve:g}"
    )
    if fit_note:
        print(fit_note)


def _resolve_model_params(
    df: pd.DataFrame, inst: dict, args
) -> tuple[float, float, str | None]:
    """fixed 直接用命令行值；mle 只在样本内前 --train-years 年上选 δ / V_e。"""
    if args.kalman_fit == "fixed":
        return args.delta, args.ve, None

    cutoff = df.index.min() + pd.DateOffset(years=int(args.train_years))
    fit_df = df[df.index < cutoff]
    if len(fit_df) < 60:
        raise SystemExit(
            f"[!] 似然调参的训练段只有 {len(fit_df)} 个交易日，太短。"
            "请减小 --train-years 或拉长样本。"
        )
    delta, ve, ll = fit_kalman_mle(
        fit_df,
        inst,
        intercept=args.intercept,
        delta_grid=_parse_grid(args.delta_grid, float),
        ve_grid=_parse_grid(args.ve_grid, float),
    )
    note = (
        f"似然调参：在样本内前 {args.train_years:g} 年（{fit_df.index.min().date()} ~ "
        f"{fit_df.index.max().date()}，{len(fit_df)} 日）上选出 δ={delta:g}、"
        f"V_e={ve:g}（对数似然 {ll:.1f}）；样本外沿用这组参数"
    )
    return delta, ve, note

def report_cost_scenarios(df, inst, args, base_kwargs) -> None:
    """挂单/返佣的成本情景对比。毛收益也会随成本微调（权益路径不同导致仓位不同）。"""
    scenarios = [
        ("基线 taker 1 跳", 0.0, 0.0),
        ("挂单 50%（0.5 跳）", 0.5, 0.0),
        ("挂单 100%（0 滑点）", 1.0, 0.0),
        ("挂单 100% + 返佣覆盖费率", 1.0, args.fee_rate),
    ]
    rows = []
    for label, mk, rb in scenarios:
        _, s = run_backtest(
            df, inst, maker_ratio=mk, rebate=rb,
            **{**base_kwargs, "maker_queue": False},
        )
        rows.append(
            {
                "成本情景": label,
                "毛收益": round(s["_gross_pnl"]),
                "成本": round(s["_cost_sum"]),
                "净额": round(s["_final_equity"] - args.capital),
                "累计收益率": s["累计收益率"],
                "年化Sharpe": s["年化Sharpe"],
                "盈亏比": s["盈亏比"],
                "笔数": s["有效成交笔数"],
            }
        )
    print("\n成本情景对比（其余参数与基线一致）：")
    print(pd.DataFrame(rows).to_string(index=False))
    print(
        "  说明：挂单只减滑点、不减冲击，且未建模挂单未成交与排队风险，"
        "这些是乐观上界；「返佣覆盖费率」把手续费压到 0，是成本侧的理论极限。"
    )


def _portfolio_kwargs(args, delta: float, ve: float) -> dict:
    return dict(
        z_window=args.z_window,
        z_open=args.z_open,
        z_close=args.z_close,
        z_stop=args.z_stop,
        slippage_ticks=args.slippage,
        fee_rate=args.fee_rate,
        maker_ratio=args.maker_ratio,
        rebate=args.rebate,
        residual_mode=args.residual_mode,
        use_roll_cost=args.roll_adjust,
        risk_free_rate=args.risk_free,
        intercept=args.intercept,
        delta=delta,
        ve=ve,
        **_experiment_kwargs(args),
    )


def _run_portfolio_main(args) -> None:
    if args.sweep:
        raise SystemExit("[!] --portfolio 与 --sweep 暂不支持同时使用。")
    set_names = get_portfolio(args.portfolio)
    base = get_instrument_set(set_names[0])
    data_path = args.data or (
        "_".join(base["keys"]) + "_main_daily.csv"
        if args.roll_adjust
        else base["data_file"]
    )
    df = load_market_data(data_path, base)
    df = _slice_sample(df, args)
    if df.empty:
        raise SystemExit("[!] 截取后的样本为空，请检查 --years / --start / --end。")

    print(
        f"组合模式：{args.portfolio}，{len(set_names)} 个子策略，"
        f"每个 {args.capital / len(set_names):,.0f} 元"
    )
    print(f"数据文件：{data_path}")
    print(
        f"样本区间：{df.index.min().date()} ~ {df.index.max().date()}，"
        f"共 {len(df)} 个交易日"
    )
    _print_cost_header(args)
    _print_roll_header(df, base, args)
    delta, ve, fit_note = _resolve_model_params(df, base, args)
    _print_model_header(args, delta, ve, fit_note)
    print()

    logs, sums, agg, equity = run_portfolio(
        df, set_names, args.capital, **_portfolio_kwargs(args, delta, ve)
    )
    report_portfolio(logs, sums, agg, equity, args.capital)

    if args.cost_scenarios:
        scenarios = [
            ("基线 taker 1 跳", 0.0, 0.0),
            ("挂单 50%（0.5 跳）", 0.5, 0.0),
            ("挂单 100%（0 滑点）", 1.0, 0.0),
            ("挂单 100% + 返佣覆盖费率", 1.0, args.fee_rate),
        ]
        rows = []
        for label, mk, rb in scenarios:
            _, _, s, _ = run_portfolio(
                df,
                set_names,
                args.capital,
                **{
                    **_portfolio_kwargs(args, delta, ve),
                    "maker_ratio": mk,
                    "rebate": rb,
                    "maker_queue": False,
                },
            )
            rows.append(
                {
                    "成本情景": label,
                    "毛收益": round(s["_gross_pnl"]),
                    "成本": round(s["_cost_sum"]),
                    "净额": round(s["_final_equity"] - args.capital),
                    "累计收益率": s["累计收益率"],
                    "年化Sharpe": s["年化Sharpe"],
                    "盈亏比": s["盈亏比"],
                    "笔数": s["有效成交笔数"],
                }
            )
        print("\n组合成本情景对比（其余参数一致）：")
        print(pd.DataFrame(rows).to_string(index=False))
        print(
            "  说明：挂单只减滑点，未建模未成交与排队风险，是乐观上界；"
            "「返佣覆盖费率」把手续费压到 0。"
        )

    ledger = pd.DataFrame(
        {
            "equity": equity,
            "margin_used": sum(log["margin_used"] for log in logs.values()),
        }
    )
    ledger.index.name = "date"
    out = (
        args.ledger
        if args.ledger != DEFAULT_LEDGER_FILE
        else f"portfolio_{args.portfolio}_ledger.csv"
    )
    ledger.to_csv(out, encoding="utf-8-sig")
    print(f"\n组合逐日台账已保存至 {out}")
    print(f"年化无风险利率：{args.risk_free:.2%}（已从 Sharpe 中扣除）")


def main() -> None:
    parser = argparse.ArgumentParser(description="卡尔曼滤波跨品种统计套利回测")
    parser.add_argument(
        "--set",
        default=DEFAULT_SET,
        help="品种组合，见 common.INSTRUMENT_SETS（默认 base_metals=有色 CU/AL/ZN）",
    )
    parser.add_argument("--data", default=None, help="行情 CSV 路径，默认按品种组合取名")
    parser.add_argument(
        "--years",
        type=float,
        default=5.0,
        help="只回测最近 N 年（按最后一根日线倒推，默认 5）；传 0 用全历史",
    )
    parser.add_argument("--start", default=None, help="起始日期，如 2021-12-11；给了就忽略 --years")
    parser.add_argument("--end", default=None, help="结束日期")
    parser.add_argument(
        "--capital",
        type=float,
        default=3_000_000.0,
        help=(
            "初始资金（元），默认 300 万；这是让 25%% 计划名义买得起一手沪铜的最小口径，"
            "低于约 185 万时目标腿会整手取整，实际杠杆偏离计划仓位"
        )
    )
    parser.add_argument(
        "--margin-rate", type=float, default=0.12,
        help="保证金率（三腿统一），默认 0.12；开仓闸门与风控比都按它计算",
    )
    parser.add_argument(
        "--entry-margin-ratio", type=float, default=DEFAULT_ENTRY_MARGIN_RATIO,
        help="建仓后 权益/占用保证金 的下限，低于它则缩容或挡单，默认 1.5",
    )
    parser.add_argument(
        "--margin-call-ratio", type=float, default=DEFAULT_MARGIN_CALL_RATIO,
        help="追缴线：权益/占用保证金 跌破它则整组平仓，默认 1.3",
    )
    parser.add_argument(
        "--liquidation-ratio", type=float, default=DEFAULT_LIQUIDATION_RATIO,
        help="强平线：权益/占用保证金 跌破它则整组平仓并计入强平次数，默认 1.0",
    )
    parser.add_argument(
        "--min-lot-mode", default="plan", choices=["plan", "legacy"],
        help="目标腿计划不足 1 手时的处理：plan=不开仓（默认），legacy=沿用 max(1,·) 强开一手",
    )
    parser.add_argument("--ledger", default=DEFAULT_LEDGER_FILE, help="逐日风控台账输出路径")
    parser.add_argument("--z-window", type=int, default=10)
    parser.add_argument("--z-open", type=float, default=0.65)
    parser.add_argument("--z-close", type=float, default=0.0)
    parser.add_argument("--z-stop", type=float, default=2.8)
    parser.add_argument("--slippage", type=int, default=1, help="单边滑点跳数")
    parser.add_argument("--exclude-extreme", type=float, default=0.0, help="剔除极端波动日比例，如 0.05")
    parser.add_argument("--risk-free", type=float, default=DEFAULT_RISK_FREE, help="年化无风险利率")
    # 成本与数据口径：成本情景、换月调整、β 固定残差、多品种组合
    parser.add_argument("--fee-rate", type=float, default=0.0002, help="单边手续费率，默认 0.0002（0.02%%）")
    parser.add_argument(
        "--rebate", type=float, default=0.0, help="单边手续费返还（费率绝对值），默认 0；手续费下限为 0"
    )
    parser.add_argument(
        "--maker-ratio", type=float, default=0.0, help="按挂单（零滑点）成交的比例，0~1，默认 0"
    )
    parser.add_argument(
        "--residual-mode",
        default="raw",
        choices=["raw", "beta_fixed"],
        help="残差口径：raw=逐期 β 的默认口径，beta_fixed=按当前 β 重算滚动窗口",
    )
    parser.add_argument(
        "--roll-adjust",
        action="store_true",
        help="使用 build_main_contracts.py 生成的换月调整行情，并计提换月成本",
    )
    parser.add_argument(
        "--portfolio",
        default="none",
        choices=["none", "metals", "ferrous"],
        help="多品种组合模式：每个品种轮流做目标腿，等资金独立运行后聚合",
    )
    parser.add_argument(
        "--rotation",
        default="none",
        choices=["none", "metals", "ferrous"],
        help="最强信号轮动：单账户内每天选 |z| 最大的品种做目标腿，持仓期内不切换",
    )
    parser.add_argument("--cost-scenarios", action="store_true", help="附加挂单/返佣成本情景对比表")
    # 执行 / 风控开关：回复性过滤、两腿退出、Maker 队列、波动率目标
    parser.add_argument(
        "--reversion-filter",
        action="store_true",
        help="开仓前要求滚动静态 OLS 残差的 AR(1) 半衰期不超过 --max-half-life",
    )
    parser.add_argument(
        "--reversion-window", type=int, default=DEFAULT_REVERSION_WINDOW,
        help="回复性过滤的滚动 OLS 窗口（交易日），默认 60",
    )
    parser.add_argument(
        "--max-half-life", type=float, default=DEFAULT_MAX_HALF_LIFE,
        help="允许开仓的最大半衰期（交易日），默认 6",
    )
    parser.add_argument(
        "--two-leg-exit",
        action="store_true",
        help="缺一条对冲腿时，改用「目标腿 vs 实际对冲腿」的两腿 z 出场",
    )
    parser.add_argument(
        "--maker-queue",
        action="store_true",
        help="用排队模型替代 maker_ratio：前收挂单，只有价格穿透 --queue-ticks 跳才按限价成交",
    )
    parser.add_argument(
        "--queue-ticks", type=int, default=DEFAULT_QUEUE_TICKS,
        help="挂单成交要求的穿透跳数，默认 1",
    )
    parser.add_argument(
        "--vol-target", type=float, default=0.0,
        help="年化波动目标（如 0.05）；0 表示关闭，仓位按 spread 滚动波动反推",
    )
    parser.add_argument(
        "--vol-window", type=int, default=DEFAULT_VOL_WINDOW,
        help="波动率目标的滚动窗口（交易日），默认 20",
    )
    parser.add_argument(
        "--vol-max-leverage", type=float, default=DEFAULT_VOL_MAX_LEVERAGE,
        help="波动率目标的杠杆上限（相对 25%% 基准），默认 2.0",
    )
    parser.add_argument(
        "--vol-min-leverage", type=float, default=DEFAULT_VOL_MIN_LEVERAGE,
        help="波动率目标的杠杆下限（相对 25%% 基准），默认 0.25",
    )
    # 卡尔曼模型设定：截距与似然调参
    parser.add_argument(
        "--intercept",
        action="store_true",
        help="滤波器状态加截距 alpha，观测方程 y=a+b1*x1+b2*x2+e",
    )
    parser.add_argument(
        "--kalman-fit",
        default="fixed",
        choices=["fixed", "mle"],
        help="fixed=用 --delta/--ve；mle=在样本内前 --train-years 年上按似然选 δ 与 V_e",
    )
    parser.add_argument("--delta", type=float, default=1e-4, help="状态噪声方差 δ，默认 1e-4")
    parser.add_argument("--ve", type=float, default=1e-3, help="观测噪声方差 V_e，默认 1e-3")
    parser.add_argument("--delta-grid", default="1e-7,1e-6,1e-5,1e-4,1e-3,1e-2")
    parser.add_argument("--ve-grid", default="1e-6,1e-5,1e-4,1e-3,1e-2,1e-1")
    # 参数扫描
    parser.add_argument("--sweep", action="store_true", help="跑参数网格并在样本外验证")
    parser.add_argument("--train-years", type=float, default=3.0, help="样本内年数")
    parser.add_argument("--z-window-grid", default="10,15,20,30")
    parser.add_argument("--z-open-grid", default="0.65,0.8,1.0,1.2,1.5")
    parser.add_argument("--z-close-grid", default="0.0,0.2")
    parser.add_argument("--z-stop-grid", default="1.5,2.0,2.8")
    parser.add_argument(
        "--objective",
        default="profit_factor",
        choices=["profit_factor", "sharpe", "win_rate", "total_ret"],
        help="样本内选参依据",
    )
    parser.add_argument("--min-trades", type=int, default=30, help="样本内最少成交笔数")
    parser.add_argument("--top", type=int, default=10, help="展示样本内前 N 组")
    args = parser.parse_args()

    if not 0.0 <= args.maker_ratio <= 1.0:
        raise SystemExit("[!] --maker-ratio 必须在 [0, 1] 之间。")
    if args.maker_queue and args.maker_ratio > 0.0:
        raise SystemExit("[!] --maker-queue 与 --maker-ratio 不能同时使用。")
    if args.rotation != "none":
        _run_rotation_main(args)
        return
    if args.portfolio != "none":
        _run_portfolio_main(args)
        return

    inst = get_instrument_set(args.set)
    data_path = _resolve_data_path(inst, args)

    df = load_market_data(data_path, inst)
    full_len = len(df)
    df = _slice_sample(df, args)
    if df.empty:
        raise SystemExit("[!] 截取后的样本为空，请检查 --years / --start / --end。")

    print(f"品种组合：{inst['label']}（目标腿 {inst['target']}，对冲腿 {inst['hedges']}）")
    window = (
        "全历史"
        if len(df) == full_len
        else f"最近 {args.years:g} 年" if not args.start else "自定义区间"
    )
    print(f"样本区间：{df.index.min().date()} ~ {df.index.max().date()}，共 {len(df)} 个交易日（{window}）")
    _print_cost_header(args)
    _print_roll_header(df, inst, args)
    delta, ve, fit_note = _resolve_model_params(df, inst, args)
    _print_model_header(args, delta, ve, fit_note)
    print()

    if args.sweep:
        cutoff = df.index.min() + pd.DateOffset(years=int(args.train_years))
        train = df[df.index < cutoff]
        test = df[df.index >= cutoff]
        if train.empty or test.empty:
            raise SystemExit(
                f"[!] --train-years={args.train_years:g} 把 {len(df)} 个交易日的样本切成了"
                f" {len(train)} / {len(test)}，样本外为空。请减小 --train-years。"
            )
        print(
            f"样本内：{train.index.min().date()} ~ {train.index.max().date()}（{len(train)} 日）\n"
            f"样本外：{test.index.min().date()} ~ {test.index.max().date()}（{len(test)} 日）\n"
        )

        grid = {
            "z_window": _parse_grid(args.z_window_grid, int),
            "z_open": _parse_grid(args.z_open_grid),
            "z_close": _parse_grid(args.z_close_grid),
            "z_stop": _parse_grid(args.z_stop_grid),
        }
        n_combo = (
            len(grid["z_window"])
            * len(grid["z_open"])
            * len(grid["z_close"])
            * len(grid["z_stop"])
        )
        print(f"网格共 {n_combo} 组，样本内逐组回测中…")
        res = sweep(
            train,
            inst,
            grid,
            args.risk_free,
            args.slippage,
            initial_capital=args.capital,
            maker_ratio=args.maker_ratio,
            rebate=args.rebate,
            residual_mode=args.residual_mode,
            use_roll_cost=args.roll_adjust,
            fee_rate=args.fee_rate,
            intercept=args.intercept,
            delta=delta,
            ve=ve,
            **_experiment_kwargs(args),
        )

        key = f"_{args.objective}"
        eligible = res[res["有效成交笔数"] >= args.min_trades]
        if eligible.empty:
            print(f"[!] 没有组合满足最少 {args.min_trades} 笔成交，放宽条件重选。")
            eligible = res
        ranked = eligible.sort_values(key, ascending=False)

        show_cols = [
            "z_window",
            "z_open",
            "z_close",
            "z_stop",
            "累计收益率",
            "年化Sharpe",
            "胜率",
            "盈亏比",
            "最大回撤",
            "有效成交笔数",
        ]
        print(f"\n样本内按 {args.objective} 排序前 {args.top} 组：")
        print(ranked[show_cols].head(args.top).to_string(index=False))

        best = ranked.iloc[0]
        print(
            f"\n样本内最优：z_window={int(best['z_window'])} z_open={best['z_open']} "
            f"z_close={best['z_close']} z_stop={best['z_stop']}"
        )

        _, ins = run_backtest(
            train,
            inst,
            initial_capital=args.capital,
            z_window=int(best["z_window"]),
            z_open=float(best["z_open"]),
            z_close=float(best["z_close"]),
            z_stop=float(best["z_stop"]),
            slippage_ticks=args.slippage,
            fee_rate=args.fee_rate,
            maker_ratio=args.maker_ratio,
            rebate=args.rebate,
            residual_mode=args.residual_mode,
            use_roll_cost=args.roll_adjust,
            risk_free_rate=args.risk_free,
            intercept=args.intercept,
            delta=delta,
            ve=ve,
            **_experiment_kwargs(args),
        )
        _, oos = run_backtest(
            test,
            inst,
            initial_capital=args.capital,
            z_window=int(best["z_window"]),
            z_open=float(best["z_open"]),
            z_close=float(best["z_close"]),
            z_stop=float(best["z_stop"]),
            slippage_ticks=args.slippage,
            fee_rate=args.fee_rate,
            maker_ratio=args.maker_ratio,
            rebate=args.rebate,
            residual_mode=args.residual_mode,
            use_roll_cost=args.roll_adjust,
            risk_free_rate=args.risk_free,
            intercept=args.intercept,
            delta=delta,
            ve=ve,
            **_experiment_kwargs(args),
        )
        metric_rows = [k for k in oos if not k.startswith("_")]
        print("\n该参数在样本内 / 样本外的表现：")
        print(
            pd.DataFrame(
                {
                    "样本内": {k: ins[k] for k in metric_rows},
                    "样本外": {k: oos[k] for k in metric_rows},
                }
            ).to_string()
        )
        print(
            "\n注意：样本外的数字才是对未来的预期。样本内最优只是选参结果，"
            "两者差距越大说明过拟合越严重。"
        )
        return

    run_kwargs = dict(
        initial_capital=args.capital,
        z_window=args.z_window,
        z_open=args.z_open,
        z_close=args.z_close,
        z_stop=args.z_stop,
        slippage_ticks=args.slippage,
        fee_rate=args.fee_rate,
        maker_ratio=args.maker_ratio,
        rebate=args.rebate,
        residual_mode=args.residual_mode,
        use_roll_cost=args.roll_adjust,
        risk_free_rate=args.risk_free,
        intercept=args.intercept,
        delta=delta,
        ve=ve,
        **_experiment_kwargs(args),
    )
    log_base, sum_base = run_backtest(df, inst, **run_kwargs)
    log_base.to_csv(args.ledger, encoding="utf-8-sig")

    sum_bh = calc_buy_and_hold(
        df, inst, initial_capital=args.capital, fee_rate=args.fee_rate,
        risk_free_rate=args.risk_free,
    )
    _, sum_slip2x = run_backtest(
        df, inst, **{**run_kwargs, "slippage_ticks": args.slippage * 2}
    )
    _, sum_no_ext = run_backtest(
        df, inst, **{**run_kwargs, "exclude_extreme_pct": 0.05}
    )

    # 表内保留十项绩效指标；带 _ 前缀的数值键单独处理，避免改动表格结构
    metric_rows = [k for k in sum_base if not k.startswith("_")]
    report = pd.DataFrame(
        {
            "Kalman套利(基线)": {k: sum_base[k] for k in metric_rows},
            "等权买入持有(对照)": {k: sum_bh[k] for k in metric_rows},
            "稳健性-2倍滑点": {k: sum_slip2x[k] for k in metric_rows},
            "稳健性-剔除5%极端日": {k: sum_no_ext[k] for k in metric_rows},
        }
    )
    print(report.to_string())
    print(f"\n年化无风险利率：{args.risk_free:.2%}（已从 Sharpe 中扣除）")
    print("年化收益率（仅供核对 Sharpe，不在表内）：")
    for name, s in (
        ("Kalman套利(基线)", sum_base),
        ("等权买入持有(对照)", sum_bh),
        ("稳健性-2倍滑点", sum_slip2x),
        ("稳健性-剔除5%极端日", sum_no_ext),
    ):
        print(f"  {name}: {s['_ann_ret'] * 100:.2f}%")

    print(
        f"\n基线成本分解：毛收益 {sum_base['_gross_pnl']:,.0f}  "
        f"成本 {sum_base['_cost_sum']:,.0f}  "
        f"净额 {sum_base['_final_equity'] - args.capital:,.0f}"
    )
    if sum_base["_roll_events"]:
        print(
            f"  其中换月成本 {sum_base['_roll_cost']:,.0f}"
            f"（{sum_base['_roll_events']} 次持有腿换月）"
        )

    if args.cost_scenarios:
        scenario_kwargs = {
            k: v for k, v in run_kwargs.items() if k not in ("maker_ratio", "rebate")
        }
        report_cost_scenarios(df, inst, args, scenario_kwargs)

    report_trade_diagnostics(sum_base, df, inst, log_base)
    print(f"\n每日风控台账已保存至 {args.ledger}")


if __name__ == "__main__":
    main()
