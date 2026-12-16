"""明日交易信号：收盘后运行，输出次日开盘的操作建议。

把回测逻辑跑在最新一根日线上，用截至今日收盘的全部历史递推估计对冲系数与残差，
再按回测同一套规则给出「明日开盘该开仓、平仓还是观望」。

注意三点：

1. 这是信号生成器，不下单、不连券商。所有成交要你自己执行。
2. 回测假设「当日收盘价成交」，这里给出的是**次日开盘**的建议，成交价与回测口径不同，
   实际滑点和跳空都会比回测里的大。
3. 策略是亏的。有色金属近五年（2021-12-13 ~ 2026-12-11，本金 300 万）基线累计
   收益 -6.76%、年化 Sharpe -1.54、盈亏比 0.73；全历史为 -36.91%、-1.69、0.64。
   黑色系近五年 -14.99%、-3.73、0.33；全历史 -32.85%、-2.00、0.47。有色单笔毛收益
   近五年 +214 元（t=0.57）、全历史 -118 元（t=-0.54），统计上都等于零，
   净收益的符号由成本决定。
   另外本金低于约 185 万时，25% 计划名义买不起一手沪铜（一手名义约 46 万），
   脚本会拒绝开仓并算出所需最低权益，不会假装在建仓。
   本脚本只是把同一套逻辑应用到最新数据，不构成投资建议。

用法：
    python signal_today.py --equity 3000000            # 联网抓最新行情并出信号
    python signal_today.py --data cu_al_zn_daily.csv   # 不联网，用本地 CSV
    python signal_today.py --set ferrous --equity 3000000
    python signal_today.py --intercept --kalman-fit mle  # 含截距 + 似然调参（实验口径）
    python signal_today.py --confirm                   # 实际成交后，把刚才的建议写入持仓状态
    python signal_today.py --set-flat                  # 手动把持仓状态清零

状态文件 position_state.json 记录当前持仓方向与手数，并记下它属于哪个品种组合。
你实际成交后必须自己更新它，否则脚本会一直按旧仓位给建议。
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from common import DEFAULT_SET, get_instrument_set, load_market_data
from run_backtest import (
    DEFAULT_ENTRY_MARGIN_RATIO,
    DEFAULT_LIQUIDATION_RATIO,
    DEFAULT_MARGIN_CALL_RATIO,
    HEDGE_WEIGHT_CAP,
    affordable_base_notional,
    fit_baskets_within_margin,
    fit_kalman_mle,
    kalman_fit,
    leg_lots,
)

STATE_FILE = "position_state.json"
SIGNAL_LOG = "signal_log.csv"


def empty_state(inst: dict) -> dict:
    return {
        "regime": 0,  # 0 空仓 / -1 做空价差 / 1 做多价差
        "pos": {k: 0 for k in inst["keys"]},
        "entry_equity": None,
        "updated": None,
        "instrument_set": inst["name"],
    }


def load_state(path: Path, inst: dict) -> dict:
    if not path.exists():
        return empty_state(inst)
    with path.open(encoding="utf-8") as f:
        state = json.load(f)

    # 持仓状态必须和品种组合对得上：拿黑色系的仓位去给有色金属算手数是纯粹的错误信号
    pos_keys = set(state.get("pos", {}))
    if pos_keys != set(inst["keys"]) or state.get("instrument_set") not in (
        None,
        inst["name"],
    ):
        raise ValueError(
            f"持仓状态文件 {path} 属于品种组合 {state.get('instrument_set')}"
            f"（仓位键 {sorted(pos_keys)}），当前是 {inst['name']}（{sorted(inst['keys'])}）。\n"
            f"请用 --state 指定另一个文件，或用 --set-flat 重置。"
        )

    state.setdefault("instrument_set", inst["name"])
    for k, v in empty_state(inst).items():
        state.setdefault(k, v)
    return state


def save_state(path: Path, state: dict) -> None:
    state["updated"] = date.today().isoformat()
    with path.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    print(f"持仓状态已写入 {path}")


def fetch_latest(out_path: str, inst: dict) -> pd.DataFrame:
    """联网抓取全历史行情（新浪日线接口）。"""
    import akshare as ak

    merged: pd.DataFrame | None = None
    for prefix, code in inst["symbols"].items():
        print(f"正在拉取 {inst['names'][prefix]} {prefix.upper()} ({code}) ...")
        df = ak.futures_zh_daily_sina(symbol=code)
        date_col = "date" if "date" in df.columns else df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).drop_duplicates(subset=[date_col]).set_index(date_col)

        oi_col = next((c for c in ("hold", "open_interest", "position") if c in df.columns), None)
        if oi_col is None:
            raise ValueError(f"{code} 缺少持仓量列（当前列：{list(df.columns)}）")

        sub = pd.DataFrame(index=df.index)
        sub[f"{prefix}_open"] = pd.to_numeric(df["open"], errors="coerce")
        sub[f"{prefix}_high"] = pd.to_numeric(df["high"], errors="coerce")
        sub[f"{prefix}_low"] = pd.to_numeric(df["low"], errors="coerce")
        sub[f"{prefix}_close"] = pd.to_numeric(df["close"], errors="coerce")
        sub[f"{prefix}_vol"] = pd.to_numeric(df["volume"], errors="coerce")
        sub[f"{prefix}_oi"] = pd.to_numeric(df[oi_col], errors="coerce")
        merged = sub if merged is None else merged.join(sub, how="inner")

    if merged is None or merged.empty:
        raise ValueError("没有取到任何数据")
    merged = merged.dropna()
    merged.to_csv(out_path, encoding="utf-8-sig")
    return merged


def compute_next_signal(
    df: pd.DataFrame,
    inst: dict,
    state: dict,
    equity: float,
    z_window: int,
    z_open: float,
    z_close: float,
    z_stop: float,
    margin_rate: float,
    fee_rate: float = 0.0002,
    maker_ratio: float = 0.0,
    rebate: float = 0.0,
    residual_mode: str = "raw",
    intercept: bool = False,
    delta: float = 1e-4,
    ve: float = 1e-3,
    slippage_ticks: int = 1,
    min_lot_mode: str = "plan",
    entry_margin_ratio: float = DEFAULT_ENTRY_MARGIN_RATIO,
    margin_call_ratio: float = DEFAULT_MARGIN_CALL_RATIO,
    size_fraction: float = 0.25,
) -> dict:
    """用截至最后一根日线的全部数据，计算「明日」这一决策行的信号。

    回测里第 t 行的决策用的是 z_t = (S_{t-1} - μ_{t-1}) / σ_{t-1}，即信息截至 t-1。
    明日那一行对应 t+1，所以这里用 S_t 与截至 t 的滚动统计量，量比和持仓变化率
    同样不再 shift——它们在回测里也是滞后一期使用的。

    定仓直接复用 run_backtest 里的三个函数（affordable_base_notional /
    fit_baskets_within_margin / leg_lots），所以默认 `plan` 模式下这里给出的手数
    与回测在同一权益、同一价格下的结果一致。
    """
    if min_lot_mode not in ("plan", "legacy"):
        raise ValueError(f"未知 min_lot_mode: {min_lot_mode}")
    keys = inst["keys"]
    tk, h1, h2 = inst["target"], inst["hedges"][0], inst["hedges"][1]
    mult, tick, names = inst["multiplier"], inst["tick"], inst["names"]

    y = np.log(df[f"{tk}_close"].to_numpy())
    x = np.column_stack(
        [np.log(df[f"{h1}_close"].to_numpy()), np.log(df[f"{h2}_close"].to_numpy())]
    )
    betas, spreads, alpha, _ = kalman_fit(y, x, delta, ve, intercept)

    spread_s = pd.Series(spreads, index=df.index)
    if residual_mode == "raw":
        mu = spread_s.rolling(z_window).mean()
        sigma = spread_s.rolling(z_window).std(ddof=1)
        z_next = (spread_s.iloc[-1] - mu.iloc[-1]) / sigma.iloc[-1]
    elif residual_mode == "beta_fixed":
        # 与回测一致：用最后一期 β 重算整个窗口的残差。最后一期残差就是明日决策输入。
        b1, b2 = betas[-1]
        a = float(alpha[-1]) if intercept else 0.0
        lo = len(df) - z_window
        r = y[lo:] - a - b1 * x[lo:, 0] - b2 * x[lo:, 1]
        z_next = (r[-1] - r.mean()) / r.std(ddof=1)
    else:
        raise ValueError(f"未知 residual_mode: {residual_mode}")

    vol_ratio = (
        sum(
            df[f"{k}_vol"] / df[f"{k}_vol"].rolling(20).mean().replace(0, np.nan)
            for k in keys
        )
        / len(keys)
    ).iloc[-1]
    weights = {tk: 0.4, h1: 0.3, h2: 0.3}
    oi_chg = (
        sum(df[f"{k}_oi"].pct_change().fillna(0.0) * weights[k] for k in keys)
    ).iloc[-1]

    # 与回测一致：量比或持仓变化率缺失时按「通过」处理（回测里是 fillna(1.0) / fillna(0.0)）
    vol_ok = True if pd.isna(vol_ratio) else float(vol_ratio) < 3.0
    oi_ok = True if pd.isna(oi_chg) else abs(float(oi_chg)) < 0.25
    can_open = vol_ok and oi_ok

    long_legs = f"买入 {names[tk]}，卖出 {names[h1]} 与 {names[h2]}"
    short_legs = f"卖出 {names[tk]}，买入 {names[h1]} 与 {names[h2]}"

    regime = state["regime"]
    action = "观望"
    target_regime = regime
    if not np.isfinite(z_next):
        action = "数据不足，无法判断"
    elif regime == 0:
        if can_open and z_next > z_open:
            target_regime = -1
            action = f"开仓：做空价差（{short_legs}）"
        elif can_open and z_next < -z_open:
            target_regime = 1
            action = f"开仓：做多价差（{long_legs}）"
        elif not can_open:
            action = "观望（过滤条件未通过，不开新仓）"
    elif regime == -1:
        if abs(z_next) >= z_stop:
            action = "平仓：触及止损线"
            target_regime = 0
        elif z_next <= z_close:
            action = "平仓：价差回归均值"
            target_regime = 0
        else:
            action = "持有：做空价差"
    elif regime == 1:
        if abs(z_next) >= z_stop:
            action = "平仓：触及止损线"
            target_regime = 0
        elif z_next >= -z_close:
            action = "平仓：价差回归均值"
            target_regime = 0
        else:
            action = "持有：做多价差"

    price = {k: float(df[f"{k}_close"].iloc[-1]) for k in keys}
    beta_h1 = float(betas[-1, 0])
    beta_h2 = float(betas[-1, 1])

    target_pos = dict(state["pos"])
    notes: list[str] = []
    if target_regime != regime:
        if target_regime == 0:
            target_pos = {k: 0 for k in keys}
        else:
            base_notional = size_fraction * max(equity, 0.0)
            # 与 run_backtest.run_backtest 保持同一套定仓规则（默认 plan 模式）：
            # 1) 对冲权重就是模型估计的 β，不设下限：权重接近 0 说明该腿对价差没有
            #    解释力，加下限只会让实际对冲与模型不一致；
            # 2) 方向按 β 的符号定，β 为负时该腿反向；
            # 3) 计划名义先压到建仓风控比允许的上限，再向下逐档找本金盖得住的成套
            #    档位，对冲腿按「该档目标腿实际建成的名义」四舍五入 —— 三腿同缩，
            #    不会留下缺腿的方向性敞口；
            # 4) 两腿手数都为 0 时不开仓，避免退化成目标腿单腿方向性押注。
            w_h1 = float(np.clip(beta_h1, -HEDGE_WEIGHT_CAP, HEDGE_WEIGHT_CAP))
            w_h2 = float(np.clip(beta_h2, -HEDGE_WEIGHT_CAP, HEDGE_WEIGHT_CAP))
            unit_t = price[tk] * mult[tk]
            lot_specs = ((w_h1, price[h1] * mult[h1]), (w_h2, price[h2] * mult[h2]))
            eff_entry_ratio = max(entry_margin_ratio, margin_call_ratio)
            cost_buffer_rate = 2.0 * (
                max(0.0, fee_rate - rebate)
                + slippage_ticks * (1.0 - maker_ratio) * tick[tk] / max(price[tk], 1e-9)
            )
            cap_base = affordable_base_notional(
                equity,
                1.0 + abs(w_h1) + abs(w_h2),
                margin_rate,
                eff_entry_ratio,
                cost_buffer_rate,
            )
            if base_notional > cap_base:
                notes.append(
                    f"计划名义 {base_notional:,.0f} 元超过建仓风控比 "
                    f"{eff_entry_ratio:.2f} 允许的上限，缩容到 {cap_base:,.0f} 元"
                )
                base_notional = cap_base

            lots_t = int(base_notional / unit_t)
            if lots_t == 0 and min_lot_mode == "legacy":
                # legacy 沿用旧口径的 max(1, ·)：把名义顶到一手，实际杠杆高于计划
                lots_t = 1
                notes.append(
                    f"--min-lot-mode legacy：{names[tk]}一手 {unit_t:,.0f} 元，"
                    f"是 {size_fraction:.0%} 权益基准（{base_notional:,.0f} 元）的 "
                    f"{unit_t / max(base_notional, 1e-9):.2f} 倍，敞口被 1 手下限放大"
                )

            baskets = (
                fit_baskets_within_margin(
                    lots_t,
                    unit_t,
                    lot_specs,
                    equity,
                    margin_rate,
                    eff_entry_ratio,
                    cost_buffer_rate,
                )
                if lots_t > 0
                else 0
            )
            lots_h1, lots_h2 = leg_lots(baskets, unit_t, *lot_specs) if baskets > 0 else (0, 0)

            if baskets > 0 and (lots_h1 > 0 or lots_h2 > 0):
                target_pos = {
                    tk: target_regime * baskets,
                    h1: -target_regime * int(np.sign(w_h1)) * lots_h1,
                    h2: -target_regime * int(np.sign(w_h2)) * lots_h2,
                }
                if lots_h1 == 0 or lots_h2 == 0:
                    missing = h1 if lots_h1 == 0 else h2
                    notes.append(
                        f"{names[missing]}腿取整为 0 手（β={abs(beta_h1 if missing == h1 else beta_h2):.4f}，"
                        f"{baskets} 手 {names[tk]} 的实际名义配套不起一手），"
                        "本次实际对冲缺一条腿，价差敞口不完全"
                    )
                else:
                    need_hedge = baskets * unit_t * (abs(w_h1) + abs(w_h2))
                    have_hedge = (
                        lots_h1 * price[h1] * mult[h1] + lots_h2 * price[h2] * mult[h2]
                    )
                    if need_hedge > 0 and have_hedge < 0.8 * need_hedge:
                        notes.append(
                            f"对冲腿名义 {have_hedge:,.0f} 元，只覆盖模型要求"
                            f"（{need_hedge:,.0f} 元）的 {have_hedge / need_hedge:.0%}，"
                            "未对冲掉的部分是目标腿的方向性敞口"
                        )
            else:
                target_regime = 0
                if lots_t <= 0:
                    action = "观望（目标腿一手都买不起，不开仓）"
                    notes.append(
                        f"{size_fraction:.0%} 权益的计划名义 {base_notional:,.0f} 元不足一手 "
                        f"{names[tk]}（{unit_t:,.0f} 元）——这是资金门槛，不是没有信号；"
                        f"要让计划名义盖得住一手，权益需约 {unit_t / size_fraction:,.0f} 元"
                    )
                elif baskets <= 0:
                    action = "观望（本金盖不住含对冲腿的成套仓位，不开仓）"
                    need = [
                        price[h] * mult[h] / (size_fraction * abs(w))
                        for h, w in ((h1, w_h1), (h2, w_h2))
                        if abs(w) > 1e-9
                    ]
                    need_txt = f"约 {max(need):,.0f} 元" if need else "无法估算"
                    notes.append(
                        f"按当前权益 {equity:,.0f} 元，每条对冲腿各建 1 手至少需要权益{need_txt}；"
                        f"权益低于该线时策略会一直拒绝开仓——这是资金门槛，不是没有信号"
                    )
                else:
                    action = "观望（该规模下两条对冲腿均取整为 0，不开仓）"
                    notes.append(
                        f"{baskets} 手 {names[tk]} 的规模下两条对冲腿都取整为 0 手，"
                        "开仓会退化成目标腿单腿方向性押注；这是取整粒度不足，不是资金不足"
                    )

    margin_used = (
        sum(abs(target_pos[k]) * price[k] * mult[k] for k in target_pos) * margin_rate
    )
    margin_ratio = margin_used / equity if equity > 0 else np.nan
    risk_ratio = equity / margin_used if margin_used > 0 else np.nan
    # 回测的保证金阶梯：风控比跌破追缴线整组平仓。这里按当日收盘与目标持仓复核一次，
    # 让「拿着仓但已经该被砍掉」这种状态在输出里看得见。
    if (
        target_regime != 0
        and margin_used > 0
        and np.isfinite(risk_ratio)
        and risk_ratio < margin_call_ratio
    ):
        notes.append(
            f"目标持仓的 权益/保证金 只有 {risk_ratio:.2f}，低于回测的追缴线 "
            f"{margin_call_ratio:.2f}（强平线 {DEFAULT_LIQUIDATION_RATIO:.2f}）；"
            "回测口径下这一组仓位已经整平，建议先减仓再谈加信号"
        )

    # 预估交易成本：按变动手数 × 滑点跳数 × 最小变动价位 × 乘数，加变动名义价值 × 手续费率
    # 挂单比例只减滑点，返佣从费率里扣，与回测的 --maker-ratio / --rebate 口径一致。
    delta_pos = {k: target_pos[k] - state["pos"][k] for k in target_pos}
    slip_cost = (
        sum(abs(delta_pos[k]) * tick[k] * mult[k] for k in delta_pos)
        * slippage_ticks
        * (1.0 - maker_ratio)
    )
    step_notional = sum(abs(delta_pos[k]) * price[k] * mult[k] for k in delta_pos)

    return {
        "as_of": df.index[-1].date().isoformat(),
        "close": price,
        "betas": {h1: beta_h1, h2: beta_h2},
        "alpha": float(alpha[-1]) if intercept else None,
        "spread": float(spread_s.iloc[-1]),
        "z_next": float(z_next) if np.isfinite(z_next) else None,
        "vol_ratio": float(vol_ratio) if pd.notna(vol_ratio) else None,
        "oi_chg": float(oi_chg) if pd.notna(oi_chg) else None,
        "can_open": can_open,
        "current_regime": regime,
        "current_pos": dict(state["pos"]),
        "target_regime": target_regime,
        "action": action,
        "notes": notes,
        "target_pos": target_pos,
        "delta_pos": delta_pos,
        "margin_used": margin_used,
        "margin_ratio": margin_ratio,
        "risk_ratio": risk_ratio,
        "min_lot_mode": min_lot_mode,
        "entry_margin_ratio": entry_margin_ratio,
        "margin_call_ratio": margin_call_ratio,
        "est_slippage": slip_cost,
        "est_fee": step_notional * max(0.0, fee_rate - rebate),
    }


def report(sig: dict, params: dict, inst: dict) -> None:
    keys = inst["keys"]
    h1, h2 = inst["hedges"]

    print("=" * 62)
    print(f"品种组合：{inst['label']}")
    print(f"数据截至：{sig['as_of']}（今日收盘后运行，信号对应明日开盘）")
    print("=" * 62)
    print("最新收盘价  " + "  ".join(f"{k.upper()} {sig['close'][k]:.1f}" for k in keys))
    if sig.get("alpha") is not None:
        print(f"截距 α     {sig['alpha']:.4f}")
    print("对冲系数    " + "   ".join(f"β_{h.upper()} {sig['betas'][h]:.4f}" for h in (h1, h2)))
    print(f"残差价差    {sig['spread']:.6f}")
    z = sig["z_next"]
    print(f"明日 Z 值   {z:.4f}" if z is not None else "明日 Z 值   数据不足")
    print(
        f"过滤条件    量比 {sig['vol_ratio'] if sig['vol_ratio'] is not None else 'N/A'} "
        f"(需 <3.0)   持仓变化率 {sig['oi_chg'] if sig['oi_chg'] is not None else 'N/A'} (需 |x|<0.25)"
    )
    print(f"            {'通过' if sig['can_open'] else '未通过'}")
    print(
        f"参数        W={params['z_window']}  z_open={params['z_open']}  "
        f"z_close={params['z_close']}  z_stop={params['z_stop']}"
    )
    if "min_lot_mode" in params:
        print(
            f"定仓        计划名义 {params['size_fraction']:.0%}×权益  "
            f"取整模式 {params['min_lot_mode']}（与回测默认一致）"
        )
    if "delta" in params:
        print(
            f"模型        {'含截距 α' if params['intercept'] else '无截距'}  "
            f"δ={params['delta']:g}  V_e={params['ve']:g}"
        )
    print("-" * 62)
    print(f"当前仓位    regime={sig['current_regime']}  {sig['current_pos']}")
    print(f"【明日操作】{sig['action']}")
    for note in sig.get("notes", []):
        print(f"  注意：{note}")
    if sig["target_regime"] != sig["current_regime"]:
        print(f"目标仓位    {sig['target_pos']}")
        print(f"变动手数    {sig['delta_pos']}")
        print(
            f"预估成本    滑点 {sig['est_slippage']:.2f} 元 + 手续费 {sig['est_fee']:.2f} 元"
        )
        if pd.notna(sig["margin_ratio"]):
            print(
                f"保证金占用  {sig['margin_used']:.2f} 元（占权益 {sig['margin_ratio'] * 100:.1f}%）"
                f"  权益/保证金 {sig['risk_ratio']:.2f}"
                f"（建仓线 {sig['entry_margin_ratio']:.2f}"
                f"／追缴线 {sig['margin_call_ratio']:.2f}）"
            )
            print(f"取整模式    {sig['min_lot_mode']}")
    elif sig["margin_used"] > 0 and np.isfinite(sig["risk_ratio"]):
        print(
            f"持仓保证金  {sig['margin_used']:,.2f} 元"
            f"  权益/保证金 {sig['risk_ratio']:.2f}"
        )
    print("-" * 62)
    print("实际成交后请运行：python signal_today.py --confirm")


def append_log(path: Path, sig: dict, inst: dict) -> None:
    row = {
        "as_of": sig["as_of"],
        "instrument_set": inst["name"],
        "z_next": sig["z_next"],
        **{f"beta_{h}": v for h, v in sig["betas"].items()},
        "can_open": sig["can_open"],
        "current_regime": sig["current_regime"],
        "action": sig["action"],
        "target_pos": json.dumps(sig["target_pos"], ensure_ascii=False),
    }
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="输出次日开盘的套利操作建议")
    parser.add_argument("--set", default=DEFAULT_SET, help="品种组合，见 common.INSTRUMENT_SETS")
    parser.add_argument("--data", default=None, help="本地行情 CSV；不传则联网抓取")
    parser.add_argument("--equity", type=float, default=None, help="当前账户权益（元）")
    parser.add_argument("--z-window", type=int, default=10)
    parser.add_argument("--z-open", type=float, default=0.65)
    parser.add_argument("--z-close", type=float, default=0.0)
    parser.add_argument("--z-stop", type=float, default=2.8)
    parser.add_argument("--margin-rate", type=float, default=0.12)
    parser.add_argument("--fee-rate", type=float, default=0.0002)
    parser.add_argument("--rebate", type=float, default=0.0, help="单边手续费返还（费率绝对值）")
    parser.add_argument(
        "--maker-ratio", type=float, default=0.0, help="按挂单（零滑点）成交的比例，0~1"
    )
    parser.add_argument(
        "--residual-mode",
        default="raw",
        choices=["raw", "beta_fixed"],
        help="与回测保持一致：raw=逐期 β，beta_fixed=按当前 β 重算窗口",
    )
    parser.add_argument(
        "--intercept", action="store_true", help="滤波器状态加截距 alpha（与回测 --intercept 一致）"
    )
    parser.add_argument(
        "--kalman-fit",
        default="fixed",
        choices=["fixed", "mle"],
        help="fixed=用 --delta/--ve；mle=在当前全部历史上按似然选 δ 与 V_e",
    )
    parser.add_argument("--delta", type=float, default=1e-4)
    parser.add_argument("--ve", type=float, default=1e-3)
    parser.add_argument(
        "--slippage", type=int, default=1, help="单边滑点跳数，与回测 --slippage 一致"
    )
    parser.add_argument(
        "--min-lot-mode",
        default="plan",
        choices=["plan", "legacy"],
        help="plan=目标腿计划名义不足一手时不开仓（与回测默认一致）；legacy=max(1,·) 强开一手",
    )
    parser.add_argument(
        "--entry-margin-ratio",
        type=float,
        default=DEFAULT_ENTRY_MARGIN_RATIO,
        help="建仓要求的最小 权益/保证金",
    )
    parser.add_argument(
        "--margin-call-ratio",
        type=float,
        default=DEFAULT_MARGIN_CALL_RATIO,
        help="追缴线：低于该 权益/保证金 回测会整组平仓",
    )
    parser.add_argument(
        "--size-fraction",
        type=float,
        default=0.25,
        help="计划名义占权益的比例，默认 0.25，与回测一致",
    )
    parser.add_argument("--state", default=STATE_FILE)
    parser.add_argument("--log", default=SIGNAL_LOG)
    parser.add_argument("--confirm", action="store_true", help="把本次建议写入持仓状态")
    parser.add_argument("--set-flat", action="store_true", help="把持仓状态清零")
    parser.add_argument(
        "--allow-stale", action="store_true", help="最后一根日线不是今天也照常出信号"
    )
    args = parser.parse_args()

    inst = get_instrument_set(args.set)
    state_path = Path(args.state)

    if args.set_flat:
        save_state(state_path, empty_state(inst))
        return

    df = (
        fetch_latest(inst["data_file"], inst)
        if args.data is None
        else load_market_data(args.data, inst)
    )

    last_date = df.index[-1].date()
    if last_date != date.today() and not args.allow_stale:
        print(
            f"[!] 最后一根日线是 {last_date}，不是今天（{date.today()}）。\n"
            "    日线接口通常在收盘后才有当日数据。确认要按这根日线出信号请加 --allow-stale。"
        )
        return

    state = load_state(state_path, inst)
    equity = args.equity if args.equity is not None else state.get("entry_equity")
    if equity is None:
        print("[!] 需要当前账户权益才能算手数，请传 --equity。")
        return

    delta, ve = args.delta, args.ve
    if args.kalman_fit == "mle":
        delta, ve, ll = fit_kalman_mle(df, inst, args.intercept)
        print(
            f"似然调参（全部可得历史，{len(df)} 日）：δ={delta:g}，V_e={ve:g}"
            f"（对数似然 {ll:.1f}）"
        )

    params = {
        "z_window": args.z_window,
        "z_open": args.z_open,
        "z_close": args.z_close,
        "z_stop": args.z_stop,
        "intercept": args.intercept,
        "delta": delta,
        "ve": ve,
        "size_fraction": args.size_fraction,
        "min_lot_mode": args.min_lot_mode,
    }
    sig = compute_next_signal(
        df, inst, state, equity, args.z_window, args.z_open, args.z_close, args.z_stop,
        args.margin_rate, args.fee_rate,
        maker_ratio=args.maker_ratio, rebate=args.rebate, residual_mode=args.residual_mode,
        intercept=args.intercept, delta=delta, ve=ve,
        slippage_ticks=args.slippage, min_lot_mode=args.min_lot_mode,
        entry_margin_ratio=args.entry_margin_ratio,
        margin_call_ratio=args.margin_call_ratio,
        size_fraction=args.size_fraction,
    )
    report(sig, params, inst)
    append_log(Path(args.log), sig, inst)

    if args.confirm:
        state["regime"] = sig["target_regime"]
        state["pos"] = sig["target_pos"]
        if sig["target_regime"] != sig["current_regime"]:
            # 开仓记录入场权益，平仓清空
            state["entry_equity"] = equity if sig["target_regime"] != 0 else None
        save_state(state_path, state)


if __name__ == "__main__":
    main()
