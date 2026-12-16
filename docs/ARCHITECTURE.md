# 架构说明

这是一个**研究性仓库**，不是生产交易系统。目标是让「数据 → 滤波 → 信号 → 成交与成本 → 台账 → 绩效」这条链路每一步都可读、可复现、可被测试证伪。

## 目录结构

仓库刻意保持**扁平**：七个顶层脚本 + 一个共享配置模块，没有拆成 Python 包。所有入口都是「一条命令跑一张表」的形态，拆包只会让读者在多个模块之间跳转才能对上一个实验。`pyproject.toml` 只把现有模块登记为可安装的 `py-modules`，不改变文件位置。

```text
.
├── common.py                     # 品种组合、合约乘数/跳、买入持有基准
├── script.py                     # 抓取连续合约日线
├── build_main_contracts.py       # 逐合约拼接 + 后复权换月调整
├── run_backtest.py               # 滤波、回测、扫描、全部实验开关
├── experiments_execution.py      # 四项执行/风控开关的 IS/OOS 表
├── experiments_model_rotation.py # 截距/似然与轮动的 IS/OOS 表
├── generate_report_charts.py     # 4 张绩效图表
├── signal_today.py               # 收盘后的次日操作建议（不联网也能跑）
├── tests/                        # 合成行情上的单元 / 回归测试
├── docs/                         # 本目录
├── data/                         # 数据说明（CSV 本身不入库）
├── contracts/                    # 逐合约缓存（不入库）
└── figures/                      # 绩效图表
```

## 数据流

```text
新浪日线 (akshare)
  └─ script.py ──────────────► cu_al_zn_daily.csv / rb_hc_i_daily.csv
  └─ build_main_contracts.py ► *_main_daily.csv（后复权） + *_main_rolls.csv
                                      │
                                      ▼
                          common.load_market_data
                                      │
                                      ▼
        run_backtest.prepare_features（卡尔曼递推 β、量比、持仓变化）
                                      │
        ┌─────────────────────────────┼──────────────────────────────┐
        ▼                             ▼                              ▼
 compute_zscore              compute_reversion_gate          compute_spread_vol
（三腿残差 z）               （静态 OLS 残差半衰期）          （价差日变化年化波动）
        │                             │                              │
        └──────────────┬──────────────┴──────────────┬───────────────┘
                       ▼                             ▼
              run_backtest / run_rotation     compute_two_leg_zscore
                       │                     （只有两腿实际持仓时的出场 z）
                       ▼
        daily_risk_ledger.csv（逐日台账） + summary dict（绩效与诊断）
                       │
        ┌──────────────┴──────────────┐
        ▼                             ▼
 generate_report_charts.py      signal_today.py
 （fig1–fig4）                  （最新一根日线的次日建议）
```

## 回测主循环的时序约定

`run_backtest` 与 `run_rotation` 共用同一套时序，这是全仓库最重要的不变量：

1. **定仓只看 t-1**：z 由 `spread.shift(1)` 与滚动统计量的 `shift(1)` 构成；对冲比例用 `beta_*_lag1`；量比与持仓变化率也都 `shift(1)`。`tests/test_no_lookahead.py` 通过篡改第 300 行之后的价格来锁死这一点。
2. **当日盯市**：先用 `close[t] - close[t-1]` 结算已有持仓，再处理换月成本、强平、出场、入场。
3. **成本口径**：滑点 = `|手数| × 跳数 × tick × multiplier`；手续费 = `成交名义 × (fee_rate - rebate)`。换月按平旧开新两个单边计提，且换月必须 taker 成交。
4. **整数手与资金闸门**：计划名义先由 `affordable_base_notional()` 压到「扣掉双边手续费与滑点后 权益/保证金 ≥ 建仓阈值」的上限，目标腿 = `int(计划名义 / (价格 × 乘数))`；该值为 0 时默认 `plan` 模式不开仓，`legacy` 模式按 `max(1, ·)` 强开一手（实际名义因此高于计划）。`fit_baskets_within_margin()` 再从该手数往下逐档试，取三腿合计名义能被本金盖住的第一档，三腿同缩。对冲腿由 `leg_lots()` 按「该档目标腿实际建成的名义」乘以 `|β|` 四舍五入、方向取 β 符号之反，所以表里的对冲比例天然偏离 β。诊断把「计划名义不足一手」「被本金挡掉的开仓日」「被取整挡掉的开仓日」分成三列：前两列是资金不足，最后一列是可负担但两条对冲腿都取整为 0，属于取整粒度问题。
5. **会计恒等式**：`毛收益 = 期末权益 - 初始权益 + 成本合计`。summary 里的 `_gross_pnl`、`_cost_sum`、`_final_equity` 必须闭合，`tests/test_backtest.py` 会检查。

## 价格口径

- `{leg}_close`：用于**盈亏**和信号。若来自 `build_main_contracts.py`，这是后复权价，换月跳空已被抹平。
- `{leg}_close_raw`：原始价。用于**定手数、手续费、保证金**。复权价在早期会被累计换月价差缩放（CU 约 -10%），拿它算名义价值会系统性放大仓位。
- `{leg}_roll`：换月标记，只有 `use_roll_cost=True` 时才读取；缺失会显式报错，不会静默按 0 处理。

## 配置与「改数字」的边界

| 位置 | 内容 | 改动后果 |
| --- | --- | --- |
| `common.INSTRUMENT_SETS` | 品种、目标/对冲腿、乘数、tick | 直接改变盈亏与滑点；改前核对交易所合约文本 |
| `run_backtest` 默认参数 | `z_window=10`、`z_open=0.65`、`z_close=0`、`z_stop=2.8` | 改变全部绩效数字 |
| `HEDGE_WEIGHT_CAP=2.0` | 对冲权重上下限 | 改变手数与风险暴露 |
| `DEFAULT_RISK_FREE=0.015` | Sharpe 的无风险利率 | 只影响 Sharpe，不影响权益 |
| `DEFAULT_*`（回复窗口、队列跳数、波动窗口/杠杆） | 四项实验默认值 | 改变实验表，不影响基准 |
| `MIN_RUNNABLE_CAPITAL=1_850_000`、`DEFAULT_ENTRY/MARGIN_CALL/LIQUIDATION_RATIO=1.50/1.30/1.00` | 资金与保证金阶梯 | 改变可建仓规模、追缴与强平次数 |

基准数字是回归锚点。任何一次改动后都应重跑默认五年回测，并与 `docs/REPRODUCIBILITY.md` 中的基线逐项对照。

## 回测引擎的扩展点

四项执行/风控开关都走「加一个关键字参数 → 在主循环里加一个分支 → summary 增加诊断字段 → 实验脚本汇总」的模式：

- `reversion_filter` / `reversion_ok` / `max_half_life`
- `two_leg_exit`（配套 `compute_two_leg_zscore`）
- `maker_queue` / `queue_ticks`（与 `maker_ratio` 互斥，冲突时抛 `ValueError`）
- `vol_target` / `vol_window` / `vol_min_leverage` / `vol_max_leverage`
- 资金与保证金：`capital` / `min_lot_mode`（`plan` 先缩整套、`legacy` 逐腿取整）/ `entry_margin_ratio` / `margin_call_ratio` / `liquidation_ratio`，诊断键 `_capital_blocked_days`、`_plan_below_one_lot_days`、`_margin_scaled_entries`、`_margin_calls`、`_risk_ratio_min_held`

新增实验时保持三个约束：默认值必须让基准行为逐位不变；新增诊断字段以 `_` 开头；在 `experiments_*.py` 里同时给出样本内与样本外，不拿样本内最优当结论。

## 测试与 CI

- `tests/conftest.py` 生成 420 个交易日的三腿合成行情（含共同因子与 OU 残差），不读取仓库里被 gitignore 的 CSV。
- `tests/test_signals.py`：z 的滞后口径、两腿 z、波动率目标上下限、回复门边界。
- `tests/test_backtest.py`：台账长度/索引、会计恒等式、整数持仓、互斥开关、回复门全关时零成交。
- `tests/test_capital_constraint.py`：`MIN_RUNNABLE_CAPITAL` 的语义（本金 ≥ 4 倍目标腿一手名义）、`plan` 在买不起一手时不开仓而 `legacy` 强开、闸门收紧沿单调方向压低名义/权益峰值、跌破追缴线当天整组平仓、默认 12% 保证金率下阶梯不触发、`affordable_base_notional()` 的反解代数、`fit_baskets_within_margin()` 只能整组缩手、`leg_lots()` 锚定「一手目标腿」名义。
- `tests/test_basket_sizing.py`：把对冲腿乘数放大到一套仓位建不起对冲时，取向不被永久挡死、不出现单腿裸持、偏离 β 随本金单调下降。
- `tests/test_metrics.py`：绩效汇总的基本口径与零成交边界。
- `tests/test_signal_today_sizing.py`：`signal_today.py` 复用同一套定仓 helper——建仓后 权益/保证金 不低于建仓线、`plan` 在目标腿买不起一手时给出资金门槛而 `legacy` 顶到一手、手数等于用 `leg_lots()` 重算的结果。
- `tests/test_no_lookahead.py`：篡改未来价格后，历史特征、回复门、持仓与权益不变。
- `.github/workflows/ci.yml` 在 Python 3.10 / 3.12 上跑编译与 `pytest`（27 项）；CI 不装 akshare，因为测试不联网。

## 已知局限

- 买入持有基准按 12% 保证金满杠杆、**没有保证金追缴与强平**，回撤可以超过 -100%，只用于对照，实盘不可达。
- 波动率按完整权益序列计算，空仓日收益为 0 也计入，会低估持仓期真实波动。
- 「剔除前 5% 极端波动日」的分位数在全样本上计算，用到了未来信息；它只用于稳健性检验，不构成可交易规则。
- 2021-12 之前的行情是原始主力连续合约，换月跳空未调整；换月调整只覆盖有逐合约数据的区间。
