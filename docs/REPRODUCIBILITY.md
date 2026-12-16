# 复现说明

本文件给出「从零到基线数字」的最短路径，以及每个数字的容差来源。**仓库不包含行情 CSV**（新浪数据没有明确再分发许可），所以复现的第一步是取数；测试与 CI 不依赖这一步。

## 1. 环境

- Python ≥ 3.10（CI 覆盖 3.10 / 3.12）
- 依赖见 `requirements.txt`：`akshare>=1.14`、`pandas>=2.0`、`numpy>=1.24`、`matplotlib>=3.7`
- 本文数字在 Python 3.12 / pandas 3.1 / numpy 2.5 上验证
- Windows 控制台默认 GBK，中文输出可能报 `UnicodeEncodeError`。临时设 `set PYTHONIOENCODING=utf-8`，或把输出重定向到文件再读。

```bash
pip install -r requirements.txt
# 只跑测试的话：
pip install -r requirements-dev.txt
```

## 2. 取数

```bash
python script.py                      # 有色金属全历史 -> cu_al_zn_daily.csv
python script.py --set ferrous        # 黑色系全历史 -> rb_hc_i_daily.csv
```

`script.py` 走 akshare 的 `futures_zh_daily_sina`，需要联网，抓的是接口返回的全部历史。三品种按交易日取内连接，所以有色从 2007-03-26 开始，黑色系从 2014-03-21 开始。

若要复现换月调整相关的实验，再建逐合约缓存（`contracts/`，同样不入库）：

```bash
python build_main_contracts.py --set base_metals --start 2021-12-01
python build_main_contracts.py --set ferrous --start 2021-12-01
```

## 3. 默认基线（近五年）

```bash
python run_backtest.py
```

默认窗口是**最后一根日线往前五年**。以 2026-12-11 收盘为最后一根日线时，窗口为 2021-12-13 ~ 2026-12-11。预期输出：

| 指标 | 有色金属 CU/AL/ZN |
| --- | --- |
| 期末权益 | 2,797,191.66（初始 3,000,000） |
| 累计收益 | -6.76% |
| 年化波动率 | 1.90% |
| 最大回撤 | -8.38% |
| 年化 Sharpe（rf=1.5%） | -1.54 |
| 胜率 / 盈亏比 | 44.59% / 0.73 |
| 成交笔数 | 296 |
| 毛收益 | +63,275 |
| 成本合计 | 266,083 |
| 净收益 | -202,808 |
| 持仓日占比 | 48.2% |
| 风控诊断 | 缺一腿 0、无对冲腿挡单 0、本金挡单 0、计划名义不足一手 0、追缴 0、强平 0 |
| 建仓对冲比例偏离 β | 均值 12.44%，P95 20.11% |
| 持仓期 权益/保证金 | 最低 15.51；名义/权益 峰值 0.537；平均名义 25.0% 权益 |
| 台账文件 | `daily_risk_ledger.csv` |

黑色系用 `python run_backtest.py --set ferrous --data rb_hc_i_daily.csv`：近五年 -14.99%、Sharpe -3.73、293 笔、毛收益 -46,960、成本 402,624、偏离 β 均值 31.42%。

**容差**：在上述数据快照上，数字应逐位吻合（权益到分，百分比到 0.01%）。如果你重新联网取数，接口会多出新的交易日，「最近五年」窗口随之后移，数字必然变化——这不是代码漂移，是样本变了。要严格对比，必须固定截至 2026-12-11 的 CSV。

`run_backtest.py` 会把逐日台账写到 `daily_risk_ledger.csv`，列为：

```text
date, equity, margin_used, margin_ratio, risk_ratio,
beta_al, beta_zn,
zscore, oi_chg_lag1, pos_cu, pos_al, pos_zn
```

## 4. 全历史与其他口径

| 命令 | 口径 | 有色 / 黑色结果 |
| --- | --- | --- |
| `python run_backtest.py --years 0` | 全历史 | 有色 -36.91%（1,106 笔）/ 黑色 -32.85%（705 笔） |
| `python run_backtest.py --years 10` | 最近 10 年 | 见 README「样本区间」 |
| `python run_backtest.py --capital 1000000` | 100 万 + 资金闸门（默认 `plan`） | 0 笔成交，601 个信号日计划名义买不起一手沪铜 |
| `python run_backtest.py --capital 1000000 --min-lot-mode legacy` | 100 万 + 逐腿取整 | -15.99%（296 笔），名义/权益峰值 1.38 |
| `python run_backtest.py --roll-adjust` | 换月按平旧开新计提 | 有色 -8.98%（298 笔），见 README「换月调整」 |
| `python run_backtest.py --portfolio metals --capital 9000000` | 三品种各 300 万子账户 | -7.44%（907 笔），见 README「组合与轮动」 |

## 5. 参数扫描与样本内/样本外

```bash
python run_backtest.py --sweep --train-years 3
python experiments_model_rotation.py
python experiments_execution.py
```

协议：前 3 年（2021-12-13 ~ 2024-12-12，728 个交易日）选参，后 2 年（2024-12-13 ~ 2026-12-11，484 个交易日）验证。样本外会重启滤波器，回复性门还需要 60 个交易日预热。两个实验脚本直接打印 markdown 表格，数字应与 README 的「截距 + 似然调参」「执行与风控开关」逐格一致。

## 6. 执行/风控开关与资金闸门的单独命令

```bash
python run_backtest.py --reversion-filter --max-half-life 6
python run_backtest.py --two-leg-exit
python run_backtest.py --maker-queue --queue-ticks 1
python run_backtest.py --vol-target 0.0414
python run_backtest.py --reversion-filter --two-leg-exit --maker-queue --queue-ticks 1

# 资金与保证金阶梯（默认即生效，这里只是显式写出）
python run_backtest.py --capital 3000000 --margin-rate 0.12 \
    --entry-margin-ratio 1.5 --margin-call-ratio 1.3 --liquidation-ratio 1.0
python run_backtest.py --capital 1000000 --min-lot-mode legacy   # 绕开闸门，看旧取整
```

`--maker-queue` 与 `--maker-ratio` 互斥，同时使用会抛 `ValueError`。`--vol-target` 的目标波动要用实验脚本里按风险匹配算出的值（单品种有色 4.14%，黑色 1.69%；轮动 1.38%、0.56%），随手填一个数会改变杠杆基准。

风控阶梯在默认口径下不会触发：300 万本金、12% 保证金率、25% 计划名义时，近五年持仓期 权益/保证金 最低 15.51，离 1.30 的追缴线很远。要把闸门跑出来得把 `--capital` 压到 100 万量级——这正是 `MIN_RUNNABLE_CAPITAL = 1,850,000` 的由来：低于它，25% 权益不够建起一手目标腿，`plan` 模式选择不开仓。

## 7. 图表与实时信号

```bash
python generate_report_charts.py     # figures/fig1..fig4.png
python signal_today.py --data cu_al_zn_daily.csv --equity 3000000
```

图表依赖系统中文字体（SimSun / Microsoft YaHei / SimHei）与 Times New Roman；Linux 上会回退并给出字体警告，图形仍能生成。`signal_today.py --confirm` 会写 `position_state.json`，这是个人持仓状态，已在 `.gitignore` 中。

## 8. 测试

```bash
python -m pytest
```

预期 27 项全部通过，墙钟约 4 秒（Python 3.12.10 / pandas 3.1.2 / numpy 2.5.5；pytest 自报 1.3 秒，其余是导入开销）。测试全部使用 `tests/conftest.py` 的合成行情（420 个交易日、固定随机种子），不需要 CSV、不联网。CI（`.github/workflows/ci.yml`）在 Python 3.10 / 3.12 上执行同样的编译与测试。

## 9. 复现失败时先查什么

1. **数字整体偏移一点**：多半是联网取数后多了新的交易日，窗口滑动。固定 CSV 再试。
2. **黑色系报缺列**：`--set ferrous` 必须配合 `--data rb_hc_i_daily.csv`，默认数据文件是有色的。
3. **`--roll-adjust` 报缺 `*_roll` 列**：先跑 `build_main_contracts.py`，或把 `--data` 指向 `*_main_daily.csv`。
4. **中文乱码 / 编码错误**：设置 `PYTHONIOENCODING=utf-8`。
5. **测试找不到模块**：在仓库根目录运行 `pytest`（`pyproject.toml` 已设 `testpaths=["tests"]`）。
6. **本金档位跑出 0 笔成交**：先看诊断行里的「计划名义不足一手的信号」。若它等于全部信号日，是资金闸门按设计挡下的（`--min-lot-mode plan`），不是代码坏了；`--capital` 提到 185 万以上或改 `legacy` 才有成交。
