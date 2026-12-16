# 行情与台账文件说明

仓库根目录下的 CSV **全部是本地生成物，不入库**。`script.py` 抓的是新浪财经期货日线，这批数据没有明确的再分发许可，所以 `.gitignore` 排除了 `*.csv` 与 `*.xlsx`。本文档只解释这些文件的含义与列定义，不存放数据副本。

## 文件一览

| 文件 | 生成方式 | 内容 |
| --- | --- | --- |
| `cu_al_zn_daily.csv` | `python script.py` | 有色三品种全历史连续合约日线 |
| `rb_hc_i_daily.csv` | `python script.py --set ferrous` | 黑色系三品种全历史连续合约日线 |
| `cu_al_zn_main_daily.csv` | `python build_main_contracts.py --set base_metals --start 2021-12-01` | 逐合约拼接、后复权的有色主力连续 |
| `rb_hc_i_main_daily.csv` | 同上，`--set ferrous` | 黑色系换月调整行情 |
| `cu_al_zn_main_rolls.csv` | 同上 | 有色换月明细（人工核对用） |
| `rb_hc_i_main_rolls.csv` | 同上 | 黑色系换月明细 |
| `daily_risk_ledger.csv` | `python run_backtest.py` | 逐日权益、保证金、β、z、仓位台账 |
| `signal_log.csv` | `python signal_today.py` | 每次运行追加一行建议；`--confirm` 另写 `position_state.json` |

## 列定义

连续合约文件（`*_daily.csv`）每个品种 6 列：

```text
{leg}_open  {leg}_high  {leg}_low  {leg}_close  {leg}_vol  {leg}_oi
```

`leg ∈ {cu, al, zn, rb, hc, i}`。三品种按交易日取内连接，缺失行直接丢弃；`cu_al_zn_daily.csv` 从 2007-03-26 起，`rb_hc_i_daily.csv` 从 2014-03-21 起。

换月调整文件（`*_main_daily.csv`）在上述列之外增加：

| 列 | 含义 |
| --- | --- |
| `{leg}_close` | **后复权**收盘价，换月跳空已抹平，用于盈亏与信号 |
| `{leg}_close_raw` | 原始收盘价，用于定手数、手续费、保证金 |
| `{leg}_roll` | 当日是否换月（0/1），`--roll-adjust` 时读取 |

使用换月调整行情时，必须把 `--data` 指向 `*_main_daily.csv` 并加 `--roll-adjust`：

```bash
python run_backtest.py --data cu_al_zn_main_daily.csv --roll-adjust
```

## 逐日台账列

```text
date, equity, margin_used, margin_ratio, beta_al, beta_zn,
zscore, oi_chg_lag1, pos_cu, pos_al, pos_zn
```

启用 `--intercept` 时会多一列 `alpha`。`pos_*` 是整数手，正数多头、负数空头。台账用于 `generate_report_charts.py` 的 fig2–fig4。

## 编码与索引

CSV 用 `utf-8-sig`（带 BOM）写出，Excel 直接打开不乱码；`pandas.read_csv(..., index_col=0, parse_dates=True)` 可正常读取。索引是交易日，不带时区。

## 不要提交这些文件

即使本地回测结果需要留档，也不要 `git add -f` 行情 CSV。要分享结果，提交台账的**汇总表**或 README 里的数字即可；原始行情让使用者自己跑 `script.py` 获取。
