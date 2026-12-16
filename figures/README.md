# figures/：绩效图表

四张图由 `generate_report_charts.py` 生成，读的是 `run_backtest.py` 默认口径（近五年、300 万本金）产出的逐日台账：

| 文件 | 内容 | 数据来源 |
| --- | --- | --- |
| `fig1_normalized_prices.png` | 三品种归一化价格 | 行情 CSV |
| `fig2_kalman_betas.png` | 卡尔曼滤波估计的时变对冲比例 | 逐日台账 |
| `fig3_zscore_signals.png` | 残差 z 与开平仓阈值 | 逐日台账 |
| `fig4_equity_drawdown.png` | 策略权益、买入持有基准与回撤 | 逐日台账 |

```bash
python run_backtest.py              # 先产出 daily_risk_ledger.csv
python generate_report_charts.py    # 再出图
```

换品种：

```bash
python run_backtest.py --set ferrous --data rb_hc_i_daily.csv
python generate_report_charts.py --set ferrous --data rb_hc_i_daily.csv
```

## 注意事项

- 图片是**某一数据快照**的产物。重新联网取数后窗口滑动，图形与仓库里的 PNG 会有差异；需要逐像素复现时固定 CSV。
- 字体按中文文档排版设置（SimSun / Microsoft YaHei / SimHei + Times New Roman）。Linux 或缺少字体的机器会回退并打印警告，图形仍可生成，但排版会变。
- 缩放倍数 `dpi` 与画布尺寸在脚本顶部统一设置，修改后四张图会一起变化。
- 图片本身可以入库（`.gitignore` 只排除 `*.csv` / `*.xlsx` / `*.docx`），但含个人信息的工作文档不要入库。
