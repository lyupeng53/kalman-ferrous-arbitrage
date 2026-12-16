# contracts/：逐合约行情缓存

`build_main_contracts.py` 会把窗口内每个交割月的合约日线缓存在这里，文件名即合约代码，例如 `CU2201.csv`、`AL2205.csv`。当前本地缓存为 420 个文件、约 6.4 MB。

**这个目录不入库。** 合约级行情同样来自新浪财经，没有再分发许可；`.gitignore` 已排除 `contracts/`。删除整个目录不会丢代码，下次运行脚本会重新抓取（需要联网）。

## 生成

```bash
python build_main_contracts.py --set base_metals --start 2021-12-01
python build_main_contracts.py --set ferrous --start 2021-12-01
```

产物写到仓库根目录：

- `*_main_daily.csv`：后复权主力连续行情，含 `{leg}_close_raw` 与 `{leg}_roll`
- `*_main_rolls.csv`：换月明细（旧合约、新合约、前一日收盘、对数价差）

## 缓存行为

- 默认复用已有缓存；加 `--no-cache` 强制重新抓取。
- 缓存文件小于 100 字节会被视为无效并重抓。
- 合约代码规则：`CU0` → `CU2501`（品种前缀 + YYMM）。
- 抓取带随机退避，接口限流时会自动重试；中断后重跑可续上已有缓存。

## 与换月成本的关系

回测读取 `{leg}_roll` 标记，在换月日按「平旧 + 开新」两个单边计提滑点与手续费。该列只存在于 `*_main_daily.csv`；用原始连续合约跑 `--roll-adjust` 会显式报错，不会静默按 0 处理。
