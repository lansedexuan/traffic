# results/ — 可提交的小结果

| 路径 | 内容 | 是否提交 |
|---|---|---|
| `results/<run_id>/summary.json` | 单个 run 的结构化摘要（指标/结论/快照） | 是 |
| `results/<run_id>/figures/` | 小图（PNG/SVG） | 是（<5MB） |
| `results/leaderboard.csv` | 跨 run 汇总表 | 是 |
| `results/analysis/` | 分析报告（Markdown） | 是 |

大文件（原始 tripinfo/output/checkpoint）放 `artifacts/` 或 `output/`，不入 git。

## leaderboard 列

`run_id, exp_id, scenario, method, seed, delay_mean, att_mean, ttc_per_km, completion_rate, fuel, co2, status, conclusion`

由 `scripts/analyze.py`（待实现）生成；P0 阶段可手工维护。
