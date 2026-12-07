---
description: 分析一个或多个 run：指标、统计、图、结论，并更新 registry
argument-hint: <run_id> [run_id ...]
---

输入：$ARGUMENTS

步骤：

1. 读 `artifacts/runs/<run_id>/summary.json`、`eval/`、`ray/progress.csv`。
2. 校验评估协议：`explore=False`、固定 eval seeds、episodes 数、是否用了训练 rollout。
3. 计算/汇总：
   - 控制：ATT、延误、油耗、CO2、TTC<3s per veh-km、吞吐、完成率、排队。
   - 学习：最后 20% 迭代均值/方差、达到基线 90% 所需 steps。
   - 预测（若有）：每 horizon/变量 MAE/RMSE/sMAPE、skill vs persistence、CRPS/覆盖率。
4. 统计：
   - 跨 seeds mean±std、95% bootstrap CI；
   - 与基线 Welch/paired test；多条件 Holm；Cohen's d。
5. 产出：
   - `results/<run_id>/summary.json`（补全 metrics/conclusion）
   - 图：学习曲线、柱状图（带误差棒）、预测散点/覆盖率
   - 一段“支持/不支持假设”的结论（≤10 行）
6. 更新 `experiments/registry.yaml` 的 metrics/conclusion/status。
7. 建议下一步：补 seed、换场景、还是停止。

约束：
- 不伪造缺失指标；缺就写 `null` 并说明。
- 不只报均值；必须报方差/CI。
- 负结果照实写，不删 run。
- 不把图直接塞进 docs；图放 `results/<run_id>/figures/`，docs 只引用路径。
