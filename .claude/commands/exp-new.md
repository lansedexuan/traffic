---
description: 从模板创建一个实验配置，并登记为 planned
argument-hint: <exp_id> <一句话假设>
---

输入：$ARGUMENTS（第一个词为 exp_id，其余为假设）

步骤：

1. 读 `configs/experiments/_TEMPLATE.yaml` 和 `docs/04_EXPERIMENTS.md` 的矩阵。
2. 创建 `configs/experiments/<exp_id>.yaml`：
   - 填 `id`、`name`、`hypothesis`、`scenario`、`seeds`、`num_steps`、`env_vars`、`model`、`rl`、`eval`。
   - 只改被研究的变量；其他保持与基线一致。
3. 在 `experiments/registry.yaml` 追加一条 `status: planned`（run_id 可先留空或写计划 ID）。
4. 在 `docs/04_EXPERIMENTS.md` 的矩阵中确认该条件存在；若不存在，建议先加矩阵行。
5. 输出：配置路径、与哪个基线对比、预计耗时、需要的 checkpoint。
6. 询问用户是否现在运行（不要自动启动长训练）。

约束：
- 不在配置里写死绝对路径；用项目相对路径。
- 不创建“只改 seed”的多个配置文件；seeds 是列表。
- 不把未实现的 model/integration 写进配置；先确认代码支持。
