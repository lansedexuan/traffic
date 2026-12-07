# configs/ — 配置分层

> 目标：所有实验参数单一来源；不再靠散落的环境变量。

| 目录 | 内容 | 例子 |
|---|---|---|
| `env/` | 场景/路网/需求/SUMO 参数 | `grid_1x1.yaml`, `grid_1x6.yaml`, `dublin.yaml` |
| `model/` | 预测器/策略结构超参 | `predictor_ga_acp.yaml`, `policy_two_branch.yaml` |
| `experiments/` | 一次实验的完整配置（引用 env/model） | `E03.yaml`, `_TEMPLATE.yaml` |

## 命名

- 实验：`E<两位编号>_<方法>_<场景>.yaml`，与 `docs/04_EXPERIMENTS.md` 的矩阵一致。
- 一个实验文件包含多个 seeds；不要为每个 seed 建文件。
- 只改被研究的变量；基线字段保持不变。

## P0 兼容

当前 `scripts/run_experiment.py` 读取 `scenario`、`num_steps`、`seeds`、`env_vars`，映射到 `flow/examples/train_ppo1.py`。
P2 迁移后由 `src/cotvts/experiments/runner.py` 原生读取全部字段。

## 规则

- 不写绝对路径（用项目相对路径）。
- 不在配置里放密钥。
- 配置变更要提交 git；run 时 runner 会快照到 `artifacts/runs/<run_id>/config.yaml`。
