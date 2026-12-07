# CoTVTS — 交通流预测与信号灯–CAV 协同控制

> 硕士毕业论文项目。基线：**CoTV**（IEEE T-ITS 2023，Flow + SUMO + RLlib）。
> 当前阶段：**P0 管线修复**（详见 `docs/00_STATE.md`）。

## 论文主线

1. **GA-ACP**：图增强的动作条件时空预测器（graph + iTransformer + action conditioning + quantile）。
2. **PFCC**：预测驱动的前瞻协同控制（frozen predictor + top-k lookahead + PBRS + 风险惩罚）。

完整方案：`docs/01_THESIS.md`；实验矩阵：`docs/04_EXPERIMENTS.md`；排期：`docs/01_THESIS.md` 第 8 节。

## 快速开始

```bash
conda activate cotvts
python -m pytest tests/ -q                       # P0 建立后
python scripts/run_experiment.py \
  --config configs/experiments/_TEMPLATE.yaml --seed 42 --dry-run
```

训练（示例）：

```bash
python flow/examples/train_ppo1.py CoTV_grid_16 --num_steps 150
```

评估（旧脚本，P0 将替换）：

```bash
python evaluation/getResults.py --scen CoTV_1x6grid --avg_num 50 --output_dir output
```

## 仓库结构

| 目录 | 作用 |
|---|---|
| `CLAUDE.md` | Claude 工作手册（L0 上下文） |
| `docs/` | 知识库：状态、方案、文献、架构、实验、git、持久化、工具链 |
| `configs/` | 实验/环境/模型配置 |
| `src/cotvts/` | 新研究代码（P1 迁移目标） |
| `scripts/` | CLI：runner、数据、训练、评估、分析 |
| `flow/` | vendored Flow/CoTV 框架（冻结，最小修补） |
| `evaluation/` | 旧评估脚本（逐步迁移） |
| `data/` / `artifacts/` | 数据与运行产物（gitignore） |
| `results/` | 可提交的 run 摘要与 leaderboard |
| `experiments/registry.yaml` | 实验台账 |
| `manifests/` | 数据/checkpoint 版本清单 |
| `scenarios/` | SUMO 路网（Dublin/1km） |

## 重要规则

- 只在 `/home/dk/ZYXProjects/cotvts` 工作；`CoTV/`、`CoTVTS/`、`*（复件）` 等目录只读参考。
- 大文件不进 git；每个实验记录 git SHA + config + seed。
- 评估必须独立（`explore=False`、固定 seeds、≥10 episodes、≥3 seeds 主实验）。
- 文献引用必须核验；2025–2026 候选在 `docs/02_LITERATURE.md` 标注“待核实”。

## 文档入口

- 新会话：`docs/00_STATE.md` → `docs/08_PROGRESS.md`
- 持久化协议：`docs/06_CONTEXT.md`
- 端到端流程：`docs/11_WORKFLOW.md`
- 工具链：`docs/07_TOOLCHAIN.md`
- 决策记录：`docs/09_DECISIONS.md`
