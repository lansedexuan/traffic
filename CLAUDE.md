# CoTVTS — 硕士毕业论文项目工作手册（Claude 必读）

> 本文件是每次会话自动加载的 L0 上下文。详细内容按指针进入 docs/，不要在这里堆细节。
> 最后更新：2026-12-07

## 0. 项目一句话

在 CoTV（IEEE T-ITS 2023：信号灯 + CAV 多智能体 PPO）上，研究**交通流预测如何真正服务于协同控制**。
论文定位：**仅硕士毕业论文**；两个大创新点 + 若干小创新点 + 完整实验工作量。
默认排期：**8 周冲刺版**（用户确认可用 1–2 个月）；若实际有 4 个月，按 docs/01_THESIS.md 的扩展版执行。

## 1. 两个大创新点（当前主张，详见 docs/01_THESIS.md）

1. **GA-ACP**：图增强的动作条件时空预测器
   Graph attention（路口/车道拓扑） + iTransformer 反转注意力 + 动作条件（信号相位/CAV 动作） + 多 horizon 分位数输出。
2. **PFCC**：预测驱动的前瞻协同控制
   Frozen predictor + top-k 候选动作 lookahead + potential-based reward shaping + 不确定性风险惩罚。

小创新：two-branch 策略、PBRS 策略不变性、CVaR/分位数风险接口、反事实数据采集协议、混合渗透率鲁棒性、可复现评估协议。
创新点候选与评分见 docs/10_IDEAS.md；端到端流程见 docs/11_WORKFLOW.md。

## 2. 会话开始协议（每次必须）

1. 读 `docs/00_STATE.md`（当前阶段/下一步/阻塞）。
2. 读 `docs/08_PROGRESS.md` 最后 2 条。
3. 按任务读对应文档：文献→`docs/02_LITERATURE.md`；代码→`docs/03_ARCHITECTURE.md`；实验→`docs/04_EXPERIMENTS.md`；git→`docs/05_GIT.md`。
4. 不要重新推导已记录的结论；若代码/实验与文档冲突，以证据为准并更新文档。
5. 用户说“继续/恢复/新会话”时，按 `/resume` 的步骤执行。

## 3. 会话结束协议（每次必须）

1. 更新 `docs/00_STATE.md`：阶段、下一步 3 件事、阻塞、最近 run。
2. 追加 `docs/08_PROGRESS.md`：日期、做了什么、证据、结论。
3. 有决策 → `docs/09_DECISIONS.md` 写 ADR。
4. 有实验 → `experiments/registry.yaml` + `results/<run_id>/summary.json`。
5. 文档与代码一起提交（commit 规范见 `docs/05_GIT.md`）。
可直接执行 `/handoff` 自动完成。

## 4. 环境与硬约束

- conda env `cotvts`：Python 3.9，Ray 2.9，torch 2.8，SUMO 1.10。
- GPU：RTX 5070 Ti 16GB；磁盘剩余约 131GB；`~/ray_results` 已占约 20GB。
- 训练主脚本：`flow/examples/train_ppo1.py`；环境配置：`flow/examples/exp_configs/rl/multiagent/`。
- `flow/` 是 vendored 框架：**只做最小兼容修补**；新研究代码放 `src/cotvts/`（迁移表见 docs/03_ARCHITECTURE.md）。
- **只在 `/home/dk/ZYXProjects/cotvts` 工作**；`CoTV/`、`CoTVTS/`、`cotvts（复件）` 等目录只读参考，避免改错目录。
- 大文件（`output/`、`checkpoints/`、`artifacts/`、`data/`、`ray_results`）不进 git；只提交 manifest/summary。
- 单卡 16GB：predictor 训练便宜；RL 训练是 CPU/SUMO 瓶颈（15 workers，1×6 一次 150 iter 约 100 分钟）。

## 5. 科研硬规则（违反则结果不可信）

- 预测数据集标签必须是 `X = t-L+1..t`，`Y = t+1..t+H`；先跑 `tests/test_dataset_window.py`。
- 加载 predictor 必须 `strict=True`，并做“加载后权重与 ckpt 相等”测试。
- 评估必须独立：`explore=False`，固定 seeds，≥10 episodes；主实验 ≥3 seeds。
- 报告 `mean±std` + 统计检验；禁止只报单次最好结果。
- 预测指标必须含 persistence baseline 与 skill score；禁止用 batch mean 算 RMSE/MAPE。
- 不删除 baseline 输出；不按 mtime 取“最后 N 个文件”当评估。
- 每个实验必须记录 git SHA、config、seed；dirty run 要保存 diff。
- 论文引用必须核实；未核实文献在 docs 中标注“待核实”，不得写进论文。

## 6. 目录地图（详见 docs/03_ARCHITECTURE.md）

```
docs/            知识库与状态（本项目的“长期记忆”）
configs/         实验/环境/模型配置（YAML）
src/cotvts/      新研究代码（目标位置）
scripts/         CLI：训练、评估、运行器、分析
flow/            vendored Flow/CoTV 框架（冻结，最小修补）
evaluation/      旧评估脚本（逐步迁移）
data/            数据集与 manifest（大文件 gitignore）
artifacts/       runs/checkpoints/ray 结果（gitignore）
results/         可提交的小结果与 leaderboard
experiments/     实验登记 registry.yaml
.claude/commands 本项目 slash commands
.mcp.json        论文检索 MCP 配置
```

## 7. 常用命令

```bash
conda activate cotvts
python -m pytest tests/ -q                         # 单元测试（P0 建立后）
python scripts/run_experiment.py --config configs/experiments/E00.yaml --seed 42 --dry-run
python flow/examples/train_ppo1.py CoTV_grid_16 --num_steps 150
python evaluation/getResults.py --scen CoTV_1x6grid --avg_num 50 --output_dir output
```

## 8. 文档写作规则

- 中文为主，论文术语/指标保留英文。
- 每个文档头部写 `更新: YYYY-MM-DD`；结论必须可追溯到 `run_id` / 论文 / 代码位置。
- 单文档尽量 < 300 行；超长就拆分并在 docs/README.md 建索引。
- 任何“用户确认过的关键结论”必须落到 docs/00_STATE.md 或 docs/09_DECISIONS.md，不能只留在对话里。
