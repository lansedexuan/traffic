# 端到端科研工作流（Workflow SOP）

> 更新：2026-12-07
> 目标：把“读论文 → 提炼创新 → 复现 → 改进 → 训练 → 分析 → 迭代 → 写作”固化成可重复的循环。
> 每个环节都有：输入、动作、产物、质量门。

---

## 0. 总览

```
                 ┌──────────────────────────────────────────────┐
                 │  每周一 /resume：读 STATE + PROGRESS + 选 RQ  │
                 └──────────────────────┬───────────────────────┘
                                        ↓
   ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
   │ 文献扫描 │ →  │ 精读笔记 │ →  │ 创新评估 │ →  │ 复现计划 │
   │ /lit-scan│    │/paper-read│   │/idea-check│   │/repro-plan│
   └─────────┘    └─────────┘    └─────────┘    └─────────┘
                                        ↓
   ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
   │ 结果分析 │ ←  │ 训练运行 │ ←  │ 实验配置 │ ←  │ 代码改进 │
   │/exp-analyze│  │ /exp-run │    │ /exp-new │    │ feat branch│
   └─────────┘    └─────────┘    └─────────┘    └─────────┘
        ↓
   ┌─────────┐    ┌─────────┐
   │ 审稿攻击 │ →  │ 会话落盘 │ → 下一轮
   │/reviewer-2│   │ /handoff │
   └─────────┘    └─────────┘
```

---

## 1. 文献 → 创新（每周 1 次，约 3 小时）

| 步骤 | 命令 | 产物 | 质量门 |
|---|---|---|---|
| 扫描 | `/lit-scan <主题>` | `docs/papers/_scan-<date>-<slug>.md` | 每条有链接/核验状态；Top10 |
| 精读 | `/paper-read <id>` ×5 | `docs/papers/<id>.md` | 方法细节 + 3 借鉴 + 1 攻击 |
| 提炼 | `/idea-check "<想法>"` | `docs/ideas/<slug>.md` + `10_IDEAS.md` | 有最小可证伪实验与降级路径 |
| 决策 | 人工/讨论 | `09_DECISIONS.md`（若采纳） | 与最近工作差异 ≥1 句；成本可承受 |

**反模式**：只读 abstract 就写创新；把“别人没做过”当新颖性；没有最小实验。

---

## 2. 复现（按需，时间盒 1–3 天）

| 步骤 | 命令 | 产物 | 质量门 |
|---|---|---|---|
| 计划 | `/repro-plan <url>` | `external/<slug>/PLAN.md` | 环境/数据/命令/验收/时间盒 |
| 隔离 | `git worktree` 或独立 conda env | `external/<slug>/` | 不污染主项目 |
| Smoke | 1 epoch / 1 episode | `external/<slug>/RESULTS.md` | 能跑通即可，不追指标 |
| 判断 | 人工 | `09_DECISIONS.md` | 值得复现 / 只读代码 / 放弃 |

**目的**：不是复现所有论文，而是确认“这个方法在本项目环境下是否可用”。

---

## 3. 改进 → 实验（每个创新点 1–2 周）

| 步骤 | 动作 | 产物 | 质量门 |
|---|---|---|---|
| 设计 | 写 config（只改一个变量） | `configs/experiments/<id>.yaml` | 与基线同协议；假设可证伪 |
| 编码 | `feat/<slug>` 分支，先写测试 | `src/cotvts/...` + `tests/` | 单测通过；旧入口不崩 |
| 预演 | `/exp-run --dry-run` | 屏幕 | run_id/命令/env 正确 |
| 训练 | `/exp-run` | `artifacts/runs/<run_id>/` | git/config/seed 快照齐全 |
| 评估 | `scripts/evaluate.py`（P0 实现） | `eval/` | explore=False + 固定 seeds |
| 分析 | `/exp-analyze <run_id>` | `results/<run_id>/summary.json` + registry | mean±std + 统计 + 结论 |
| 迭代 | 根据结论改一个变量 | 新 run | 不同时改多个变量 |

**反模式**：一次改 5 个超参；用训练 rollout 评估；只跑 1 seed 就下结论；失败 run 不登记。

---

## 4. 写作（从第 1 周并行）

| 周 | 写作任务 | 依赖 |
|---|---|---|
| W1 | 第 1 章绪论框架、第 2 章文献表 | `02_LITERATURE` |
| W2 | 第 3 章方法（GA-ACP） | P1–P3 结果 |
| W3 | 第 3 章实验、第 4 章框架 | E0–E3 |
| W4 | 第 4 章实验 | E4–E5 |
| W5 | 第 5 章主结果 | 1×6 结果 |
| W6 | 第 5 章消融/鲁棒性/讨论 | E8–E10 |
| W7 | 全文整合、摘要、结论 | 全部 |
| W8 | 格式、图表、答辩 PPT | 终稿 |

**规则**：论文里的每个数字必须来自 `results/<run_id>/summary.json`；每个引用必须核验；负结果写“局限”，不藏。

---

## 5. 每周节奏（建议）

| 时间 | 事项 |
|---|---|
| 周一上午 | `/resume`；定本周 1 个 RQ + 1 个实验 |
| 周一下午 | 文献扫描 + 精读 2 篇 |
| 周二–周三 | 编码/实验（1×1 快速迭代） |
| 周四 | 1×6 长跑（过夜）+ 写作 |
| 周五 | `/exp-analyze` + 更新 registry + `/reviewer-2` |
| 周五晚 | `/handoff` + 备份 + 下周计划 |

---

## 6. 质量门（每次迭代问 5 个问题）

1. 这个实验能证伪哪个假设？如果不能，别跑。
2. 结果能追溯到 `run_id`/git SHA/config 吗？
3. 评估是独立的吗（explore=False、固定 seeds、≥10 episodes）？
4. 和 baseline 同协议吗（同算力/同超参/同 seeds）？
5. 如果结果是负的，论文怎么写？——先想好再跑。

---

## 7. 工具与文件的对应关系

| 环节 | 命令 | 主要文件 |
|---|---|---|
| 恢复 | `/resume` | `00_STATE.md`, `08_PROGRESS.md` |
| 文献 | `/lit-scan`, `/paper-read` | `02_LITERATURE.md`, `papers/` |
| 创新 | `/idea-check` | `10_IDEAS.md`, `ideas/` |
| 复现 | `/repro-plan` | `external/<slug>/PLAN.md` |
| 配置 | `/exp-new` | `configs/experiments/` |
| 训练 | `/exp-run` | `scripts/run_experiment.py`, `artifacts/runs/` |
| 分析 | `/exp-analyze` | `results/`, `experiments/registry.yaml` |
| 审稿 | `/reviewer-2` | `docs/papers/_review-*.md` |
| 落盘 | `/handoff` | `00_STATE.md`, `08_PROGRESS.md`, `09_DECISIONS.md` |
