# docs/ — 项目知识库索引

> 更新：2026-12-07
> 这是本项目的“长期记忆”。新会话先读 `../CLAUDE.md`，再按任务进入对应文档。

## 阅读地图（按任务）

| 你要做什么 | 先读 | 再读 |
|---|---|---|
| 恢复上下文 / 新会话 | `00_STATE.md` | `08_PROGRESS.md` 最后 2 条 |
| 想论文主线、创新点 | `01_THESIS.md` | `10_IDEAS.md`、`02_LITERATURE.md` |
| 读论文 / 找 gap | `02_LITERATURE.md` | `papers/` 单篇笔记 |
| 改代码 / 迁移架构 | `03_ARCHITECTURE.md` | `09_DECISIONS.md` |
| 设计/跑实验 | `04_EXPERIMENTS.md` | `05_GIT.md` |
| 管理 git / 回溯结果 | `05_GIT.md` | `04_EXPERIMENTS.md` |
| 上下文持久化机制 | `06_CONTEXT.md` | `00_STATE.md` |
| 装 MCP / 用命令 | `07_TOOLCHAIN.md` | `.claude/commands/` |
| 端到端科研流程 | `11_WORKFLOW.md` | `04_EXPERIMENTS.md` |
| 查历史决策 | `09_DECISIONS.md` | `08_PROGRESS.md` |

## 文件职责（单一事实源）

| 文件 | 职责 | 更新方式 |
|---|---|---|
| `00_STATE.md` | **当前真相**：阶段、下一步、阻塞、最近 run | 每次会话结束覆盖 |
| `01_THESIS.md` | 论文主方案：RQ、创新点、章节、排期、go/no-go | 阶段变化时更新 |
| `02_LITERATURE.md` | 文献地图、必读清单、核验状态、综述提纲 | 读论文时更新 |
| `03_ARCHITECTURE.md` | 目标代码树、模块契约、迁移表 | 架构变化时更新 |
| `04_EXPERIMENTS.md` | 实验矩阵、协议、指标、统计、runbook | 实验设计变化时更新 |
| `05_GIT.md` | 分支/提交/tag/产物/数据版本规范 | 少改，改则写 ADR |
| `06_CONTEXT.md` | 三层持久化协议、handoff 模板 | 少改 |
| `07_TOOLCHAIN.md` | MCP、slash commands、插件、成本 | 工具变化时更新 |
| `08_PROGRESS.md` | 按时间追加的进展日志 | 只追加，不改旧条目 |
| `09_DECISIONS.md` | ADR 决策记录（为什么这样做） | 每次关键决策追加 |
| `10_IDEAS.md` | 创新点候选池与评分 | 有新想法就加 |
| `11_WORKFLOW.md` | 端到端科研 SOP（读→创→复现→跑→析） | 流程变化时更新 |
| `papers/` | 单篇论文精读笔记 | 每篇一个文件 |
| `ideas/` | 单个创新点的详细论证 | 每个候选一个文件 |

## 三层持久化（详见 06_CONTEXT.md）

1. **仓库文档（本目录）**：权威、可 diff、随 git 版本化。研究状态、决策、实验、文献都在这里。
2. **Claude 自动记忆**（`~/.claude/projects/-home-dk-ZYXProjects-cotvts/memory/`）：只放跨会话指针与用户偏好，不放细节。
3. **MCP memory（可选）**：语义检索用；与仓库文档重复时不写。

## 新会话最小恢复包（复制给 Claude）

> 读 `CLAUDE.md`，按 `/resume` 协议恢复：读 `docs/00_STATE.md` 和 `docs/08_PROGRESS.md` 最后 2 条，然后用 10 行总结当前阶段、最近实验、下一步 3 件事。先不要改代码。

## 文档维护规则

- 每篇头部写 `更新: YYYY-MM-DD`。
- 结论必须带证据：`run_id`、代码路径:行号、论文链接。
- 不确定的内容明确标注 `待核实`。
- 旧进展不删，归档到 `08_PROGRESS.md` 的“历史”小节；`00_STATE.md` 只保留当前。
