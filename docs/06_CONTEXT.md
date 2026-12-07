# 上下文持久化协议（Context Persistence）

> 更新：2026-12-07
> 目标：**新开会话 2 分钟内恢复研究状态**，不依赖“上一次对话还记得”。
> 核心：仓库文档是权威；Claude 记忆只放指针；长对话结论必须落盘。

---

## 1. 三层架构

| 层 | 位置 | 存什么 | 不存什么 | 生命周期 |
|---|---|---|---|---|
| **L-A 仓库文档** | `docs/`、`experiments/registry.yaml`、`results/` | 状态、决策、实验、文献、代码架构 | 密钥、大日志、临时草稿 | 永久，随 git |
| **L-B Claude 自动记忆** | `~/.claude/projects/-home-dk-ZYXProjects-cotvts/memory/` | 跨会话指针、用户偏好、环境事实 | 项目细节（docs 已有） | 长期，按需更新 |
| **L-C MCP memory（可选）** | 本地 memory MCP | 语义检索用的论文/概念节点 | 与 docs 重复的内容 | 可选 |

**唯一事实源优先级**：代码/实验结果 > `docs/00_STATE.md` > `docs/08_PROGRESS.md` > 对话记忆。
冲突时：以可复现实验为准，然后更新文档。

> 注意：Claude Code 的 `--continue/--resume` 只解决“同一会话/近期上下文”，长对话会被压缩/截断；**不要把它当长期记忆**。跨天、跨任务一律走 `docs/00_STATE.md` + `/resume`。

---

## 2. 文档分层（L0–L3）

| 层 | 文件 | 长度 | 加载时机 |
|---|---|---|---|
| L0 | `CLAUDE.md` | <150 行 | 每次会话自动 |
| L1 | `docs/00_STATE.md` | <80 行 | 每次会话开始 |
| L2 | `01_THESIS` / `03_ARCHITECTURE` / `04_EXPERIMENTS` / `05_GIT` | 100–300 行 | 按任务 |
| L3 | `08_PROGRESS` / `09_DECISIONS` / `papers/` / `ideas/` / registry | 不限 | 按需检索 |

**上下文预算**：一次会话默认只读 L0+L1+最近 2 条进展（约 300–500 行）；不要一上来把 docs 全读一遍。

---

## 3. 会话开始协议（Resume）

新会话第一句话（用户可复制）：

> 读 `CLAUDE.md`，按 `/resume` 恢复：读 `docs/00_STATE.md` 和 `docs/08_PROGRESS.md` 最后 2 条，用 10 行总结当前阶段、最近实验、下一步 3 件事。先不要改代码。

Claude 执行步骤：

1. 读 `CLAUDE.md`（自动）+ `docs/00_STATE.md`。
2. 读 `docs/08_PROGRESS.md` 最后 2 条。
3. 若任务涉及实验：读 `experiments/registry.yaml` 最后 3 条 + `04_EXPERIMENTS.md` 对应矩阵。
4. 若任务涉及文献：读 `02_LITERATURE.md` 的“待读/已读”+ 相关 `papers/` 笔记。
5. 输出：当前阶段 / 最近 run / 下一步 3 件事 / 需要用户确认的决策。
6. 等待用户确认后再动手（除非用户明确说“直接做”）。

---

## 4. 会话结束协议（Handoff）

Claude 执行步骤（或用户输入 `/handoff`）：

1. 更新 `docs/00_STATE.md`：
   - 阶段、下一步 3 件事、阻塞、最近 run、关键指标。
2. 追加 `docs/08_PROGRESS.md`（只追加，不改旧条目）：
   - 日期、做了什么、证据（run_id/文件/命令）、结论、下一步。
3. 有决策 → `docs/09_DECISIONS.md` 新增 ADR（编号递增）。
4. 有实验 → `experiments/registry.yaml` + `results/<run_id>/summary.json`。
5. 有文献 → `docs/papers/<id>.md` + `02_LITERATURE.md` 状态。
6. 有代码 → 提交（commit 规范见 `05_GIT.md`）。
7. 输出 5 行 handoff 摘要给用户。

**Handoff 模板（<100 行）**：

```markdown
## YYYY-MM-DD HH:MM — <主题>
- 阶段：P0 / P1 / ...
- 分支/commit：
- 做了什么：
- 证据：run_id / 文件:行号 / 命令输出
- 结论：
- 未完成/阻塞：
- 下一步 3 件事：
  1.
  2.
  3.
```

---

## 5. 什么写到哪（决策表）

| 信息 | 写到哪里 |
|---|---|
| 用户偏好/约束（时间、目标、工具权限） | `00_STATE.md` + Claude memory |
| 研究方案/创新点/RQ | `01_THESIS.md` / `10_IDEAS.md` |
| 论文笔记 | `papers/<id>.md` |
| 文献趋势/gap | `02_LITERATURE.md` |
| 代码结构/迁移 | `03_ARCHITECTURE.md` |
| 实验设计/矩阵/指标 | `04_EXPERIMENTS.md` |
| 单个 run 的结果 | `results/<run_id>/summary.json` + registry |
| 为什么做某个决定 | `09_DECISIONS.md`（ADR） |
| 每天/每次会话做了什么 | `08_PROGRESS.md` |
| 当前下一步 | `00_STATE.md` |
| 临时草稿/大段日志 | `artifacts/`（gitignore），不进 docs |

---

## 6. 防止“上下文腐烂”

1. **STATE 只留当前**：完成的旧事项移到 PROGRESS；STATE 永远 <80 行。
2. **PROGRESS 按月归档**：超过 3 个月，移到 `docs/archive/PROGRESS-YYYY-MM.md`，主文件保留最近 30 条。
3. **决策只增不改**：ADR 错了就新增“supersedes”，不删历史。
4. **文献状态可过期**：2025–2026 论文标注检索日期；引用前重新核验。
5. **代码变了就更新架构文档**：迁移一个模块，改一次 `03_ARCHITECTURE.md` 的迁移表。
6. **每周一次 `/weekly-review`**：对齐 STATE/PROGRESS/registry，清理过期 TODO。

---

## 7. Claude 自动记忆（L-B）用法

目录：`~/.claude/projects/-home-dk-ZYXProjects-cotvts/memory/`

建议只放 3–5 条：

| 类型 | 例子 | 说明 |
|---|---|---|
| project | “CoTVTS 硕士论文项目；入口 docs/00_STATE.md；两个创新点 GA-ACP+PFCC” | 指针，不写细节 |
| user | “用户偏好中文、完整方案、先思考后动手” | 交互偏好 |
| feedback | “不要自动提交；不要加 Claude 署名” | 已有 `no-claude-coauthor` |
| reference | “论文 MCP 配置见 docs/07_TOOLCHAIN.md” | 外部资源 |

**规则**：
- 不把 docs 的内容复制进 memory；只写“去哪找”。
- 用户说“记住”时，先判断是项目事实（进 docs）还是交互偏好（进 memory）。
- memory 与 docs 冲突时，以 docs/代码为准，并更新 memory。

---

## 8. 新会话恢复示例（完整）

**用户**：继续昨天的 P0 修复。

**Claude**（执行 `/resume` 后）：

```
当前阶段：P0 第 1 周，修数据标签/ckpt/评估。
最近 run：E0 baseline 1x1 s42（2026-12-08），延误 12.3±0.4。
已完成：test_dataset_window 通过；ckpt strict 加载通过。
阻塞：1x6 baseline 的 FixedTime 输出还没接入。
下一步：
1. 修 feature extractor 选车方向 + 固定车道顺序。
2. 跑 E0 1x6 s42/s43/s44。
3. 写独立评估脚本的最小版。
需要你确认：FixedTime 用 SUMO actuated 还是固定 60s 周期？
```

---

## 9. 与 MCP memory 的边界

- 如果启用 memory MCP：只存“论文/概念/实验”的语义索引，不存密钥、不存大段日志。
- 与 docs 重复时，以 docs 为准；MCP 只做检索加速。
- 不在 MCP memory 里写“当前状态”——状态永远在 `00_STATE.md`。

---

## 10. 自动化（可选）

- `.claude/commands/resume.md`、`handoff.md`：本项目已提供。
- `scripts/session_snapshot.py`（可选）：打印 git 状态、最近 run、STATE 摘要；Claude 可用 Bash 直接跑。
- 不建议做“自动改文档”的 hook：研究结论需要人/模型判断，自动写入容易污染。

---

## 11. 上下文压缩协议（Context Compaction）

> 适用：上下文占用 ≥60%，或一次会话即将结束但工作未收尾。
> 原则：**先落盘，再压缩；压缩只保留“指针 + 结论 + 下一步”，细节留在 docs。**

### 11.1 三步落盘（压缩前必须做）

1. **更新 `docs/00_STATE.md`**：当前阶段、最近 run + 关键数字、下一步 3 件事、阻塞。
2. **追加 `docs/08_PROGRESS.md`**：一条“上下文检查点”，只写：
   - 今天完成了什么（带 run_id / 文件路径 / 证据）；
   - 哪些结论已确认、哪些被推翻；
   - 下一步 3 件事；
   - 不要粘长日志/代码。
3. **更新 memory**：`~/.claude/projects/-home-dk-ZYXProjects-cotvts/memory/cotvts-thesis-project.md`
   - 只写“当前阶段 + 指针”，不写细节。

### 11.2 `/compact` 指令模板

在 Claude Code 中执行：

```
/compact 保留以下语义，其余压缩为指针：
1) 用户目标：仅硕士毕业论文，1-2 月初稿 + 1 个月完善（12 周）；
2) 论文主线：GA-ACP（图+动作条件+分位数）+ PFCC（lookahead+PBRS+CVaR）；
3) P0 已修：数据窗口、ckpt strict、特征、独立评估、seed、FixedTime；未修：数据集重采集、duplicate env 注册、Dublin、MaxPressure；
4) 当前实验：E00 CoTV 1x1 seed42 已完成，eval 20ep：ATT 48.78±0.42 / delay 5.48±0.29 / TTC/km 0.753±0.156；下一步 seeds 43/44、1x6 3 seeds、重采数据集、GA-ACP；
5) 关键文件：docs/00_STATE.md、docs/08_PROGRESS.md、docs/01_THESIS.md、docs/04_EXPERIMENTS.md、experiments/registry.yaml；
6) 丢弃：长日志、重复代码、失败的中间尝试细节（需要时按路径回查）。
```

### 11.3 保留 / 丢弃清单

| 必须保留 | 可以丢弃 |
|---|---|
| 用户约束（时间、目标、工具权限） | 完整代码块 |
| 两个大创新点 + 通过标准 | 反复试错的命令输出 |
| P0 已修/未修清单 | 长日志、完整 progress.csv |
| 当前 run_id + 关键指标 | 中间版本的讨论 |
| 下一步 3 件事 + 阻塞 | 已写入 docs 的文献细节 |
| 文件路径（docs/registry/results） | 临时 `/tmp` 路径 |

### 11.4 压缩后验证

1. 新会话先跑 `/resume`，用 10 行复述当前状态；
2. 如果复述缺了“两个创新点/P0/当前 run/下一步”，说明压缩过度，重新从 `docs/00_STATE.md` 补；
3. 不要在压缩后立刻读大文件；先按 `docs/README.md` 的阅读地图定位。

### 11.5 降低上下文增速的日常习惯

- 读代码用 `grep -n` + `Read offset/limit`，不整文件读；
- 大范围调研/搜索交给 subagent，只把结论带回来；
- 日志只看 `tail` 的关键行，不 `cat` 全量；
- 每个结论落 docs 后，对话里只保留指针；
- 每周归档一次 `08_PROGRESS.md`，主文件保留最近 30 条。
