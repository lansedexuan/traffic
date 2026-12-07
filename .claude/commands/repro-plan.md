---
description: 为论文/仓库制定复现计划（环境、数据、命令、验收标准）
argument-hint: <论文 ID 或 GitHub 仓库 URL>
---

输入：$ARGUMENTS

步骤：

1. **获取信息**：读论文的方法/实验节 + 仓库 README/requirements/issues。
2. **判断可行性**：
   - 代码是否完整、license、依赖、数据是否可得、算力需求。
   - 与本项目环境（Python 3.9 / Ray 2.9 / SUMO 1.10 / 16GB GPU）的冲突。
3. **写计划**：`external/<slug>/PLAN.md`（不要先 clone 大仓库；先建目录和计划）。
   包含：
   - 目标：复现哪张表/哪个指标
   - 环境：conda/venv、依赖、版本
   - 数据：下载方式、大小、预处理
   - 命令：逐条可复制
   - 验收：指标阈值、容差、随机种子
   - 风险：缺失代码/数据、API 变更、算力
   - 时间盒：最多几天；到点停止并汇报
4. **最小 smoke test**：只跑 1 个 epoch/1 个 episode，确认能跑通，不追求指标。
5. **汇报**：给出“值得复现 / 只读代码 / 放弃”的建议与理由。

约束：
- 不擅自下载 >1GB 数据或 clone 大仓库；先问用户。
- 不修改 `flow/` 或主项目代码来迁就第三方仓库；隔离在 `external/`。
- 复现结果写入 `external/<slug>/RESULTS.md`，不混入主实验 registry。
