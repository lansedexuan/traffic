---
description: 会话结束落盘：更新 STATE、追加 PROGRESS、登记实验、记录决策
argument-hint: (可选) 本次会话主题
---

执行会话结束协议（先只改文档，不自动 commit）：

1. 更新 `docs/00_STATE.md`：
   - 阶段、下一步 3 件事、阻塞、最近 run（run_id + 指标）。
   - 保持 <80 行；旧内容移到 PROGRESS。
2. 追加 `docs/08_PROGRESS.md` 一条：
   - 日期时间、主题（$ARGUMENTS 或自动概括）、做了什么、证据（run_id/文件:行号/命令）、结论、下一步。
   - 只追加，不改旧条目。
3. 如果有新决策：在 `docs/09_DECISIONS.md` 追加 ADR（编号递增），写背景/决策/后果。
4. 如果有实验：
   - 确保 `experiments/registry.yaml` 有对应条目；
   - 确保 `results/<run_id>/summary.json` 存在；
   - 若缺失，列出缺什么，不要伪造指标。
5. 如果读了论文：确保 `docs/papers/<id>.md` 存在，并更新 `docs/02_LITERATURE.md` 状态。
6. 输出 5 行 handoff 摘要 + `git status --short` 的变更文件列表。
7. 询问用户：“是否提交这些文档变更？”——**不要自动 commit**。

约束：
- 不写没有证据的指标。
- 不删除旧进展。
- 不把大段日志粘进 docs；日志留在 artifacts/。
