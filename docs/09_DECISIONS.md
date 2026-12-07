# 决策记录（ADR）

> 规则：只增不改；被推翻时新增 ADR 并标注 `supersedes`。
> 格式：日期、状态、背景、决策、后果。

---

## ADR-0001 — flow/ 冻结，研究代码进 src/cotvts/

- 日期：2026-12-07
- 状态：Accepted
- 背景：研究逻辑散落在 `flow/`、`evaluation/`、`examples/`；直接改 vendored 框架导致无法升级、难回滚、难测试。
- 决策：`flow/` 只做最小兼容修补；新预测器、wrapper、策略、评估、runner 全部放 `src/cotvts/`；旧入口保留 shim。
- 后果：需要一次迁移（P1）；短期多一层 import，长期可测试、可复用、可写论文附录。

---

## ADR-0002 — 论文定位“仅硕士毕业论文”，按 8 周冲刺排期

- 日期：2026-12-07
- 状态：Accepted
- 背景：用户确认成果目标为仅硕士论文，可用窗口约 1–2 个月。
- 决策：默认 8 周冲刺版；4 周保底版作为应急；4 个月扩展版仅在未来时间变化时启用（5 seeds、Dublin、混合渗透率、更多 baseline）。
- 后果：砍掉非必需实验；主结果锁定 1×1 + 1×6 + 3 seeds；论文主张必须克制、可证据化。

---

## ADR-0003 — 两个大创新点定为 GA-ACP + PFCC

- 日期：2026-12-07
- 状态：Accepted
- 背景：原方案“CoTV + iTransformer + GNN”是组合创新；2026 年前沿要求“预测与决策耦合/不确定性/世界模型”。
- 决策：
  - 大创新 1：GA-ACP（图增强 + 动作条件 + 多 horizon 分位数预测）。
  - 大创新 2：PFCC（frozen predictor + top-k lookahead + PBRS + 不确定性风险惩罚）。
- 后果：预测侧要有反事实评估；控制侧要有 zero/shuffled/oracle 三控；若 G1/G2 不过，按 fallback 降级（图/动作条件/ lookahead 可分别降级）。

---

## ADR-0004 — 实验用 config+seed+git SHA 标识，不用“每实验一个分支”

- 日期：2026-12-07
- 状态：Accepted
- 背景：分支爆炸会导致合并地狱；实验差异主要是配置/种子，不是代码。
- 决策：`main` + `feat/*` + 少量 `exp/*`；每个 run 写 `artifacts/runs/<run_id>/`（config/git/pip/seed/log），registry 记录；里程碑打 tag。
- 后果：需要 runner 与 registry 纪律；dirty run 必须保存 diff；论文数字可回溯到 SHA。

---

## ADR-0005 — 评估协议：独立、固定种子、多种子、统计检验

- 日期：2026-12-07
- 状态：Accepted
- 背景：现有评估用训练 rollout、按 mtime 取文件、batch mean 算 RMSE，结论不可信。
- 决策：
  - 控制：加载 checkpoint，`explore=False`，固定 eval seeds，10–20 episodes；主实验 3 seeds。
  - 预测：per sample/horizon/variable；persistence baseline + skill score；禁用 MAPE。
  - 统计：mean±std、Welch/paired test、bootstrap CI、Holm；报告效应量。
- 后果：评估脚本必须重写；旧 `getResults.py` 只作参考；baseline 输出不删除。

---

## ADR-0006 — 上下文持久化采用“仓库文档为权威 + Claude memory 指针”

- 日期：2026-12-07
- 状态：Accepted
- 背景：项目大、上下文长；新会话需要快速恢复；对话记忆不可靠。
- 决策：三层（docs / Claude memory / 可选 MCP memory）；`CLAUDE.md` 为 L0，`00_STATE.md` 为 L1；`/resume`、`/handoff` 固化协议；关键结论必须落 docs。
- 后果：每次会话有维护成本（约 5 分钟）；换来可恢复、可审计、可写论文。

---

## ADR-0007 — P0 修复优先于任何模型创新

- 日期：2026-12-07
- 状态：Accepted
- 背景：数据标签错位、ckpt 未加载、在线 predictor 各 worker 各训、评估不成立；在这些问题修复前，任何提升/下降都不可信。
- 决策：第 1 周只做 P0：标签窗口、strict 加载、特征提取、独立评估、种子、单一配置源；G0 不过不进模型开发。
- 后果：可能推迟创新点 3–5 天，但避免“在错误管线上跑一个月”。

---

## ADR-0008 — 主实验冻结 predictor；online 仅作消融

- 日期：2026-12-07
- 状态：Accepted
- 背景：每个 worker 各训 predictor 导致非平稳、不可复现；论文无法报告“训练后的 ITS policy”。
- 决策：主实验用离线训练 + 冻结 ckpt（`ITS_TRAIN_PRED=0`）；online adaptation 作为 E-series 消融（若时间允许）。
- 后果：少一个“在线自适应”卖点，但换来可复现与可信对比；在线版本可在讨论/展望中写。

---

## ADR-0009 — 工具链最小套件 + 自定义命令

- 日期：2026-12-07
- 状态：Accepted
- 背景：论文 MCP 成熟但工具 schema 耗 token；交通/RL 专用 MCP 不成熟；用户允许项目级配置。
- 决策：默认 `.mcp.json` 只放 arxiv / paper-search / fetch（无 key）；Zotero/GitHub/W&B/HF 按需；自建 10 个 slash commands 固化流程。
- 后果：需要安装 uv；第三方 skill 先核验源码；不在 MCP 里放密钥。

---

## ADR-0010 — 文献引用必须核验，2026 候选先标“待核实”

- 日期：2026-12-07
- 状态：Accepted
- 背景：自动检索返回的 2025–2026 论文/DOI 可能不准；错误引用会毁掉论文可信度。
- 决策：`02_LITERATURE.md` 的候选表标注“待核实”；引用前 `/paper-read` 核对标题/作者/venue/年份/DOI；关键证据必须能定位到原文。
- 后果：写作前多一道核验工序；但避免答辩被指出“引用不存在”。

---

## ADR-0011 — 总窗口 12 周：8 周初稿 + 4 周完善

- 日期：2026-12-07
- 状态：Accepted（补充 ADR-0002，不推翻）
- 背景：用户确认“1–2 个月写初稿，再 1 个月完善”，开发环境为 PyCharm + conda，仿真全部在 Linux。
- 决策：W1–W8 按冲刺版完成实验与初稿；W9–W12 补 seeds/场景/统计与论文打磨；若初稿提前，W9–W12 用于扩展实验。
- 后果：比纯 8 周从容，但仍不允许无限扩实验；W1 的 P0 修复仍是硬门槛。

---

## ADR-0012 — P0 实现细节：strict ckpt、独立评估、容错 XML、冻结 predictor

- 日期：2026-12-07
- 状态：Accepted
- 背景：P0 执行中发现数据标签、ckpt 静默跳过、预测 NaN、SUMO 输出未闭合、Ray checkpoint 恢复需要 `exp_configs`/env 注册等问题。
- 决策：
  1. 预测器 ckpt 统一保存 `net_state/revin_state/meta`，加载 `strict=True` 且校验 `meta.C`；新增 `apply_predictor_ckpt`。
  2. 主实验固定 `ITS_TRAIN_PRED=0`，wrapper 在冻结时 `net.eval()`；在线训练仅作消融。
  3. 独立评估不启动 RLlib worker：用 `Policy.from_checkpoint` 直接加载 `tl`/`cav` 策略；每个 episode 独立 env + 独立输出目录；`explore=False` + 固定 seed。
  4. SUMO 输出可能缺 closing tag：tripinfo 用“截断到最后一个完整元素 + 补根标签”解析；TTC 用正则解析 `TTCSpan`，不依赖 XML 完整。
  5. wrapper 输入缓冲 `_x_cpu` 必须与 `_x_np` 共享内存，禁止 `pin_memory()` 的一次性拷贝。
  6. seed 统一：driver `SEED`、RLlib `config["seed"]`、SUMO `SUMO_SEED`；`train_ppo1` 同时 seed Python/NumPy/Torch。
- 后果：P0 smoke 全链路通过；旧 `getResults.py` 不再作为主评估；P1 仍需清理 config/train_ppo1 的重复 env 注册与 Dublin adapter。

---

## 模板（新增 ADR 复制此段）

```markdown
## ADR-XXXX — <标题>
- 日期：YYYY-MM-DD
- 状态：Proposed | Accepted | Superseded by ADR-YYYY
- 背景：
- 决策：
- 后果：
```
