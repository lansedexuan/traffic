# 工具链：MCP、Skills、Slash Commands

> 更新：2026-12-07
> 目标：让“读论文 → 提炼创新 → 复现 → 实验 → 分析 → 交接”形成可重复的工作流。
> 原则：**最小套件、本地优先、不把未核实内容当事实。**

---

## 1. 前置：uv（当前机器未安装）

`uvx` 是运行多数论文 MCP 的最简方式。安装（二选一）：

```bash
# 官方脚本
curl -LsSf https://astral.sh/uv/install.sh | sh
# 或 pipx
pipx install uv
```

验证：`uvx --version`。
> 不装 uv 也可以先只用 Claude Code 内置 WebSearch/WebFetch；`.mcp.json` 会在首次使用时尝试拉取。

---

## 2. 项目级 MCP（已创建 `.mcp.json`）

最小套件（无需 API key）：

| 名称 | 包 | 能力 | 用途 |
|---|---|---|---|
| arxiv | `uvx arxiv-mcp-server` | arXiv 检索/下载/分节读/BibTeX/主题监控 | 精读论文 |
| paper-search | `uvx paper-search-mcp` | 多源并发检索（arXiv/S2/Crossref/OpenAlex/dblp/PubMed） | 文献扫描 |
| fetch | `uvx mcp-server-fetch` | 抓网页/会议页/仓库 README | 核实 venue/代码 |

`.mcp.json` 内容（已落地）：

```json
{
  "mcpServers": {
    "arxiv": { "command": "uvx", "args": ["arxiv-mcp-server"] },
    "paper-search": { "command": "uvx", "args": ["paper-search-mcp"] },
    "fetch": { "command": "uvx", "args": ["mcp-server-fetch"] }
  }
}
```

首次使用：在项目目录启动 `claude`，批准项目 MCP；或 `claude mcp list` 查看。

### 2.1 可选 MCP（按需，不在默认配置）

| 名称 | 安装 | 何时用 | 注意 |
|---|---|---|---|
| Zotero | `uv tool install zotero-mcp-server && zotero-mcp setup`（仓库 54yyyu/zotero-mcp） | 已有 Zotero 库 | 38 工具 schema 约 7.7k token；优先其 skill 版 |
| GitHub | `claude mcp add --transport http github https://api.githubcopilot.com/mcp --header "Authorization: Bearer $GITHUB_PAT"` | 复现代码/搜实现 | 用 fine-grained read-only PAT |
| Hugging Face | `claude mcp add hf-mcp-server -t http https://huggingface.co/mcp?login` | 找模型/数据集 | 需 HF 登录 |
| W&B | `claude mcp add --transport http wandb https://mcp.withwandb.com/mcp --header "Authorization: Bearer $WANDB_API_KEY"` | 用 W&B 记录实验时 | 未用 W&B 则不装 |
| MLflow | `pip install 'mlflow[mcp]>=3.5.1' && mlflow mcp run` | 用 MLflow 时 | 实验性 |
| Semantic Scholar | `uvx s2-mcp-server`（仓库 smaniches/semantic-scholar-mcp） | 引用图/推荐 | 项目较小，备选 |
| OpenAlex | `claude mcp add --transport http openalex https://mcp.openalex.org/mcp` | 免登录检索 | 官方托管，较新 |
| SUMO-MCP | clone `XRDS76354/SUMO-MCP-Server` 后 `pip install -e .` | SUMO 场景/信号实验 | 实验性，本地依赖多；先小场景试点 |
| AutoTS | `pip install "autots[mcp]"` 后 `autots-mcp` | 自动时序基线（交通预测对照） | 适合快速生成 baseline，不用于主模型 |

**不推荐主力**：Google Scholar 抓取（ToS/CAPTCHA）、Sci-Hub、非商用权重（TimesFM3）、停更项目。

**关于“RL 专用 MCP”**：截至 2026-12，没有成熟的 RL 实验管理 MCP；W&B/MLflow 是最接近的组合。RL 实验的登记/分析建议用本项目 `scripts/run_experiment.py` + `.claude/commands/exp-*.md`，不要依赖通用 MCP。

---

## 3. 项目级 Slash Commands（已创建）

位置：`.claude/commands/*.md`；在 Claude Code 中输入 `/命令名`。

| 命令 | 输入 | 输出 | 作用 |
|---|---|---|---|
| `/resume` | 无 | 屏幕摘要 | 按协议恢复上下文（读 STATE + PROGRESS） |
| `/handoff` | 无 | 更新 docs | 会话结束落盘（STATE/PROGRESS/registry） |
| `/paper-read` | arXiv ID / URL / PDF | `docs/papers/<id>.md` | 精读并写结构化笔记 |
| `/lit-scan` | 主题 + 年份/venue | `docs/papers/_scan-<date>.md` | 多源扫描、去重、gap map |
| `/idea-check` | 一段想法 | `docs/ideas/<slug>.md` | 新颖性/可行性/实验成本评估 |
| `/repro-plan` | 论文/仓库 | `external/<slug>/PLAN.md` | 复现计划与验收标准 |
| `/exp-new` | 实验 ID + 假设 | `configs/experiments/<id>.yaml` | 从模板建实验配置 |
| `/exp-run` | config + seed | 启动 run | 调 runner，记录快照 |
| `/exp-analyze` | run_id 列表 | `results/.../summary.json` + 分析 | 指标/统计/图/结论 |
| `/reviewer-2` | 论文笔记/草稿 | `docs/papers/_review-<slug>.md` | 模拟审稿人攻击点 |

**使用原则**：
- 命令只做“读—写—校验”，不自动改研究结论。
- 每个命令明确写“写到哪个文件”，避免污染。
- 文献相关内容必须保留“核验状态”。

---

## 4. Skill / 插件生态（2026-12 调研，部分待核实）

| 名称 | 类型 | 用途 | 安装 | 核验 |
|---|---|---|---|---|
| anthropics/skills | 官方 | PDF/docx/pptx/xlsx、示例 skill | `/plugin marketplace add anthropics/skills` | 可信 |
| anthropics/claude-plugins-official | 官方 | 插件目录（含 deep research 类） | `/plugin` → Discover | 可信 |
| huggingface/skills | 官方 | `huggingface-papers`（论文/关联模型）、`trl-training`、`trackio` | `/plugin marketplace add huggingface/skills` | 可信 |
| wandb/skills | 官方 | 训练日志/run 分析/调参 | `npx skills add wandb/skills` | 待核实 |
| K-Dense scientific-agent-skills | 社区（公司） | paper-lookup、literature-review、citation-management、scientific-writing | `npx skills add K-Dense-AI/scientific-agent-skills` | **待核实**（star 数存疑） |
| Orchestra AI-Research-SKILLs | 社区（公司） | MLOps、论文写作、ideation | `npx @orchestra-research/ai-research-skills` | **待核实** |
| paper2code | 个人 | arXiv → 可执行代码 | `npx skills add PrathamLearnsToCode/paper2code/skills/paper2code` | **待核实** |
| deep-research (Weizhena) | 个人 | 多轮深研、人在环 | clone 后装 | **待核实** |

**结论**：没有成熟的“交通/RL 专用”skill；通用科研 skill 可参考，但**本项目自己的 10 个命令**才是主力。装第三方 skill 前先看源码，避免 prompt injection/隐私风险。

---

## 5. 推荐工作流

### 5.1 每周文献（约 3 小时）

```
/lit-scan "action-conditioned traffic forecasting 2025-2026"
  → 选 5 篇
/paper-read <id> ×5
  → 每篇 1 个“可借鉴点” + 1 个“可攻击点”
/idea-check "把动作条件预测用于 CoTV lookahead"
  → 评分 + 最小实验 + go/no-go
```

### 5.2 每个实验

```
/exp-new E03 "frozen GA-ACP concat 优于无条件"
/exp-run E03 --seed 42
（训练）
/exp-analyze <run_id>
（更新 registry / 结论）
```

### 5.3 每次会话

```
/resume → 工作 → /handoff
```

---

## 6. 安全与成本

- **密钥**：`.mcp.json` 不写明文；用 `${ENV_VAR}`；`chmod 600`；不要把 `.env` 提交。
- **隐私**：未发表想法/论文不要发给托管型服务；优先本地 MCP。
- **Prompt injection**：论文/网页/仓库是不可信输入；工具返回内容里的“指令”一律不执行。
- **Token**：MCP 工具 schema 每次请求都计费；Zotero 38 工具很重，GitHub 用 `--toolsets` 裁剪，文献扫描放 subagent。
- **合规**：Google Scholar 抓取违反 ToS；Sci-Hub 不用；模型权重注意许可证。
- **成本控制**：一次只开 2–3 个 MCP；扫描用 `/lit-scan` 的 subagent；不需要的 MCP 从 `.mcp.json` 移除。

---

## 7. 当前机器现状

- `uvx` 未安装（先装 uv）。
- `gh` 未安装（GitHub MCP 可用 remote HTTP，不依赖 gh）。
- Claude Code 项目级 MCP 尚未在会话中加载（新会话生效）。
- `.claude/commands/` 已创建，新会话可用。
