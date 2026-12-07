---
description: 扫描一个主题的最新文献，去重并输出 Top10 + gap map
argument-hint: <主题> [年份范围/venue]
---

输入：$ARGUMENTS

步骤：

1. **检索**
   - 用 arxiv MCP / paper-search MCP（若可用），否则 WebSearch/WebFetch。
   - 至少覆盖：arXiv、Semantic Scholar/OpenAlex、会议页（NeurIPS/ICLR/ICML/KDD/AAAI/IJCAI/WWW）、期刊（T-ITS/TR-C）。
   - 关键词组合：主题 + traffic / spatio-temporal / MARL / signal control / world model / decision-focused / uncertainty。
2. **去重与筛选**
   - 按标题+作者+年份去重；排除无链接/无法核验的条目。
   - 分三档：必读（直接相关）、重要（方法可借鉴）、观察（趋势）。
3. **输出文件**
   - `docs/papers/_scan-YYYYMMDD-<slug>.md`
   - 表格列：标题、venue/年、链接、一句话核心、相关性、代码、核验状态。
   - 末尾写 5 条 gap map：哪些问题已被解决、哪些空白、哪些是灌水。
4. **更新索引**
   - 在 `docs/02_LITERATURE.md` 加一行“扫描记录”，不要重复粘贴整表。
5. **建议**
   - 给出“本周读哪 5 篇”的排序与理由。

约束：
- 不把自动检索结果当已核实；每条标 `待核实` 或 `已核验`。
- 不收录 Google Scholar 抓取/Sci-Hub 内容作为关键证据。
- 控制在 2500 字以内，信息密度优先。
