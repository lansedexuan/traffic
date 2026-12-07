---
description: 启动一个实验 run，自动快照 git/config/seed 并登记
argument-hint: <config 路径> [seed]
---

输入：$ARGUMENTS

步骤：

1. 读配置，确认 `scenario`、`seeds`、`num_steps`、`env_vars`、checkpoint 存在。
2. `git status --short`：
   - 若 dirty，提示“该 run 将标记 dirty 并保存 diff”，询问是否继续。
3. 先 dry-run：
   ```bash
   python scripts/run_experiment.py --config <config> --seed <seed> --dry-run
   ```
   检查 run_id、命令、输出目录。
4. 确认后启动（长训练用后台）：
   ```bash
   python scripts/run_experiment.py --config <config> --seed <seed>
   ```
5. 记录：run_id、开始时间、预计时长；提示用户如何监控 `train.log`。
6. 不并行跑两个 1×6（SUMO CPU 会互相拖慢）。

约束：
- 1×6 单次约 100 分钟；启动前必须让用户确认。
- 不中途改代码；要改就停掉、新 run。
- 不在训练脚本里临时 export 环境变量；全部走 config。
