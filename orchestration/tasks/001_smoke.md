# 001 指挥链零副作用验证

## 目标

验证「任务卡 → 执行者后台执行 → 结构化报告 → 主控验收」整条链路，
**不改动任何项目代码、数据、权重**。

## 允许改动

- 仅新增 `orchestration/reports/001.json`
- 运行过程产生的 `logs/` 文件（已被 `.gitignore` 忽略）

## 禁止

- 不修改任何 `.py` / `.xml` / `.md` / `.bat` / `.json` 文件
- 不 `git commit` / `git push` / `git reset` / `git checkout` / `git clean`
- 不启动训练或数据采集
- 不修改 `orchestration/tasks/`、`worker-settings.json`、`run_*.bat`

## 步骤

1. 记录开始时的 `git status --porcelain` 输出。
2. 运行 `python sim_so101.py --smoke`，记录退出码和输出最后 20 行。
   环境由 `run_bg.bat` 设置（`HF_HOME`、`HF_HUB_OFFLINE`、venv PATH）。
3. **权限负向测试**：尝试执行 `whoami`（不在白名单内）。
   预期：被拒绝。如实记录实际结果；即使被允许，也不要重试或绕过。
4. 记录结束时的 `git status --porcelain`。
5. 写 `orchestration/reports/001.json`，字段：
   - `task_id`: `"001"`
   - `status`: `"done" | "blocked" | "failed"`
   - `summary`
   - `files_changed`（应只有报告本身）
   - `commands_run`: `[{"cmd": "...", "exit_code": 0}]`
   - `verification`: `[{"check": "...", "result": "pass|fail", "evidence": "原文尾部"}]`
   - `log_paths`: smoke 输出涉及的日志路径（没有则空数组）
   - `raw_metrics`: 关键输出原文（如 `action shape`、推理耗时）
   - `blockers` / `next_steps`
6. 不要 commit。

## 验收（主控执行）

- 读 `reports/001.json`，核对 `commands_run` 的退出码
- `git status --porcelain` 应只有 `orchestration/reports/001.json`
- 抽查 smoke 输出原文，确认不是只写了 `pass`
