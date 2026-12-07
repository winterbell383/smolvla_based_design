# Orchestration：Gemini 指挥 / Claude Code 执行

## 角色与边界

- **主控（Antigravity + Gemini）**：规划、写任务卡、发起会话、验收报告；**验收通过后才 commit**。
- **执行者（Claude Code）**：只做任务卡里的事，写结构化报告；**不 commit、不 push、不 reset**。
- 两边不要同时改同一文件。执行期间代码目录归执行者独占。

## 目录

```
orchestration/
  README.md              # 本文件（给主控的操作手册）
  worker-settings.json   # 执行者权限配置（--settings 传入）
  tasks/                 # 任务卡（主控写）
  templates/task.md      # 任务卡模板
  reports/               # 执行者报告（主控验收后提交）
  run_sync.bat           # 短任务：同步执行
  run_bg.bat             # 长任务：后台执行
  gpu.lock               # 仅当需要显式串行时使用（默认不用）
```

## 启动命令

全部在 `D:\smolvla_work` 下执行（bat 已内置 `cd /d` 和环境变量）。

**短任务（< 10 分钟）**

```bat
orchestration\run_sync.bat 001
```

- 阻塞到结束；CLI 信封写到 `reports/001.cli.json`
- 任务报告由执行者写到 `reports/001.json`
- `--permission-prompts none`：未放行命令直接拒绝，不会挂起等确认

**长任务（采集 / 训练 / 批量评测）**

```bat
orchestration\run_bg.bat 002
```

- 立即返回 session id
- 查看：`claude agents --json --all`
- 输出：`claude logs <id>`
- 中止：`claude stop <id>`
- 结束后**不会**自动通知 Antigravity，需要人工轮询/转告

## 任务卡规范

模板见 `templates/task.md`，按 `tasks/NNN.md` 命名。必须写清：

1. 目标
2. 允许改动的文件
3. 禁止事项
4. 验收命令（可执行、可判定）
5. 报告文件路径

执行者**不得修改** `tasks/`、`worker-settings.json`、`run_*.bat`。

## 报告契约

执行者必须写 `reports/NNN.json`：

```json
{
  "task_id": "001",
  "status": "done | blocked | failed",
  "started_at": "2026-12-07T14:00:00+08:00",
  "finished_at": "2026-12-07T14:05:00+08:00",
  "summary": "...",
  "files_changed": ["path/to/file"],
  "commands_run": [{"cmd": "...", "exit_code": 0}],
  "verification": [{"check": "...", "result": "pass | fail", "evidence": "命令输出原文尾部"}],
  "log_paths": ["logs/...log"],
  "raw_metrics": ["EVAL_RESULT ..."],
  "blockers": [],
  "next_steps": []
}
```

## 验收清单（主控执行）

1. `git status --porcelain`：只应出现报告文件和任务卡允许的改动；新增文件也在这里看
2. 读 `reports/NNN.json`，核对每条 `commands_run[].exit_code`
3. 抽查 `log_paths` / `raw_metrics` 的原始内容，不接受只写 `pass`
4. 看代码改动：`git diff --stat` + `git status --porcelain`（后者才能看到新文件）
5. 通过 → 主控 `git add` + `git commit` + `git push`
6. 不通过 → 按下面回滚，然后写修复卡

## 回滚

```bash
git clean -nd      # 先预览会删除哪些未跟踪文件
git clean -fd      # 再删
git checkout -- .  # 还原已跟踪文件
```

## GPU 纪律

同一时刻只跑一个 GPU 任务。发长任务卡前先用 `claude agents --json --all`
确认没有其他后台会话在训练/评测。默认不使用静态锁文件（会死锁）；确需锁时，
锁内容写 `pid + timestamp`，并校验进程是否存活。

## 已知坑

- `claude --bg` 与 `-p` 互斥，不要混用
- `--bg` 必须在项目根目录启动，否则执行者在错误目录干活
- **`--bg` 要求工作区已信任**（`~/.claude.json` 中 `hasTrustDialogAccepted: true`）；
  `-p` 不需要信任
- **执行者在 Windows 上用的是 PowerShell 工具**：白名单必须同时写 `Bash(...)` 和
  `PowerShell(...)`；带路径的命令用冒号式规则（如
  `PowerShell(.venv/Scripts/python.exe:*)`）
- `HF_HOME` / `HF_HUB_OFFLINE` 已在 bat 中设置；手动启动时也要带
- `.bat` 必须 CRLF（`.gitattributes` 已固定）
- `worker-settings.json` 是护栏不是沙箱；最终回滚手段是 git
