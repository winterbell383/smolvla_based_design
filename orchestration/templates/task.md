# NNN 任务标题

## 目标

<!-- 一句话说明要达成什么，以及为什么 -->

## 背景 / 输入

<!-- 相关文件、已有结论、日志路径 -->

## 允许改动

- `path/to/file`

## 禁止

- 不修改 `SO-ARM100/`
- 不 `git commit` / `git push` / `git reset` / `git clean`
- 不启动超过 10 分钟的 GPU 任务（除非本卡明确允许）
- 不修改 `orchestration/tasks/`、`worker-settings.json`、`run_*.bat`

## 验收命令

逐条实际执行，记录退出码和输出尾部：

1. `command`
2. `command`

## 报告

写 `orchestration/reports/NNN.json`，字段见 `orchestration/README.md`。
