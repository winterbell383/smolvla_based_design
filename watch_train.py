r"""训练进度看板：每 5 秒刷新一次，只读日志，不影响训练。

用法：
    python watch_train.py [--log logs\train_xxx.log] [--total 6000] [--interval 5]

不传 --log 时自动选 logs\ 里最新的 train_*.log。
Ctrl+C 退出。
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAUSE_FILE = ROOT / "logs" / "PAUSE"
ALERT_FILE = ROOT / "logs" / "TRAIN_ALERT.txt"
ALERT_LOG = ROOT / "logs" / "train_alerts.log"
CKPT_DIR = ROOT / "outputs" / "smolvla_so101" / "checkpoints"


def beep() -> None:
    """Windows 控制台提示音；其他平台退回 \a。"""
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONHAND)
    except Exception:
        sys.stdout.write("\a")
        sys.stdout.flush()


def set_title(text: str) -> None:
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleTitleW(text)
    except Exception:
        pass


def write_alert(step: int, stalled_for: float, log: Path) -> None:
    now = datetime.now()
    msg = (f"{now:%Y-%m-%d %H:%M:%S} 训练疑似卡住：step {step} 已 {stalled_for:.0f}s 未推进"
           f"（日志 {log.relative_to(ROOT)}，阈值见看板 --stall-seconds）")
    ALERT_FILE.write_text(msg + "\n", encoding="utf-8")
    with ALERT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def clear_alert() -> None:
    try:
        ALERT_FILE.unlink()
    except FileNotFoundError:
        pass

TQDM_RE = re.compile(r"(\d+)/(\d+) \[([\d:]+)<([\d:]+),\s*([\d.]+)s/(?:step|it)\]")
LOSS_RE = re.compile(r"step:(\S+) smpl:(\S+) ep:(\S+) epch:([\d.]+) loss:([\d.]+)")


def latest_log() -> Path | None:
    logs = sorted((ROOT / "logs").glob("train_*.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def parse_hms(text: str) -> timedelta:
    parts = [int(x) for x in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return timedelta(hours=parts[0], minutes=parts[1], seconds=parts[2])


def human(delta: timedelta) -> str:
    total = int(delta.total_seconds())
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}"


def read_state(log: Path) -> dict:
    raw = log.read_text(encoding="utf-8", errors="replace")
    state: dict = {"mtime": datetime.fromtimestamp(log.stat().st_mtime)}

    m = None
    for m in TQDM_RE.finditer(raw):
        pass  # 取最后一个
    if m:
        state["step"] = int(m.group(1))
        state["total"] = int(m.group(2))
        state["elapsed"] = parse_hms(m.group(3))
        state["remain"] = parse_hms(m.group(4))
        state["sec_per_step"] = float(m.group(5))

    losses = [m.groups() for m in LOSS_RE.finditer(raw)]
    state["losses"] = losses[-8:]
    return state


def bar(frac: float, width: int = 32) -> str:
    filled = int(round(max(0.0, min(1.0, frac)) * width))
    return "█" * filled + "░" * (width - filled)


def render(log: Path, state: dict, interval: float, stall_seconds: float = 180.0,
           stalled_for: float = 0.0) -> str:
    now = datetime.now()
    total = state.get("total", 6000)
    step = state.get("step", 0)
    frac = step / total if total else 0.0

    lines = [
        f"SmolVLA 微调进度          刷新 {now:%H:%M:%S}（每 {interval:g}s 自动刷新，Ctrl+C 退出）",
        f"日志: {log.relative_to(ROOT)}",
        "",
        f"[{bar(frac)}] {frac * 100:5.1f}%   {step:,} / {total:,} 步",
    ]

    if "remain" in state:
        eta = now + state["remain"]
        lines.append(
            f"速度 {state['sec_per_step']:.2f} s/步 | 已用 {human(state['elapsed'])} | "
            f"剩余 {human(state['remain'])} | 预计 {eta:%H:%M} 结束"
        )
    if frac >= 1.0:
        lines.append("*** 训练已完成 ***")

    lines.append("")
    lines.append("loss 走势（每 50 步一个采样点）")
    losses = state.get("losses", [])
    if not losses:
        lines.append("  （还没到第一次 log）")
    for raw_step, smpl, ep, epch, loss in losses:
        lines.append(f"  step {raw_step:>4}  smpl {smpl:>4}  epch {epch:>4}  loss {loss}")

    lines.append("")
    if CKPT_DIR.exists():
        ck = sorted(d.name for d in CKPT_DIR.iterdir() if d.is_dir() and d.name.isdigit())
        if ck:
            lines.append(f"checkpoint: 最近 {ck[-1]}，共 {len(ck)} 个（最新 3 个: {', '.join(ck[-3:])}）")
        else:
            lines.append("checkpoint: 还没有落盘（按 --save_freq 存盘）")
    else:
        lines.append("checkpoint: 输出目录尚未创建")

    stale = (now - state["mtime"]).total_seconds()
    status = "训练进程在写日志" if stale < 30 else f"日志已 {stale:.0f}s 没更新（可能已停止或暂停）"
    if PAUSE_FILE.exists():
        status += f"；检测到 {PAUSE_FILE.name}，训练挂起中"
    lines.append("")
    lines.append(f"状态: {status}")
    lines.append(f"卡住监视: step 已 {stalled_for:.0f}s 未推进（阈值 {stall_seconds:g}s）")
    if stalled_for > stall_seconds and not PAUSE_FILE.exists() and frac < 1.0:
        lines.append("!!! 警告：步数长时间不推进，疑似卡住/进程已停止 —— 已响铃并写入 logs/TRAIN_ALERT.txt !!!")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--total", type=int, default=15000)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--stall-seconds", type=float, default=180.0,
                    help="步数连续多少秒不推进就判定疑似卡住（暂停文件存在时不报警）")
    args = ap.parse_args()

    log = Path(args.log).resolve() if args.log else latest_log()
    if log is None or not log.exists():
        print("找不到训练日志（logs/train_*.log）")
        return 1

    last_step = -1
    last_progress = time.time()
    last_beep = 0.0
    alerted = False
    base_title = "SmolVLA training progress"
    try:
        while True:
            state = read_state(log)
            state.setdefault("total", args.total)
            total = state.get("total", args.total)
            step = state.get("step", 0)
            now = time.time()
            if step != last_step:
                last_step = step
                last_progress = now
                if alerted:
                    clear_alert()
                    set_title(base_title)
                    alerted = False
            stalled_for = now - last_progress
            finished = step >= total

            sys.stdout.write("\033[2J\033[H")  # 清屏 + 回左上角
            print(render(log, state, args.interval, args.stall_seconds, stalled_for))
            sys.stdout.flush()

            if (not finished and not PAUSE_FILE.exists()
                    and stalled_for > args.stall_seconds):
                if not alerted:
                    write_alert(step, stalled_for, log)
                    set_title(f"[STALLED] SmolVLA step {step} - {stalled_for:.0f}s no progress")
                    alerted = True
                if now - last_beep > 60.0:
                    beep()
                    last_beep = now
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n已退出看板（训练不受影响）")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
