r"""checkpoint 批量评测看板：每 5 秒刷新一次，只读日志，不影响评测。

用法：
    python watch_eval.py [--log logs\eval_all_xxx.log] [--interval 5] [--stall-seconds 300]

不传 --log 时自动选 logs\ 里最新的 eval_all_*.log。
显示：整体进度条、当前 checkpoint、已完成排名（保持率优先）、ETA、卡住告警。
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent

HEADER_RE = re.compile(r"共\s+(\d+)\s+个 checkpoint")
START_RE = re.compile(r"\[(\d+)/(\d+)\]\s+(\d+)\s+评测中")
DONE_RE = re.compile(
    r"\[(\d+)/(\d+)\]\s+(\d+).*?抬起\s+(\d+)/(\d+).*?保持\s+(\d+)/(\d+)"
    r".*?保持比例\s+(\d+)%.*?用时\s+(\d+)s"
)
EVAL_RESULT_RE = re.compile(
    r"EVAL_RESULT\s+lift=(\d+)/(\d+)\s+held=(\d+)/(\d+)\s+"
    r"mean_end_z=(-?[\d.]+)\s+hold_frac=(-?[\d.]+)"
)


def latest_log() -> Path | None:
    logs = sorted((ROOT / "logs").glob("eval_all_*.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def beep() -> None:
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


def read_checkpoint_result(step: int) -> dict | None:
    p = ROOT / "logs" / f"eval_ckpt_{step:06d}.log"
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8", errors="replace")
    ms = list(EVAL_RESULT_RE.finditer(text))
    if not ms:
        return None
    l_ok, l_n, h_ok, h_n, mz, hf = ms[-1].groups()
    return {
        "lift": int(l_ok), "lift_n": int(l_n),
        "held": int(h_ok), "held_n": int(h_n),
        "mean_end_z": float(mz), "hold_frac": float(hf),
    }


def parse(log: Path) -> dict:
    raw = log.read_text(encoding="utf-8", errors="replace")
    state: dict = {"mtime": datetime.fromtimestamp(log.stat().st_mtime)}

    m = HEADER_RE.search(raw)
    total = int(m.group(1)) if m else 30

    starts = list(START_RE.finditer(raw))
    if starts:
        state["idx"] = int(starts[-1].group(1))
        state["cur_step"] = int(starts[-1].group(3))

    done: list[dict] = []
    for m in DONE_RE.finditer(raw):
        idx, _, step = int(m.group(1)), int(m.group(2)), int(m.group(3))
        lift, lift_n, held, held_n, pct, dur = (
            int(m.group(4)), int(m.group(5)), int(m.group(6)),
            int(m.group(7)), int(m.group(8)), float(m.group(9)),
        )
        r = read_checkpoint_result(step) or {
            "lift": lift, "lift_n": lift_n, "held": held, "held_n": held_n,
            "mean_end_z": 0.0, "hold_frac": pct / 100.0,
        }
        r.update({"idx": idx, "step": step, "dur": dur})
        done.append(r)

    state.update({"total": total, "done": done,
                  "finished": len(done) >= total})
    return state


def rank_key(r: dict) -> tuple:
    return (
        r["held"] / max(1, r["held_n"]),
        r["lift"] / max(1, r["lift_n"]),
        r["hold_frac"],
        r["mean_end_z"],
    )


def bar(frac: float, width: int = 32) -> str:
    filled = int(round(max(0.0, min(1.0, frac)) * width))
    return "█" * filled + "░" * (width - filled)


def hm(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}"


def render(log: Path, state: dict, interval: float, stalled_for: float,
           stall_seconds: float) -> str:
    now = datetime.now()
    total = state.get("total", 30)
    done = state.get("done", [])
    n_done = len(done)
    frac = n_done / total if total else 0.0

    lines = [
        f"SmolVLA checkpoint 评测进度      刷新 {now:%H:%M:%S}"
        f"（每 {interval:g}s 自动刷新，Ctrl+C 退出）",
        f"日志: {log.relative_to(ROOT)}",
        "",
        f"[{bar(frac)}] {frac * 100:5.1f}%   {n_done} / {total} 个 checkpoint",
    ]

    if not state.get("finished"):
        cur = state.get("cur_step")
        if cur is not None:
            lines.append(f"当前: {cur:06d}（已 {stalled_for:.0f}s）")
        else:
            lines.append("当前: 等待评测开始 ...")
    else:
        lines.append("*** 评测已完成 ***")

    durs = [r["dur"] for r in done if r.get("dur")]
    if durs:
        avg = sum(durs) / len(durs)
        remain = avg * (total - n_done)
        used = hm(avg * n_done)
        lines.append(
            f"速度 {avg:.0f}s/个 | 已用 {used} | 剩余 {hm(remain)} | "
            f"预计 {(now + timedelta(seconds=remain)):%H:%M} 结束"
        )

    lines.append("")
    if done:
        ranked = sorted(done, key=rank_key, reverse=True)
        lines.append("已完成排名（保持率优先）")
        for i, r in enumerate(ranked, 1):
            lines.append(
                f"  {i:2d}. {r['step']:06d}  抬起 {r['lift']:2d}/{r['lift_n']:2d}  "
                f"保持 {r['held']:2d}/{r['held_n']:2d}  "
                f"保持比例 {r['hold_frac'] * 100:3.0f}%  结束z {r['mean_end_z']:.3f}"
            )
    else:
        lines.append("还没有完成的 checkpoint")

    lines.append("")
    stale = (now - state["mtime"]).total_seconds()
    status = "评测进程在写日志" if stale < 60 \
        else f"日志已 {stale:.0f}s 没更新（每个 checkpoint 结束才写一行，属正常）"
    lines.append(f"状态: {status}")
    lines.append(f"卡住监视: 当前 checkpoint 已 {stalled_for:.0f}s 未完成（阈值 {stall_seconds:g}s）")
    if not state.get("finished") and stalled_for > stall_seconds:
        lines.append("!!! 警告：当前 checkpoint 评测时间过长，疑似卡住（已响铃） !!!")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--stall-seconds", type=float, default=300.0,
                    help="单个 checkpoint 超过多少秒还没出结果就告警")
    ap.add_argument("--once", action="store_true", help="只渲染一帧后退出（自检用）")
    args = ap.parse_args()

    log = Path(args.log).resolve() if args.log else latest_log()
    if log is None or not log.exists():
        print("找不到评测日志（logs/eval_all_*.log）")
        return 1

    last_done = 0
    last_mtime = 0.0
    last_progress = time.time()
    last_beep = 0.0
    alerted = False
    base_title = "SmolVLA eval progress"

    try:
        while True:
            state = parse(log)
            now = time.time()
            n_done = len(state.get("done", []))
            mtime = state["mtime"].timestamp()
            if n_done != last_done:
                last_done = n_done
                last_progress = now
                if alerted:
                    set_title(base_title)
                    alerted = False
            elif mtime > last_mtime:
                # 日志有新内容 = 新 checkpoint 开始（或刚完成上一个）
                last_progress = mtime
            last_mtime = mtime
            stalled_for = now - last_progress

            sys.stdout.write("\033[2J\033[H")
            print(render(log, state, args.interval, stalled_for, args.stall_seconds))
            sys.stdout.flush()
            if args.once:
                return 0

            if (not state.get("finished")
                    and stalled_for > args.stall_seconds):
                set_title(f"[STALLED] eval {stalled_for:.0f}s no progress")
                alerted = True
                if now - last_beep > 60.0:
                    beep()
                    last_beep = now
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n已退出看板（评测不受影响）")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
