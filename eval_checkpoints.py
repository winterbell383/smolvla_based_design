r"""批量评测 checkpoints，按「保持率」排序，可选只保留前 N 个。

用法：
    python eval_checkpoints.py --episodes 10 --seed 11 --max-seconds 15
    python eval_checkpoints.py --keep 3 --prune      # 评测后删除前 3 以外的 checkpoint
    python eval_checkpoints.py --only 008500,010000  # 只测指定步数

每个 checkpoint 单独调用 `sim_so101.py --eval-episodes ... --hold-check`，
从输出里解析稳定 ASCII 行：
    EVAL_RESULT lift=A/N held=B/N mean_end_z=... hold_frac=...
排序键：保持率 > 抬起率 > 抬起后保持比例 > 平均结束高度。

`--prune` 删除其余 checkpoint 目录，并把 `checkpoints/last` 指向最佳、写 `BEST.txt`；
`sim_so101.py` 会自动优先加载 BEST.txt 指定的 checkpoint。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT_DIR = ROOT / "outputs" / "smolvla_so101" / "checkpoints"
RESULT_RE = re.compile(
    r"EVAL_RESULT\s+lift=(\d+)/(\d+)\s+held=(\d+)/(\d+)\s+"
    r"mean_end_z=(-?[\d.]+)\s+hold_frac=(-?[\d.]+)"
)


def find_checkpoints(root: Path, only: set[int] | None) -> list[tuple[int, Path]]:
    cands: list[tuple[int, Path]] = []
    for d in root.iterdir():
        if not d.is_dir() or not d.name.isdigit():
            continue
        step = int(d.name)
        if only is not None and step not in only:
            continue
        pm = d / "pretrained_model"
        model = pm / "model.safetensors"
        if not (pm / "config.json").exists() or not model.exists():
            print(f"跳过 {d.name}：缺少 pretrained_model")
            continue
        if model.stat().st_size < 100 * 1024 * 1024:
            print(f"跳过 {d.name}：model.safetensors 不完整（可能在保存中）")
            continue
        cands.append((step, pm))
    return sorted(cands)


def eval_one(step: int, pm: Path, episodes: int, seed: int,
             max_seconds: float, timeout: float, log_dir: Path) -> dict:
    log_path = log_dir / f"eval_ckpt_{step:06d}.log"
    cmd = [
        sys.executable, str(ROOT / "sim_so101.py"),
        "--checkpoint", str(pm),
        "--eval-episodes", str(episodes),
        "--seed", str(seed),
        "--max-seconds", str(max_seconds),
        "--hold-check",
    ]
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=ROOT, env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") + (exc.stderr or "")
        log_path.write_text(out, encoding="utf-8")
        return {"step": step, "error": f"超时 {timeout:.0f}s", "dur_s": time.time() - t0}
    out = (proc.stdout or "") + (proc.stderr or "")
    log_path.write_text(out, encoding="utf-8")

    m = RESULT_RE.search(out)
    if not m:
        return {"step": step, "error": f"没解析到 EVAL_RESULT（exit {proc.returncode}）",
                "dur_s": time.time() - t0, "log": str(log_path)}
    lift_ok, lift_n, held_ok, held_n, mean_z, hold_frac = m.groups()
    return {
        "step": step,
        "lift": int(lift_ok),
        "lift_n": int(lift_n),
        "held": int(held_ok),
        "held_n": int(held_n),
        "mean_end_z": float(mean_z),
        "hold_frac": float(hold_frac),
        "dur_s": time.time() - t0,
        "log": str(log_path),
    }


def rank_key(r: dict) -> tuple:
    return (
        r["held"] / r["held_n"],
        r["lift"] / r["lift_n"],
        r["hold_frac"],
        r["mean_end_z"],
    )


def write_summary(results: list[dict], out_json: Path, out_md: Path,
                  keep: int = 0) -> list[dict]:
    good = [r for r in results if "error" not in r]
    bad = [r for r in results if "error" in r]
    ranked = sorted(good, key=rank_key, reverse=True)
    for i, r in enumerate(ranked, 1):
        r["rank"] = i

    out_json.write_text(json.dumps({"ranked": ranked, "failed": bad}, indent=2,
                                   ensure_ascii=False), encoding="utf-8")
    lines = [
        f"# Checkpoint 批量评测（{datetime.now():%Y-%m-%d %H:%M:%S}）",
        "",
        "| 排名 | checkpoint | 抬起 | 保持 | 保持比例 | 平均结束z | 用时 | 日志 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in ranked:
        mark = " **(保留)**" if keep and r["rank"] <= keep else ""
        lines.append(
            f"| {r['rank']}{mark} | {r['step']:06d} | {r['lift']}/{r['lift_n']} | "
            f"{r['held']}/{r['held_n']} | {r['hold_frac'] * 100:.0f}% | "
            f"{r['mean_end_z']:.3f} m | {r['dur_s']:.0f}s | `{Path(r['log']).name}` |"
        )
    if bad:
        lines += ["", "## 失败", ""]
        for r in bad:
            lines.append(f"- {r['step']:06d}: {r['error']}")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ranked


def set_best(ckpt_dir: Path, best_step: int) -> None:
    best_name = f"{best_step:06d}"
    (ckpt_dir / "BEST.txt").write_text(best_name + "\n", encoding="utf-8")
    last = ckpt_dir / "last"
    try:
        if last.is_symlink() or last.exists():
            last.unlink()
        os.symlink(best_name, last, target_is_directory=True)
    except OSError as exc:
        print(f"注意：重建 last 链接失败（{exc}），已写 BEST.txt，不影响加载")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-seconds", type=float, default=15.0)
    ap.add_argument("--only", default=None, help="只测这些步数，逗号分隔，例如 008500,010000")
    ap.add_argument("--keep", type=int, default=0, help="只保留排名前 N 个")
    ap.add_argument("--prune", action="store_true", help="按 --keep 删除其余 checkpoint（不可恢复）")
    ap.add_argument("--timeout", type=float, default=1800.0, help="单个 checkpoint 评测超时（秒）")
    args = ap.parse_args()

    ckpt_dir = args.root.resolve()
    if not ckpt_dir.exists():
        print(f"找不到 checkpoint 目录：{ckpt_dir}")
        return 1
    only = {int(x) for x in args.only.split(",")} if args.only else None
    cks = find_checkpoints(ckpt_dir, only)
    if not cks:
        print("没有可评测的 checkpoint")
        return 1

    logs_dir = ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = logs_dir / f"eval_checkpoints_{stamp}.json"
    out_md = logs_dir / f"eval_checkpoints_{stamp}.md"

    print(f"共 {len(cks)} 个 checkpoint，每个 {args.episodes} 条，seed={args.seed}，"
          f"max_seconds={args.max_seconds:g}，预计 {len(cks) * (25 + args.episodes * 6) / 60:.0f} 分钟",
          flush=True)
    results: list[dict] = []
    for i, (step, pm) in enumerate(cks, 1):
        print(f"[{i}/{len(cks)}] {step:06d} 评测中 ...", end="", flush=True)
        r = eval_one(step, pm, args.episodes, args.seed, args.max_seconds,
                     args.timeout, logs_dir)
        results.append(r)
        if "error" in r:
            print(f" 失败：{r['error']}", flush=True)
        else:
            print(f" 抬起 {r['lift']}/{r['lift_n']}，保持 {r['held']}/{r['held_n']}，"
                  f"保持比例 {r['hold_frac'] * 100:.0f}%，用时 {r['dur_s']:.0f}s", flush=True)

    ranked = write_summary(results, out_json, out_md, args.keep)
    print(f"\n结果：{out_md}\n      {out_json}")
    print("\n排名（保持率优先）：")
    for r in ranked:
        keep_mark = "  <== 保留" if args.keep and r["rank"] <= args.keep else ""
        print(f"  {r['rank']:2d}. {r['step']:06d}  抬起 {r['lift']}/{r['lift_n']}  "
              f"保持 {r['held']}/{r['held_n']}  保持比例 {r['hold_frac'] * 100:3.0f}%  "
              f"结束z {r['mean_end_z']:.3f}{keep_mark}")

    if args.prune:
        if args.keep <= 0:
            print("\n--prune 需要同时指定 --keep N，未删除任何文件")
            return 1
        keep_steps = {r["step"] for r in ranked[:args.keep]}
        removed = 0
        for d in sorted(ckpt_dir.iterdir()):
            if d.is_dir() and d.name.isdigit() and int(d.name) not in keep_steps:
                shutil.rmtree(d)
                removed += 1
                print(f"已删除 {d.name}")
        if ranked:
            set_best(ckpt_dir, ranked[0]["step"])
            print(f"\n保留 {sorted(keep_steps)}，删除 {removed} 个；"
                  f"BEST.txt -> {ranked[0]['step']:06d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
