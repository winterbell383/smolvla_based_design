r"""数据集完整性检查：条数/帧数/动作统计/视频文件。

用法: python logs/diagnostics/check_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "datasets" / "so101_pick_cube"


def main() -> None:
    info = json.loads((DS / "meta" / "info.json").read_text(encoding="utf-8"))
    print("== meta/info.json ==")
    for k in ("codebase_version", "fps", "robot_type", "total_episodes", "total_frames",
              "total_tasks", "chunks_size"):
        print(f"  {k}: {info.get(k)}")

    parts = sorted((DS / "data").rglob("*.parquet"))
    print(f"\n== parquet: {len(parts)} 个文件 ==")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    eps = sorted(df["episode_index"].unique())
    print(f"  episode 数: {len(eps)}（{eps[0]}…{eps[-1]}，连续={eps == list(range(len(eps)))}）")
    print(f"  总帧数: {len(df)}")

    lens = df.groupby("episode_index").size()
    print(f"  每条帧数: min={lens.min()} max={lens.max()} mean={lens.mean():.1f}")
    bad = lens[lens < 100]
    print(f"  过短条目(<100 帧): {len(bad)}")

    A = np.stack(df["action"].values).astype(np.float64)
    S = np.stack(df["observation.state"].values).astype(np.float64)
    print("\n== 动作/状态 ==")
    print("  action 范围(deg):", np.round(A.min(0), 1), "→", np.round(A.max(0), 1))
    print("  state  范围(deg):", np.round(S.min(0), 1), "→", np.round(S.max(0), 1))
    print("  NaN:", int(np.isnan(A).sum() + np.isnan(S).sum()))

    # 每条 episode 内的动作平滑度（跨条边界要排除）
    diffs = []
    for e in eps:
        a = A[df["episode_index"].values == e]
        if len(a) > 1:
            diffs.append(np.abs(np.diff(a, axis=0)))
    d = np.concatenate(diffs)
    print("  |dAction| p99(deg):", np.round(np.percentile(d, 99, axis=0), 2))
    print("  |dAction| max(deg):", np.round(d.max(0), 1))
    # 夹爪每条的张开→闭合次数
    gtrans = []
    for e in eps:
        g = A[df["episode_index"].values == e, 5]
        gtrans.append(int(np.sum(np.abs(np.diff(g)) > 20)))
    print("  夹爪大跳变次数分布:", np.bincount(gtrans).tolist())

    # 方块位置覆盖（用每条动作里 shoulder_pan/lift 无法直接推；这里给 action 前两维的分布）
    print("\n== 视频 ==")
    vids = sorted((DS / "videos").rglob("*.mp4"))
    zero = [p for p in vids if p.stat().st_size == 0]
    print(f"  文件数: {len(vids)}（v3 按相机分文件，可能是多段拼接；空文件 {len(zero)}）")

    # LeRobot v3：每个相机的视频按 file-000/001... 分文件，帧数之和应等于总帧数
    try:
        import av
        for cam in ("camera1", "camera2", "camera3"):
            fs = [p for p in vids if cam in p.as_posix()]
            if not fs:
                print(f"  {cam}: 找不到视频")
                continue
            total_frames = 0
            details = []
            for f in fs:
                with av.open(str(f)) as c:
                    s = c.streams.video[0]
                    n = sum(1 for _ in c.decode(video=0))
                    total_frames += n
                    details.append(f"{f.name}:{n}帧")
            print(f"  {cam}: {len(fs)} 个文件，合计 {total_frames} 帧"
                  f"（= 数据 {len(df)} 帧？{total_frames == len(df)}）[{', '.join(details)}]")
    except Exception as exc:  # noqa: BLE001
        print(f"  视频解码检查失败: {exc}")

    ep_meta = sorted((DS / "meta" / "episodes").rglob("*.parquet"))
    if ep_meta:
        em = pd.concat([pd.read_parquet(p) for p in ep_meta], ignore_index=True)
        print(f"\n== meta/episodes: {len(em)} 条 ==")
        print(f"  length 合计: {int(em['length'].sum())}（数据帧数 {len(df)}）")
        print(f"  episode_index 连续: {sorted(em['episode_index']) == list(range(len(eps)))}")

    print(f"\n数据集总体积: "
          f"{sum(p.stat().st_size for p in DS.rglob('*') if p.is_file()) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
