r"""统计 100 条演示里实际采集的方块位置分布。

数据集只存关节状态/动作，不存方块坐标；这里用夹爪闭合帧的 FK 反推：
    方块中心 = gripperframe 位置 + 0.019 m × site z 轴
与采集时的 CUBE_OFFSET_ALONG_JAW 一致。

用法：python logs/diagnostics/cube_positions.py
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "so101_pick_cube" / "data"
SCENE_XML = ROOT / "sim_assets" / "so101_scene_cams.xml"
GRIPPER_IDX = 5
CUBE_OFFSET_ALONG_JAW = 0.019


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    site = model.site("gripperframe").id

    files = sorted(DATA_DIR.glob("chunk-*/*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    print(f"读取 {len(files)} 个 parquet，共 {len(df)} 帧")
    eps = sorted(df["episode_index"].unique())
    rows = []
    for ep in eps:
        sub = df[df["episode_index"] == ep]
        states = np.stack(sub["observation.state"].values).astype(np.float64)
        actions = np.stack(sub["action"].values).astype(np.float64)
        closed = np.where(actions[:, GRIPPER_IDX] < 20.0)[0]
        idx = int(closed[0]) if len(closed) else len(actions) // 2
        data.qpos[:6] = np.deg2rad(states[idx])
        mujoco.mj_forward(model, data)
        p = data.site_xpos[site]
        z_axis = data.site_xmat[site].reshape(3, 3)[:, 2]
        cube = p + CUBE_OFFSET_ALONG_JAW * z_axis
        rows.append({"episode": int(ep), "x": float(cube[0]), "y": float(cube[1]),
                     "close_frame": idx, "frames": len(actions)})

    xs = np.array([r["x"] for r in rows])
    ys = np.array([r["y"] for r in rows])
    print(f"episodes: {len(rows)} | 推定方块位置 x∈[{xs.min():.4f},{xs.max():.4f}] "
          f"y∈[{ys.min():+.4f},{ys.max():+.4f}]")
    print(f"均值 x={xs.mean():.4f}±{xs.std():.4f}  y={ys.mean():+.4f}±{ys.std():.4f}")
    print(f"x 覆盖 0.25~0.30 的比例: {np.mean((xs >= 0.25) & (xs <= 0.30)) * 100:.0f}%"
          f" | y 覆盖 -0.06~0.06: {np.mean(np.abs(ys) <= 0.06) * 100:.0f}%")

    print("\nx 直方图（5mm 一格）:")
    edges = np.arange(0.245, 0.3051, 0.005)
    hist, _ = np.histogram(xs, bins=edges)
    for i, h in enumerate(hist):
        print(f"  [{edges[i]:.3f},{edges[i+1]:.3f})  {h:3d}  {'#' * h}")

    print("\ny 直方图（2cm 一格）:")
    yedges = np.arange(-0.06, 0.0601, 0.02)
    yhist, _ = np.histogram(ys, bins=yedges)
    for i, h in enumerate(yhist):
        print(f"  [{yedges[i]:+.2f},{yedges[i+1]:+.2f})  {h:3d}  {'#' * h}")

    # 前 30 条 vs 后 70 条（分别是 seed 3 / seed 0 采的）
    print("\n前 30 条 vs 后 70 条:")
    for label, sl in (("0-29", slice(0, 30)), ("30-99", slice(30, None))):
        print(f"  {label}: n={len(xs[sl])} x={xs[sl].mean():.4f}±{xs[sl].std():.4f} "
              f"y={ys[sl].mean():+.4f}±{ys[sl].std():.4f} "
              f"x范围[{xs[sl].min():.3f},{xs[sl].max():.3f}] "
              f"y范围[{ys[sl].min():+.3f},{ys[sl].max():+.3f}]")

    # 覆盖度：最近邻距离（越小说明位置越密集/重复）
    pts = np.stack([xs, ys], axis=1)
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    print(f"\n最近邻距离: 均值 {nn.mean()*1000:.1f}mm，最小 {nn.min()*1000:.1f}mm，"
          f"最大 {nn.max()*1000:.1f}mm")
    print(f"位置完全重复(<1mm)的条数: {int((nn < 0.001).sum())}")

    out = ROOT / "logs" / "diagnostics" / "cube_positions.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n明细: {out}")


if __name__ == "__main__":
    main()
