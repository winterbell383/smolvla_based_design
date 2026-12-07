r"""测量闭合抓取姿态下两块指垫的接触面朝向，给出可动垫需要补偿的旋转角。

用法：python logs/diagnostics/pad_tilt.py [--episode 0]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCENE_XML = ROOT / "sim_assets" / "so101_scene_cams.xml"
DATA_DIR = ROOT / "datasets" / "so101_pick_cube" / "data"


def quat2mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)

    files = sorted(DATA_DIR.glob("chunk-*/*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    sub = df[df["episode_index"] == args.episode]
    states = np.stack(sub["observation.state"].values).astype(np.float64)
    actions = np.stack(sub["action"].values).astype(np.float64)
    closed = np.where(actions[:, 5] < 20.0)[0]
    idx = int(closed[0]) if len(closed) else len(actions) // 2
    print(f"episode {args.episode}: 闭合帧 {idx}, state grip={states[idx,5]:.1f}°, "
          f"action grip={actions[idx,5]:.1f}°")

    # 摆到抓取位姿，用 FK 反推方块位置，把方块放进两指之间再闭合
    data.qpos[:6] = np.deg2rad(states[idx])
    mujoco.mj_forward(model, data)
    sid = model.site("gripperframe").id
    site_R0 = data.site_xmat[sid].reshape(3, 3)
    cube = data.site_xpos[sid] + 0.019 * site_R0[:, 2]
    data.qpos[6:9] = [cube[0], cube[1], 0.016]
    data.qpos[9:13] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[5] = np.deg2rad(100.0)  # 先张开
    data.ctrl[:6] = np.deg2rad(actions[idx, :6])
    mujoco.mj_forward(model, data)
    for _ in range(int(1.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    sid = model.site("gripperframe").id
    site_R = data.site_xmat[sid].reshape(3, 3)
    print(f"闭合后 grip qpos={np.rad2deg(data.qpos[5]):.1f}°")
    print(f"site 轴（世界系）: x={np.round(site_R[:,0],3)} "
          f"y={np.round(site_R[:,1],3)} z={np.round(site_R[:,2],3)}")

    for name in ("pad_fixed", "pad_moving"):
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        Rg = data.geom_xmat[g].reshape(3, 3)
        n = Rg[:, 2]  # 厚度方向 = 接触面法向
        # 面法向朝内还是朝外：与 site z（两指开合方向）比较符号
        print(f"{name}: 世界法向={np.round(n,4)}  |n|=1  与 site z 点积={n @ site_R[:,2]:+.3f}")
        if name == "pad_moving":
            n_mov = n
        else:
            n_fix = n

    # 期望：两块垫片内表面法向相反（平行）。计算把可动垫法向转到 -固定垫法向 的最小旋转
    target = -n_fix
    v = np.cross(n_mov, target)
    c = float(n_mov @ target)
    angle = np.degrees(np.arctan2(np.linalg.norm(v), c))
    axis_world = v / (np.linalg.norm(v) + 1e-12)
    print(f"\n可动垫与固定垫法向夹角 = {180 - np.degrees(np.arccos(np.clip(c,-1,1))):.1f}° "
          f"(对齐需旋转 {angle:.1f}°)")
    print(f"世界旋转轴 = {np.round(axis_world,3)}")

    # 该旋转在可动指 body 局部系下的轴；以及相对 geom 局部 x/y/z 的分量
    bid = model.geom_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_moving")]
    Rbody = data.xmat[bid].reshape(3, 3)
    axis_body = Rbody.T @ axis_world
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_moving")
    Rgeom = quat2mat(model.geom_quat[g])
    axis_geom = Rgeom.T @ axis_body
    print(f"旋转轴（可动指 body 系）= {np.round(axis_body,3)}")
    print(f"旋转轴（pad_moving geom 系）= {np.round(axis_geom,3)}")


if __name__ == "__main__":
    main()
