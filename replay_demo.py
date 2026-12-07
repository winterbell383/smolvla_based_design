r"""把采集到的演示（LeRobot 数据集里的动作序列）在 MuJoCo 里原样重放。

数据集只记录了关节状态和动作，没有方块坐标；这里用「夹爪闭合那一帧」的正运动学
反推方块位置：方块中心 = gripperframe 位置 + 0.019 m × site z 轴（与采集时的
CUBE_OFFSET_ALONG_JAW 一致）。

用法：
    python replay_demo.py                 # 重放 episode 0，带窗口
    python replay_demo.py --episode 7     # 指定 episode
    python replay_demo.py --speed 0.5     # 半速
    python replay_demo.py --no-viewer     # 无窗口，只统计是否抬起
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from sim_scene import build_scene

ROOT = Path(__file__).resolve().parent
DATA_PARQUET = ROOT / "datasets" / "so101_pick_cube" / "data" / "chunk-000" / "file-000.parquet"
CONTROL_HZ = 30.0
GRIPPER_IDX = 5
CUBE_OFFSET_ALONG_JAW = 0.019


def load_episode(episode: int) -> tuple[np.ndarray, np.ndarray]:
    import pandas as pd

    df = pd.read_parquet(DATA_PARQUET)
    sub = df[df["episode_index"] == episode]
    if sub.empty:
        raise SystemExit(f"数据集里没有 episode {episode}")
    states = np.stack(sub["observation.state"].values).astype(np.float64)
    actions = np.stack(sub["action"].values).astype(np.float64)
    return states, actions


def infer_cube_xy(model: mujoco.MjModel, data: mujoco.MjData,
                  states: np.ndarray, actions: np.ndarray) -> tuple[float, float]:
    """夹爪从张开 (>20°) 跳到闭合 (<20°) 的那一帧，用 FK 反推方块中心。"""
    closed = np.where(actions[:, GRIPPER_IDX] < 20.0)[0]
    idx = int(closed[0]) if len(closed) else len(actions) // 2
    data.qpos[:6] = np.deg2rad(states[idx])
    mujoco.mj_forward(model, data)
    site = model.site("gripperframe").id
    p = data.site_xpos[site]
    z_axis = data.site_xmat[site].reshape(3, 3)[:, 2]
    cube = p + CUBE_OFFSET_ALONG_JAW * z_axis
    return float(cube[0]), float(cube[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.0, help="播放倍速")
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(build_scene()))
    data = mujoco.MjData(model)
    states, actions = load_episode(args.episode)
    cube_xy = infer_cube_xy(model, data, states, actions)
    print(f"episode {args.episode}: {len(actions)} 帧, 推定方块位置 ({cube_xy[0]:.3f}, {cube_xy[1]:+.3f})")

    mujoco.mj_resetData(model, data)
    data.qpos[:6] = np.deg2rad(states[0])
    data.qpos[6:9] = [cube_xy[0], cube_xy[1], 0.016]
    data.qpos[9:13] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    spc = max(1, int(round((1.0 / CONTROL_HZ) / model.opt.timestep)))
    ctrl_lo = model.actuator_ctrlrange[:6, 0]
    ctrl_hi = model.actuator_ctrlrange[:6, 1]
    data.ctrl[:6] = np.clip(np.deg2rad(actions[0]), ctrl_lo, ctrl_hi)
    for _ in range(spc):
        mujoco.mj_step(model, data)

    cube_id = model.body("red_cube").id
    max_z = float(data.xpos[cube_id][2])
    t0 = time.perf_counter()

    def run_frame(i: int, viewer) -> None:
        nonlocal max_z
        data.ctrl[:6] = np.clip(np.deg2rad(actions[i, :6]), ctrl_lo, ctrl_hi)
        for _ in range(spc):
            mujoco.mj_step(model, data)
        if viewer is not None:
            viewer.sync()
        max_z = max(max_z, float(data.xpos[cube_id][2]))
        if i % 30 == 0:
            print(f"  帧 {i:4d}/{len(actions)} | 方块z={data.xpos[cube_id][2]:.3f} | "
                  f"夹爪={np.rad2deg(data.qpos[GRIPPER_IDX]):5.1f}°", flush=True)

    if args.no_viewer:
        for i in range(len(actions)):
            run_frame(i, None)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.28, 0.0, 0.10]
            viewer.cam.distance = 0.75
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -25.0
            for i in range(len(actions)):
                if not viewer.is_running():
                    break
                t = time.perf_counter()
                run_frame(i, viewer)
                wait = i / CONTROL_HZ / max(args.speed, 1e-3) - (time.perf_counter() - t0)
                if wait > 0:
                    time.sleep(min(wait, 0.05))
            # 停住让画面停一会儿
            for _ in range(int(1.5 * CONTROL_HZ)):
                if not viewer.is_running():
                    break
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(1.0 / CONTROL_HZ)

    print(f"重放结束：方块最高 z={max_z:.3f} m -> {'抬起成功' if max_z > 0.05 else '未抬起'}")


if __name__ == "__main__":
    main()
