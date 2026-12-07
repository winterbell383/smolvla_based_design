r"""量化"抖动"：跑一条策略回合，记录每步动作目标与关节速度，看抖在哪。

用法：
    python probe_jitter.py [--checkpoint <dir>] [--steps 200] [--seed 0]

输出：
    - 动作目标每步变化量的均值 / 最大值（度）
    - 相邻动作变化的方向翻转率（高频抖动的标志）
    - chunk 边界（每 50 步）处与 chunk 内部的跳变对比
    - 关节实际速度的均值 / 最大值
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from sim_scene import build_scene
from sim_so101 import (
    CAM_H,
    CAM_W,
    CUBE_X,
    CUBE_Y,
    INITIAL_TASK,
    N_JOINTS,
    build_obs,
    find_latest_checkpoint,
    load_policy,
    render_cams,
    reset_episode,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint()
    xml_path = build_scene()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, pre, post = load_policy(device, ckpt)

    rng = np.random.default_rng(args.seed)
    reset_episode(model, data, (float(rng.uniform(*CUBE_X)), float(rng.uniform(*CUBE_Y))))
    policy.reset()

    renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)
    n = min(N_JOINTS, model.nu, model.nq)
    steps_per_control = max(1, int(round((1.0 / 30.0) / model.opt.timestep)))

    acts, vels = [], []
    for _ in range(args.steps):
        frames = render_cams(renderer, data)
        obs = build_obs(policy, frames, data.qpos[:n].copy(), INITIAL_TASK)
        batch = pre(obs)
        with torch.inference_mode():
            action = post(post(policy.select_action(batch)))
        q_deg = action.squeeze(0).detach().cpu().numpy()[:n]
        acts.append(q_deg)
        ctrl = np.deg2rad(q_deg)
        if model.actuator_ctrlrange is not None:
            ctrl = np.clip(ctrl, model.actuator_ctrlrange[:n, 0], model.actuator_ctrlrange[:n, 1])
        data.ctrl[:n] = ctrl
        for _ in range(steps_per_control):
            mujoco.mj_step(model, data)
        vels.append(np.rad2deg(data.qvel[:n]).copy())
    renderer.close()

    acts = np.asarray(acts)
    vels = np.asarray(vels)
    d = np.diff(acts, axis=0)                      # 每步动作目标变化
    step_jump = np.linalg.norm(d, axis=1)           # 6 维联合跳变量（度）
    flips = np.mean(np.abs(np.diff(np.sign(d), axis=0)).sum(axis=1) > 0)
    is_boundary = (np.arange(len(d)) + 1) % 50 == 0  # chunk 边界（每 50 步重规划）

    print(f"checkpoint: {ckpt}")
    print(f"步数: {len(acts)}  控制 {30}Hz")
    print(f"动作目标每步变化: 均值 {step_jump.mean():.2f}°  中位 {np.median(step_jump):.2f}°  "
          f"最大 {step_jump.max():.2f}°")
    print(f"  分关节均值: {np.round(np.abs(d).mean(axis=0), 2).tolist()}")
    print(f"  每步变化 >1° 的比例: {np.mean(step_jump > 1.0) * 100:.0f}%   "
          f">3° 的比例: {np.mean(step_jump > 3.0) * 100:.0f}%")
    print(f"变化方向翻转率: {flips * 100:.0f}%  （高 = 高频来回抖）")
    if is_boundary.any():
        print(f"chunk 边界跳变: 均值 {step_jump[is_boundary].mean():.2f}°  "
              f"最大 {step_jump[is_boundary].max():.2f}°")
        print(f"chunk 内部跳变: 均值 {step_jump[~is_boundary].mean():.2f}°  "
              f"最大 {step_jump[~is_boundary].max():.2f}°")
    print(f"关节速度: 均值 {np.abs(vels).mean(axis=0).round(1).tolist()} °/s  "
          f"峰值 {np.abs(vels).max(axis=0).round(1).tolist()} °/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
