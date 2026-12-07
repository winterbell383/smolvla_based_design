r"""诊断：微调 SmolVLA 闭环下，下发目标序列与关节实际运动的抖动程度。

只读地调用 sim_so101 里的场景/策略构建函数，不改动主脚本。
输出：每条控制步的目标(deg)、关节 qpos(deg)、qvel，以及抖动统计。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import sim_so101 as S  # noqa: E402

N_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 120


def main() -> None:
    xml = S.build_scene()
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    S.reset_episode(model, data, (0.275, 0.0))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, pre, post = S.load_policy(device, S.find_latest_checkpoint())
    renderer = mujoco.Renderer(model, height=S.CAM_H, width=S.CAM_W)

    n = S.N_JOINTS
    spc = max(1, int(round((1.0 / S.CONTROL_HZ) / model.opt.timestep)))
    policy.reset()

    targets, qpos_l, qvel_l, dt_l = [], [], [], []
    for _ in range(N_STEPS):
        t0 = time.perf_counter()
        frames = S.render_cams(renderer, data)
        obs = S.build_obs(policy, frames, data.qpos[:n].copy(), S.INITIAL_TASK)
        batch = pre(obs)
        with torch.inference_mode():
            action = post(policy.select_action(batch))
        a_deg = action.squeeze(0).cpu().numpy()[:n]
        tgt = np.clip(np.deg2rad(a_deg), model.actuator_ctrlrange[:n, 0], model.actuator_ctrlrange[:n, 1])
        data.ctrl[:n] = tgt
        for _ in range(spc):
            mujoco.mj_step(model, data)
        targets.append(a_deg.copy())
        qpos_l.append(np.rad2deg(data.qpos[:n].copy()))
        qvel_l.append(data.qvel[:n].copy())
        dt_l.append(time.perf_counter() - t0)

    T = np.array(targets)
    Q = np.array(qpos_l)
    V = np.array(qvel_l)
    dt = np.array(dt_l)

    np.savez(ROOT / "logs" / "diagnostics" / "jitter_trace.npz", target=T, qpos=Q, qvel=V, dt=dt)

    names = model.actuator_names if hasattr(model, "actuator_names") else [f"j{i}" for i in range(n)]
    print("\n===== 目标序列（deg）逐控制步变化 =====")
    dT = np.diff(T, axis=0)
    for j in range(n):
        rev = int(np.sum(np.diff(np.sign(dT[:, j])) != 0))
        print(f"{names[j]:>14s}: |dT| mean={np.abs(dT[:, j]).mean():.3f} max={np.abs(dT[:, j]).max():.3f} deg/step  "
              f"range={T[:, j].max()-T[:, j].min():.2f} deg  方向反转={rev}/{len(dT)-1}")

    print("\n===== 关节实际运动 =====")
    dQ = np.diff(Q, axis=0)
    for j in range(n):
        rev = int(np.sum(np.diff(np.sign(dQ[:, j])) != 0))
        print(f"{names[j]:>14s}: |qvel| mean={np.abs(V[:, j]).mean():.3f} max={np.abs(V[:, j]).max():.3f} rad/s  "
              f"qpos 范围={Q[:, j].max()-Q[:, j].min():.2f} deg  方向反转={rev}/{len(dQ)-1}")

    print(f"\n控制步实际耗时: mean={dt.mean()*1000:.0f}ms  max={dt.max()*1000:.0f}ms  "
          f"→ 有效控制频率≈{1.0/dt.mean():.1f}Hz (设计 {S.CONTROL_HZ:.0f}Hz)")
    print(f"轨迹已存: logs/diagnostics/jitter_trace.npz")


if __name__ == "__main__":
    main()
