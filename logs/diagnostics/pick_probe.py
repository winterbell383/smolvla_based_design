r"""诊断：完整一条抓取，记录方块高度、夹爪指令与实际开合，定位"夹起来又掉"。

用法: python logs/diagnostics/pick_probe.py [max_seconds] [x] [y]
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import sim_so101 as S  # noqa: E402


def main() -> None:
    max_seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
    cube_x = float(sys.argv[2]) if len(sys.argv) > 2 else 0.275
    cube_y = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0

    model = mujoco.MjModel.from_xml_path(str(S.build_scene()))
    if len(sys.argv) > 4:
        lim = float(sys.argv[4])
        model.actuator_forcerange[S.GRIPPER_IDX] = [-lim, lim]
        print(f"[probe] 夹爪力矩上限改为 ±{lim:.2f} N·m")
    data = mujoco.MjData(model)
    S.reset_episode(model, data, (cube_x, cube_y))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, pre, post = S.load_policy(device, S.find_latest_checkpoint())
    renderer = mujoco.Renderer(model, height=S.CAM_H, width=S.CAM_W)

    n = S.N_JOINTS
    spc = max(1, int(round((1.0 / S.CONTROL_HZ) / model.opt.timestep)))
    smoother = S.ActionSmoother(n)
    policy.reset()
    smoother.reset()

    freeze = len(sys.argv) > 5 and sys.argv[5] == "freeze"
    hold_ctrl = None

    cube_id = model.body("red_cube").id
    site_id = model.site("gripperframe").id
    cube_gid = model.geom("red_cube_geom").id
    pad_gids = {model.geom("pad_fixed").id, model.geom("pad_moving").id}
    rows = []
    lifted_at = None
    dropped_at = None
    for i in range(int(max_seconds * S.CONTROL_HZ)):
        frames = S.render_cams(renderer, data)
        obs = S.build_obs(policy, frames, data.qpos[:n].copy(), S.INITIAL_TASK)
        batch = pre(obs)
        with torch.inference_mode():
            raw = post(policy.select_action(batch)).squeeze(0).cpu().numpy()
        cmd = smoother(raw)
        ctrl_now = np.clip(np.deg2rad(cmd[:n]),
                           model.actuator_ctrlrange[:n, 0],
                           model.actuator_ctrlrange[:n, 1])
        if hold_ctrl is not None:
            data.ctrl[:n] = hold_ctrl
        else:
            data.ctrl[:n] = ctrl_now
        for _ in range(spc):
            mujoco.mj_step(model, data)

        cz = float(data.xpos[cube_id][2])
        gq = float(np.rad2deg(data.qpos[5]))
        # 方块中心在夹爪 site 坐标系里的位置（x=接近方向, y=侧向, z=两指开合方向）
        rel = data.site_xmat[site_id].reshape(3, 3).T @ (data.xpos[cube_id] - data.site_xpos[site_id])
        # 方块与指垫之间的接触数 + 法向力
        n_contact = 0
        fn_sum = 0.0
        force = np.zeros(6)
        for c in range(data.ncon):
            con = data.contact[c]
            pair = {con.geom1, con.geom2}
            if cube_gid in pair and (pair & pad_gids):
                mujoco.mj_contactForce(model, data, c, force)
                n_contact += 1
                fn_sum += abs(float(force[0]))
        rows.append((i, cz, float(cmd[5]), gq, float(raw[5]), *rel, n_contact, fn_sum,
                     float(np.rad2deg(data.qpos[4]))))

        if hold_ctrl is not None and i % 15 == 0:
            # 冻结后每 0.5s 打印一次接触：法向（世界系）和接触点相对方块中心的位置
            print(f"  [contacts] step {i} cube=({data.xpos[cube_id][0]:.3f},{data.xpos[cube_id][1]:+.3f},{cz:.3f}) "
                  f"qvel={np.linalg.norm(data.qvel[6:9]):.4f}m/s")
            for c in range(data.ncon):
                con = data.contact[c]
                pair = {con.geom1, con.geom2}
                if cube_gid in pair and (pair & pad_gids):
                    n_world = np.array(con.frame[:3])
                    r = np.array(con.pos) - data.xpos[cube_id]
                    print(f"     {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)}-"
                          f"{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)} "
                          f"n=({n_world[0]:+.2f},{n_world[1]:+.2f},{n_world[2]:+.2f}) "
                          f"mu={con.friction[0]:.2f} "
                          f"点-方块中心=({r[0]*1000:+.1f},{r[1]*1000:+.1f},{r[2]*1000:+.1f})mm")
        if lifted_at is None and cz > 0.05:
            lifted_at = i
            if freeze:
                hold_ctrl = data.qpos[:n].copy()
                hold_ctrl[S.GRIPPER_IDX] = ctrl_now[S.GRIPPER_IDX]
                print(f"[probe] 抬起后冻结手臂（step {i}），继续观察 {int(max_seconds) - i // 30}s")
        if lifted_at is not None and dropped_at is None and cz < 0.03:
            dropped_at = i

    R = np.array(rows)
    print("\n step | cube z | 指令(原始->平滑) | 实际 | 方块在site系 x,y,z(mm)"
          " | 接触 法向力(N) | wrist_roll")
    for r in R[::15]:
        print(f"{int(r[0]):5d} | {r[1]:6.4f} | {r[4]:6.1f}->{r[2]:6.1f} | {r[3]:6.1f} | "
              f"{r[5]*1000:6.1f} {r[6]*1000:6.1f} {r[7]*1000:6.1f} | {int(r[8]):2d} {r[9]:6.1f} | {r[10]:6.1f}")
    print(f"\n方块最高 z = {R[:,1].max():.4f} m")
    print(f"抬起(>0.05) 于 step {lifted_at} | 掉回(<0.03) 于 step {dropped_at}")
    if lifted_at is not None and dropped_at is not None:
        seg = R[lifted_at:dropped_at + 1]
        print("抬起→掉落期间：夹爪指令 %.1f~%.1f | 实际 %.1f~%.1f° | 方块在site系 z %.1f~%.1fmm | "
              "接触数 %d~%d | 法向力 %.1f~%.1fN"
              % (seg[:,2].min(), seg[:,2].max(), seg[:,3].min(), seg[:,3].max(),
                 seg[:,7].min() * 1000, seg[:,7].max() * 1000,
                 seg[:,8].min(), seg[:,8].max(), seg[:,9].min(), seg[:,9].max()))
        print("\n掉落前后逐步（step %d..%d）：" % (dropped_at - 6, dropped_at + 4))
        for r in R[max(0, dropped_at - 6):dropped_at + 5]:
            print(f"{int(r[0]):5d} | z={r[1]:.4f} | grip cmd={r[2]:6.1f} act={r[3]:6.1f} | "
                  f"rel=({r[5]*1000:5.1f},{r[6]*1000:5.1f},{r[7]*1000:5.1f})mm | "
                  f"接触 {int(r[8])} 力 {r[9]:5.1f}N | roll {r[10]:5.1f}")
    np.savez(ROOT / "logs" / "diagnostics" / "pick_trace.npz", rows=R)


if __name__ == "__main__":
    main()
