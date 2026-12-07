r"""保持失败诊断：多回合对比「抓住保持」与「滑脱」，定位是夹偏、接触几何还是手臂运动。

用法：
    python logs/diagnostics/hold_probe.py --checkpoint outputs/.../pretrained_model \
        --episodes 8 --seed 11 --max-seconds 15
    python logs/diagnostics/hold_probe.py --checkpoint ... --episodes 8 --freeze

每回合记录：
    - 首次抬起时的方块位置（夹爪 site 系，x=接近方向, y=侧向, z=开合方向）
    - 夹爪指令/实际角度、指垫接触数、法向力
    - 抬起后的手臂角速度、方块速度
    - 是否保持到结束、滑脱时刻
输出：逐回合表 + 保持/滑脱两组均值对比 + 相关性摘要。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

import sim_so101 as S  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None, help="默认自动加载 BEST/latest")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-seconds", type=float, default=15.0)
    ap.add_argument("--freeze", action="store_true", help="抬起后冻结手臂（模拟 GUI 的抓取锁定）")
    ap.add_argument("--out", default="logs/diagnostics/hold_probe.json")
    args = ap.parse_args()

    checkpoint = Path(args.checkpoint) if args.checkpoint else S.find_latest_checkpoint()
    model = mujoco.MjModel.from_xml_path(str(S.build_scene()))
    data = mujoco.MjData(model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, pre, post = S.load_policy(device, checkpoint)
    renderer = mujoco.Renderer(model, height=S.CAM_H, width=S.CAM_W)

    n = min(S.N_JOINTS, model.nu, model.nq)
    spc = max(1, int(round((1.0 / S.CONTROL_HZ) / model.opt.timestep)))
    smoother = S.ActionSmoother(n)
    rng = np.random.default_rng(args.seed)

    cube_id = model.body("red_cube").id
    site_id = model.site("gripperframe").id
    cube_gid = model.geom("red_cube_geom").id
    pad_gids = {model.geom("pad_fixed").id, model.geom("pad_moving").id}
    hold_thr = S.HOLD_LIFT_Z - 0.005
    max_steps = int(args.max_seconds * S.CONTROL_HZ)

    print(f"checkpoint: {checkpoint}\n冻结模式: {args.freeze} | 回合: {args.episodes} | "
          f"seed={args.seed} | max_seconds={args.max_seconds:g}", flush=True)

    rows = []
    for ep in range(args.episodes):
        cube_xy = (float(rng.uniform(*S.CUBE_X)), float(rng.uniform(*S.CUBE_Y)))
        S.reset_episode(model, data, cube_xy)
        policy.reset()
        smoother.reset()
        freeze_ctrl = None
        lift_step = -1
        drop_step = -1
        grasp_rel = None
        grasp_grip_cmd = grasp_grip_act = grasp_contacts = grasp_force = 0.0
        grasp_qvel_arm = grasp_cube_speed = 0.0
        prev_rel = None
        max_z = 0.0
        for i in range(max_steps):
            frames = S.render_cams(renderer, data)
            obs = S.build_obs(policy, frames, data.qpos[:n].copy(), S.INITIAL_TASK)
            batch = pre(obs)
            with torch.inference_mode():
                raw = post(policy.select_action(batch)).squeeze(0).cpu().numpy()
            cmd = smoother(raw)
            ctrl = np.clip(np.deg2rad(cmd[:n]),
                           model.actuator_ctrlrange[:n, 0],
                           model.actuator_ctrlrange[:n, 1])
            data.ctrl[:n] = freeze_ctrl if freeze_ctrl is not None else ctrl
            for _ in range(spc):
                mujoco.mj_step(model, data)

            cz = float(data.xpos[cube_id][2])
            max_z = max(max_z, cz)
            rel = data.site_xmat[site_id].reshape(3, 3).T @ (data.xpos[cube_id] - data.site_xpos[site_id])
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

            if lift_step < 0 and cz > S.HOLD_LIFT_Z:
                lift_step = i
                grasp_rel = rel.copy()
                grasp_grip_cmd = float(cmd[S.GRIPPER_IDX])
                grasp_grip_act = float(np.rad2deg(data.qpos[S.GRIPPER_IDX]))
                grasp_contacts = n_contact
                grasp_force = fn_sum
                grasp_qvel_arm = float(np.linalg.norm(np.rad2deg(data.qvel[:S.GRIPPER_IDX])))
                grasp_cube_speed = float(np.linalg.norm(data.qvel[6:9]))
                if args.freeze:
                    freeze_ctrl = data.qpos[:n].copy()
                    freeze_ctrl[S.GRIPPER_IDX] = ctrl[S.GRIPPER_IDX]

            if lift_step >= 0 and drop_step < 0 and cz < 0.03:
                drop_step = i

            prev_rel = rel

        end_z = float(data.xpos[cube_id][2])
        held = lift_step >= 0 and end_z > hold_thr
        row = {
            "ep": ep + 1,
            "cube_xy": [round(cube_xy[0], 4), round(cube_xy[1], 4)],
            "lift_step": lift_step,
            "drop_step": drop_step,
            "max_z": round(max_z, 4),
            "end_z": round(end_z, 4),
            "held": bool(held),
            "site_x_mm": round(float(grasp_rel[0]) * 1000, 1) if grasp_rel is not None else None,
            "site_y_mm": round(float(grasp_rel[1]) * 1000, 1) if grasp_rel is not None else None,
            "site_z_mm": round(float(grasp_rel[2]) * 1000, 1) if grasp_rel is not None else None,
            "grip_cmd_deg": round(grasp_grip_cmd, 1),
            "grip_act_deg": round(grasp_grip_act, 1),
            "contacts": grasp_contacts,
            "normal_N": round(grasp_force, 1),
            "arm_speed_deg_s": round(grasp_qvel_arm, 1),
            "cube_speed_m_s": round(grasp_cube_speed, 3),
        }
        rows.append(row)
        print(f"第 {ep + 1}/{args.episodes} 条：xy=({cube_xy[0]:.3f},{cube_xy[1]:+.3f}) "
              f"抬起step={lift_step} 最高z={max_z:.3f} 结束z={end_z:.3f} "
              f"{'保持' if held else '滑脱'} | site系=({row['site_x_mm']},{row['site_y_mm']},{row['site_z_mm']})mm "
              f"夹爪cmd={row['grip_cmd_deg']}° act={row['grip_act_deg']}° "
              f"接触{row['contacts']} 力{row['normal_N']}N", flush=True)

    held_rows = [r for r in rows if r["held"]]
    drop_rows = [r for r in rows if r["lift_step"] >= 0 and not r["held"]]
    no_lift = [r for r in rows if r["lift_step"] < 0]
    print(f"\n结果：保持 {len(held_rows)}/{len(rows)}，抬起后滑脱 {len(drop_rows)}，未抬起 {len(no_lift)}")
    if args.freeze:
        print("（冻结模式：抬起后手臂关节固定，若仍滑脱 => 抓取几何/接触问题，而非手臂运动）")

    def agg(rs: list[dict], key: str) -> str:
        vals = [r[key] for r in rs if r.get(key) is not None]
        if not vals:
            return "-"
        return f"{np.mean(vals):+.1f}±{np.std(vals):.1f}"

    print("\n分组均值（site 系单位 mm，力 N，角度 deg）：")
    for label, rs in (("保持", held_rows), ("滑脱", drop_rows), ("未抬起", no_lift)):
        print(f"  {label:4s} n={len(rs):2d} | site_x {agg(rs, 'site_x_mm')} | "
              f"site_y {agg(rs, 'site_y_mm')} | site_z {agg(rs, 'site_z_mm')} | "
              f"夹爪cmd {agg(rs, 'grip_cmd_deg')} | 接触 {agg(rs, 'contacts')} | "
              f"法向力 {agg(rs, 'normal_N')} | 手臂速度 {agg(rs, 'arm_speed_deg_s')}")

    if held_rows and drop_rows:
        hx = [r["site_x_mm"] for r in held_rows if r["site_x_mm"] is not None]
        dx = [r["site_x_mm"] for r in drop_rows if r["site_x_mm"] is not None]
        if hx and dx:
            print(f"\nsite_x 对比：保持 {np.mean(hx):+.1f}mm vs 滑脱 {np.mean(dx):+.1f}mm"
                  f"（越接近 0 越居中；>+10mm 表示夹在指垫前缘）")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "checkpoint": str(checkpoint),
        "freeze": args.freeze,
        "seed": args.seed,
        "max_seconds": args.max_seconds,
        "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n明细已写入 {out}")


if __name__ == "__main__":
    main()
