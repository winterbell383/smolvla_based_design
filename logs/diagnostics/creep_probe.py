r"""蠕滑诊断：抬起后长时间（默认 60s）记录方块相对指垫/夹爪 site 的慢速位移。

用途：区分三种「缓慢下滑」根因
  1. 接触滑动 —— 方块相对固定指垫持续移动（贴面滑动 / 走位）；
  2. 手臂下沉 —— site 和方块一起下降（位置伺服/重力）；
  3. 姿态漂移 —— 方块相对指垫转动（楔形走位），平动很小但角速度持续。

用法：
    python logs/diagnostics/creep_probe.py --freeze --max-seconds 60 --episodes 1
    python logs/diagnostics/creep_probe.py --max-seconds 60 --episodes 1          # 闭环
    python logs/diagnostics/creep_probe.py --freeze --noslip 20 --label noslip20
    python logs/diagnostics/creep_probe.py --freeze --cone elliptic --iters 200
    python logs/diagnostics/creep_probe.py --freeze --condim 4 --pad-tilt-deg -15
    python logs/diagnostics/creep_probe.py --freeze --force 2.0 --pad-friction 8

注意：--max-seconds 是整条 episode 的时长（从 reset 开始，含抓取阶段），实际
保持窗口约为 max_seconds 减去抬起所需时间（通常 7~9s）。

输出：
    - 控制台：抬起后每 10s 的方块 z / 相对指垫位置 / 角速度 / 接触法向力
    - logs/diagnostics/creep_<label>.npz：逐控制步轨迹
    - logs/diagnostics/creep_results.jsonl：一行摘要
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

import sim_scene as SC  # noqa: E402
import sim_so101 as S  # noqa: E402

PAD_NAMES = ("pad_fixed", "pad_moving")


def _rotate_quat(model: mujoco.MjModel, gid: int, axis: np.ndarray, deg: float) -> None:
    qrot = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qrot, axis, np.deg2rad(deg))
    qnew = np.zeros(4)
    mujoco.mju_mulQuat(qnew, model.geom_quat[gid], qrot)
    model.geom_quat[gid] = qnew


def _contact_stats(model: mujoco.MjModel, data: mujoco.MjData,
                   cube_gid: int, pad_gids: tuple[int, int]) -> tuple[int, float, float, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """返回 (接触数, 法向力合计, 切向力合计, 平均接触点世界系,
    固定垫平均法向世界系, 可动垫平均法向世界系, 固定垫最大穿透, 可动垫最大穿透)。

    法向必须按垫片分开统计：两块垫片的法向相反，合并求平均会相互抵消。
    穿透取 contact.dist 的负值（MuJoCo 软接触允许少量负距离）。
    """
    n = 0
    fn = 0.0
    ft = 0.0
    pts: list[np.ndarray] = []
    normals_fixed: list[np.ndarray] = []
    normals_moving: list[np.ndarray] = []
    pen_fixed = 0.0
    pen_moving = 0.0
    force = np.zeros(6)
    for c in range(data.ncon):
        con = data.contact[c]
        pair = {int(con.geom1), int(con.geom2)}
        if cube_gid not in pair or not (pair & set(pad_gids)):
            continue
        mujoco.mj_contactForce(model, data, c, force)
        n += 1
        fn += abs(float(force[0]))
        ft += float(np.hypot(force[1], force[2]))
        pts.append(np.array(con.pos, dtype=float))
        normal = np.array(con.frame[:3], dtype=float)
        dist = float(con.dist)
        if pad_gids[0] in pair:
            normals_fixed.append(normal)
            pen_fixed = max(pen_fixed, -dist)
        if pad_gids[1] in pair:
            normals_moving.append(normal)
            pen_moving = max(pen_moving, -dist)
    mean_fixed = np.mean(normals_fixed, axis=0) if normals_fixed else np.zeros(3)
    mean_moving = np.mean(normals_moving, axis=0) if normals_moving else np.zeros(3)
    mean_pt = np.mean(pts, axis=0) if pts else np.zeros(3)
    return n, fn, ft, mean_pt, mean_fixed, mean_moving, pen_fixed, pen_moving


def _box_overlap_depth(model: mujoco.MjModel, data: mujoco.MjData,
                       a_gid: int, b_gid: int) -> float:
    """几何 A 的 8 个角点有多少落进几何 B 的盒体（正值=可见穿模深度，米）。

    只适用于 box 类型；返回最大 '角点-B 表面' 深度，没有重叠则为 0。
    """
    Ra = data.geom_xmat[a_gid].reshape(3, 3)
    Rb = data.geom_xmat[b_gid].reshape(3, 3)
    pa = data.geom_xpos[a_gid]
    pb = data.geom_xpos[b_gid]
    ha = model.geom_size[a_gid]
    hb = model.geom_size[b_gid]
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    corners = pa + (signs * ha) @ Ra.T
    local = (corners - pb) @ Rb
    inside = np.all(np.abs(local) < hb, axis=1)
    if not inside.any():
        return 0.0
    depths = np.min(hb - np.abs(local[inside]), axis=1)
    return float(depths.max())


def _linear_rate(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """对每个分量拟合 y = a*t+b，返回斜率（单位/秒）。"""
    if len(t) < 2:
        return np.zeros_like(y[0])
    A = np.stack([t, np.ones_like(t)], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cube-x", type=float, default=None, help="固定方块 x（默认按 seed 随机）")
    ap.add_argument("--cube-y", type=float, default=None, help="固定方块 y（默认按 seed 随机）")
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--freeze", action="store_true", help="抬起稳定后冻结手臂指令（模拟 GUI 抓取锁定）")
    ap.add_argument("--confirm-steps", type=int, default=S.HOLD_CONFIRM_STEPS,
                    help="抬起后连续确认步数，和 GUI HOLD_CONFIRM_STEPS 一致")
    ap.add_argument("--noslip", type=int, default=None, help="model.opt.noslip_iterations")
    ap.add_argument("--iters", type=int, default=None, help="model.opt.iterations")
    ap.add_argument("--cone", choices=("pyramidal", "elliptic"), default=None)
    ap.add_argument("--impratio", type=float, default=None)
    ap.add_argument("--condim", type=int, default=None, help="覆盖方块和两块垫片的 condim")
    ap.add_argument("--pad-tilt-deg", type=float, default=None,
                    help="在当前场景基础上再旋转可动垫的角度（度）")
    ap.add_argument("--force", type=float, default=None, help="夹爪力矩上限 N·m")
    ap.add_argument("--pad-friction", type=float, default=None)
    ap.add_argument("--cube-friction", type=float, default=None)
    ap.add_argument("--solref", type=str, default=None,
                    help="覆盖方块+垫片 solref，如 '0.002 1' 或直接刚度 '-100000 -1000'")
    ap.add_argument("--solimp", type=str, default=None,
                    help="覆盖方块+垫片 solimp，如 '0.99 0.999 0.0001'")
    ap.add_argument("--timestep", type=float, default=None, help="覆盖 model.opt.timestep")
    ap.add_argument("--micro-seconds", type=float, default=0.0,
                    help="抬起后额外按物理步（500Hz）记录 N 秒，用于分析高频抽搐")
    ap.add_argument("--smooth-alpha", type=float, default=S.SMOOTH_ALPHA)
    ap.add_argument("--gripper-slew", type=float, default=S.GRIPPER_SLEW_DEG)
    ap.add_argument("--joint-slew", type=float, default=S.JOINT_SLEW_DEG)
    ap.add_argument("--arm-kp", type=float, default=None, help="覆盖前 5 个手臂位置执行器 kp")
    ap.add_argument("--arm-kv", type=float, default=None, help="覆盖前 5 个手臂位置执行器 kv（阻尼）")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="logs/diagnostics/creep_results.jsonl")
    ap.add_argument("--trace-dir", default="logs/diagnostics")
    args = ap.parse_args()

    checkpoint = Path(args.checkpoint) if args.checkpoint else S.find_latest_checkpoint()
    model = mujoco.MjModel.from_xml_path(str(S.build_scene()))
    data = mujoco.MjData(model)

    # ---- 模型改动（只影响本次进程）----
    if args.noslip is not None:
        model.opt.noslip_iterations = args.noslip
    if args.iters is not None:
        model.opt.iterations = args.iters
    if args.cone is not None:
        model.opt.cone = (mujoco.mjtCone.mjCONE_ELLIPTIC if args.cone == "elliptic"
                          else mujoco.mjtCone.mjCONE_PYRAMIDAL)
    if args.impratio is not None:
        model.opt.impratio = args.impratio
    if args.condim is not None:
        for name in ("red_cube_geom", *PAD_NAMES):
            model.geom_condim[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)] = args.condim
    if args.pad_tilt_deg is not None:
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_moving")
        _rotate_quat(model, g, np.array([0.0, -1.0, 0.0]), args.pad_tilt_deg)
        print(f"可动垫额外旋转 {args.pad_tilt_deg:g}°", flush=True)
    if args.force is not None:
        model.actuator_forcerange[S.GRIPPER_IDX] = [-args.force, args.force]
        print(f"夹爪力矩上限 -> ±{args.force:g} N·m", flush=True)
    if args.pad_friction is not None:
        for name in PAD_NAMES:
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            model.geom_friction[g, 0] = args.pad_friction
    if args.cube_friction is not None:
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "red_cube_geom")
        model.geom_friction[g, 0] = args.cube_friction
    if args.solref is not None:
        vals = np.array([float(v) for v in args.solref.replace(",", " ").split()])
        for name in ("red_cube_geom", *PAD_NAMES):
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            model.geom_solref[g, :len(vals)] = vals
        print(f"solref -> {vals.tolist()}", flush=True)
    if args.solimp is not None:
        vals = np.array([float(v) for v in args.solimp.replace(",", " ").split()])
        for name in ("red_cube_geom", *PAD_NAMES):
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            model.geom_solimp[g, :len(vals)] = vals
        print(f"solimp -> {vals.tolist()}", flush=True)
    if args.timestep is not None:
        model.opt.timestep = args.timestep
        print(f"timestep -> {args.timestep:g}", flush=True)
    if args.arm_kp is not None or args.arm_kv is not None:
        for i in range(min(S.GRIPPER_IDX, model.nu)):
            kp = args.arm_kp if args.arm_kp is not None else float(model.actuator_gainprm[i, 0])
            kv = args.arm_kv if args.arm_kv is not None else float(-model.actuator_biasprm[i, 2])
            model.actuator_gainprm[i, 0] = kp
            model.actuator_biasprm[i, 1] = -kp
            model.actuator_biasprm[i, 2] = -kv
        print(f"arm kp/kv -> {kp:g}/{kv:g}", flush=True)

    tilt_extra = float(args.pad_tilt_deg) if args.pad_tilt_deg is not None else 0.0
    tilt_total = SC.PAD_MOVING_TILT_DEG + tilt_extra
    label = args.label or (
        f"{'freeze' if args.freeze else 'closed'}_"
        f"noslip{model.opt.noslip_iterations}_it{model.opt.iterations}_"
        f"cone{'E' if model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else 'P'}_"
        f"dim{int(model.geom_condim[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'pad_fixed')])}_"
        f"F{model.actuator_forcerange[S.GRIPPER_IDX, 1]:g}_"
        f"tilt{tilt_total:+g}_{args.max_seconds:g}s"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, pre, post = S.load_policy(device, checkpoint)
    renderer = mujoco.Renderer(model, height=S.CAM_H, width=S.CAM_W)

    n = min(S.N_JOINTS, model.nu, model.nq)
    spc = max(1, int(round((1.0 / S.CONTROL_HZ) / model.opt.timestep)))
    smoother = S.ActionSmoother(n, args.smooth_alpha, args.gripper_slew, args.joint_slew)
    rng = np.random.default_rng(args.seed)

    cube_id = model.body("red_cube").id
    site_id = model.site("gripperframe").id
    cube_gid = model.geom("red_cube_geom").id
    pad_gids = (model.geom("pad_fixed").id, model.geom("pad_moving").id)
    pad_fixed_gid, pad_moving_gid = pad_gids
    _vis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_moving_visual")
    pad_visual_gid = _vis_id if _vis_id >= 0 else None
    jnt = model.joint("red_cube_joint")
    dof0, qadr = int(jnt.dofadr[0]), int(jnt.qposadr[0])
    max_steps = int(args.max_seconds * S.CONTROL_HZ)
    micro_steps = int(round(args.micro_seconds / model.opt.timestep)) if args.micro_seconds > 0 else 0

    print(f"checkpoint={checkpoint}\nlabel={label} freeze={args.freeze} eps={args.episodes} "
          f"seed={args.seed} max={args.max_seconds:g}s", flush=True)
    print(f"opt: noslip={model.opt.noslip_iterations} iters={model.opt.iterations} "
          f"cone={model.opt.cone} impratio={model.opt.impratio:g} "
          f"condim={int(model.geom_condim[cube_gid])} "
          f"grip_forcerange=±{model.actuator_forcerange[S.GRIPPER_IDX, 1]:g}N·m", flush=True)

    summaries = []
    for ep in range(args.episodes):
        if args.cube_x is not None or args.cube_y is not None:
            cube_xy = (args.cube_x if args.cube_x is not None else float(SC.CUBE_POS[0]),
                       args.cube_y if args.cube_y is not None else float(SC.CUBE_POS[1]))
        else:
            cube_xy = (float(rng.uniform(*S.CUBE_X)), float(rng.uniform(*S.CUBE_Y)))
        S.reset_episode(model, data, cube_xy)
        policy.reset()
        smoother.reset()
        lift_step = -1
        freeze_ctrl = None
        streak = 0
        trace = {k: [] for k in (
            "t", "cube_z", "cube_pos", "cube_quat", "cube_vel", "cube_omega",
            "site_z", "rel_site", "rel_pad_fixed", "rel_pad_moving",
            "ctrl", "qpos", "qvel", "grip_force", "ncon", "fn", "ft",
            "contact_point", "contact_normal_fixed", "contact_normal_moving", "site_pos",
            "pen_fixed", "pen_moving", "ov_cube_fixed", "ov_cube_moving",
            "ov_cube_visual", "ov_pad_visual_in_cube", "vis_dist",
            "micro_t", "micro_cube_pos", "micro_cube_quat", "micro_cube_vel",
            "micro_cube_omega", "micro_qpos", "micro_qvel", "micro_grip_force",
            "micro_fn", "micro_ncon", "micro_pen_fixed", "micro_pen_moving",
            "pre_t", "pre_cmd", "pre_qpos", "pre_qvel", "pre_cube_z",
        )}
        t0 = 0.0
        for i in range(max_steps):
            do_policy = freeze_ctrl is None or not args.freeze
            if do_policy:
                frames = S.render_cams(renderer, data)
                obs = S.build_obs(policy, frames, data.qpos[:n].copy(), S.INITIAL_TASK)
                batch = pre(obs)
                with torch.inference_mode():
                    raw = post(policy.select_action(batch)).squeeze(0).cpu().numpy()
                cmd = smoother(raw)
                target = np.clip(np.deg2rad(cmd[:n]),
                                 model.actuator_ctrlrange[:n, 0],
                                 model.actuator_ctrlrange[:n, 1])
            else:
                target = freeze_ctrl

            data.ctrl[:n] = target
            for _ in range(spc):
                mujoco.mj_step(model, data)
                if micro_steps and lift_step >= 0 and len(trace["micro_t"]) < micro_steps:
                    m_ncon, m_fn, _, _, _, _, m_penf, m_penm = _contact_stats(
                        model, data, cube_gid, pad_gids)
                    trace["micro_t"].append(float(data.time))
                    trace["micro_cube_pos"].append(data.xpos[cube_id].copy())
                    trace["micro_cube_quat"].append(data.qpos[qadr:qadr + 4].copy())
                    trace["micro_cube_vel"].append(data.qvel[dof0:dof0 + 3].copy())
                    trace["micro_cube_omega"].append(data.qvel[dof0 + 3:dof0 + 6].copy())
                    trace["micro_qpos"].append(np.array(data.qpos[:n]).copy())
                    trace["micro_qvel"].append(np.array(data.qvel[:n]).copy())
                    trace["micro_grip_force"].append(float(data.actuator_force[S.GRIPPER_IDX]))
                    trace["micro_fn"].append(m_fn)
                    trace["micro_ncon"].append(m_ncon)
                    trace["micro_pen_fixed"].append(m_penf)
                    trace["micro_pen_moving"].append(m_penm)

            cz = float(data.xpos[cube_id][2])
            if lift_step < 0:
                trace["pre_t"].append(i / S.CONTROL_HZ)
                trace["pre_cmd"].append(np.asarray(cmd, dtype=float).copy())
                trace["pre_qpos"].append(np.array(data.qpos[:n]).copy())
                trace["pre_qvel"].append(np.array(data.qvel[:n]).copy())
                trace["pre_cube_z"].append(cz)
                if cz > S.HOLD_LIFT_Z:
                    streak += 1
                    if streak >= args.confirm_steps:
                        lift_step = i
                        t0 = i / S.CONTROL_HZ
                        if args.freeze:
                            freeze_ctrl = data.qpos[:n].copy()
                            freeze_ctrl[S.GRIPPER_IDX] = target[S.GRIPPER_IDX]
                            print(f"  第{ep + 1}条：抬起并锁定（step {i}, z={cz:.3f}）", flush=True)
                else:
                    streak = 0
                continue

            if args.freeze and freeze_ctrl is None:
                continue

            t = i / S.CONTROL_HZ - t0
            Rf = data.geom_xmat[pad_fixed_gid].reshape(3, 3)
            Rm = data.geom_xmat[pad_moving_gid].reshape(3, 3)
            Rs = data.site_xmat[site_id].reshape(3, 3)
            cp = data.xpos[cube_id].copy()
            sp = data.site_xpos[site_id].copy()
            ncon, fn, ft, cpt, cnrm_fixed, cnrm_moving, pen_fixed, pen_moving = _contact_stats(
                model, data, cube_gid, pad_gids)
            ov_cube_fixed = _box_overlap_depth(model, data, cube_gid, pad_fixed_gid)
            ov_cube_moving = _box_overlap_depth(model, data, cube_gid, pad_moving_gid)
            if pad_visual_gid is not None:
                ov_cube_visual = _box_overlap_depth(model, data, cube_gid, pad_visual_gid)
                ov_pad_visual_in_cube = _box_overlap_depth(model, data, pad_visual_gid, cube_gid)
                vis_dist = float(mujoco.mj_geomDistance(
                    model, data, cube_gid, pad_visual_gid, 0.02, np.zeros(6)))
            else:
                ov_cube_visual = ov_pad_visual_in_cube = 0.0
                vis_dist = 0.02
            trace["t"].append(t)
            trace["cube_z"].append(cz)
            trace["cube_pos"].append(cp)
            trace["cube_quat"].append(data.qpos[qadr:qadr + 4].copy())
            trace["cube_vel"].append(data.qvel[dof0:dof0 + 3].copy())
            trace["cube_omega"].append(data.qvel[dof0 + 3:dof0 + 6].copy())
            trace["site_z"].append(float(sp[2]))
            trace["site_pos"].append(sp)
            trace["rel_site"].append(Rs.T @ (cp - sp))
            trace["rel_pad_fixed"].append(Rf.T @ (cp - data.geom_xpos[pad_fixed_gid]))
            trace["rel_pad_moving"].append(Rm.T @ (cp - data.geom_xpos[pad_moving_gid]))
            trace["ctrl"].append(np.array(data.ctrl[:n]).copy())
            trace["qpos"].append(np.array(data.qpos[:n]).copy())
            trace["qvel"].append(np.array(data.qvel[:n]).copy())
            trace["grip_force"].append(float(data.actuator_force[S.GRIPPER_IDX]))
            trace["ncon"].append(ncon)
            trace["fn"].append(fn)
            trace["ft"].append(ft)
            trace["contact_point"].append(cpt)
            trace["contact_normal_fixed"].append(cnrm_fixed)
            trace["contact_normal_moving"].append(cnrm_moving)
            trace["pen_fixed"].append(pen_fixed)
            trace["pen_moving"].append(pen_moving)
            trace["ov_cube_fixed"].append(ov_cube_fixed)
            trace["ov_cube_moving"].append(ov_cube_moving)
            trace["ov_cube_visual"].append(ov_cube_visual)
            trace["ov_pad_visual_in_cube"].append(ov_pad_visual_in_cube)
            trace["vis_dist"].append(vis_dist)

        if lift_step < 0:
            print(f"  第{ep + 1}条：未抬起，跳过（xy={cube_xy}）", flush=True)
            summaries.append({"label": label, "ep": ep + 1, "cube_xy": cube_xy,
                              "lifted": False, "freeze": args.freeze,
                              "max_seconds": args.max_seconds})
            continue

        arr = {k: np.asarray(v) for k, v in trace.items() if v}
        out_npz = Path(args.trace_dir) / f"creep_{label}_ep{ep + 1}.npz"
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, **arr)

        t = arr["t"]
        half = t >= (t[-1] / 2)
        rel = arr["rel_pad_fixed"]
        v_rel = _linear_rate(t[half], rel[half])
        v_world = _linear_rate(t[half], arr["cube_pos"][half])
        v_site = _linear_rate(t[half], arr["site_pos"][half])
        omega = np.linalg.norm(arr["cube_omega"][half], axis=1)
        # 世界系竖向速度（z 负值代表下滑）
        vz = float(v_world[2])
        # 固定垫局部 x 近似接近方向（朝下），+x 增大 = 相对垫片下滑
        slide_x = float(v_rel[0])
        end_z = float(arr["cube_z"][-1])
        start_z = float(arr["cube_z"][0])
        print(f"  第{ep + 1}条：xy=({cube_xy[0]:.3f},{cube_xy[1]:+.3f}) "
              f"{arr['t'][-1]:.0f}s 内 z {start_z:.4f}->{end_z:.4f} "
              f"(vz={vz * 1000:+.2f} mm/s) | 相对固定垫 x {rel[0, 0] * 1000:+.1f}->{rel[-1, 0] * 1000:+.1f}mm "
              f"(vx={slide_x * 1000:+.2f} mm/s) | site vz={v_site[2] * 1000:+.2f} mm/s | "
              f"|ω|={omega.mean():.3f} rad/s | 接触{int(np.round(arr['ncon'].mean()))} "
              f"FN={arr['fn'].mean():.1f}N FT={arr['ft'].mean():.1f}N", flush=True)
        print(f"    相对垫片速度(mm/s): x={v_rel[0] * 1000:+.2f} y={v_rel[1] * 1000:+.2f} "
              f"z={v_rel[2] * 1000:+.2f} | 相对 site 速度(mm/s): "
              f"{_linear_rate(t[half], arr['rel_site'][half]) * 1000}", flush=True)
        print(f"    穿透(mm) fixed mean/max={arr['pen_fixed'].mean() * 1000:.2f}/"
              f"{arr['pen_fixed'].max() * 1000:.2f} moving mean/max={arr['pen_moving'].mean() * 1000:.2f}/"
              f"{arr['pen_moving'].max() * 1000:.2f} | 方块角点进垫片(mm) fixed max="
              f"{arr['ov_cube_fixed'].max() * 1000:.2f} moving max={arr['ov_cube_moving'].max() * 1000:.2f} "
              f"| 视觉垫穿模(mm) cube-in-visual max={arr['ov_cube_visual'].max() * 1000:.2f} "
              f"visual-in-cube max={arr['ov_pad_visual_in_cube'].max() * 1000:.2f} "
              f"geomDist min={arr['vis_dist'].min() * 1000:.2f}",
              flush=True)
        micro = {}
        if micro_steps and len(arr.get("micro_t", [])) > 2:
            mt = arr["micro_t"]
            dt = float(np.median(np.diff(mt))) or model.opt.timestep
            mp = arr["micro_cube_pos"]
            dev = mp - mp.mean(axis=0)
            omega = np.linalg.norm(arr["micro_cube_omega"], axis=1)
            mq = arr["micro_qvel"]
            arm_rms = float(np.rad2deg(np.sqrt(np.mean(mq[:, :S.GRIPPER_IDX] ** 2))))
            grip_rms = float(np.rad2deg(np.sqrt(np.mean(mq[:, S.GRIPPER_IDX] ** 2))))
            mz = mp[:, 2] - mp[:, 2].mean()
            amp = np.abs(np.fft.rfft(mz))
            freqs = np.fft.rfftfreq(len(mz), dt)
            peak_hz = float(freqs[np.argmax(amp[1:]) + 1]) if len(amp) > 1 else 0.0
            micro = {
                "micro_len": int(len(mt)),
                "micro_cube_dev_max_mm": round(float(np.linalg.norm(dev, axis=1).max()) * 1000, 3),
                "micro_z_p2p_mm": round(float(np.ptp(mp[:, 2])) * 1000, 3),
                "micro_omega_max": round(float(omega.max()), 3),
                "micro_omega_mean": round(float(omega.mean()), 3),
                "micro_arm_qvel_rms_deg_s": round(arm_rms, 3),
                "micro_grip_qvel_rms_deg_s": round(grip_rms, 3),
                "micro_z_peak_hz": round(peak_hz, 2),
                "micro_fn_p2p_n": round(float(np.ptp(arr["micro_fn"])), 3),
            }
            print(f"    微步({len(mt)} 步 @{1 / dt:.0f}Hz): 方块偏移max="
                  f"{micro['micro_cube_dev_max_mm']:.3f}mm z峰峰={micro['micro_z_p2p_mm']:.3f}mm "
                  f"|ω|max={micro['micro_omega_max']:.2f} mean={micro['micro_omega_mean']:.3f}rad/s "
                  f"z主频={micro['micro_z_peak_hz']:.1f}Hz | 手臂qvel RMS={arm_rms:.2f}°/s "
                  f"夹爪qvel RMS={grip_rms:.2f}°/s | FN峰峰={micro['micro_fn_p2p_n']:.2f}N",
                  flush=True)
        pre_metrics = {}
        if len(arr.get("pre_cmd", [])) > 2:
            pc = arr["pre_cmd"]
            pv = arr["pre_qvel"]
            dcmd = np.diff(pc, axis=0)
            arm_dcmd = np.abs(dcmd[:, :S.GRIPPER_IDX])
            acc = np.abs(np.diff(pv[:, :S.GRIPPER_IDX], axis=0)) * S.CONTROL_HZ
            sign = np.sign(dcmd[:, :S.GRIPPER_IDX])
            reversals = int(((sign[1:] * sign[:-1]) < 0).sum())
            pre_metrics = {
                "pre_steps": int(len(pc)),
                "pre_arm_dcmd_max_deg": round(float(arm_dcmd.max()), 2),
                "pre_arm_dcmd_p95_deg": round(float(np.percentile(arm_dcmd, 95)), 2),
                "pre_arm_qvel_max_deg_s": round(
                    float(np.abs(pv[:, :S.GRIPPER_IDX]).max() * 180 / np.pi), 1),
                "pre_arm_accel_max_deg_s2": round(float(acc.max() * 180 / np.pi), 1),
                "pre_grip_dcmd_max_deg": round(float(np.abs(dcmd[:, S.GRIPPER_IDX]).max()), 2),
                "pre_arm_reversals": reversals,
            }
            print(f"    抓取前{len(pc)}步: 手臂 Δcmd max={pre_metrics['pre_arm_dcmd_max_deg']:.2f}° "
                  f"p95={pre_metrics['pre_arm_dcmd_p95_deg']:.2f}° | qvel max="
                  f"{pre_metrics['pre_arm_qvel_max_deg_s']:.1f}°/s | 加速度 max="
                  f"{pre_metrics['pre_arm_accel_max_deg_s2']:.0f}°/s^2 | 换向 {reversals} 次 | "
                  f"夹爪 Δcmd max={pre_metrics['pre_grip_dcmd_max_deg']:.2f}°", flush=True)

        summary = {
            "label": label, "ep": ep + 1, "cube_xy": cube_xy, "lifted": True,
            "checkpoint": str(checkpoint),
            "freeze": args.freeze, "max_seconds": args.max_seconds,
            "scene_pad_tilt_deg": SC.PAD_MOVING_TILT_DEG,
            "extra_pad_tilt_deg": tilt_extra,
            "start_z": round(start_z, 4), "end_z": round(end_z, 4),
            "vz_mm_s": round(vz * 1000, 3),
            "slide_x_mm_s": round(slide_x * 1000, 3),
            "site_vz_mm_s": round(float(v_site[2]) * 1000, 3),
            "omega_mean": round(float(omega.mean()), 4),
            "fn_mean": round(float(arr["fn"].mean()), 2),
            "ft_mean": round(float(arr["ft"].mean()), 2),
            "ncon_mean": round(float(arr["ncon"].mean()), 2),
            "pen_fixed_mean_mm": round(float(arr["pen_fixed"].mean()) * 1000, 3),
            "pen_fixed_max_mm": round(float(arr["pen_fixed"].max()) * 1000, 3),
            "pen_moving_mean_mm": round(float(arr["pen_moving"].mean()) * 1000, 3),
            "pen_moving_max_mm": round(float(arr["pen_moving"].max()) * 1000, 3),
            "ov_cube_fixed_max_mm": round(float(arr["ov_cube_fixed"].max()) * 1000, 3),
            "ov_cube_moving_max_mm": round(float(arr["ov_cube_moving"].max()) * 1000, 3),
            "ov_cube_visual_max_mm": round(float(arr["ov_cube_visual"].max()) * 1000, 3),
            "ov_pad_visual_in_cube_max_mm": round(float(arr["ov_pad_visual_in_cube"].max()) * 1000, 3),
            "vis_dist_min_mm": round(float(arr["vis_dist"].min()) * 1000, 3),
            **micro,
            **pre_metrics,
            "noslip": int(model.opt.noslip_iterations),
            "iters": int(model.opt.iterations),
            "cone": "elliptic" if model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else "pyramidal",
            "condim": int(model.geom_condim[cube_gid]),
            "gripper_force": float(model.actuator_forcerange[S.GRIPPER_IDX, 1]),
            "pad_friction": float(model.geom_friction[pad_fixed_gid, 0]),
            "cube_friction": float(model.geom_friction[cube_gid, 0]),
            "npz": str(out_npz),
        }
        summaries.append(summary)

    if summaries:
        with open(args.out, "a", encoding="utf-8") as fh:
            for s in summaries:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
        lifted = [s for s in summaries if s.get("lifted")]
        if lifted:
            print(f"\n[{label}] n={len(lifted)} 平均 vz="
                  f"{np.mean([s['vz_mm_s'] for s in lifted]):+.2f} mm/s | 平均相对垫片 "
                  f"vx={np.mean([s['slide_x_mm_s'] for s in lifted]):+.2f} mm/s | "
                  f"平均结束 z={np.mean([s['end_z'] for s in lifted]):.4f}", flush=True)
        print(f"已追加摘要到 {args.out}", flush=True)


if __name__ == "__main__":
    main()
