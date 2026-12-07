r"""A/B 探针：在同一个 checkpoint 上扫夹爪力度、闭合速度、垫片前移、冻结保持。

用法：
    python logs/diagnostics/ab_probe.py --checkpoint <ckpt> --episodes 5 --label force1.0
    python logs/diagnostics/ab_probe.py --checkpoint <ckpt> --force 0.5 --slew 10 --label f0.5_s10
    python logs/diagnostics/ab_probe.py --checkpoint <ckpt> --pad-extend-mm 10 --label pad10
    python logs/diagnostics/ab_probe.py --checkpoint <ckpt> --freeze --label freeze

输出每条结果 + `EVAL_RESULT` 行，并把一行 JSON 追加到 logs/diagnostics/ab_results.jsonl。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import sim_so101 as S  # noqa: E402

PAD_NAMES = ("pad_fixed", "pad_moving")


def pad_forward_axis(model: mujoco.MjModel, gid: int) -> np.ndarray:
    """垫片局部 x 轴在 body 系的方向（实测与 site x 接近方向一致）。"""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.geom_quat[gid])
    return R.reshape(3, 3)[:, 0].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-seconds", type=float, default=15.0)
    ap.add_argument("--force", type=float, default=None, help="夹爪力矩上限 N·m（覆盖场景值）")
    ap.add_argument("--slew", type=float, default=S.GRIPPER_SLEW_DEG, help="夹爪每步最大角度")
    ap.add_argument("--alpha", type=float, default=S.SMOOTH_ALPHA, help="EMA 平滑系数")
    ap.add_argument("--pad-extend-mm", type=float, default=0.0, help="两块垫片向指尖方向延长 mm")
    ap.add_argument("--pad-height-mm", type=float, default=0.0, help="垫片在高度方向（site y）加高 mm（上下对称）")
    ap.add_argument("--pad-tilt-deg", type=float, default=0.0,
                    help="可动垫绕 geom 局部 y 轴旋转补偿角（度），用于对齐两指垫面")
    ap.add_argument("--noslip", type=int, default=None,
                    help="覆盖 model.opt.noslip_iterations（场景默认 10；复现旧结果传 0）")
    ap.add_argument("--pad-friction", type=float, default=None, help="覆盖垫片摩擦系数")
    ap.add_argument("--cube-friction", type=float, default=None, help="覆盖方块摩擦系数")
    ap.add_argument("--freeze", action="store_true", help="抬起后冻结手臂（保持夹爪指令）")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=str(ROOT / "logs" / "diagnostics" / "ab_results.jsonl"))
    args = ap.parse_args()

    checkpoint = Path(args.checkpoint) if args.checkpoint else S.find_latest_checkpoint()
    model = mujoco.MjModel.from_xml_path(str(S.build_scene()))
    if args.noslip is not None:
        model.opt.noslip_iterations = args.noslip
        print(f"noslip_iterations -> {args.noslip}", flush=True)
    if args.force is not None:
        model.actuator_forcerange[S.GRIPPER_IDX] = [-args.force, args.force]

    if args.pad_extend_mm:
        d = args.pad_extend_mm / 1000.0
        for name in PAD_NAMES:
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            axis = pad_forward_axis(model, g)
            model.geom_pos[g] = model.geom_pos[g] + 0.5 * d * axis
            model.geom_size[g, 0] += 0.5 * d
        print(f"垫片沿接近方向延长 {args.pad_extend_mm:g}mm", flush=True)

    if args.pad_height_mm:
        d = args.pad_height_mm / 1000.0
        for name in PAD_NAMES:
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            model.geom_size[g, 1] += 0.5 * d
        print(f"垫片高度方向加高 {args.pad_height_mm:g}mm", flush=True)

    if args.pad_tilt_deg:
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_moving")
        qrot = np.zeros(4)
        mujoco.mju_axisAngle2Quat(qrot, np.array([0.0, -1.0, 0.0]),
                                 np.deg2rad(args.pad_tilt_deg))
        qnew = np.zeros(4)
        mujoco.mju_mulQuat(qnew, model.geom_quat[g], qrot)
        model.geom_quat[g] = qnew
        print(f"可动垫旋转补偿 {args.pad_tilt_deg:g}°", flush=True)

    for name, mu in (("pad_fixed", args.pad_friction), ("pad_moving", args.pad_friction),
                     ("red_cube_geom", args.cube_friction)):
        if mu is not None:
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            model.geom_friction[g, 0] = mu
            print(f"{name} friction -> {mu:g}", flush=True)

    data = mujoco.MjData(model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, pre, post = S.load_policy(device, checkpoint)
    renderer = mujoco.Renderer(model, height=S.CAM_H, width=S.CAM_W)

    n = min(S.N_JOINTS, model.nu, model.nq)
    spc = max(1, int(round((1.0 / S.CONTROL_HZ) / model.opt.timestep)))
    smoother = S.ActionSmoother(n, alpha=args.alpha, gripper_slew_deg=args.slew)
    rng = np.random.default_rng(args.seed)
    cube_id = model.body("red_cube").id
    hold_thr = S.HOLD_LIFT_Z - 0.005
    max_steps = int(args.max_seconds * S.CONTROL_HZ)

    label = args.label or f"force={args.force} slew={args.slew} pad={args.pad_extend_mm} freeze={args.freeze}"
    print(f"[{label}] checkpoint={checkpoint} eps={args.episodes} seed={args.seed}", flush=True)

    rows = []
    for ep in range(args.episodes):
        cube_xy = (float(rng.uniform(*S.CUBE_X)), float(rng.uniform(*S.CUBE_Y)))
        S.reset_episode(model, data, cube_xy)
        policy.reset()
        smoother.reset()
        freeze_ctrl = None
        lift_step = drop_step = -1
        post_steps = post_held = 0
        t0 = time.perf_counter()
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
            if lift_step >= 0:
                post_steps += 1
                post_held += int(cz > hold_thr)
            if lift_step < 0 and cz > S.HOLD_LIFT_Z:
                lift_step = i
                if args.freeze:
                    freeze_ctrl = data.qpos[:n].copy()
                    freeze_ctrl[S.GRIPPER_IDX] = ctrl[S.GRIPPER_IDX]
            if lift_step >= 0 and drop_step < 0 and cz < 0.03:
                drop_step = i
        end_z = float(data.xpos[cube_id][2])
        held = lift_step >= 0 and end_z > hold_thr
        row = {
            "label": label, "ep": ep + 1, "cube_xy": [round(cube_xy[0], 4), round(cube_xy[1], 4)],
            "lift_step": lift_step, "drop_step": drop_step,
            "end_z": round(end_z, 4), "held": bool(held),
            "hold_frac": round(post_held / post_steps, 4) if post_steps else 0.0,
            "dur_s": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        print(f"  第{ep + 1}/{args.episodes}条 xy=({cube_xy[0]:.3f},{cube_xy[1]:+.3f}) "
              f"lift={lift_step} drop={drop_step} end_z={end_z:.3f} "
              f"{'保持' if held else '滑脱/失败'}", flush=True)

    n_lift = sum(1 for r in rows if r["lift_step"] >= 0)
    n_held = sum(1 for r in rows if r["held"])
    hold_frac = float(np.mean([r["hold_frac"] for r in rows if r["lift_step"] >= 0])) if n_lift else 0.0
    mean_end_z = float(np.mean([r["end_z"] for r in rows])) if rows else 0.0
    print(f"[{label}] 抬起 {n_lift}/{len(rows)}  保持 {n_held}/{len(rows)}  "
          f"保持比例 {hold_frac * 100:.1f}%  平均结束z {mean_end_z:.4f}", flush=True)
    print(f"EVAL_RESULT lift={n_lift}/{len(rows)} held={n_held}/{len(rows)} "
          f"mean_end_z={mean_end_z:.4f} hold_frac={hold_frac:.4f}", flush=True)

    summary = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "label": label, "checkpoint": str(checkpoint),
        "episodes": args.episodes, "seed": args.seed, "max_seconds": args.max_seconds,
        "force": args.force, "slew": args.slew, "alpha": args.alpha,
        "noslip": int(model.opt.noslip_iterations),
        "pad_tilt_deg": args.pad_tilt_deg,
        "pad_extend_mm": args.pad_extend_mm, "freeze": args.freeze,
        "lift": n_lift, "held": n_held, "hold_frac": round(hold_frac, 4),
        "mean_end_z": round(mean_end_z, 4), "rows": rows,
    }
    with open(args.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
    print(f"已追加到 {args.out}", flush=True)


if __name__ == "__main__":
    main()
