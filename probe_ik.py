"""探测：SO-101 能否用 5 个关节把夹爪（gripperframe）摆到方块上方、朝下。

只用 numpy + MuJoCo 的雅可比做阻尼最小二乘（DLS）IK，不依赖 scipy。
"""

import mujoco
import numpy as np

from sim_scene import build_scene

SITE = "gripperframe"


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def solve_ik(model, sid, target_pos, target_axis, q0, iters=400, lam=0.05, axis_w=0.35):
    d = mujoco.MjData(model)
    d.qpos[:5] = q0
    lo = model.jnt_range[:5, 0]
    hi = model.jnt_range[:5, 1]
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    ep = ea = None
    for _ in range(iters):
        mujoco.mj_forward(model, d)
        p = d.site_xpos[sid]
        R = d.site_xmat[sid].reshape(3, 3)
        a = R[:, 0]  # 夹爪接近方向（指尖方向）
        ep = target_pos - p
        ea = np.cross(target_axis, a)
        err = np.concatenate([ep, axis_w * ea])
        if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(ea) < 5e-3:
            break
        mujoco.mj_jacSite(model, d, jacp, jacr, sid)
        Jp = jacp[:, :5]
        Ja = -skew(a) @ jacr[:, :5]
        J = np.vstack([Jp, axis_w * Ja])
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), err)
        d.qpos[:5] = np.clip(d.qpos[:5] + dq, lo, hi)
    mujoco.mj_forward(model, d)
    return d.qpos[:5].copy(), np.linalg.norm(ep), np.linalg.norm(ea)


def main():
    model = mujoco.MjModel.from_xml_path(str(build_scene()))
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE)
    down = np.array([0.0, 0.0, -1.0])

    base_q = np.array([0.0, 0.3, -0.5, 0.6, 0.0])
    for x in (0.30, 0.33, 0.36, 0.39, 0.42):
        for y in (-0.05, 0.0, 0.05):
            best = None
            for seed in (base_q, -base_q * 0.5, np.array([0.5, 0.0, 0.0, 0.0, 0.0])):
                q, ep, ea = solve_ik(model, sid, np.array([x, y, 0.03]), down, seed)
                if best is None or ep + ea < best[1] + best[2]:
                    best = (q, ep, ea)
            q, ep, ea = best
            ok = ep < 5e-3 and ea < 0.05
            print(
                f"x={x:.2f} y={y:+.2f} -> {'OK ' if ok else 'FAIL'} "
                f"pos_err={ep*1000:.1f}mm axis_err={ea:.3f} "
                f"q(deg)={np.round(np.rad2deg(q), 1).tolist()}"
            )


if __name__ == "__main__":
    main()
