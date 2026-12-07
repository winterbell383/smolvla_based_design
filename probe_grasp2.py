"""IK（位置+朝下+爪口水平）+ 物理抓取验证。"""

import mujoco
import numpy as np

from sim_scene import build_scene

SITE = "gripperframe"
DOWN = np.array([0.0, 0.0, -1.0])


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class IK:
    def __init__(self, model, sid, w_axis=0.3, w_roll=0.15):
        self.m, self.sid = model, sid
        self.d = mujoco.MjData(model)
        self.lo, self.hi = model.jnt_range[:5, 0], model.jnt_range[:5, 1]
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.w_axis, self.w_roll = w_axis, w_roll

    def fk(self, q):
        self.d.qpos[:5] = q
        mujoco.mj_forward(self.m, self.d)
        R = self.d.site_xmat[self.sid].reshape(3, 3).copy()
        return self.d.site_xpos[self.sid].copy(), R

    def residual(self, q, target):
        p, R = self.fk(q)
        return np.concatenate([
            p - target,
            self.w_axis * np.cross(R[:, 0], DOWN),
            [self.w_roll * R[2, 2]],
        ])

    def jac(self, q, target):
        _, R = self.fk(q)
        mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.sid)
        r = self.jacr[:, :5]
        Ja = -skew(R[:, 0]) @ r
        Jr = (-skew(R[:, 2]) @ r)[2:3]
        return np.vstack([self.jacp[:, :5], self.w_axis * Ja, self.w_roll * Jr])

    def solve(self, target, q0, iters=300):
        q = np.clip(q0.copy(), self.lo, self.hi)
        r = self.residual(q, target)
        cost = r @ r
        lam = 1e-2
        for _ in range(iters):
            J = self.jac(q, target)
            dq = np.linalg.solve(J.T @ J + lam * np.eye(5), -J.T @ r)
            n = np.linalg.norm(dq)
            if n > 0.12:
                dq *= 0.12 / n
            qn = np.clip(q + dq, self.lo, self.hi)
            rn = self.residual(qn, target)
            cn = rn @ rn
            if cn < cost:
                q, r, cost, lam = qn, rn, cn, lam * 0.5
            else:
                lam *= 4.0
        p, R = self.fk(q)
        return {
            "q": q, "pos_err": np.linalg.norm(p - target),
            "axis_err": np.linalg.norm(np.cross(R[:, 0], DOWN)),
            "roll": abs(R[2, 2]), "p": p, "R": R,
        }


def main():
    model = mujoco.MjModel.from_xml_path(str(build_scene()))
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE)
    ik = IK(model, sid)

    seeds = [np.deg2rad(v) for v in (
        [0.3, 58.9, -62.3, 72.3, -82.2],
        [0.2, 54.8, -61.4, 84.9, 125.4],
        [1.1, 35.1, -27.4, 61.0, 103.2],
        [0.0, 67.6, -85.0, 88.1, 30.0],
    )]
    for z in (0.04, 0.03, 0.02):
        best = None
        for s in seeds:
            r = ik.solve(np.array([0.36, 0.0, z]), s)
            score = r["pos_err"] * 100 + r["axis_err"] + r["roll"]
            if best is None or score < best[0]:
                best = (score, r)
        r = best[1]
        print(f"z={z:.2f}: pos_err={r['pos_err']*1000:.1f}mm axis_err={r['axis_err']:.2f} "
              f"roll={r['roll']:.2f} q={np.round(np.rad2deg(r['q']),1)} p={np.round(r['p'],3)}")

    # 用 z=0.03 的解做物理抓取测试
    r = ik.solve(np.array([0.36, 0.0, 0.03]), seeds[0])
    q_grasp = r["q"]
    q_pre = ik.solve(np.array([0.36, 0.0, 0.10]), q_grasp)["q"]
    q_lift = ik.solve(np.array([0.36, 0.0, 0.15]), q_grasp)["q"]

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    steps = max(1, int(round((1 / 30.0) / model.opt.timestep)))

    def move(a, b, n, grip):
        for i in range(1, n + 1):
            data.ctrl[:5] = a + (b - a) * (i / n)
            data.ctrl[5] = grip
            for _ in range(steps):
                mujoco.mj_step(model, data)

    cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    jaw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    grip_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    jaw_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == jaw]
    fixed_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == grip_body]

    move(np.zeros(5), q_pre, 45, 1.745)
    move(q_pre, q_grasp, 35, 1.745)
    mujoco.mj_forward(model, data)
    print("before close: cube", np.round(data.xpos[cube], 4),
          "jaw tip", np.round(data.geom_xpos[jaw_geoms[0]], 4),
          "fixed tips", [np.round(data.geom_xpos[g], 4).tolist() for g in fixed_geoms])
    move(q_grasp, q_grasp, 30, -0.175)
    mujoco.mj_forward(model, data)
    print("after close : cube", np.round(data.xpos[cube], 4),
          "jaw tip", np.round(data.geom_xpos[jaw_geoms[0]], 4),
          "contacts:", data.ncon)
    move(q_grasp, q_lift, 45, -0.175)
    mujoco.mj_forward(model, data)
    print("after lift  : cube", np.round(data.xpos[cube], 4),
          "site", np.round(data.site_xpos[sid], 4))


if __name__ == "__main__":
    main()
