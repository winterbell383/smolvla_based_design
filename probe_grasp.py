"""IK 细化 + 抓取可行性验证（numpy LM，不依赖 scipy）。

结论先行：把夹爪摆成"朝下"是过约束的（关节限位），允许约 20-25° 倾角即可。
"""

import mujoco
import numpy as np

from sim_scene import build_scene

SITE = "gripperframe"
DOWN = np.array([0.0, 0.0, -1.0])
Q_HOME = np.zeros(5)

# 随机采样找到的、靠近 (0.36, 0, 0.03) 且朝下的种子
SEED = np.deg2rad([-0.9, 67.6, -85.0, 88.1, 30.0])


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class IK:
    def __init__(self, model, sid, axis_w=0.12):
        self.m = model
        self.sid = sid
        self.d = mujoco.MjData(model)
        self.lo = model.jnt_range[:5, 0]
        self.hi = model.jnt_range[:5, 1]
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.axis_w = axis_w

    def fk(self, q):
        self.d.qpos[:5] = q
        mujoco.mj_forward(self.m, self.d)
        p = self.d.site_xpos[self.sid].copy()
        a = self.d.site_xmat[self.sid].reshape(3, 3)[:, 0].copy()
        return p, a

    def residual(self, q, target):
        p, a = self.fk(q)
        return np.concatenate([p - target, self.axis_w * np.cross(a, DOWN)])

    def jac(self, q, target):
        self.fk(q)
        a = self.d.site_xmat[self.sid].reshape(3, 3)[:, 0]
        mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.sid)
        Ja = -skew(a) @ self.jacr[:, :5]
        return np.vstack([self.jacp[:, :5], self.axis_w * Ja])

    def solve(self, target, q0, iters=200):
        q = np.clip(q0.copy(), self.lo, self.hi)
        r = self.residual(q, target)
        cost = r @ r
        lam = 1e-2
        for _ in range(iters):
            J = self.jac(q, target)
            dq = np.linalg.solve(J.T @ J + lam * np.eye(5), -J.T @ r)
            n = np.linalg.norm(dq)
            if n > 0.15:
                dq *= 0.15 / n
            qn = np.clip(q + dq, self.lo, self.hi)
            rn = self.residual(qn, target)
            cn = rn @ rn
            if cn < cost:
                q, r, cost, lam = qn, rn, cn, lam * 0.5
            else:
                lam *= 4.0
            if np.linalg.norm(r[:3]) < 1e-3 and np.linalg.norm(r[3:]) < 0.01:
                break
        p, a = self.fk(q)
        return q, np.linalg.norm(p - target), np.linalg.norm(np.cross(a, DOWN))


def main():
    model = mujoco.MjModel.from_xml_path(str(build_scene()))
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE)
    ik = IK(model, sid)

    target = np.array([0.36, 0.0, 0.03])
    q, ep, ea = ik.solve(target, SEED)
    print(f"grasp  q={np.round(np.rad2deg(q),1)} pos_err={ep*1000:.1f}mm axis_err={ea:.2f}")

    pre, ep2, ea2 = ik.solve(np.array([0.36, 0.0, 0.10]), q)
    print(f"pre    q={np.round(np.rad2deg(pre),1)} pos_err={ep2*1000:.1f}mm axis_err={ea2:.2f}")

    # 仿真：home -> pre -> grasp -> 闭合 -> 抬起
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    steps = max(1, int(round((1 / 30.0) / model.opt.timestep)))

    def move(q_from, q_to, n_frames, grip, record_cb=None):
        for i in range(1, n_frames + 1):
            qq = q_from + (q_to - q_from) * (i / n_frames)
            data.ctrl[:5] = qq
            data.ctrl[5] = grip
            for _ in range(steps):
                mujoco.mj_step(model, data)
            if record_cb:
                record_cb(data)

    cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    print("cube start:", np.round(data.xpos[cube], 4))

    q_cur = np.zeros(5)
    move(q_cur, pre, 40, 1.745)  # 张开
    print("after pre:", np.round(data.site_xpos[sid], 3), "cube:", np.round(data.xpos[cube], 3))
    move(pre, q, 30, 1.745)
    print("after descend:", np.round(data.site_xpos[sid], 3), "cube:", np.round(data.xpos[cube], 3))
    move(q, q, 30, -0.175)  # 闭合
    print("after close:", np.round(data.site_xpos[sid], 3), "cube:", np.round(data.xpos[cube], 3))
    q_lift, ep3, ea3 = ik.solve(np.array([0.36, 0.0, 0.14]), q)
    print(f"lift   q={np.round(np.rad2deg(q_lift),1)} pos_err={ep3*1000:.1f}mm axis_err={ea3:.2f}")
    move(q, q_lift, 40, -0.175)
    print("after lift: site", np.round(data.site_xpos[sid], 3), "cube:", np.round(data.xpos[cube], 3))


if __name__ == "__main__":
    main()
