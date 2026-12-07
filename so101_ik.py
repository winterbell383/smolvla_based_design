"""SO-101 数值 IK（numpy 阻尼最小二乘），供探针和采集器共用。

目标：让夹爪 frame（gripperframe，指尖中心）到达指定位置，同时
  - 接近轴（site x）尽量朝下；
  - 爪口开合轴（site z）尽量水平。
允许约 20° 的姿态妥协（腕部限位决定的过约束），位置误差可做到 <1mm。
"""

from __future__ import annotations

import mujoco
import numpy as np

SITE_NAME = "gripperframe"
DOWN = np.array([0.0, 0.0, -1.0])

# 在 site 坐标系下，方块中心应位于 +z（开合轴）方向 1.9cm 处：
# 固定指内表面在 z=0，留 4mm 间隙，下探时指垫不会蹭到方块上棱。
CUBE_OFFSET_ALONG_JAW = 0.019


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class SO101IK:
    def __init__(self, model, w_axis: float = 0.3, w_roll: float = 0.15, w_zaxis: float = 1.0):
        self.m = model
        self.sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE_NAME)
        if self.sid < 0:
            raise RuntimeError("模型里没有 gripperframe site")
        self.d = mujoco.MjData(model)
        self.lo = model.jnt_range[:5, 0]
        self.hi = model.jnt_range[:5, 1]
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.w_axis = w_axis
        self.w_roll = w_roll
        self.w_zaxis = w_zaxis
        # 指定的爪口开合轴（None = 只要求水平）；用于固定腕部 roll 分支
        self.z_ref: np.ndarray | None = None

    def fk(self, q):
        self.d.qpos[:5] = q
        mujoco.mj_forward(self.m, self.d)
        return (
            self.d.site_xpos[self.sid].copy(),
            self.d.site_xmat[self.sid].reshape(3, 3).copy(),
        )

    def residual(self, q, target):
        p, R = self.fk(q)
        parts = [
            p - target,
            self.w_axis * np.cross(R[:, 0], DOWN),
            [self.w_roll * R[2, 2]],
        ]
        if self.z_ref is not None:
            parts.append(self.w_zaxis * np.cross(R[:, 2], self.z_ref))
        return np.concatenate(parts)

    def jac(self, q):
        _, R = self.fk(q)
        mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.sid)
        rot = self.jacr[:, :5]
        rows = [
            self.jacp[:, :5],
            self.w_axis * (-skew(R[:, 0]) @ rot),
            self.w_roll * (-skew(R[:, 2]) @ rot)[2:3],
        ]
        if self.z_ref is not None:
            rows.append(self.w_zaxis * (-skew(R[:, 2]) @ rot))
        return np.vstack(rows)

    def solve(self, target, q0, iters: int = 300, z_axis=None):
        old_ref = self.z_ref
        self.z_ref = None if z_axis is None else np.asarray(z_axis, dtype=float)
        try:
            return self._solve(target, q0, iters)
        finally:
            self.z_ref = old_ref

    def _solve(self, target, q0, iters: int):
        q = np.clip(np.asarray(q0, dtype=float).copy(), self.lo, self.hi)
        r = self.residual(q, target)
        cost = r @ r
        lam = 1e-2
        for _ in range(iters):
            J = self.jac(q)
            lam = max(lam, 1e-6)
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
            "q": q,
            "pos_err": float(np.linalg.norm(p - target)),
            "axis_err": float(np.linalg.norm(np.cross(R[:, 0], DOWN))),
            "roll": float(abs(R[2, 2])),
            "p": p,
            "R": R,
        }


DEFAULT_SEEDS = [np.deg2rad(v) for v in (
    [-2.0, 39.0, -33.0, 83.0, 92.0],
    [-2.0, 23.0, -7.0, 75.0, 93.0],
    [-2.0, 8.0, 14.0, 68.0, 93.0],
    [0.0, 67.6, -85.0, 88.1, 30.0],
)]


def solve_best(ik: SO101IK, target, seeds=DEFAULT_SEEDS, extra=(), z_axis=None):
    best = None
    for s in list(extra) + list(seeds):
        r = ik.solve(target, s, z_axis=z_axis)
        score = r["pos_err"] * 100 + r["axis_err"] + r["roll"]
        if best is None or score < best[0]:
            best = (score, r)
    return best[1]


def solve_grasp(ik: SO101IK, cube_xy, site_z: float = 0.006, q0=None, iters: int = 5):
    """求解抓取位姿：方块中心在 site 坐标系 +z 方向 1.5cm 处。"""
    cube = np.array([cube_xy[0], cube_xy[1], 0.016], dtype=float)
    seed = q0 if q0 is not None else DEFAULT_SEEDS[0]
    target = cube.copy()

    def target_for(R):
        zax = R[:, 2].copy()
        zax[2] = 0.0
        n = np.linalg.norm(zax)
        if n < 1e-9:
            zax = np.array([0.0, 1.0, 0.0])
        else:
            zax /= n
        return np.array([
            cube[0] - CUBE_OFFSET_ALONG_JAW * zax[0],
            cube[1] - CUBE_OFFSET_ALONG_JAW * zax[1],
            site_z,
        ])

    r = None
    for _ in range(iters):
        r = solve_best(ik, target, extra=([seed] if seed is not None else []))
        seed = r["q"]
        new_target = target_for(r["R"])
        done = np.linalg.norm(new_target - target) < 1e-4
        target = new_target
        if done:
            break
    # 最后一次解必须对应它自己算出来的 target（否则爪口分支跳变时对齐会偏）
    r = solve_best(ik, target, extra=[seed])
    r["target"] = target
    r["cube"] = cube
    r["cube_site_frame"] = (cube - r["p"]) @ r["R"]
    return r


# 垂直下探路点（site 高度，米）；低于方块顶面(0.031)后指垫才进入方块两侧
DESCENT_ZS = (0.090, 0.070, 0.050, 0.030, 0.015, 0.008, 0.006)


def plan_grasp(ik: SO101IK, cube_xy, site_z: float = 0.006, max_err: float = 0.004):
    """求抓取位姿 + 一条爪口朝向一致的垂直下探路点链。

    关键：所有路点都带同一个 z_axis 约束，否则腕部 roll 会在中途翻到另一个
    分支（q5 92° -> 35°），下探时指垫把方块扫走。
    """
    g = solve_grasp(ik, cube_xy, site_z=site_z)
    if g["pos_err"] > max_err or g["axis_err"] > 0.5:
        return None
    zh = g["R"][:, 2].copy()
    zh[2] = 0.0
    n = np.linalg.norm(zh)
    if n < 1e-6:
        return None
    zh /= n

    zs = [z for z in DESCENT_ZS if z > site_z] + [site_z]
    waypoints = []
    for z in zs:
        target = np.array([g["target"][0], g["target"][1], z])
        waypoints.append(solve_best(ik, target, extra=[g["q"]], z_axis=zh))
    return {
        "grasp": g,
        "q_grasp": g["q"],
        "waypoints": waypoints,
        "q_hover": waypoints[0]["q"],
        "z_axis": zh,
    }
