"""在可精确到达的区域（x<=0.33）验证完整抓取：接近 -> 下探 -> 闭合 -> 抬起。"""

import mujoco
import numpy as np

from probe_grasp2 import IK
from sim_scene import build_scene

SEEDS = [np.deg2rad(v) for v in (
    [-2.0, 8.0, 14.0, 68.0, 93.0],
    [-2.0, 23.0, -7.0, 75.0, 93.0],
    [-2.0, 39.0, -33.0, 83.0, 92.0],
    [0.0, 67.6, -85.0, 88.1, 30.0],
)]


def best_ik(ik, target, extra_seeds=()):
    best = None
    for s in list(extra_seeds) + SEEDS:
        r = ik.solve(target, s)
        score = r["pos_err"] * 100 + r["axis_err"] + r["roll"]
        if best is None or score < best[0]:
            best = (score, r)
    return best[1]


def run_case(cube_xy, descend_z, lift_z=0.16, render=False):
    model = mujoco.MjModel.from_xml_path(str(build_scene()))
    sid = model.site("gripperframe").id
    ik = IK(model, sid)
    x, y = cube_xy
    q_grasp = best_ik(ik, np.array([x, y, descend_z]))["q"]
    q_pre = best_ik(ik, np.array([x, y, 0.10]), extra_seeds=[q_grasp])["q"]
    q_lift = best_ik(ik, np.array([x, y, lift_z]), extra_seeds=[q_grasp])["q"]

    data = mujoco.MjData(model)
    data.qpos[6:9] = [x, y, 0.016]
    data.qpos[9:13] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    steps = max(1, int(round((1 / 30.0) / model.opt.timestep)))

    def move(a, b, n, grip):
        for i in range(1, n + 1):
            data.ctrl[:5] = a + (b - a) * (i / n)
            data.ctrl[5] = grip
            for _ in range(steps):
                mujoco.mj_step(model, data)

    cube = model.body("red_cube").id
    start = data.xpos[cube].copy()
    move(np.zeros(5), q_pre, 50, 1.745)
    move(q_pre, q_grasp, 40, 1.745)
    mujoco.mj_forward(model, data)
    pre_close = data.xpos[cube].copy()
    move(q_grasp, q_grasp, 25, -0.175)
    mujoco.mj_forward(model, data)
    after_close = data.xpos[cube].copy()
    move(q_grasp, q_lift, 50, -0.175)
    mujoco.mj_forward(model, data)
    end = data.xpos[cube].copy()

    if render:
        r = mujoco.Renderer(model, 360, 480)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [x, y, 0.06]
        cam.distance = 0.30
        cam.azimuth = 135
        cam.elevation = -20
        r.update_scene(data, camera=cam)
        import cv2
        cv2.imwrite(f"logs/grasp_case_{x:.2f}.png", cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        r.close()

    lifted = end[2] - start[2]
    print(f"cube=({x:.2f},{y:+.2f}) target_z={descend_z:.2f}: "
          f"drift_before_close={np.linalg.norm(pre_close[:2]-start[:2])*1000:.1f}mm "
          f"after_close=({after_close[0]:.3f},{after_close[1]:+.3f},{after_close[2]:.3f}) "
          f"lift={lifted*1000:+.1f}mm -> {'GRASP OK' if lifted > 0.03 else 'FAIL'}")
    return lifted > 0.03


if __name__ == "__main__":
    for z in (0.02, 0.012):
        for x in (0.26, 0.29, 0.32):
            run_case((x, 0.0), z, render=(x == 0.29))
