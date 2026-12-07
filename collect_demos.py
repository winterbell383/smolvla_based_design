r"""脚本化 IK 采集器：在仿真里自动生成"抓红色方块"演示，存成 LeRobot 数据集。

用法：
    cd /d D:\smolvla_work
    .venv\Scripts\activate.bat
    python collect_demos.py                # 采集 30 条（默认）
    python collect_demos.py --episodes 5   # 先少量试跑
    python collect_demos.py --dry-run      # 不写数据集，只验证 IK/物理

暂停 / 恢复：
    - 新建 D:\smolvla_work\logs\PAUSE 文件即暂停（每一帧都会检查），删除后自动继续。
    - Ctrl+C：当前这一条丢弃，已完成的 episode 会保留；重新运行脚本会从断点继续
      （用 LeRobotDataset.resume 追加）。

产物：
    D:\smolvla_work\datasets\so101_pick_cube   （LeRobot v3 格式）
    字段：camera1(top_cam) / camera2(wrist_cam) / camera3(side_cam) /
          observation.state(6 关节角，度) / action(6 目标关节角，度) / task
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from sim_scene import build_scene
from so101_ik import SO101IK, plan_grasp

ROOT = Path(__file__).resolve().parent
DATASET_REPO = "local/so101_pick_cube"
DATASET_ROOT = ROOT / "datasets" / "so101_pick_cube"
PAUSE_FILE = ROOT / "logs" / "PAUSE"
LOG_DIR = ROOT / "logs"

TASK = "pick up the red cube"
FPS = 30
CAM_W, CAM_H = 320, 240
N_JOINTS = 6
GRIP_OPEN = 1.745
GRIP_CLOSED = -0.175
HOME = np.zeros(5)

# 方块随机范围（实测 x>0.30 时接近臂展极限，下探会蹭到方块，成功率高的是这个区间）
CUBE_X = (0.25, 0.30)
CUBE_Y = (-0.06, 0.06)

FEATURES = {
    "observation.images.camera1": {
        "dtype": "video", "shape": (3, CAM_H, CAM_W), "names": ["channels", "height", "width"],
    },
    "observation.images.camera2": {
        "dtype": "video", "shape": (3, CAM_H, CAM_W), "names": ["channels", "height", "width"],
    },
    "observation.images.camera3": {
        "dtype": "video", "shape": (3, CAM_H, CAM_W), "names": ["channels", "height", "width"],
    },
    "observation.state": {"dtype": "float32", "shape": (N_JOINTS,), "names": None},
    "action": {"dtype": "float32", "shape": (N_JOINTS,), "names": None},
}


class Logger:
    def __init__(self) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOG_DIR / f"collect_{time.strftime('%Y%m%d_%H%M%S')}.log"
        self.fh = self.path.open("w", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def paused() -> bool:
    return PAUSE_FILE.exists()


def wait_while_paused(log: Logger) -> None:
    if not paused():
        return
    log(f"检测到 {PAUSE_FILE.name}，暂停中（删除该文件继续）...")
    while paused():
        time.sleep(0.5)
    log("继续采集")


def render_all(renderer, data) -> dict[str, np.ndarray]:
    out = {}
    for key, cam in (("camera1", "top_cam"), ("camera2", "wrist_cam"), ("camera3", "side_cam")):
        renderer.update_scene(data, camera=cam)
        out[key] = renderer.render()  # HWC uint8
    return out


def plan_episode(ik: SO101IK, cube_xy, rng):
    """抓取位姿 + 垂直下探路点链；不可达则返回 None。"""
    site_z = float(rng.uniform(0.004, 0.010))
    plan = plan_grasp(ik, cube_xy, site_z=site_z)
    if plan is None:
        return None
    plan["site_z"] = site_z
    plan["grasp_err"] = plan["grasp"]["pos_err"]
    return plan


def record_episode(model, renderer, data, plan, dataset, log: Logger) -> bool:
    """执行一条轨迹，边执行边写 dataset；成功后 save_episode。"""
    steps_per_frame = max(1, int(round((1.0 / FPS) / model.opt.timestep)))
    q_grasp = plan["q_grasp"]
    waypoints = plan["waypoints"]
    q_hover = plan["q_hover"]

    def push_frame(action5, grip):
        wait_while_paused(log)
        imgs = render_all(renderer, data)
        state_deg = np.rad2deg(data.qpos[:N_JOINTS]).astype(np.float32)
        act_deg = np.rad2deg(np.concatenate([action5, [grip]])).astype(np.float32)
        if dataset is not None:
            dataset.add_frame({
                "observation.images.camera1": imgs["camera1"],
                "observation.images.camera2": imgs["camera2"],
                "observation.images.camera3": imgs["camera3"],
                "observation.state": state_deg,
                "action": act_deg,
                "task": TASK,
            })
        data.ctrl[:5] = action5
        data.ctrl[5] = grip
        for _ in range(steps_per_frame):
            mujoco.mj_step(model, data)

    def segment(a, b, n, grip):
        for i in range(1, n + 1):
            push_frame(a + (b - a) * (i / n), grip)

    # 起始：home 姿态，夹爪张开
    segment(HOME, HOME, 10, GRIP_OPEN)
    segment(HOME, q_hover, 70, GRIP_OPEN)
    # 沿路点垂直下探（每段 12 帧；路点都在同一爪口分支上，不会扫到方块）
    prev = q_hover
    for rr in waypoints[1:]:
        segment(prev, rr["q"], 12, GRIP_OPEN)
        prev = rr["q"]
    segment(prev, q_grasp, 10, GRIP_OPEN)
    # 闭合（慢一点，让接触稳定）
    segment(q_grasp, q_grasp, 35, GRIP_CLOSED)
    segment(q_grasp, q_hover, 45, GRIP_CLOSED)
    segment(q_hover, q_hover, 20, GRIP_CLOSED)

    mujoco.mj_forward(model, data)
    cube_id = model.body("red_cube").id
    cube_pos = data.xpos[cube_id]
    lifted = cube_pos[2] > 0.05
    if not lifted:
        log(f"  抓取失败：方块 z={cube_pos[2]:.3f}（起始 0.015），丢弃该条")
        if dataset is not None:
            dataset.clear_episode_buffer()
    return lifted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true", help="不写数据集，只验证流程")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    log = Logger()
    log(f"采集器启动：目标 {args.episodes} 条，数据集 {DATASET_ROOT}")

    xml_path = build_scene()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)
    ik = SO101IK(model)
    rng = np.random.default_rng(args.seed)

    dataset = None
    done = 0
    if not args.dry_run:
        import lerobot_compat  # noqa: F401  （av.option 兼容补丁，必须在 lerobot 之前）
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if (DATASET_ROOT / "meta" / "info.json").exists():
            dataset = LeRobotDataset.resume(
                DATASET_REPO, root=DATASET_ROOT, video_backend="pyav"
            )
            done = dataset.meta.total_episodes
            log(f"发现已有数据集，从第 {done + 1} 条继续")
        else:
            dataset = LeRobotDataset.create(
                DATASET_REPO, fps=FPS, features=FEATURES, root=DATASET_ROOT,
                robot_type="so101", use_videos=True, video_backend="pyav",
            )
            log("新建数据集")

    data = mujoco.MjData(model)
    attempt = 0
    while done < args.episodes:
        wait_while_paused(log)
        cube_xy = (float(rng.uniform(*CUBE_X)), float(rng.uniform(*CUBE_Y)))
        plan = plan_episode(ik, cube_xy, rng)
        if plan is None:
            attempt += 1
            if attempt % 10 == 1:
                log(f"  {cube_xy} IK 不可达，换位置（累计 {attempt} 次）")
            continue
        attempt = 0

        mujoco.mj_resetData(model, data)
        data.qpos[6:9] = [cube_xy[0], cube_xy[1], 0.016]
        data.qpos[9:13] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(model, data)
        for _ in range(30):  # 让方块落稳
            data.ctrl[:] = 0.0
            mujoco.mj_step(model, data)

        if args.dry_run:
            ok = record_episode(model, renderer, data, plan, None, log)
            log(f"[dry-run] 方块 {cube_xy} IK 误差 {plan['grasp_err']*1000:.1f}mm "
                f"-> {'成功' if ok else '失败'}")
        else:
            try:
                ok = record_episode(model, renderer, data, plan, dataset, log)
            except KeyboardInterrupt:
                dataset.clear_episode_buffer()
                dataset.finalize()
                log("收到 Ctrl+C：已丢弃当前这条，完成的数据已保存；重新运行可从断点继续")
                raise
        if ok:
            if not args.dry_run:
                # 串行编码：Windows 上用进程池编码时子进程会异常退出（BrokenProcessPool）
                dataset.save_episode(parallel_encoding=False)
            done += 1
            log(f"第 {done}/{args.episodes} 条完成：方块 {cube_xy[0]:.3f},{cube_xy[1]:+.3f} | "
                f"site_z={plan['site_z']:.3f} | IK 误差 {plan['grasp_err']*1000:.1f}mm")

    if dataset is not None:
        dataset.finalize()
        log(f"数据集已保存：{DATASET_ROOT}（{dataset.meta.total_episodes} 条）")
    renderer.close()
    log("采集结束")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
