r"""SO-101 + SmolVLA 仿真闭环：三路相机 + 可抓取方块 + 实时指令切换。

用法：
    cd /d D:\smolvla_work
    set HF_HOME=D:\smolvla_work\cache\hf
    set HF_HUB_OFFLINE=1
    .venv\Scripts\activate.bat

    python sim_so101.py                     # 默认加载微调 checkpoint（找不到就用 base）
    python sim_so101.py --base              # 强制用 lerobot/smolvla_base
    python sim_so101.py --checkpoint outputs\smolvla_so101\checkpoints\000750\pretrained_model
    python sim_so101.py --smoke             # 一次前向推理自检
    python sim_so101.py --eval-episodes 10  # 无窗口跑 10 条，统计抓取成功率
    python sim_so101.py --eval-episodes 5 --dump-frames logs\eval   # 同时存下相机画面

切换指令：修改 D:\smolvla_work\task.txt 的内容（脚本每 0.5s 检查一次），
或者在有控制台时直接在终端输入并回车。
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import torch

from sim_scene import build_scene

ROOT = Path(__file__).resolve().parent
TASK_FILE = ROOT / "task.txt"
MODEL_ID = "lerobot/smolvla_base"
LATEST_CKPT_DIR = ROOT / "outputs" / "smolvla_so101" / "checkpoints"

CAM_W, CAM_H = 320, 240
CONTROL_HZ = 30.0
N_JOINTS = 6
INITIAL_TASK = "pick up the red cube"

# 动作平滑：flow-matching 策略每个 chunk 独立采样，逐帧目标有 1~3° 锯齿、chunk 间跳 2~3°，
# 直接喂给 kp=998/kv=2.731 的欠阻尼位置伺服（ζ≈0.2）会持续振铃。这里只处理控制指令，
# 不改模型和场景。alpha=1.0 或 slew=0 即关闭。
SMOOTH_ALPHA = 0.3          # EMA 新值权重：越小越平滑
GRIPPER_SLEW_DEG = 8.0      # 夹爪每个控制步最大变化量（deg/step）；20 太快，5~8 更柔和
JOINT_SLEW_DEG = 3.0        # 手臂 5 个关节每个控制步最大变化量（deg/step），抑制 chunk 跳变
GRIPPER_IDX = 5

# 抓取成功后锁定：策略在抬起后仍持续下发带噪声的目标，手臂残余抖动会把方块晃掉。
# 只有方块连续 HOLD_CONFIRM_STEPS 个控制步都高于 HOLD_LIFT_Z 才锁定——刚过阈值就冻结
# 会让抓握还没坐实，反而滑脱。锁定后 5 个手臂关节冻结在实测角度、夹爪保持闭合指令；
# 指令变化时自动解除。HOLD_LIFT_Z=0 表示关闭。
HOLD_LIFT_Z = 0.050
HOLD_CONFIRM_STEPS = 10

# 与采集中一致：方块随机范围
CUBE_X = (0.25, 0.30)
CUBE_Y = (-0.06, 0.06)

CAMS = ("top_cam", "wrist_cam", "side_cam")
CAM_KEYS = ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3")

# smolvla_base 自带的统计量键名是 "so100.buffer.action" 这种带数据集前缀的形式，
# 而处理器按 "action" 查找，导致归一化静默失效（动作被当成 0 度）。
# 这里手动把动作统计量挂到 "action" 上，使反归一化生效。只对 base 模型需要。
ACTION_STATS_KEY = "so100.buffer"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ActionSmoother:
    """EMA 平滑 + 夹爪限速，抑制策略下发的逐帧抖动。

    - 所有关节：ema = alpha*new + (1-alpha)*ema
    - 夹爪额外限速：每控制步最多变化 gripper_slew_deg 度，避免在开/合之间来回切换
    """

    def __init__(self, n_joints: int, alpha: float = SMOOTH_ALPHA,
                 gripper_slew_deg: float = GRIPPER_SLEW_DEG,
                 joint_slew_deg: float = JOINT_SLEW_DEG) -> None:
        self.n = n_joints
        self.alpha = float(alpha)
        self.gripper_slew = float(gripper_slew_deg)
        self.joint_slew = float(joint_slew_deg)
        self.ema: np.ndarray | None = None
        self.out: np.ndarray | None = None

    def reset(self) -> None:
        self.ema = None
        self.out = None

    def __call__(self, action_deg: np.ndarray) -> np.ndarray:
        a = np.asarray(action_deg, dtype=np.float64)[: self.n]
        if self.ema is None or self.ema.shape != a.shape:
            self.ema = a.copy()
        else:
            self.ema = self.alpha * a + (1.0 - self.alpha) * self.ema
        out = self.ema.copy()
        if self.out is not None:
            n_arm = min(GRIPPER_IDX, self.n)
            if self.joint_slew > 0.0:
                out[:n_arm] = self.out[:n_arm] + np.clip(
                    out[:n_arm] - self.out[:n_arm], -self.joint_slew, self.joint_slew
                )
            if self.gripper_slew > 0.0 and self.n > GRIPPER_IDX:
                out[GRIPPER_IDX] = self.out[GRIPPER_IDX] + float(np.clip(
                    out[GRIPPER_IDX] - self.out[GRIPPER_IDX],
                    -self.gripper_slew, self.gripper_slew,
                ))
        self.out = out
        return out


def find_latest_checkpoint() -> Path | None:
    if not LATEST_CKPT_DIR.exists():
        return None
    # 批量评测后写入 BEST.txt，优先加载用户选定的最佳 checkpoint
    best_file = LATEST_CKPT_DIR / "BEST.txt"
    if best_file.exists():
        name = best_file.read_text(encoding="utf-8").strip()
        pm = LATEST_CKPT_DIR / name / "pretrained_model"
        if (pm / "model.safetensors").exists():
            return pm
    cands = []
    for d in LATEST_CKPT_DIR.iterdir():
        if not d.is_dir() or not d.name.isdigit():
            continue
        pm = d / "pretrained_model"
        if (pm / "model.safetensors").exists():
            cands.append((int(d.name), pm))
    if not cands:
        return None
    return max(cands)[1]


class TkPreview:
    """cv2 是 headless 版本，没有 imshow；用 Tkinter + PIL 显示相机画面。"""

    def __init__(self, title: str = "SmolVLA Cameras", update_hz: float = 10.0) -> None:
        import tkinter as tk
        from PIL import Image, ImageTk

        self._tk = tk
        self._Image = Image
        self._ImageTk = ImageTk
        self.root = tk.Tk()
        self.root.title(title)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.label = tk.Label(self.root)
        self.label.pack()
        self.closed = False
        self._hold = None
        self._interval = 1.0 / update_hz
        self._last = 0.0

    def show(self, bgr: np.ndarray) -> None:
        if self.closed:
            return
        now = time.perf_counter()
        if now - self._last < self._interval:
            return
        self._last = now
        try:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self._hold = self._ImageTk.PhotoImage(self._Image.fromarray(rgb))
            self.label.configure(image=self._hold)
            self.root.update_idletasks()
            self.root.update()
        except self._tk.TclError:
            self.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.root.destroy()
        except Exception:
            pass


def open_preview() -> TkPreview | None:
    try:
        return TkPreview()
    except Exception as exc:  # 没有桌面/没有 tk 时退化为无预览
        log(f"预览窗口创建失败，仅运行 3D 视图: {exc}")
        return None


def load_policy(device: str, checkpoint: Path | None):
    import lerobot_compat  # noqa: F401  （PyAV 兼容补丁）
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if checkpoint is not None:
        log(f"加载微调权重: {checkpoint}")
        policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device)
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config, pretrained_path=str(checkpoint)
        )
    else:
        log(f"加载基础权重: {MODEL_ID}")
        policy = SmolVLAPolicy.from_pretrained(MODEL_ID).to(device)
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config, pretrained_path=MODEL_ID
        )
        _patch_action_stats(preprocessor, postprocessor)
    policy.eval()
    return policy, preprocessor, postprocessor


def _patch_action_stats(preprocessor, postprocessor) -> None:
    """把 base 模型自带的动作统计量挂到 "action" 键上（否则反归一化是空操作）。"""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(
        MODEL_ID,
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
        local_files_only=True,
    )
    stats = load_file(path)
    mean = stats.get(f"{ACTION_STATS_KEY}.action.mean")
    std = stats.get(f"{ACTION_STATS_KEY}.action.std")
    if mean is None or std is None:
        log(f"未找到 {ACTION_STATS_KEY} 的动作统计量，保持原样")
        return
    for pipeline, tag in ((preprocessor, "pre"), (postprocessor, "post")):
        for step in pipeline.steps:
            tensor_stats = getattr(step, "_tensor_stats", None)
            if tensor_stats is None:
                continue
            tensor_stats["action"] = {
                "mean": mean.to(dtype=torch.float32, device="cpu"),
                "std": std.to(dtype=torch.float32, device="cpu"),
            }
            # to() 会从 step.stats 重建 _tensor_stats，所以两边都要写
            stats_dict = getattr(step, "stats", None)
            if stats_dict is not None:
                stats_dict["action"] = {
                    "mean": mean.cpu().numpy(),
                    "std": std.cpu().numpy(),
                }
            log(f"[{tag}] 已注入动作统计量 {ACTION_STATS_KEY}: {step.__class__.__name__}")


def start_task_watchers(state: dict[str, object], stop: threading.Event) -> None:
    def from_file() -> None:
        last = None
        while not stop.is_set():
            try:
                if TASK_FILE.exists():
                    text = TASK_FILE.read_text(encoding="utf-8").strip()
                    if text and text != last:
                        last = text
                        state["task"] = text
                        state["changed"] = True
                        log(f"指令更新: {text}")
            except OSError:
                pass
            stop.wait(0.5)

    threading.Thread(target=from_file, daemon=True).start()

    if sys.stdin and sys.stdin.isatty():
        def from_console() -> None:
            while not stop.is_set():
                try:
                    text = input("\n[指令] 输入英文任务并回车: ").strip()
                except (EOFError, OSError):
                    return
                if text:
                    state["task"] = text
                    state["changed"] = True
                    log(f"指令更新: {text}")

        threading.Thread(target=from_console, daemon=True).start()


def render_cams(renderer, data) -> dict[str, np.ndarray]:
    out = {}
    for cam in CAMS:
        renderer.update_scene(data, camera=cam)
        out[cam] = renderer.render()
    return out


def build_obs(policy, frames: dict[str, np.ndarray], qpos_rad: np.ndarray, task: str):
    def to_tensor(rgb: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255.0)

    state_deg = torch.from_numpy(np.rad2deg(qpos_rad).astype(np.float32))
    obs = {
        CAM_KEYS[0]: to_tensor(frames["top_cam"]),
        CAM_KEYS[1]: to_tensor(frames["wrist_cam"]),
        CAM_KEYS[2]: to_tensor(frames["side_cam"]),
        "observation.state": state_deg,
        "task": task,
    }
    # 只保留模型声明过的特征，避免多余 key 触发校验错误
    return {k: v for k, v in obs.items() if k in policy.config.input_features or k == "task"}


def reset_episode(model, data, cube_xy, settle_steps: int = 30) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[6:9] = [cube_xy[0], cube_xy[1], 0.016]
    data.qpos[9:13] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    for _ in range(settle_steps):
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)


def run_eval(model, data, renderer, policy, preprocessor, postprocessor, smoother: ActionSmoother,
             episodes: int, max_seconds: float, seed: int, dump_dir: Path | None,
             hold_check: bool = False) -> None:
    rng = np.random.default_rng(seed)
    steps_per_control = max(1, int(round((1.0 / CONTROL_HZ) / model.opt.timestep)))
    max_steps = int(max_seconds * CONTROL_HZ)
    cube_id = model.body("red_cube").id
    site_id = model.site("gripperframe").id
    n_joints = min(N_JOINTS, model.nu, model.nq)
    hold_threshold = HOLD_LIFT_Z - 0.005  # 方块结束时仍高于 0.045 m 才算「保持住」
    ok = 0
    held_count = 0
    end_zs: list[float] = []
    hold_fracs: list[float] = []
    for ep in range(episodes):
        cube_xy = (float(rng.uniform(*CUBE_X)), float(rng.uniform(*CUBE_Y)))
        reset_episode(model, data, cube_xy)
        policy.reset()
        smoother.reset()
        lifted = False
        lift_step = -1
        post_lift_steps = 0
        post_lift_held = 0
        min_dist = float("inf")
        t0 = time.perf_counter()
        for i in range(max_steps):
            frames = render_cams(renderer, data)
            if dump_dir is not None and i % 15 == 0:
                dump_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dump_dir / f"ep{ep:02d}_{i:03d}.png"),
                            cv2.cvtColor(frames["top_cam"], cv2.COLOR_RGB2BGR))
            obs = build_obs(policy, frames, data.qpos[:n_joints].copy(), INITIAL_TASK)
            batch = preprocessor(obs)
            with torch.inference_mode():
                action = postprocessor(policy.select_action(batch))
            action_deg = smoother(action.squeeze(0).detach().cpu().numpy())
            target_rad = np.deg2rad(action_deg[:n_joints])
            if model.actuator_ctrlrange is not None and len(model.actuator_ctrlrange) >= n_joints:
                target_rad = np.clip(
                    target_rad, model.actuator_ctrlrange[:n_joints, 0], model.actuator_ctrlrange[:n_joints, 1]
                )
            data.ctrl[:n_joints] = target_rad
            for _ in range(steps_per_control):
                mujoco.mj_step(model, data)
            cube_z = float(data.xpos[cube_id][2])
            min_dist = min(min_dist, float(np.linalg.norm(data.site_xpos[site_id] - data.xpos[cube_id])))
            if lifted:
                post_lift_steps += 1
                post_lift_held += int(cube_z > hold_threshold)
            if not lifted and cube_z > HOLD_LIFT_Z:
                lifted = True
                lift_step = i
                if not hold_check:
                    break
        dur = time.perf_counter() - t0
        cube_z = float(data.xpos[cube_id][2])
        held = lifted and cube_z > hold_threshold
        ok += int(lifted)
        held_count += int(held)
        end_zs.append(cube_z)
        if lifted:
            hold_fracs.append(post_lift_held / post_lift_steps if post_lift_steps else 0.0)
        if hold_check:
            detail = f"抬起={'是' if lifted else '否'}(step {lift_step}) 保持={'是' if held else '否'} 结束z={cube_z:.3f}"
        else:
            detail = f"z={cube_z:.3f}"
        log(f"第 {ep + 1}/{episodes} 条：方块 ({cube_xy[0]:.3f},{cube_xy[1]:+.3f}) "
            f"{detail} 夹爪最近距离={min_dist:.3f}m -> {'成功' if lifted else '失败'}（{dur:.1f}s）")
    log(f"抓取成功率（抬起过）：{ok}/{episodes}")
    mean_end_z = float(np.mean(end_zs)) if end_zs else 0.0
    mean_hold_frac = float(np.mean(hold_fracs)) if hold_fracs else 0.0
    if hold_check:
        log(f"保持成功率（结束仍 >{hold_threshold:.3f} m）：{held_count}/{episodes}")
        log(f"保持明细：平均结束z={mean_end_z:.3f}m，抬起后保持比例均值={mean_hold_frac * 100:.1f}%")
    # 供批量评测脚本解析的稳定 ASCII 行（未开 --hold-check 时 held 记 n/a）
    held_txt = f"{held_count}/{episodes}" if hold_check else "n/a"
    log(f"EVAL_RESULT lift={ok}/{episodes} held={held_txt} "
        f"mean_end_z={mean_end_z:.4f} hold_frac={mean_hold_frac:.4f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="只做一次推理自检")
    parser.add_argument("--base", action="store_true", help="强制使用 lerobot/smolvla_base")
    parser.add_argument("--checkpoint", type=str, default=None, help="微调 checkpoint 目录")
    parser.add_argument("--eval-episodes", type=int, default=0, help="无窗口跑 N 条并统计成功率")
    parser.add_argument("--max-seconds", type=float, default=12.0, help="单条最长仿真秒数")
    parser.add_argument("--hold-check", action="store_true",
                        help="评估时抬起后不提前结束，额外统计「结束时仍抬起」的保持率")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dump-frames", type=str, default=None, help="把 top_cam 画面存到这里")
    parser.add_argument("--smooth-alpha", type=float, default=SMOOTH_ALPHA,
                        help="动作 EMA 平滑系数（1.0 关闭，默认 %.2f）" % SMOOTH_ALPHA)
    parser.add_argument("--gripper-slew", type=float, default=GRIPPER_SLEW_DEG,
                        help="夹爪每控制步最大变化 deg（0 关闭，默认 %.1f）" % GRIPPER_SLEW_DEG)
    parser.add_argument("--joint-slew", type=float, default=JOINT_SLEW_DEG,
                        help="手臂关节每控制步最大变化 deg（0 关闭，默认 %.1f）" % JOINT_SLEW_DEG)
    parser.add_argument("--arm-kv", type=float, default=None,
                        help="覆盖前 5 个手臂位置执行器的阻尼 kv（默认用模型值 2.731）")
    parser.add_argument("--cube-x", type=float, default=None, help="GUI 模式下方块起始 x（默认场景值 0.275）")
    parser.add_argument("--cube-y", type=float, default=None, help="GUI 模式下方块起始 y（默认场景值 0）")
    args = parser.parse_args()

    xml_path = build_scene()
    log(f"场景: {xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    log(f"模型加载完成 nq={model.nq} nu={model.nu} ncam={model.ncam}")
    if args.arm_kv is not None:
        for i in range(min(GRIPPER_IDX, model.nu)):
            kp = float(model.actuator_gainprm[i, 0])
            model.actuator_gainprm[i, 0] = kp
            model.actuator_biasprm[i, 1] = -kp
            model.actuator_biasprm[i, 2] = -float(args.arm_kv)
        log(f"手臂位置执行器 kv -> {args.arm_kv:g}")

    checkpoint = None
    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
    elif not args.base:
        checkpoint = find_latest_checkpoint()
        if checkpoint is None:
            log("outputs 里没有找到微调 checkpoint，回退到基础模型")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"正在加载 SmolVLA 到 {device} ...")
    policy, preprocessor, postprocessor = load_policy(device, checkpoint)
    log(f"SmolVLA 就绪 ({sum(p.numel() for p in policy.parameters()) / 1e6:.1f}M 参数)")

    renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)
    n_joints = min(N_JOINTS, model.nu, model.nq)
    steps_per_control = max(1, int(round((1.0 / CONTROL_HZ) / model.opt.timestep)))
    smoother = ActionSmoother(n_joints, args.smooth_alpha, args.gripper_slew, args.joint_slew)
    log(f"动作平滑: EMA α={args.smooth_alpha:.2f} | 关节限速 {args.joint_slew:.1f}°/步 | "
        f"夹爪限速 {args.gripper_slew:.1f}°/步")
    cube_body_id = model.body("red_cube").id

    # ---- 自检模式：一次渲染 + 一次推理 ----
    if args.smoke:
        frames = render_cams(renderer, data)
        obs = build_obs(policy, frames, data.qpos[:n_joints].copy(), INITIAL_TASK)
        batch = preprocessor(obs)
        t0 = time.perf_counter()
        with torch.inference_mode():
            action = postprocessor(policy.select_action(batch))
        log(
            f"推理成功: action shape={tuple(action.shape)} "
            f"动作(deg)={np.round(action.squeeze(0).cpu().numpy(), 1).tolist()} "
            f"耗时={(time.perf_counter() - t0) * 1000:.0f}ms"
        )
        renderer.close()
        return 0

    # ---- 无窗口评估模式 ----
    if args.eval_episodes > 0:
        dump_dir = Path(args.dump_frames) if args.dump_frames else None
        run_eval(model, data, renderer, policy, preprocessor, postprocessor, smoother,
                 args.eval_episodes, args.max_seconds, args.seed, dump_dir, args.hold_check)
        renderer.close()
        return 0

    if args.cube_x is not None or args.cube_y is not None:
        cx = args.cube_x if args.cube_x is not None else float(data.qpos[6])
        cy = args.cube_y if args.cube_y is not None else float(data.qpos[7])
        data.qpos[6:9] = [cx, cy, 0.016]
        data.qpos[9:13] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(model, data)
        log(f"方块起始位置: ({cx:.3f}, {cy:+.3f})")

    state: dict[str, object] = {"task": INITIAL_TASK, "changed": False}
    TASK_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not TASK_FILE.exists():
        TASK_FILE.write_text(INITIAL_TASK, encoding="utf-8")

    stop = threading.Event()
    start_task_watchers(state, stop)
    preview = open_preview()

    log("仿真启动：关闭 3D 窗口或在终端 Ctrl+C 结束；3D 窗口里按住 Ctrl + 右键拖动可移动方块")
    step_count = 0
    last_report = time.perf_counter()
    report_steps = 0
    last_infer_ms = 0.0
    hold_target: np.ndarray | None = None  # 抓取成功后锁定的关节目标
    lift_streak = 0  # 方块连续高于 HOLD_LIFT_Z 的控制步数

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                t_start = time.perf_counter()

                frames = render_cams(renderer, data)

                if preview is not None and not preview.closed:
                    canvas = np.hstack([frames["top_cam"], frames["wrist_cam"], frames["side_cam"]])
                    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
                    for i, cam in enumerate(CAMS):
                        cv2.putText(canvas, cam, (i * CAM_W + 8, 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(canvas, f"Task: {state['task']}", (8, CAM_H - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
                    preview.show(canvas)

                if state["changed"]:
                    # 丢弃旧指令下排好的动作队列，让新指令立即生效
                    policy.drop_queued_actions()
                    state["changed"] = False
                    if hold_target is not None:
                        hold_target = None
                        lift_streak = 0
                        log("指令变化，解除抓取保持，恢复策略控制")

                obs = build_obs(policy, frames, data.qpos[:n_joints].copy(), str(state["task"]))
                batch = preprocessor(obs)

                t_infer = time.perf_counter()
                with torch.inference_mode():
                    action = policy.select_action(batch)
                    action = postprocessor(action)
                last_infer_ms = (time.perf_counter() - t_infer) * 1000.0

                raw_deg = action.squeeze(0).detach().cpu().numpy()
                action_deg = smoother(raw_deg)
                target_rad = np.deg2rad(action_deg[:n_joints])
                if model.actuator_ctrlrange is not None and len(model.actuator_ctrlrange) >= n_joints:
                    target_rad = np.clip(
                        target_rad,
                        model.actuator_ctrlrange[:n_joints, 0],
                        model.actuator_ctrlrange[:n_joints, 1],
                    )
                if hold_target is not None:
                    # 已抓到：手臂冻结、夹爪保持闭合，不再跟随策略输出
                    data.ctrl[:n_joints] = hold_target
                else:
                    data.ctrl[:n_joints] = target_rad

                for _ in range(steps_per_control):
                    mujoco.mj_step(model, data)
                viewer.sync()

                if hold_target is None and HOLD_LIFT_Z > 0.0:
                    cube_z_now = float(data.xpos[cube_body_id][2])
                    if cube_z_now > HOLD_LIFT_Z:
                        lift_streak += 1
                        if lift_streak >= HOLD_CONFIRM_STEPS:
                            hold_target = data.qpos[:n_joints].copy()
                            # 夹爪保持当前的下压指令（不要用实测角，否则夹持力会消失）
                            hold_target[GRIPPER_IDX] = target_rad[GRIPPER_IDX]
                            log(f"抓取成功（方块 z={cube_z_now:.3f}，稳定 "
                                f"{HOLD_CONFIRM_STEPS} 步），锁定手臂保持，等待指令变化")
                    else:
                        lift_streak = 0

                step_count += 1
                report_steps += 1
                now = time.perf_counter()
                if now - last_report >= 5.0:
                    fps = report_steps / (now - last_report)
                    cube_z = float(data.xpos[cube_body_id][2])
                    grip_deg = float(np.rad2deg(data.qpos[GRIPPER_IDX])) if model.nq > GRIPPER_IDX else float("nan")
                    log(
                        f"步数 {step_count} | 实际 {fps:.1f}Hz | 上次推理 {last_infer_ms:.0f}ms | "
                        f"方块z={cube_z:.3f} 夹爪={grip_deg:.0f}° | "
                        f"任务: {state['task']} | 动作(deg): {np.round(action_deg[:n_joints], 1).tolist()}"
                    )
                    last_report = now
                    report_steps = 0

                elapsed = time.perf_counter() - t_start
                if elapsed < 1.0 / CONTROL_HZ:
                    time.sleep(1.0 / CONTROL_HZ - elapsed)
    except KeyboardInterrupt:
        log("收到 Ctrl+C，正在退出")
    finally:
        stop.set()
        if preview is not None:
            preview.close()
        renderer.close()
        log("仿真已停止")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
