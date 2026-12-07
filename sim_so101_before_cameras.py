import time
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np
import torch

try:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    HAS_PROCESSOR = True
except ImportError:
    from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    HAS_PROCESSOR = False

# 1. 定位 SO-101 官方 MuJoCo 场景文件
sim_dir = Path(r"D:\smolvla_work\SO-ARM100\Simulation\SO101")
xml_candidates = [sim_dir / "scene.xml", sim_dir / "so101_new_calib.xml"]
xml_path = next((p for p in xml_candidates if p.exists()), None)
if xml_path is None:
    xmls = list(sim_dir.glob("*.xml"))
    if not xmls:
        raise FileNotFoundError(f"未在 {sim_dir} 找到 SO-101 的 XML 文件，请检查仓库目录。")
    xml_path = xmls[0]

print(f"1/3 加载 SO-101 仿真模型: {xml_path}")
model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

# 初始化离屏渲染器（自动适配默认缓冲区上限）
cam_h = min(480, model.vis.global_.offheight)
cam_w = min(640, model.vis.global_.offwidth)
renderer = mujoco.Renderer(model, height=cam_h, width=cam_w)

# 2. 加载本地缓存的 SmolVLA 模型到 5060 Ti
device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "lerobot/smolvla_base"
print(f"2/3 正在将 SmolVLA 加载到 {device}...")
policy = SmolVLAPolicy.from_pretrained(model_id).to(device)
policy.eval()

preprocessor, postprocessor = (None, None)
if HAS_PROCESSOR:
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=model_id)

n_joints = min(6, model.nu, model.nq)
control_hz = 30.0
steps_per_control = max(1, int(round((1.0 / control_hz) / model.opt.timestep)))
task_prompt = "pick up the cube"

print("3/3 启动 3D 仿真窗口（点击窗口右上角 × 或在 CMD 按 Ctrl+C 停止）...")

# 3. 启动交互式 3D 窗口并运行闭环推理
with mujoco.viewer.launch_passive(model, data) as viewer:
    step_count = 0
    while viewer.is_running():
        t_start = time.perf_counter()

        # 渲染虚拟相机画面 -> (1, 3, H, W)
        renderer.update_scene(data)
        rgb = renderer.render()
        img_tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)

        # 读取当前 6 个关节角度（弧度转角度）
        state_deg = np.rad2deg(data.qpos[:n_joints]).astype(np.float32)
        state_tensor = torch.from_numpy(state_deg).unsqueeze(0).to(device)

        # 动态匹配模型所需的输入字典
        obs = {"task": task_prompt}
        for key, feat in policy.config.input_features.items():
            if "image" in key:
                obs[key] = img_tensor
            elif "state" in key:
                obs[key] = state_tensor
            else:
                obs[key] = torch.zeros(1, *feat.shape, device=device)

        if HAS_PROCESSOR:
            batch = preprocessor(obs)
        else:
            obs["task"] = [obs["task"]]
            batch = obs

        # 推理输出目标关节位置并驱动仿真舵机
        with torch.inference_mode():
            action = policy.select_action(batch)
            if HAS_PROCESSOR:
                action = postprocessor(action)

        action_deg = action.squeeze(0).detach().cpu().numpy()
        target_rad = np.deg2rad(action_deg[:n_joints])
        if model.actuator_ctrlrange is not None and len(model.actuator_ctrlrange) >= n_joints:
            target_rad = np.clip(
                target_rad,
                model.actuator_ctrlrange[:n_joints, 0],
                model.actuator_ctrlrange[:n_joints, 1],
            )
        data.ctrl[:n_joints] = target_rad

        # 推进物理仿真步进并刷新画面
        for _ in range(steps_per_control):
            mujoco.mj_step(model, data)
        viewer.sync()

        step_count += 1
        if step_count % 30 == 0:
            print(f"仿真运行中 | 已执行 {step_count} 步 | 当前关节目标(度): {np.round(action_deg[:n_joints], 1)}")

        # 保持约 30Hz 实时节奏
        elapsed = time.perf_counter() - t_start
        if elapsed < (1.0 / control_hz):
            time.sleep((1.0 / control_hz) - elapsed)

renderer.close()
print("仿真已停止。")