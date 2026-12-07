"""验证 smolvla_base 的归一化统计量是否生效，并查看原始输出量级。"""

import glob

import mujoco
import numpy as np
import torch
from safetensors.torch import load_file

from sim_scene import build_scene

xml = build_scene()
model = mujoco.MjModel.from_xml_path(str(xml))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=240, width=320)
renderer.update_scene(data, camera="top_cam")
top = renderer.render()
renderer.update_scene(data, camera="wrist_cam")
wrist = renderer.render()
renderer.close()

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path="lerobot/smolvla_base")
policy.config.empty_cameras = 1

qpos_deg = np.rad2deg(data.qpos[:6]).astype(np.float32)


def to_t(img):
    return torch.from_numpy(img.copy()).permute(2, 0, 1).float().div(255.0)


obs = {
    "observation.images.camera1": to_t(top),
    "observation.images.camera2": to_t(wrist),
    "observation.state": torch.from_numpy(qpos_deg),
    "task": "pick up the red cube",
}
batch = pre(obs)

with torch.inference_mode():
    raw = policy.predict_action_chunk(batch)

print("raw action chunk shape:", tuple(raw.shape))
print("raw[0,0] (normalized):", np.round(raw[0, 0].cpu().numpy(), 3))
print("raw mean over chunk:", np.round(raw[0].mean(0).cpu().numpy(), 3))
print("raw std over chunk :", np.round(raw[0].std(0).cpu().numpy(), 3))

snap = glob.glob(r"D:/smolvla_work/cache/hf/hub/models--lerobot--smolvla_base/snapshots/*/")[0]
stats = load_file(snap + "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
for name in ("so100.buffer", "so100-blue.buffer", "so100-red.buffer"):
    mean = stats[f"{name}.action.mean"]
    std = stats[f"{name}.action.std"]
    act = raw[0].cpu() * std + mean
    print(f"\n[{name}] first action (deg): {np.round(act[0].numpy(), 1)}")
    print(f"[{name}] chunk min/max (deg): {np.round(act.min(0).values.numpy(), 1)} / "
          f"{np.round(act.max(0).values.numpy(), 1)}")
