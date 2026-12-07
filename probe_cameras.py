"""无界面渲染检查：确认 top_cam / wrist_cam / side_cam 的视角和场景内容正确。"""

from pathlib import Path

import cv2
import mujoco
import numpy as np

from sim_scene import build_scene

OUT = Path(r"D:\smolvla_work\logs")
OUT.mkdir(parents=True, exist_ok=True)

xml_path = build_scene()
print("XML:", xml_path)

model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print(f"nq={model.nq} nu={model.nu} ncam={model.ncam}")
for name in ("top_cam", "wrist_cam", "side_cam"):
    print(f"camera '{name}' id={model.camera(name).id}")

try:
    print("gripperframe pos:", np.round(data.site_xpos[model.site("gripperframe").id], 4))
except KeyError:
    print("no gripperframe site")

try:
    print("wrist_camera body pos:", np.round(data.xpos[model.body("wrist_camera").id], 4))
except KeyError:
    print("no wrist_camera body")

print("cube qpos (freejoint):", np.round(data.qpos[-7:], 4))

renderer = mujoco.Renderer(model, height=240, width=320)
for cam in ("top_cam", "wrist_cam", "side_cam"):
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    p = OUT / f"probe_{cam}.png"
    cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"saved {p}  mean={img.mean():.1f}")
renderer.close()
