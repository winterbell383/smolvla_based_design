"""打印夹爪几何关系并渲染一个第三人称视角，便于确定腕部相机位置。"""

from pathlib import Path

import cv2
import mujoco
import numpy as np

from sim_scene import build_scene

OUT = Path(r"D:\smolvla_work\logs")
OUT.mkdir(parents=True, exist_ok=True)

xml_path = build_scene()
model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)


def show(name):
    bid = model.body(name).id
    print(f"body {name:22s} pos={np.round(data.xpos[bid], 4)}")
    return data.xpos[bid].copy()


for b in ("wrist", "gripper", "wrist_camera_mount", "wrist_camera", "moving_jaw_so101_v1"):
    show(b)

sid = model.site("gripperframe").id
print("site gripperframe pos:", np.round(data.site_xpos[sid], 4))
print("site gripperframe xmat (world axes as rows?):\n", np.round(data.site_xmat[sid].reshape(3, 3), 3))

print("\njoint names:", [model.joint(i).name for i in range(model.njnt)])
print("body names:", [model.body(i).name for i in range(model.nbody)])

# 第三人称视角：从 -y 方向看整个机械臂
renderer = mujoco.Renderer(model, height=360, width=640)
cam = mujoco.MjvCamera()
mujoco.mjv_defaultFreeCamera(model, cam)
cam.lookat[:] = [0.22, 0.0, 0.12]
cam.distance = 0.85
cam.azimuth = 90.0     # 从 -y 侧看
cam.elevation = -20.0
renderer.update_scene(data, camera=cam)
img = renderer.render()
cv2.imwrite(str(OUT / "probe_thirdperson.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

# 近景：夹爪和腕部相机模块
cam.lookat[:] = [0.34, 0.0, 0.22]
cam.distance = 0.35
cam.azimuth = 120.0
cam.elevation = -15.0
renderer.update_scene(data, camera=cam)
img = renderer.render()
cv2.imwrite(str(OUT / "probe_gripper_closeup.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
renderer.close()
print("saved third-person renders")
