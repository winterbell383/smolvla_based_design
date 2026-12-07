"""对比多个腕部相机候选视角，输出一张拼图供选择。"""

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco
import numpy as np

from sim_scene import build_scene, _look_at_axes

OUT = Path(r"D:\smolvla_work\logs")
OUT.mkdir(parents=True, exist_ok=True)

base_xml = build_scene()
tree = ET.parse(base_xml)
root = tree.getroot()

# 候选：世界坐标（home 姿态下） (pos, target)
CANDIDATES = {
    "camA": ((0.30, 0.090, 0.26), (0.42, 0.0, 0.12)),
    "camB": ((0.31, 0.070, 0.29), (0.40, 0.0, 0.16)),
    "camC": ((0.32, 0.060, 0.24), (0.42, 0.0, 0.05)),
    "camD": ((0.34, 0.050, 0.25), (0.41, 0.0, 0.00)),
}

model0 = mujoco.MjModel.from_xml_path(str(base_xml))
data0 = mujoco.MjData(model0)
mujoco.mj_forward(model0, data0)

gid = model0.body("gripper").id
r_g = data0.xmat[gid].reshape(3, 3).copy()
p_g = data0.xpos[gid].copy()

gripper_body = next(b for b in root.iter("body") if b.get("name") == "gripper")
for name, (pos, target) in CANDIDATES.items():
    x_w, y_w = _look_at_axes(pos, target)
    pos_l = r_g.T @ (np.array(pos) - p_g)
    x_l = r_g.T @ x_w
    y_l = r_g.T @ y_w
    cam = ET.SubElement(gripper_body, "camera", name=name,
                        pos=" ".join(f"{v:.6g}" for v in pos_l))
    cam.set("xyaxes", " ".join(f"{v:.6g}" for v in np.concatenate([x_l, y_l])))
    cam.set("fovy", "60")

tmp = OUT / "wrist_candidates.xml"
tree.write(tmp, encoding="utf-8")

model = mujoco.MjModel.from_xml_path(str(tmp))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=240, width=320)
tiles = []
for name in CANDIDATES:
    renderer.update_scene(data, camera=name)
    img = renderer.render()
    tile = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.putText(tile, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    tiles.append(tile)
renderer.update_scene(data, camera="top_cam")
top = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
cv2.putText(top, "top_cam", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
renderer.close()

if len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
sheet = np.vstack(rows)
cv2.imwrite(str(OUT / "wrist_candidates.png"), sheet)
cv2.imwrite(str(OUT / "top_cam_check.png"), top)
print("saved", OUT / "wrist_candidates.png")
