"""构建 SO-101 仿真场景：全局俯视相机 + 腕部相机 + 桌面 + 可抓取红色方块。

不修改仓库里的原始模型文件，而是在同目录读取后生成一份新 XML
（默认写到 D:\\smolvla_work\\sim_assets\\so101_scene_cams.xml）。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_SIM_DIR = Path(r"D:\smolvla_work\SO-ARM100\Simulation\SO101")
OUT_DIR = Path(r"D:\smolvla_work\sim_assets")
OUT_NAME = "so101_scene_cams.xml"

# 放在夹爪可精确到达的区域（x<=0.31 时 IK 误差 <1mm）。
# 演示/GUI 的初始位置取训练范围 [0.25, 0.30] 的中心：x=0.30 是边缘，
# 策略在边缘更容易夹偏（实测偏 13mm 就会被指垫楔形挤出）。
# 采集（collect_demos）和评估（--eval-episodes）会各自随机/指定位置，不受这里影响。
CUBE_POS = (0.275, 0.0, 0.016)
CUBE_HALF = 0.015

# 全局相机：从侧前方俯瞰工作台
TOP_CAM_POS = (0.08, -0.42, 0.62)
TOP_CAM_TARGET = (0.28, 0.0, 0.08)
TOP_CAM_FOVY = 55.0

# 腕部相机：挂在 gripper 连杆上，位于指尖后方、沿接近轴看出去（跟着夹爪转）
WRIST_CAM_BODY = "gripper"
WRIST_CAM_BACK = 0.05    # 从指尖（gripperframe）沿 -x 后退多少
WRIST_CAM_AHEAD = 0.15   # 看向指尖前方多远
WRIST_CAM_FOVY = 75.0

# 第三路相机：从右前方看工作区（base 模型需要 camera1/2/3 三路）
SIDE_CAM_POS = (0.52, 0.34, 0.34)
SIDE_CAM_TARGET = (0.28, 0.0, 0.06)
SIDE_CAM_FOVY = 50.0


def _pick_base_xml(sim_dir: Path) -> Path:
    # 优先用仓库自带的、带校准腕部相机挂载的版本
    for name in ("so101_new_calib_camera.xml", "so101_new_calib.xml"):
        p = sim_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"{sim_dir} 下没有找到 SO-101 模型 XML")


def _look_at_axes(
    pos, target, up_hint=(0.0, 0.0, 1.0)
) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo 相机沿自身 -z 看：返回让相机朝向 target 的 (x_axis, y_axis)。"""
    pos = np.asarray(pos, dtype=float)
    target = np.asarray(target, dtype=float)
    z_axis = pos - target
    n = np.linalg.norm(z_axis)
    z_axis = z_axis / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
    up = np.asarray(up_hint, dtype=float)
    if abs(float(np.dot(z_axis, up))) > 0.9:
        up = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return x_axis, y_axis


def _find_body(root: ET.Element, names: tuple[str, ...]) -> ET.Element | None:
    for name in names:
        for body in root.iter("body"):
            if body.get("name") == name:
                return body
    return None


def _apply_solver_options(root: ET.Element) -> None:
    """打开 MuJoCo 的 noslip 迭代，消除持续接触下的缓慢切向渗漏（见常量注释）。"""
    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        # MuJoCo 参考顺序是 compiler → option → size/visual/default → worldbody，
        # 固定在 <compiler> 之后插入，避免上游 XML 结构变化时落到 worldbody 之后。
        compiler = root.find("compiler")
        index = list(root).index(compiler) + 1 if compiler is not None else 0
        root.insert(index, opt)
    opt.set("noslip_iterations", str(SOLVER_NOSLIP_ITERATIONS))


def _to_body_frame_camera(
    xml_path: Path, body_name: str, world_pos, world_target
) -> tuple[np.ndarray, np.ndarray]:
    """把世界坐标系下的相机位姿转到 body 坐标系（相机沿自身 -z 看）。"""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    bid = model.body(body_name).id
    p_body = data.xpos[bid].copy()
    r_body = data.xmat[bid].reshape(3, 3).copy()

    x_w, y_w = _look_at_axes(world_pos, world_target)
    pos_local = r_body.T @ (np.asarray(world_pos, dtype=float) - p_body)
    x_local = r_body.T @ x_w
    y_local = r_body.T @ y_w
    return pos_local, np.concatenate([x_local, y_local])


def _wrist_cam_world_from_site(xml_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """home 姿态下，从 gripperframe 推出腕部相机的世界位姿（沿接近轴看出去）。"""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sid = model.site("gripperframe").id
    p = data.site_xpos[sid].copy()
    x_axis = data.site_xmat[sid].reshape(3, 3)[:, 0]
    return p - WRIST_CAM_BACK * x_axis, p + WRIST_CAM_AHEAD * x_axis


GRIPPER_BODY = "gripper"
MOVING_JAW_BODY = "moving_jaw_so101_v1"
FIXED_JAW_MESH = "wrist_roll_follower_so101_v1"
MOVING_JAW_MESH = "moving_jaw_so101_v1"

# 夹爪碰撞垫片（盒体）的尺寸：沿接近方向 4cm、横向 2.4cm、厚 6mm。
# 加长版（5cm/6cm）会让前缘伸出指尖，和夹爪网格穿模；实测加长也没能消除滑脱，
# 所以保持 4cm。方块滑脱的根因是策略夹得偏 + 活动指垫闭合时面倾斜（楔形），
# 详见 logs/OPERATIONS.md 2026-11-21 09:57 条目。
PAD_HALF = (0.020, 0.012, 0.003)
PAD_CENTER_X = -0.020  # 从指尖往掌心方向 2cm
PAD_FRICTION = "4.0 0.005 0.0001"   # 橡胶垫片；默认为 2.0，实测滑动明显

# 接触阻抗：越接近 1 越硬。原来的 "0.95 0.99 0.001" 在 ~35N 夹持力下让方块
# 陷进 6mm 厚垫片 2~3mm，GUI 里看起来像指垫穿模。改成 0.99/0.999/0.0001 后
# 穿透降到 0.3~0.7mm，肉眼基本不可见；配合 noslip 仍保持零蠕滑。
# 注意：不要用负值 solref 直接刚度（-100000 会掉块，-300000 直接数值爆炸），
# solref 保持 "0.002 1"。
PAD_CUBE_SOLIMP = "0.99 0.999 0.0001"

# 可动指垫的闭合面在工作姿态下比固定指垫倾斜约 10°，曾用 -15° 旋转补偿来
# 抑制缓慢下滑。2026-11-23 用 60s 冻结探针定位到真正根因：方块相对固定垫以
# ~0.5mm/s 匀速滑动，法向力 29N、切向力仅 0.8N（≈重力），接触远未到摩擦上限
# —— 是默认求解器（pyramidal 锥、noslip=0）的软摩擦约束在持续切向载荷下渗漏。
# 打开 noslip 迭代后滑移归零。但 2026-11-23 又发现：边角只有 2~3 个接触点时，
# 方块会在两指间「抽搐/摇摆」（微步探针实测 20s 内偏移 5~10mm、|ω| 达 5~8rad/s，
# 而手臂 qvel 仅 0.1°/s）。-12° 补偿能把可动垫面调平行、接触点从 2 个回到 4~8 个，
# 抽搐消失；但**只对碰撞体生效**，可见垫片仍保持原始 0° 朝向（否则会与夹爪网格
# 穿模、画面也不像采集数据）。碰撞垫改为不可见，视觉垫片单独生成且不参与碰撞。
PAD_MOVING_TILT_DEG = -12.0

# MuJoCo 默认 noslip_iterations=0：正常求解后再做 N 次「无滑移」修正。
# 实测（2026-11-23，冻结保持 60s）：tilt=0 + noslip=0 时 5/5 方块滑出指垫；
# tilt=0 + noslip=10 时 5/5 保持，正常夹持的向下滑移 <0.01mm/s。300s 长测中心
# 位置 z 变化 <0.5mm；边角 2~3 触点抓取仍可能有缓慢侧移/转动（z 不下降），
# 需要单独留意。noslip=5 出现过向上漂移，10/20 均稳定，故取 10（官方文档建议
# 1~3，本模型是经验值）。25s 官方评测窗口太短，看不出蠕滑差异（跌破阈值要约 33s），
# 判定保持要用冻结 60s+ 的 creep_probe。
SOLVER_NOSLIP_ITERATIONS = 10

# 夹爪力矩上限（N·m）。上游 kp=998 配 ±3.35 N·m 时夹持法向力可达 90~300N，
# 策略只要夹得偏一点（方块中心偏离 site 前端 13mm）就会把 30mm 方块"挤"出去。
# 实测 ±1.0 N·m 时夹持力 25~35N，足够 80g 方块且不再打滑。
GRIPPER_FORCE_LIMIT = 1.0

# 上游 sts3215 位置执行器 kv=2.731，对手臂惯量来说欠阻尼（ζ≈0.2），运动时明显
# 振铃/发飘。只把 5 个手臂关节的 kv 提到 6.0（夹爪保持原值），实测同样动作下
# 关节加速度 max 从 6300~7200°/s² 降到 2500~6000°/s²，评估抬起/保持仍为 9~10/10。
# 注意：这会改变仿真动力学，后续新采集数据会与现有 100 条（kv=2.731）不同口径。
ARM_KV = 6.0


def _disable_bodies_collision(root: ET.Element, body_names: tuple[str, ...]) -> None:
    """把指定连杆上的 collision 网格设为不参与碰撞（凸包会堵死指间空隙）。"""
    for body in root.iter("body"):
        if body.get("name") not in body_names:
            continue
        for geom in body.findall("geom"):
            if geom.get("class") == "collision":
                geom.set("contype", "0")
                geom.set("conaffinity", "0")


def _mesh_inner_face(model, data, body_name: str, mesh_name: str, site_id: int):
    """返回该网格在 site 坐标系里、指尖区域内的 z 极值（朝内的一面）。"""
    import mujoco

    gid = None
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if model.body(model.geom_bodyid[g]).name != body_name:
            continue
        mid = model.geom_dataid[g]
        if model.mesh(mid).name == mesh_name:
            gid = g
            break
    if gid is None:
        raise RuntimeError(f"找不到 {body_name}/{mesh_name} 的碰撞网格")

    mid = model.geom_dataid[gid]
    adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    verts = model.mesh_vert[adr : adr + num]
    world = data.geom_xpos[gid] + verts @ data.geom_xmat[gid].reshape(3, 3).T
    site_p = data.site_xpos[site_id]
    site_r = data.site_xmat[site_id].reshape(3, 3)
    rel = (world - site_p) @ site_r
    near = rel[(rel[:, 0] > -0.035) & (rel[:, 0] < 0.005) & (np.abs(rel[:, 1]) < 0.025)]
    if not len(near):
        raise RuntimeError(f"{mesh_name} 指尖区域没有顶点")
    return float(near[:, 2].min()), float(near[:, 2].max())


def _add_gripper_pads(root: ET.Element, xml_path: Path) -> None:
    """给夹爪注入两块平行碰撞垫片，并把原始网格碰撞关掉。"""
    import mujoco

    _disable_bodies_collision(
        root, (GRIPPER_BODY, MOVING_JAW_BODY, "wrist_camera_mount", "wrist_camera")
    )
    # 先写一版（碰撞已关闭、还没有垫片），用来算连杆局部坐标
    ET.ElementTree(root).write(xml_path, encoding="utf-8")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    site_id = model.site("gripperframe").id
    site_p = data.site_xpos[site_id].copy()
    site_r = data.site_xmat[site_id].reshape(3, 3).copy()

    fixed_lo, fixed_hi = _mesh_inner_face(model, data, GRIPPER_BODY, FIXED_JAW_MESH, site_id)
    mov_lo, mov_hi = _mesh_inner_face(model, data, MOVING_JAW_BODY, MOVING_JAW_MESH, site_id)

    specs = (
        (GRIPPER_BODY, np.array([PAD_CENTER_X, 0.0, fixed_hi - PAD_HALF[2]]), "pad_fixed"),
        (MOVING_JAW_BODY, np.array([PAD_CENTER_X, 0.0, mov_lo + PAD_HALF[2]]), "pad_moving"),
    )
    for body_name, offset_site, pad_name in specs:
        bid = model.body(body_name).id
        body_p = data.xpos[bid].copy()
        body_r = data.xmat[bid].reshape(3, 3).copy()
        pos_w = site_p + site_r @ offset_site
        pos_local = body_r.T @ (pos_w - body_p)
        r_local = body_r.T @ site_r
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, r_local.flatten())
        quat_visual = quat.copy()
        if pad_name == "pad_moving" and PAD_MOVING_TILT_DEG:
            # 在 geom 局部系里绕 y 轴旋转，使闭合时的可动垫面与固定垫面平行
            qrot = np.zeros(4)
            mujoco.mju_axisAngle2Quat(qrot, np.array([0.0, -1.0, 0.0]),
                                      np.deg2rad(PAD_MOVING_TILT_DEG))
            qnew = np.zeros(4)
            mujoco.mju_mulQuat(qnew, quat, qrot)
            quat = qnew
        body_el = _find_body(root, (body_name,))
        if body_el is None:
            raise RuntimeError(f"XML 里找不到 {body_name}")
        if pad_name == "pad_moving":
            # 碰撞垫：带 -12° 补偿、不可见（alpha=0，group=3）
            ET.SubElement(
                body_el, "geom", name=pad_name, type="box",
                size=" ".join(f"{v:g}" for v in PAD_HALF),
                pos=" ".join(f"{v:.6g}" for v in pos_local),
                quat=" ".join(f"{v:.6g}" for v in quat),
                friction=PAD_FRICTION, rgba="0 0 0 0", group="3",
                contype="1", conaffinity="1",
                solref="0.002 1", solimp=PAD_CUBE_SOLIMP,
            )
            # 视觉垫片：保持原始 0° 朝向、绿色可见、不参与碰撞
            ET.SubElement(
                body_el, "geom", name="pad_moving_visual", type="box",
                size=" ".join(f"{v:g}" for v in PAD_HALF),
                pos=" ".join(f"{v:.6g}" for v in pos_local),
                quat=" ".join(f"{v:.6g}" for v in quat_visual),
                rgba="0.25 0.85 0.35 1", group="2",
                contype="0", conaffinity="0",
            )
        else:
            ET.SubElement(
                body_el, "geom", name=pad_name, type="box",
                size=" ".join(f"{v:g}" for v in PAD_HALF),
                pos=" ".join(f"{v:.6g}" for v in pos_local),
                quat=" ".join(f"{v:.6g}" for v in quat),
                friction=PAD_FRICTION, rgba="0.25 0.85 0.35 1", group="2",
                contype="1", conaffinity="1",
                solref="0.002 1", solimp=PAD_CUBE_SOLIMP,
            )
    print(
        f"[sim_scene] 夹爪垫片: fixed_face_z={fixed_hi:+.4f} moving_face_z={mov_lo:+.4f} "
        f"(site 坐标)"
    )


def _limit_gripper_force(root: ET.Element) -> None:
    """把夹爪执行器的力矩上限改小，避免大力夹持把方块挤飞。"""
    act = root.find("actuator")
    if act is None:
        return
    for el in act:
        if el.get("name") == "gripper":
            el.set("forcerange", f"-{GRIPPER_FORCE_LIMIT:g} {GRIPPER_FORCE_LIMIT:g}")


def _tune_arm_damping(root: ET.Element) -> None:
    """提高 5 个手臂位置执行器的阻尼，抑制欠阻尼振铃（夹爪不动）。"""
    act = root.find("actuator")
    if act is None:
        return
    names = {"shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"}
    for el in act:
        if el.get("name") in names:
            el.set("kv", f"{ARM_KV:g}")


def build_scene(sim_dir: Path = REPO_SIM_DIR, out_xml: Path | None = None) -> Path:
    sim_dir = Path(sim_dir)
    out_xml = Path(out_xml) if out_xml is not None else OUT_DIR / OUT_NAME
    out_xml.parent.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(_pick_base_xml(sim_dir))
    root = tree.getroot()

    # 生成的 XML 放在仓库外，meshdir 需要改成绝对路径
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("meshdir", (sim_dir / "assets").as_posix())

    _apply_solver_options(root)

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("模型 XML 里没有 worldbody")

    ET.SubElement(
        worldbody, "light", pos="0.2 0 1.2", dir="0 0 -1", diffuse="0.9 0.9 0.9"
    )
    # 补光：腕部相机接近水平看出去时只有顶光会很暗
    ET.SubElement(
        worldbody, "light", pos="0.55 -0.35 0.45", dir="-0.55 0.55 -0.35",
        diffuse="0.55 0.55 0.55", specular="0.1 0.1 0.1",
    )
    ET.SubElement(
        worldbody, "geom", name="sim_table", type="plane",
        size="1 1 0.05", rgba="0.82 0.84 0.86 1", friction="1.2 0.005 0.0001",
    )
    top_x, top_y = _look_at_axes(TOP_CAM_POS, TOP_CAM_TARGET)
    top_cam = ET.SubElement(worldbody, "camera", name="top_cam", pos="%.4f %.4f %.4f" % TOP_CAM_POS)
    top_cam.set("xyaxes", " ".join(f"{v:.6g}" for v in np.concatenate([top_x, top_y])))
    top_cam.set("fovy", f"{TOP_CAM_FOVY:g}")

    side_x, side_y = _look_at_axes(SIDE_CAM_POS, SIDE_CAM_TARGET)
    side_cam = ET.SubElement(worldbody, "camera", name="side_cam", pos="%.4f %.4f %.4f" % SIDE_CAM_POS)
    side_cam.set("xyaxes", " ".join(f"{v:.6g}" for v in np.concatenate([side_x, side_y])))
    side_cam.set("fovy", f"{SIDE_CAM_FOVY:g}")

    cube = ET.SubElement(
        worldbody, "body", name="red_cube",
        pos="%.4f %.4f %.4f" % CUBE_POS,
    )
    ET.SubElement(cube, "freejoint", name="red_cube_joint")
    ET.SubElement(
        cube, "geom", name="red_cube_geom", type="box",
        size=f"{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}",
        rgba="0.92 0.18 0.18 1", mass="0.08", friction="2.0 0.005 0.0001",
        # 默认 solref 对 80g 的小方块太软，夹紧时会被压进方块 1cm 以上
        solref="0.002 1", solimp=PAD_CUBE_SOLIMP,
    )

    cam_body = _find_body(root, (WRIST_CAM_BODY, "gripper", "wrist"))
    if cam_body is None:
        cam_body = worldbody
    wrist_cam = ET.SubElement(cam_body, "camera", name="wrist_cam", fovy=f"{WRIST_CAM_FOVY:g}")
    body_name = cam_body.get("name")

    # 先写一遍，再加载模型把世界位姿换算到连杆坐标系，最后写最终版本
    tree.write(out_xml, encoding="utf-8")
    if body_name:
        try:
            cam_pos, cam_target = _wrist_cam_world_from_site(out_xml)
            pos, xyaxes = _to_body_frame_camera(out_xml, body_name, cam_pos, cam_target)
            wrist_cam.set("pos", " ".join(f"{v:.6g}" for v in pos))
            wrist_cam.set("xyaxes", " ".join(f"{v:.6g}" for v in xyaxes))
        except Exception as exc:  # 退化成默认朝向，不阻塞主流程
            print(f"[sim_scene] 腕部相机朝向计算失败，使用默认值: {exc}")
    tree.write(out_xml, encoding="utf-8")
    _add_gripper_pads(root, out_xml)
    _limit_gripper_force(root)
    _tune_arm_damping(root)
    tree.write(out_xml, encoding="utf-8")
    return out_xml


if __name__ == "__main__":
    print(build_scene())
