# SO-101 + SmolVLA 仿真抓取项目报告

> 生成日期：2026-11-21
> 适用范围：`D:\smolvla_work` 全部脚本与产物
> 数据集状态：已扩充到 **100 条 / 26236 帧**（`collect_demos.py --episodes 100`，10:10 完成）。
> 文中 §8.3 / §10.2 的「30 条数据 / 6000 步」结果属于旧数据集，2000/4000/6000 三个
> checkpoint 仍基于旧数据；新数据尚未训练。

---

## 1. 摘要

本项目在 MuJoCo 中搭建 SO-101 六轴机械臂 + 三路相机的抓取场景，用脚本化 IK 采集
「抓红色方块」演示，微调开源视觉-语言-动作模型 **SmolVLA**（`lerobot/smolvla_base`），
再把微调权重接回仿真做闭环推理，验证「仿真采集 → 训练 → 闭环部署」的完整链路。

核心结论：

- 整条链路可复现：30 条演示、6000 步训练（约 2.4 小时 / RTX 5060 Ti）后，
  策略能在仿真中完成抓取，n=10 评估成功率约 7~9/10（有方差）。
- 策略精度是当前主要瓶颈：抓取位置偶发偏前约 14 mm，导致方块被夹在指垫边缘；
  仿真侧已通过摩擦、力矩、动作平滑、抓取锁定等手段缓解，但不能完全消除。
- 数据规模是最值得投入的方向：本项目后续方向是扩到 100 条以上演示并重新训练。

---

## 2. 任务定义

| 项目 | 内容 |
|---|---|
| 机器人 | SO-101（6 自由度：shoulder_pan / lift / elbow / wrist_flex / wrist_roll / gripper） |
| 任务 | 用自然语言指令「pick up the red cube」抓取桌面上的红色方块 |
| 输出 | 6 维关节目标角度（度），写入 MuJoCo 位置执行器 |
| 观测 | 3 路 RGB（俯视 `top_cam`、腕部 `wrist_cam`、侧视 `side_cam`）+ 6 维关节角 |
| 成功判据 | 方块中心高度 > 0.05 m（注意：这是「抬起过」的口径，见 §10.3） |

---

## 3. 系统架构

```
                  ┌─────────────────────┐
                  │  SO-ARM100 上游模型   │  （只读）
                  │  so101_new_calib.xml │
                  └──────────┬──────────┘
                             │ sim_scene.py 注入
                             ▼
             ┌────────────────────────────────┐
             │ sim_assets/so101_scene_cams.xml │  灯光/桌面/3 相机/方块/垫片/力矩上限
             └───────┬────────────────┬───────┘
                     │                │
     ┌───────────────▼──────┐   ┌─────▼────────────────┐
     │ collect_demos.py     │   │ sim_so101.py         │
     │ 脚本化 IK 采集        │   │ 策略闭环推理/GUI/评估  │
     └───────┬──────────────┘   └─────┬────────────────┘
             │ LeRobot 数据集          │
             ▼                        │
   datasets/so101_pick_cube            │
             │                        │
             ▼                        │
   ┌──────────────────────┐           │
   │ train_smolvla.py      │           │
   │ SmolVLA 微调          │           │
   └───────┬──────────────┘           │
           │ checkpoints/NNNNNN/      │
           └──────────►───────────────┘
```

数据流：演示数据只用于训练；推理时策略每一步读当前三路画面 + 关节角，输出未来 50 步动作，
按 30 Hz 控制周期逐个下发到位置执行器。

---

## 4. 环境搭建

### 4.1 硬件

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti，17.1 GB 显存，算力 sm_120（Blackwell） |
| 系统 | Windows 11 Pro 10.0.26100 |
| 磁盘 | D: 盘 1.5 TB（报告时剩余约 800 GB） |

### 4.2 软件版本（实测）

| 组件 | 版本 | 说明 |
|---|---|---|
| Python | 3.13.9 | 项目自带 `.venv` |
| PyTorch | 2.11.0+cu128 | `cuda build 12.8`，CUDA 可用 |
| torchvision | 0.26.0+cu128 | |
| CUDA 运行库 | 随 wheel 自带 | `torch/lib/` 下有 `cudart64_12.dll`、`cublas*`、`cudnn64_9.dll`；**不需要**装 CUDA Toolkit，也没有 `nvidia-*` pip 包 |
| cuDNN | 91900 | |
| lerobot | 0.7.0 | 策略、数据集、训练入口 |
| MuJoCo | 4.0.1 | `mujoco`、`mujoco-core`、`mujoco-studio` 均 4.0.1 |
| PyAV | 19.0.2 | 与 lerobot 0.7.0 要求的 `av>=15,<16` 不兼容，需要补丁 |
| transformers | 5.22.2 | |
| accelerate | 1.15.0 | |
| datasets | 5.2.0 | |
| huggingface_hub | 2.4.0 | |

### 4.3 目录结构

| 路径 | 作用 |
|---|---|
| `sim_scene.py` | 生成场景 XML：灯光、桌面、三路相机、红方块、夹爪垫片、夹爪力矩上限 |
| `sim_so101.py` | 主程序：渲染三相机 → 预处理 → SmolVLA 推理 → 驱动关节；支持 GUI / `--smoke` / `--eval-episodes` |
| `so101_ik.py` | numpy 阻尼最小二乘 IK + 抓取位姿与下探路点规划 |
| `collect_demos.py` | 脚本化 IK 采集演示，写 LeRobot v3 数据集，支持断点续采与暂停 |
| `train_smolvla.py` | `lerobot-train` 包装器：PyAV 补丁 + `logs/PAUSE` 暂停 |
| `watch_train.py` / `watch_train.bat` | 独立控制台看板（只读日志） |
| `lerobot_compat.py` | lerobot 0.7.0 与 PyAV 19 的兼容补丁 |
| `replay_demo.py` | 把数据集里的演示动作在 MuJoCo 中重放（本报告新增） |
| `probe_cameras.py` / `probe_wrist.py` / `probe_geometry.py` | 相机/几何无界面检查 |
| `probe_grasp*.py` | IK 抓取可行性探针（部分已过时） |
| `logs/diagnostics/*.py` | 抖动/抓取/接触诊断探针（本报告新增） |
| `task.txt` | 实时指令文件（GUI 每 0.5 s 轮询） |
| `datasets/so101_pick_cube/` | LeRobot v3 数据集 |
| `outputs/smolvla_so101/checkpoints/` | 微调 checkpoint（每个约 1.6 GB） |
| `cache/hf/` | 离线 HuggingFace 缓存（smolvla_base + SmolVLA2 tokenizer） |
| `SO-ARM100/` | 上游模型仓库，**只读** |
| `logs/OPERATIONS.md` | 按时间记录的操作日志 |
| `sim_assets/` | 生成的场景 XML |
| `.venv/` | Python 环境 |

### 4.4 环境变量与离线运行

```cmd
set HF_HOME=D:\smolvla_work\cache\hf
set HF_HUB_OFFLINE=1
```

模型与 tokenizer 均已缓存到 `cache/hf`，可完全离线运行。

### 4.5 依赖安装要点

- **PyAV 兼容**：lerobot 0.7.0 要求 `av>=15,<16`，本机是 19.0.2，缺 `av.option` 和
  `Codec.descriptor`。`lerobot_compat.py` 做了运行时补丁；**任何 `import lerobot` 之前必须先
  `import lerobot_compat`**（`train_smolvla.py` 已内置）。
- **Windows 进程池**：`dataset.save_episode()` 必须 `parallel_encoding=False`，
  否则 `BrokenProcessPool`；训练 dataloader 必须 `--num_workers=0`，否则卡死。
- **`.bat` 换行**：必须 CRLF，LF 会让 cmd 吃掉行首字符。

---

## 5. 仿真场景

### 5.1 上游模型

`SO-ARM100/Simulation/SO101/so101_new_calib.xml` 提供机械臂本体。项目约定**不修改上游文件**，
所有改动通过 `sim_scene.py` 解析 XML 后注入，输出到 `sim_assets/so101_scene_cams.xml`。

### 5.2 场景注入内容

`sim_scene.build_scene()` 依次做：

1. 把 `<compiler meshdir>` 改为上游 assets 的绝对路径；
2. 加主光源 + 补光（腕部相机接近水平看出去时只有顶光会很暗）；
3. 加地面/桌面 plane（`friction="1.2 ..."`，`rgba` 浅灰）；
4. 加 `top_cam`、`side_cam`（世界坐标 + look-at 换算的 xyaxes）；
5. 加红色方块 `red_cube`（freejoint，30 mm 立方，mass 0.08 kg）；
6. 加 `wrist_cam`（挂到 `gripper` 连杆，先写临时 XML、加载模型把世界位姿换算到连杆坐标系）；
7. 注入夹爪垫片 `pad_fixed` / `pad_moving`（见 §5.6）；
8. 把夹爪执行器的力矩上限改为 ±1.0 N·m（见 §5.7）。

### 5.3 执行器与动力学参数

上游 `sts3215` class 默认值（全部 6 个位置执行器）：

| 参数 | 值 |
|---|---|
| 执行器类型 | MuJoCo `<position>`（PD，无积分项） |
| kp | 998.22 |
| kv | 2.731 |
| forcerange | ±3.35 N·m（夹爪被项目改为 ±1.0） |
| 关节 damping | 0.60 |
| 关节 frictionloss | 0.052 |
| 关节 armature | 0.028 |
| timestep | 0.002 s |
| integrator | Euler（0） |
| 控制频率 | 30 Hz（每个控制周期 17 个物理步） |

**动态特性**（用 `mj_fullM` 实测）：

- 等效阻尼比 ζ ≈ 0.20–0.26，固有频率 23–30 Hz → 欠阻尼；
- 阶跃 17° 超调约 6°，振铃约 0.26 s；
- 目标不变时关节 3 秒内抖动 0.0000°（数值稳定）；
- PD 稳态跟踪误差：手臂 0.02–0.39°，夹爪约 1°。

> 注意：这不是 PID。没有积分项，重力下存在微小稳态误差，但对本项目可忽略。

### 5.4 相机

| 相机 | 位置/朝向 | 分辨率 |
|---|---|---|
| `top_cam` | 世界坐标 `(0.08, -0.42, 0.62)`，看向 `(0.28, 0, 0.08)`，fovy 55° | 320×240 |
| `wrist_cam` | 挂在 `gripper` 连杆上，从指尖后退 5 cm，看向前方 15 cm，fovy 75° | 320×240 |
| `side_cam` | 世界坐标 `(0.52, 0.34, 0.34)`，看向 `(0.28, 0, 0.06)`，fovy 50° | 320×240 |

模型内部用 `resize_with_pad` 到 512×512；送入网络前把 `float[0,1]` 三通道张量。

### 5.5 方块与接触

| 参数 | 值 |
|---|---|
| 尺寸 | 30 mm 立方（`CUBE_HALF=0.015`） |
| 质量 | 0.08 kg |
| 摩擦 | 2.0（原 1.5，本次调优提高） |
| 接触 | `solref="0.002 1"`、`solimp="0.95 0.99 0.001"` |
| 初始高度 | 中心 z = 0.016 m |
| GUI 默认位置 | `(0.275, 0)`（原 0.30，训练范围中心） |
| 采集随机范围 | x ∈ [0.25, 0.30]，y ∈ [−0.06, 0.06] |

### 5.6 夹爪碰撞垫片

**为什么需要垫片**：`wrist_roll_follower_so101_v1` 和 `moving_jaw_so101_v1` 的碰撞网格是凸包，
会把两指之间的空隙填死，方块被「挤出去」。`sim_scene.py` 关闭这两个连杆（含腕部相机）的
`collision` geom，再注入两块平行 box 垫片：

| 参数 | 值 |
|---|---|
| 尺寸（沿接近方向 × 横向 × 厚） | 40 mm × 24 mm × 6 mm（`PAD_HALF=(0.020,0.012,0.003)`） |
| 位置 | 从指尖向掌心 20 mm（`PAD_CENTER_X=-0.020`） |
| 覆盖范围（site 系） | x ∈ [−40, 0] mm |
| 摩擦 | **4.0**（原 2.0，本次调优提高） |
| 接触 | `solref="0.002 1"`、`solimp="0.95 0.99 0.001"` |
| 全开间隙 | 80.6 mm（qpos≈90°） |
| 闭合间隙 | 6.4 mm（qpos=−10°） |

### 5.7 夹爪力矩上限（本次调优）

上游 ±3.35 N·m 在 kp=998 下可产生 **90–300 N** 的夹持法向力，对 80 g 方块过大：
策略只要夹偏一点，方块就会被「挤西瓜子」式弹出。现改为 `GRIPPER_FORCE_LIMIT=1.0`，
夹持力约 25–35 N，足够夹住且不再暴力弹出。

### 5.8 可达区与几何约束

- 夹爪朝下时 `gripperframe` 只有 **x ≤ 0.30 能精确到达**（IK 误差≈0）；
  x=0.33 约 4–5 mm，x=0.36 不可达（16 mm）。
- 朝下姿态 site 最高只能到 z≈0.07–0.10，因此**没有**「z=0.10 预抓取」这种轨迹。
- `gripperframe` 的 x 轴是接近方向（指尖），z 轴是两指开合方向；固定指内表面在 site z=0。
- 方块中心放在 site **+z 1.9 cm** 处（`CUBE_OFFSET_ALONG_JAW=0.019`），留 4 mm 间隙，
  否则下探时指垫会蹭到方块上棱。

---

## 6. 逆运动学与抓取规划（`so101_ik.py`）

- 算法：numpy 阻尼最小二乘（DLS）迭代，5 个关节（不含夹爪）。
- 约束：末端朝下、爪口方向固定、关节限位。
- 路点：接近 → 下探 → 闭合 → 抬起，每个路点独立求解。
- **两个关键坑**：
  1. **腕部 roll 有等价分支**（q5≈92° / 35°）。下探途中若跳分支，指垫会扫过方块。
     所有下探路点必须带同一个 `z_axis` 约束。
  2. **目标位姿必须由该位姿自己的 ẑ 算出后再解一次**，不能复用。
  修好后抓取成功率从 1/10 → 20/20。
- 采集时用同一套规划，保证演示动作平滑（每步 |Δ| 的 p99 ≤ 1.4°，夹爪是一次性
  100°→−10° 的快合）。

---

## 7. 数据采集（`collect_demos.py`）

### 7.1 流程

1. 随机采样方块位置 `(x, y) ∈ [0.25,0.30] × [−0.06,0.06]`；
2. 用 IK 生成抓取轨迹，逐帧驱动仿真（30 Hz）；
3. 每帧记录三路相机（320×240）、6 维关节角（度）、6 维动作（度）；
4. 写 LeRobot v3 数据集，`save_episode(parallel_encoding=False)`。

### 7.2 暂停 / 断点续采

- 新建 `logs\PAUSE` 即暂停（每帧检查），删除继续；
- Ctrl+C 丢弃当前条；重跑自动从 `dataset.meta.total_episodes` 续采。

### 7.3 LeRobot v3 数据集结构

```
datasets/so101_pick_cube/
├── data/chunk-000/file-000.parquet      # 状态/动作/时间戳/索引
├── videos/...                           # 3 路相机，AV1 编码，30 fps，320×240
├── meta/
│   ├── info.json                        # fps、features、总条数/帧数
│   ├── episodes/chunk-000/file-000.parquet
│   └── tasks.parquet
```

parquet 字段：`observation.state`（6 维，度）、`action`（6 维，度）、`timestamp`、
`frame_index`、`episode_index`、`index`、`task_index`。

> 数据集**不记录方块坐标**。需要重放演示时，可从「夹爪闭合那一帧」的正运动学反推：
> 方块中心 = `site + 0.019 m × ẑ`（`replay_demo.py` 已实现）。

### 7.4 数据统计（2026-11-21 10:10 完成，100 条）

| 指标 | 值 |
|---|---|
| 条数 | **100**（episode_index 0–99，连续） |
| 帧数 | **26236** |
| 每帧率 | 30 fps |
| 每条长度 | 250–274 帧（均值 262.4，约 8.3–9.1 s） |
| 视频 | 每相机 2 个 mp4（file-000 7884 帧 + file-001 18352 帧），合计与数据帧数一致 |
| 体积 | 约 0.24 GB |
| 任务数 | 1（`pick up the red cube`） |
| NaN | 0 |
| 动作平滑度 | 每条内 \|Δaction\| p99 ≤ 1.51°，最大 2.6°（夹爪 110° 单帧快合除外） |
| 夹爪大跳变 | 每条恰好 1 次（张开 → 闭合） |

完整性检查脚本：`python logs/diagnostics/check_dataset.py`。

> 注意：前 30 条是旧物理参数（夹爪 ±3.35 N·m、摩擦 2.0/1.5）采集的，后 70 条用的是
> 新参数（±1.0 N·m、摩擦 4.0/2.0）。两者画面与动作风格一致，物理差异只影响夹持阶段，
> 混合训练没有问题；若追求严格一致，可考虑重新采集前 30 条。

---

## 8. 训练（`train_smolvla.py`）

### 8.1 模型

- `lerobot/smolvla_base`：SmolVLA（SmolVLM2-500M-Video-Instruct 视觉语言骨干 + 动作专家）。
- 微调配置：`num_vlm_layers=16`、`expert_width_multiplier=0.75`、`freeze_vision_encoder=true`、
  `train_expert_only=true`、`train_state_proj=true`。
- 参数量：**450.0M**（加载日志实测）。
- 动作生成：flow matching，`num_steps=10`，`chunk_size=50`，`n_action_steps=50`。
- 归一化：图像 IDENTITY，状态/动作 MEAN_STD。

### 8.2 训练超参（历史 30 条那轮）

| 参数 | 值 |
|---|---|
| steps | 6000 |
| batch_size | 16 |
| lr | 1e-4（warmup 1000，decay 到 2.5e-6 @30000） |
| num_workers | 0（Windows 必须） |
| save_freq | 250 |
| log_freq | 50 |
| 数据轮数 | 12.18 epoch（96K 样本） |

### 8.3 实测性能（RTX 5060 Ti）

| 指标 | 值 |
|---|---|
| 单步耗时 | 1.44 s（约 11 samples/s） |
| 显存 | 6.10 GB |
| 6000 步总耗时 | 2:23:35 |
| 最终 loss | 0.017–0.020（step 50 是 0.379） |
| checkpoint | 000250…006000 共 24 个 + `last`，每个约 1.6 GB |

### 8.4 训练命令

```cmd
python train_smolvla.py --policy.type=smolvla ^
  --policy.pretrained_path=<smolvla_base 本地快照目录> --policy.push_to_hub=false ^
  --dataset.repo_id=local/so101_pick_cube --dataset.root=D:\smolvla_work\datasets\so101_pick_cube ^
  --dataset.video_backend=pyav --output_dir=outputs/smolvla_so101 ^
  --steps=15000 --batch_size=16 --num_workers=0 --save_freq=500 --log_freq=50
```

- `--policy.pretrained_path` **必须传本地快照目录**，传 `lerobot/smolvla_base` 会因 pathlib
  把 `/` 变 `\` 导致 repo id 校验失败。
- 训练必须直接调 `lt.main()`；用 `runpy.run_module` 会新建模块命名空间，暂停钩子失效。

### 8.5 暂停 / 恢复 / 监控

- 新建 `logs\PAUSE`：下一步挂起（状态在内存），删除继续；
- 彻底停：结束进程后用 `--resume=true` 从最新 `checkpoints\NNNNNN` 继续（15000 步配置下
  每 500 步存一次，约 13 分钟）；
- `watch_train.py` / `watch_train.bat`：每 5 s 刷新进度/剩余/loss/checkpoint（只读日志）；
  按 step 推进计时，超过 `--stall-seconds`（默认 180 s）不推进且无 `logs\PAUSE` 时响铃、
  改窗口标题、写 `logs\TRAIN_ALERT.txt`，恢复后自动清除。

---

## 9. 推理与闭环控制（`sim_so101.py`）

### 9.1 观测构建

每控制步渲染三路 320×240 RGB → `float[0,1]` → `camera1/2/3`；关节角转成度作为
`observation.state`（6 维）；`task` 文本来自 `task.txt`。只保留模型声明的特征键。

### 9.2 动作处理

1. 策略输出 6 维角度（度）；
2. 动作平滑（本次新增）：EMA α=0.3 + 夹爪限速 20°/步；
3. `deg2rad` 后按 `actuator_ctrlrange` 裁剪；
4. 写入 `data.ctrl`（6 个位置执行器）。

### 9.3 控制频率与动作队列

- 控制 30 Hz；每个控制周期推进 17 个物理步（0.034 s）。
- 动作队列 50 步：每 50 个控制步才重新推理一次；切换指令时必须
  `policy.drop_queued_actions()`。
- 实测 GUI 综合频率约 15 Hz（三路渲染 + 推理 2.4–2.5 s 的瓶颈），
  `--eval-episodes` 可达 20+ Hz。

### 9.4 动作平滑（本次新增 `ActionSmoother`）

**为什么要加**：flow-matching 每个 chunk 独立采样，逐帧目标有 1–3° 锯齿、chunk 间跳 2–3°；
kp=998/kv=2.731 的欠阻尼伺服会持续振铃。实测指令抖动 ≈ 运动抖动（wrist_roll 4.04 vs 4.07°），
说明抖动完全来自策略指令。

**实现**：

- 全部关节 EMA：`ema = α·new + (1−α)·ema`，α=0.3；
- 夹爪限速 20°/步（演示里夹爪是 1 帧 110° 快合，限速后 5 步到 90°，仍快于伺服物理闭合）；
- 参数：`--smooth-alpha`、`--gripper-slew`（1.0 / 0 即关闭）；
- 离线回放验证：运动残差 j4 0.92→0.48°，j5 0.92→0.48°，j1 0.55→0.24°。

### 9.5 抓取成功锁定（本次新增）

- 条件：方块中心连续 10 个控制步（0.33 s）高于 0.050 m；
- 动作：把 5 个手臂关节冻结在当时的实测角度，夹爪保持闭合指令（不能用实测角，
  否则夹持力消失）；
- 解除：`task.txt` 指令变化时自动恢复策略控制；
- 常量：`HOLD_LIFT_Z=0.050`、`HOLD_CONFIRM_STEPS=10`（`HOLD_LIFT_Z=0` 关闭）。

> 早期版本在 z>0.045 立即锁定，实测会在抓握尚未坐实时冻结，反而滑脱；现已改为连续确认。

### 9.6 指令切换

`task.txt` 每 0.5 s 轮询，或控制台输入回车。变化后丢弃旧动作队列并解除锁定。

### 9.7 GUI 与方块位置

- 3D 窗口：`mujoco.viewer.launch_passive`；三路相机预览：Tkinter（cv2 是 headless 构建，
  不能用 `imshow`）。
- **移动方块**：
  - 启动时指定：`--cube-x 0.27 --cube-y 0.03`；
  - 运行中：在 3D 窗口里 **Ctrl + 右键拖动**方块（MuJoCo 内置扰动）；
  - 策略会读最新画面与关节角，位置在训练范围内（x 0.25–0.30，y ±0.06）时效果最好。

### 9.8 周期日志

每 5 s 输出：步数、实际频率、上次推理耗时、**方块 z**、**夹爪实际角度**、任务、动作（度）。
新增的 `方块z=` / `夹爪=` 字段可以直接看出「抬起 / 掉落 / 夹空」。

---

## 10. 评估方法与结果

### 10.1 方法

```cmd
python sim_so101.py --checkpoint outputs/smolvla_so101/checkpoints/004000/pretrained_model ^
  --eval-episodes 10 --seed 11
```

- 每条随机方块位置（seed 决定），每条最长 12 s；
- **必须多条评估**：SmolVLA 每次 `select_action` 采样噪声，同一 checkpoint 同一位置
  复跑结果会变（历史上出现过 3/3 与 0/3）。n≤4 的读数不可信。

### 10.2 历史结果

| checkpoint | 配置 | 成功率 |
|---|---|---|
| 002000 | 30 条数据 / 无平滑 / ±3.35 N·m | 7/10 |
| 004000 | 同上 | 9/10 |
| 006000 | 同上 | 8/10 |
| 004000 | 平滑 + ±1.0 N·m | 10/10 |

### 10.3 指标口径（重要）

`run_eval` 在 `cube z > 0.05` 时**立即 break 记成功**。因此「10/10」只代表**抬起过**，
不代表**保持住**。GUI 里观察到方块抬起后 4–10 s 又掉回桌面的情况，就是该口径掩盖的问题。
若要评估「保持」，需要改成「整条跑满 12 s 且结束时 z > 0.04」或「抬升持续 ≥1 s」。
历史 7/9/8 与 10/10 都是同一口径，比较时需注意。

### 10.4 失败模式

1. **到位没夹住**：夹爪距方块 15–19 mm，方块 z 仍 0.015；集中在采样框边缘（x≈0.25、y≈±0.057）。
2. **夹起后滑脱**：抬到 0.05–0.09 m 后缓慢下滑；详见 §11.4。

---

## 11. 问题与解决（按主题）

### 11.1 场景 / 抓取物理

| 问题 | 原因 | 解决 |
|---|---|---|
| 方块被两指凸包挤出 | 夹爪碰撞网格是凸包，填死指间空隙 | 关闭两连杆 collision，注入 box 垫片 |
| 夹紧压进方块 1 cm+ | 默认 solref 太软 | 方块/垫片 `solref="0.002 1"`、`solimp="0.95 0.99 0.001"` |
| 方块 x=0.33 抓不到 | IK 达界 | 随机范围限定 x ∈ [0.25, 0.30] |
| 下探扫飞方块 | 腕部 roll 分支跳变 + 位姿 ẑ 不一致 | 统一下探 z_axis 约束、每个位姿重解 |
| 抬起后被挤飞 | 夹持力 90–300 N | 夹爪 forcerange ±3.35 → ±1.0 N·m |
| 抬起后缓慢滑脱 | 见 §11.4 | 摩擦、动作平滑、锁定保持；仍未根治 |

### 11.2 lerobot / 训练

| 问题 | 解决 |
|---|---|
| PyAV 19 与 lerobot 0.7.0 不兼容 | `lerobot_compat.py` 运行时补丁，import 前先导入 |
| Windows `save_episode` 进程池崩溃 | `parallel_encoding=False` |
| Windows dataloader 卡死 | `--num_workers=0` |
| `pretrained_path` 传 repo id 失败 | 传本地快照目录 |
| 暂停钩子失效 | 直接调 `lt.main()`，不用 `runpy` |
| base 模型动作被归一化失效 | `_patch_action_stats` 把 `so100.buffer` 统计挂到 `action` |
| 微调后不需要补丁 | checkpoint 自带正确统计 |

### 11.3 抖动诊断（本次）

- 实测：目标固定 3 s 抖动 0.0000°；跟踪误差 0.02–0.39°；指令抖动 ≈ 运动抖动。
- 结论：抖动来自策略逐帧输出 + chunk 跳变，被欠阻尼伺服放大。
- 处理：EMA 平滑 + 夹爪限速 + 抓取后锁定；残差抖动降低约 48%。

### 11.4 「夹起后掉」的完整诊断（本次，重要）

实验配置与结果（**都是手臂冻结下测的**，排除抖动）：

| 垫片 | 摩擦 | 夹爪力矩 | 法向力 | 结果 |
|---|---|---|---|---|
| 4 cm | 4.0 | 1.0 N·m | ~25 N | 冻结后 6.5 s 掉 |
| 5 cm | 4.0 | 1.0 N·m | ~30 N | 冻结后 7.5 s 掉 |
| 5 cm | 4.0 | 0.5 N·m | ~12 N | 冻结后约 10 s 掉 |

接触诊断：

- 8 个接触点，实测摩擦系数 4.00，法向在 ±y 掌面方向；
- **活动指垫法向带 −0.16 的 z 分量（约 9° 倾斜）** —— 两指垫面在闭合时不平行，
  产生持续斜向分力；
- 方块以约 3 mm/s **匀速**滑出（不是自由落体）；
- 手臂本身不漂：`ctrl=qpos` 固定 900 步只下沉 0.2 mm。

结论：

- 策略常把方块夹在 site `x≈+14 mm`（理想 0），指垫只咬住方块后缘约 1 mm；
- 加上活动指垫倾斜，方块被楔形分力缓慢推出；摩擦和法向同比例，调 μ/力矩不改变比例；
- 加长垫片能增加覆盖（6 cm 版本实测 20 s 不掉），但前缘伸出指尖会和夹爪网格**穿模**，
  不可接受，已回退 4 cm；
- **根因是策略抓取精度**，不是仿真参数。当前保留 4 cm + 摩擦 4.0 + ±1.0 N·m + 平滑 + 锁定。

---

## 12. 工具清单

| 脚本 | 用途 | 典型命令 |
|---|---|---|
| `sim_so101.py` | 主程序 | `python sim_so101.py [--checkpoint ...] [--cube-x ..] [--eval-episodes 10]` |
| `collect_demos.py` | 采集 | `python collect_demos.py --episodes 100` |
| `train_smolvla.py` | 训练 | 见 §8.4 |
| `replay_demo.py` | 演示重放 | `python replay_demo.py --episode 0 [--speed 0.5] [--no-viewer]` |
| `watch_train.py` | 训练看板 | `python watch_train.py` |
| `probe_cameras.py` | 相机检查 | `python probe_cameras.py` |
| `logs/diagnostics/jitter_probe.py` | 抖动/指令统计 | `python logs/diagnostics/jitter_probe.py 120` |
| `logs/diagnostics/pick_probe.py` | 单条抓取诊断（接触/冻结） | `python logs/diagnostics/pick_probe.py 20 0.275 0.0 1.0 freeze` |

---

## 13. 日志与运维

- 运行日志全部写入 `logs/`，重要操作同步到 `logs/OPERATIONS.md`（按时间倒序追加）。
- 诊断图/截图：`logs/gui_*_crop.png`、`logs/replay_screen.png` 等。
- 训练/采集暂停：新建 `logs\PAUSE`。
- 编码注意：Python 在 Windows 控制台默认 GBK，日志文件是 GBK 编码；
  用 `python -X utf8` 或显式 `encoding='gbk'` 读取。

---

## 14. 当前状态与后续计划

### 14.1 当前状态（2026-11-22 夜）

- 数据：**100 条 / 26236 帧**（前 30 条旧物理参数，后 70 条新参数），完整性检查通过。
- 训练：从 `smolvla_base` 重训 15000 步 / batch 16，总耗时 **6:17**，最终 loss 0.021。
- 权重：全量评测 30 个 checkpoint 后保留 5 个（003000/003500/005500/007500/009500）；
  **003000 最好：抬起 10/10、保持 8/10、保持比例 97%、平均结束 z=0.056 m**。
  训练后期反而下降（015000 保持 3/10）。旧 30 条基线仍在 `outputs/smolvla_so101_30ep/`。
- 评估口径：`sim_so101.py --hold-check` 同时报告「抬起过」与「结束时仍 >0.045 m」；
  旧 006000 基线为抬起 10/10、保持 4/10。
- **保持失败的根因已定位，-15° 补偿只部分改善**：可动指垫闭合面比固定垫倾斜 9.9°，
  形成持续蠕滑。在 `sim_scene.py` 里给可动垫绕局部 y 轴补偿 -15°（`PAD_MOVING_TILT_DEG`）后：
  - 冻结模式 10/10；正常闭环 15s / 25s 均 10/10；官方评测 003000 抬起/保持均 10/10
  - **但 15s→25s 平均结束 z 从 0.084 降到 0.072（~1.2 mm/s），仍在缓慢下滑**；
    25s 的 10/10 只是窗口内没跌破 0.045
  - 旋转的是可见垫片，与夹爪网格**穿模**（用户目视确认）
  - 因此这只是把蠕滑速度降下来，尚未根治，视觉也不可接受
- 软改动候选：夹爪闭合 slew 5°/步（无副作用，可后续默认化）。

### 14.2 后续计划（建议顺序）

1. **（部分完成）修接触几何**：-15° 补偿已让指标大幅改善，但仍有 ~1.2 mm/s 蠕滑；
   下一步把补偿改成**不可见碰撞专用几何**（视觉垫片保持原样、不穿模），
   用 **60s** 窗口复测真实保持时间；若仍持续下滑，考虑指垫机械止挡或换贴合形状的物体。
2. **（暂缓）扩大位置覆盖**：等保持真正稳定后再做。IK 可达区 x 0.18~0.30、y ±0.12；
   按当前密度需 250~480 条演示，训练 25000~30000 步（10~12 小时）。
3. **闭合速度**：评估把 `GRIPPER_SLEW_DEG` 从 20 降到 5~10 作为默认值。
4. **工程化**：把 `hold_probe.py` / `ab_probe.py` 固化成回归测试；把「保持率」纳入常规评估。

---

## 15. 附录

### 15.1 常用命令速查

```cmd
cd /d D:\smolvla_work
set HF_HOME=D:\smolvla_work\cache\hf
set HF_HUB_OFFLINE=1
.venv\Scripts\activate.bat

python sim_so101.py --smoke                    &rem 一次渲染+推理自检
python sim_so101.py                            &rem GUI，自动最新 checkpoint
python sim_so101.py --cube-x 0.27 --cube-y 0.03
python sim_so101.py --eval-episodes 10 --seed 11
python collect_demos.py --episodes 100
python replay_demo.py --episode 0
python watch_train.py
```

### 15.2 关键常量

| 常量 | 位置 | 值 |
|---|---|---|
| `PAD_HALF` / `PAD_CENTER_X` | `sim_scene.py` | (0.020, 0.012, 0.003) / −0.020 |
| `PAD_FRICTION` | `sim_scene.py` | 4.0 |
| `GRIPPER_FORCE_LIMIT` | `sim_scene.py` | 1.0 N·m |
| `CUBE_POS` / `CUBE_HALF` | `sim_scene.py` | (0.275, 0, 0.016) / 0.015 |
| `CONTROL_HZ` / `CAM_W×H` | `sim_so101.py` | 30 / 320×240 |
| `SMOOTH_ALPHA` / `GRIPPER_SLEW_DEG` | `sim_so101.py` | 0.3 / 20.0 |
| `HOLD_LIFT_Z` / `HOLD_CONFIRM_STEPS` | `sim_so101.py` | 0.050 / 10 |
| `chunk_size` / `n_action_steps` | checkpoint `config.json` | 50 / 50 |
| `num_steps`（flow） | checkpoint `config.json` | 10 |
| `CUBE_OFFSET_ALONG_JAW` | `so101_ik.py` | 0.019 m |

### 15.3 数据集字段速查

| 字段 | 形状 | 说明 |
|---|---|---|
| `observation.images.camera1/2/3` | 3×240×320 | top / wrist / side |
| `observation.state` | 6 | 关节角（度） |
| `action` | 6 | 目标关节角（度） |
| `timestamp` | 1 | 秒 |
| `frame_index` / `episode_index` / `index` / `task_index` | 1 | 索引 |

### 15.4 已知坑清单（速览）

1. PyAV 版本补丁；2. Windows 串行编码；3. `num_workers=0`；4. 本地快照路径；
5. 凸包碰撞网格；6. 接触 solref；7. IK 分支跳变；8. 动作单位与裁剪；
9. 动作队列与指令切换；10. flow-matching 评估方差；11. GBK 日志编码；
12. `.bat` 必须 CRLF；13. `mujoco.viewer` 需要显式 `import mujoco.viewer`；
14. 夹爪力矩过大导致挤脱；15. 评估口径「抬起即成功」。


---

## 16. 2026-11-23 更新：蠕滑根因与 noslip 修复

> 本节取代 §14.1 中「-15° 补偿/待修接触几何」的结论。§14.1 保留为 11-22 夜的历史状态。

### 16.1 根因

新增 `logs/diagnostics/creep_probe.py`，抬起后冻结手臂 60s 逐控制步记录。修复前
（`PAD_MOVING_TILT_DEG=-15`，MuJoCo 默认 `noslip_iterations=0`）测得：

- 方块相对固定指垫以 **+0.48 mm/s** 匀速滑动，site 位移 <0.03mm、四元数净变化 0°；
- 接触法向力 **FN≈29N**，切向力 **FT≈0.79N ≈ mg**，而 μ=4 时摩擦上限 ≈116N
  （仅用掉 0.7%）；
- `iters=300` 无改善（-0.59mm/s），`impratio=10` 只降到 -0.17mm/s，elliptic 锥 -0.16mm/s。

结论：不是摩擦耗尽、手臂下沉或楔形转动，而是**默认软接触摩擦约束在持续切向载荷下的
缓慢渗漏**（MuJoCo 文档称为 *slow slippage*）。`-15°` 垫片旋转只是把渗漏方向/速度
压低的症状补偿。

### 16.2 修复

`sim_scene.py`：

- 新增 `SOLVER_NOSLIP_ITERATIONS = 10`，生成 XML 时注入
  `<option noslip_iterations="10"/>`（插在 `<compiler>` 之后）；
- 碰撞/视觉垫分离：`pad_moving` 改为**不可见碰撞垫**（group=3、alpha=0）并保留
  -12° 补偿；新增 `pad_moving_visual`（绿色、0° 原始朝向、不参与碰撞）。既让接触面
  平行、消除边角浅夹持的摇摆，又不让可见垫片穿模。
- 5 个手臂位置执行器 `kv` 从 2.731 提到 **6.0**（`ARM_KV`），夹爪保持原值，抑制
  欠阻尼振铃；`GRIPPER_SLEW_DEG` 20→8，新增 `JOINT_SLEW_DEG=3`。
- 新增 `PAD_CUBE_SOLIMP = "0.99 0.999 0.0001"`（垫片 + 方块），`solref` 保持
  `"0.002 1"`。原来的 `0.95 0.99 0.001` 在 ~35N 夹持下会让方块陷进 6mm 垫片
  2~3mm（GUI 可见穿模）；硬化后穿透降到 **0.3~0.7mm**，肉眼看不出。
  负值直接刚度 `solref` 实测会掉块/数值爆炸，不要用。

### 16.3 验证

| 实验 | 结果 |
|---|---|
| 干净 A/B（tilt=0，冻结，5 个方块位置，post-lift ≈62s） | noslip=0：**5/5 滑出指垫**（结束 z=0.0148）；noslip=10：**5/5 保持**，相对滑移 <0.01mm/s |
| 300s 长测（noslip=10，2 条） | 中心位置 z 0.0657→0.0662（<0.5mm），末 100s 斜率 ≈0；边角 3 触点有早期上移/侧移后稳定，无向下滑移 |
| 官方评测 003000 / seed 11 / n=10 / 25s | 抬起 10/10、保持 10/10、平均结束 z=0.0823、保持比例 100% |
| 修复后 15s 单次（n=10） | 003000 9/10 保持 z=0.077；007500 10/10 z=0.081；003500 9/10、8/10；005500 8/10；009500 7/10 |

注意：

- **25s 窗口分辨不出蠕滑**：按修复前 ~1.2mm/s 要 ~33s 才跌破 0.045m，修复前 25s 也是
  10/10。验证保持必须用 `creep_probe.py --freeze --max-seconds 60+`。
- **单次 n=10 波动很大**：历史同配置同位置重跑出现 held 7/8→2/8；15s 数据只能看方向，
  不能据此改 `BEST.txt`。
- **闭环 60s 的「掉桌」多数是策略主动开爪**（t≈20~35s 夹爪指令 -8°→+14°、接触力归零），
  不是接触蠕滑；需要看 `creep_probe` 的 npz（`ctrl`/`ncon`/`fn`）归因。
- **边角 2~3 触点浅夹持**仍有缓慢侧移/转动（z 不下降）；`noslip=10` 高于 MuJoCo 文档
  常见的 1~3，边角偶有颤振，且现有 `solref="0.002 1"` 的 timeconst 等于 timestep，
  处于稳定性边缘。若要调整 `solref` 需单独 A/B，不要与 noslip 混在一起下结论。
- 现有 100 条演示是 **noslip=0** 采集的；`collect_demos.py` 现在会以 noslip=10 采集新数据，
  新旧数据会混两种接触求解器。若继续扩数据，需统一口径并在数据集元数据里记录物理参数。

### 16.4 诊断工具

- `python logs/diagnostics/creep_probe.py --freeze --episodes 5 --max-seconds 70`
- `--noslip/--iters/--cone/--impratio/--condim/--pad-tilt-deg/--force/--pad-friction`
  可在运行时覆盖物理参数做 A/B；摘要追加到 `logs/diagnostics/creep_results.jsonl`。
- `ab_probe.py` 新增 `--noslip`，summary 记录 `noslip/pad_tilt_deg`。
- 独立复核记录：`logs/diagnostics/verify_noslip_workflow.md`。



### 16.5 GUI 视觉复核（13:00）

- 修复前截图 `logs/gui_shot.png`：方块几乎被绿色垫片吞掉；实测穿透固定垫 2.88mm、
  可动垫 2.10mm（垫片厚 6mm）。
- 硬化 `solimp` 后截图 `logs/gui_shot_hardsolimp.png`：垫片干净贴在方块两侧，
  无可见穿透；60s 冻结 4/5 抬起全部保持、相对滑移 ≈0。
- 官方 25s 评测三次（003000/seed 11）：保持 6/10、9/10、9/10；第一次的 3 条掉落
  在闭环 10 条轨迹里没有复现（相对指垫滑移 ≈0），暂判为策略随机/开爪，不是接触
  滑移。需要多进程重复才能把 hold 率波动与 solimp 因果分开。


### 16.6 方块抽搐与运动平滑（13:30–14:05）

- **抽搐根因**：冻结手臂时，边角 2~3 触点抓取会让方块在两指之间摇摆。500Hz 微步
  实测 20s 内偏移 **5~10mm**、|ω| **5~8rad/s**，而手臂 qvel 仅 0.1°/s、夹爪 0.3°/s
  ——不是手臂在动，是浅夹持下的方块摇摆/走位。
- **接触参数扫描**（5 条/组）：原 0° 碰撞垫 2/5 严重抽搐；`solref dampratio=2` 最差
  4.6mm/3.6rad/s；`dampratio=4` 全部稳定但穿透增至 3~4mm（重新穿模）；
  碰撞垫 tilt=-12°/-15° + 正常阻尼：全部稳定、穿透 0.2~0.7mm。
- **最终方案**：碰撞垫（-12°、不可见）与视觉垫（0°、绿色、非碰撞）分离。5 条微步
  复测（最终 kv=6 场景，5 条/20s）：偏移 0.27~0.58mm、z 峰峰 ~0.28mm、|ω|max
  0.10~1.09rad/s；穿透 0.32~0.64mm；方块与视觉垫最近距离最小 -0.97mm（亚毫米级，
  画面不可见）。方块角点进视觉垫 / 视觉垫角点进方块均为 **0mm**；
  截图 `logs/gui_shot_cam3.png` 无穿模。
- **运动抖动**：手臂执行器原 `kv=2.731` 对臂惯量欠阻尼（ζ≈0.2），关节加速度
  6300~7200°/s²。`ARM_KV=6` 后降到 2500~6000°/s²；两次 25s 评测抬起 10/10、9/10，
  保持 9/10、8/10。动作侧：夹爪 slew 20→8、手臂关节 slew 3°/步；EMA alpha 0.2
  更平滑但抬起降到 8/10，最终保持 0.3。
- **最终同场景 25s/10 条**：抬起 8/10、保持 8/10（两条失败均为边缘没夹起，不是滑脱），
  mean_end_z=0.0708，hold_frac=1.0。
- **口径提醒**：新场景物理（noslip=10、硬 solimp、碰撞垫 -12°、手臂 kv=6）与现有
  100 条演示（noslip=0、solimp 0.95/0.99/0.001、垫片 0°、kv=2.731）不同；现有权重
  仍可用，但新采集数据不要与旧数据静默混合。

---

*报告结束。若数据扩充或训练配置变化，请同步更新 §7.4、§8.3、§10.2 与 §14。*
