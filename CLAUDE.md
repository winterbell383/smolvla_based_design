# SO-101 + SmolVLA 仿真项目

用 MuJoCo 仿真 SO-101 机械臂做「抓红色方块」：脚本化 IK 采集 100 条演示 → 微调
`lerobot/smolvla_base` → 把权重接回仿真闭环。三路相机（俯视 + 腕部 + 侧视）。

## 目录结构

| 路径 | 作用 |
|---|---|
| `sim_scene.py` | 场景构建：在仓库模型 XML 基础上注入灯光、桌面、`top_cam`/`wrist_cam`/`side_cam`、红色方块、夹爪碰撞垫片，生成 `sim_assets/so101_scene_cams.xml`（不改动仓库原文件） |
| `sim_so101.py` | 主脚本：渲染三相机 → 预处理 → SmolVLA 推理 → 驱动关节；`--eval-episodes N` 无窗口统计成功率 |
| `so101_ik.py` | numpy 阻尼最小二乘 IK（5 关节 + 朝下/爪口约束）+ 抓取位姿与垂直下探路点规划 |
| `collect_demos.py` | 脚本化 IK 采集器：自动生成抓取轨迹并写成 LeRobot 数据集（暂停/断点续采） |
| `train_smolvla.py` | lerobot-train 包装器：PyAV 兼容补丁 + `logs\PAUSE` 训练暂停 |
| `watch_train.py` / `watch_train.bat` | 独立控制台看板：每 5s 刷新进度/剩余/loss/checkpoint；步数超过 `--stall-seconds`（默认 180s）不推进会响铃、改窗口标题并写 `logs/TRAIN_ALERT.txt` |
| `eval_checkpoints.py` | 批量评测 `outputs/smolvla_so101/checkpoints/*`，按保持率排序；`--keep N --prune` 只留前 N 个并写 `BEST.txt`（`sim_so101.py` 会优先加载它） |
| `watch_eval.py` / `watch_eval.bat` | 评测进度看板：整体进度条、当前 checkpoint、已完成排名、ETA；单个 checkpoint 超 300s 未完成会响铃并改窗口标题 |
| `lerobot_compat.py` | lerobot 0.7.0 与 PyAV 19 的兼容补丁（`av.option`、`Codec.descriptor`） |
| `probe_cameras.py` / `probe_wrist.py` / `probe_geometry.py` | 相机/几何无界面检查 |
| `probe_grasp*.py` | 抓取可行性探针（IK 误差、物理抓取验证） |
| `task.txt` | 实时指令文件（脚本每 0.5s 轮询） |
| `datasets/so101_pick_cube/` | 采集产物（LeRobot v3，100 条 / 26236 帧 × 3 相机；前 30 条旧物理参数、后 70 条新参数） |
| `outputs/smolvla_so101/` | 当前微调输出（100 条数据 × 15000 步；评测后只保留 5 个 checkpoint：003000/003500/005500/007500/009500，`BEST.txt` 与 `last` 指向 003000） |
| `outputs/smolvla_so101_30ep/` | 旧基线（30 条 × 6000 步），保留用于同口径对照 |
| `logs/` | 运行日志、渲染检查图 |
| `logs/OPERATIONS.md` | 操作日志（按时间记录做过什么） |
| `sim_assets/` | 生成的场景 XML |
| `SO-ARM100/` | 上游 SO-101 模型仓库，**只读，不要修改** |
| `cache/hf/` | 离线 HuggingFace 缓存（smolvla_base + SmolVLM2 tokenizer） |
| `.venv/` | Python 环境（lerobot 0.7.0、mujoco 4.0.1、cv2、av 19） |

## 运行方式

```cmd
cd /d D:\smolvla_work
set HF_HOME=D:\smolvla_work\cache\hf
set HF_HUB_OFFLINE=1
.venv\Scripts\activate.bat

python sim_so101.py --smoke             # 自检：三相机渲染 + 一次推理
python sim_so101.py                     # 自动加载 outputs 里最新的微调 checkpoint
python sim_so101.py --base              # 强制用 lerobot/smolvla_base
python sim_so101.py --eval-episodes 10  # 无窗口跑 10 条，打印抓取成功率（抬起过即算）
python sim_so101.py --eval-episodes 10 --hold-check --max-seconds 15
                                        # 额外统计「结束时仍抬起」的保持率
python sim_so101.py --checkpoint outputs/smolvla_so101_30ep/checkpoints/006000/pretrained_model ^
  --eval-episodes 10 --seed 11 --max-seconds 15 --hold-check   # 旧基线同口径对照

python watch_train.py --total 15000 --stall-seconds 240
                                        # 另开窗口看训练进度（或双击 watch_train.bat 并加参数）
```

**卡住监视**：看板按日志里的 step 推进计时，超过阈值仍未推进（且没有 `logs\PAUSE`）就响铃、
把窗口标题改成 `[STALLED]` 并写 `logs\TRAIN_ALERT.txt`；恢复推进后自动删掉告警文件。

**评估必须多条**：SmolVLA 是 flow-matching 策略，`select_action` 每次采样噪声且未设种子，
同一个 checkpoint 同一位置复跑结果会变（实测 3/3 与 0/3 都出现过）。`--seed` 只决定方块位置，
不决定策略噪声，所以判定好坏至少跑 10 条，别用 3~4 条下结论。

切换指令：改 `task.txt` 内容即可（例如 `pick up the red cube`），或直接在控制台输入。

### 采集 → 训练

```cmd
python collect_demos.py --dry-run --episodes 5     # 只验证 IK/物理，不写数据集
python collect_demos.py --episodes 30              # 正式采集（自动断点续采）

python train_smolvla.py --policy.type=smolvla ^
  --policy.pretrained_path=<smolvla_base 快照目录> --policy.push_to_hub=false ^
  --dataset.repo_id=local/so101_pick_cube --dataset.root=D:\smolvla_work\datasets\so101_pick_cube ^
  --dataset.video_backend=pyav --output_dir=outputs/smolvla_so101 ^
  --steps=15000 --batch_size=16 --num_workers=0 --save_freq=500 --log_freq=50
```

**暂停/恢复（两条路都支持）**

- 采集：新建 `logs\PAUSE` 即暂停（每帧检查），删除继续；Ctrl+C 丢弃当前条，重跑自动续采。
- 训练：新建 `logs\PAUSE` 时下一步挂起（状态在内存，删除继续）；要彻底停就结束进程，
  再用 `--resume=true` 从最新 `checkpoints\NNNNNN` 继续（当前每 500 步存一次，约 13 分钟）。

## 关键约束（踩过的坑）

### 场景 / 抓取物理

- **夹爪碰撞网格是凸包**：`wrist_roll_follower_so101_v1` 和 `moving_jaw_so101_v1` 的凸包会把
  两指间的空隙填死，方块被"挤出去"。`sim_scene.py` 里关掉这两个连杆（含腕部相机）的
  `collision` geom，再往 `gripper` / `moving_jaw_so101_v1` 上注入两块 box 垫片
  （`pad_fixed`/`pad_moving`，4cm×2.4cm×6mm），全开间隙 80.6mm、闭合 6.4mm。
- **接触太软**：默认 `solref` 对 80g 小方块太软，夹紧会压进方块 1cm+。方块与垫片都要
  `solref="0.002 1" solimp="0.95 0.99 0.001"`，方块 `mass=0.08`、`friction="1.5 ..."`。
- **可达区**：夹爪朝下时 `gripperframe` 只有 **x≤0.30 能精确到达**（误差≈0），x=0.33 约
  4–5mm，x=0.36 不可达（16mm）；朝下姿态 site 最高只能到 z≈0.07–0.10，所以**没有**
  "z=0.10 预抓取"这种轨迹。方块的随机范围就是 `x∈[0.25,0.30], y∈[-0.06,0.06]`。
- **site 轴**：`gripperframe` 的 x 轴是接近方向（指尖），z 轴是两指开合方向；固定指内表面在
  site z=0。方块中心要放在 site **+z 1.9cm** 处（`CUBE_OFFSET_ALONG_JAW`），留 4mm 间隙，
  否则下探时指垫会蹭到方块上棱把方块推走。
- **IK 分支跳变（最坑）**：腕部 roll 有两个等价分支（q5≈92° / 35°），下探途中若跳分支，
  指垫会扫过方块。所有下探路点必须带同一个 `z_axis` 约束（`plan_grasp()`），且每个位姿的
  target 必须由它自己的 ẑ 算出后**再解一次**。改完这两个问题，抓取成功率从 1/10 → 20/20。

### lerobot / 训练

- **PyAV 版本**：lerobot 0.7.0 要 `av>=15,<16`，本机是 19，缺 `av.option` 和
  `Codec.descriptor`。`lerobot_compat.py` 做了补丁；任何 `import lerobot` 之前先
  `import lerobot_compat`（`train_smolvla.py` 已内置）。
- **视频编码必须串行**：Windows 上 `dataset.save_episode()` 的进程池会 `BrokenProcessPool`，
  必须 `save_episode(parallel_encoding=False)`。
- **dataloader 必须 `--num_workers=0`**：Windows 上大于 0 会卡死。
- **`--policy.pretrained_path` 传本地快照目录**：传 `lerobot/smolvla_base` 会被 pathlib 把
  `/` 变成 `\`，`hf_hub_download` 校验 repo id 失败。用
  `cache/hf/hub/models--lerobot--smolvla_base/snapshots/<hash>`。
- **训练必须直接调 `lt.main()`**：用 `runpy.run_module` 会新建模块命名空间，monkeypatch
  （暂停钩子）失效。
- **微调后不需要 `_patch_action_stats`**：checkpoint 自带用本数据集统计量存好的 processor；
  base 模型才需要那个 `so100.buffer` 补丁。
- **模型输入**：`observation.state` 6 维（角度制），3 路相机 `camera1/2/3`，模型内部
  `resize_with_pad` 到 512，渲染 320×240、喂 float[0,1] 即可。
- **动作单位**：模型输出是角度制，`deg2rad` 后按 `model.actuator_ctrlrange` 裁剪写入
  `data.ctrl`（6 个 `position` 执行器）。
- **动作队列**：`chunk_size = n_action_steps = 50`，30Hz 下最多 1.7s 才重规划；切换指令
  必须 `policy.drop_queued_actions()`。
- `data.qpos[:6]` 仍是 6 个机械臂关节（方块 freejoint 的 7 维排在后面）。

### 环境

- **场景文件位置**：生成的 XML 在 `sim_assets/`，`sim_scene.py` 把 `meshdir` 改成绝对路径。
- **离线运行**：`HF_HOME` + `HF_HUB_OFFLINE=1`。
- **cv2 是 headless 构建**：`cv2.imshow` 会抛异常；预览用 Tkinter + PIL（`TkPreview`）。
- **Git Bash 里传 `lerobot/smolvla_base` 这类参数**要小心 MSYS 路径转换（必要时
  `MSYS_NO_PATHCONV=1`）；更根本的办法是像上面那样直接传本地目录。
- 训练速度参考（RTX 5060 Ti）：batch 16 约 1.5s/步（≈11 samples/s，显存 6.1GB）；
  30 条 × 6000 步约 2:24，100 条 × 15000 步约 6.3~6.5 小时。
- **评估有方差**：策略采样随机，n≤4 的读数不可信；n=10 时旧 30 条数据的 2000/4000/6000
  三个 checkpoint 抬起率分别为 7/10、9/10、8/10，无统计差别。失败都是「到位没夹住」
  （夹爪离方块 15~19mm、方块 z 仍 0.015），且集中在方块采样框边缘（x≈0.25、y≈±0.057）。
- **抬起 ≠ 保持**：旧口径在方块 `z>0.05` 时立即 break，只测「抬起过」。加入
  `--hold-check` 后，旧 006000 在 seed 11 / n=10 下是**抬起 10/10、保持（结束仍 >0.045m）
  4/10**，滑脱主要发生在抬起后数秒。比较新旧模型时必须用同一口径；旧权重路径
  `outputs/smolvla_so101_30ep/checkpoints/006000/pretrained_model`。
- **数据混合**：100 条里前 30 条是旧物理参数（夹爪 ±3.35 N·m、摩擦 2/1.5），后 70 条是
  新参数（±1.0 N·m、摩擦 4/2）。动作轨迹由同一 IK 规划器生成，混合训练可用；但对比
  实验时要知道这一点。
- **100 条重训评测（2026-11-22，修正前口径 tilt=-15/noslip=0）**：最好 **003000：抬起 10/10、保持 8/10、保持比例 97%、
  平均结束 z=0.056 m**；003500、007500 次之。训练越久越差（015000 只有 3/10）。保留
  003000/003500/005500/007500/009500，其余删除；`BEST.txt`/`last` 指向 003000。
- **缓慢下滑根因已定位：MuJoCo 软接触摩擦渗漏（2026-11-23）**：冻结手臂 60s 探针
  （`logs/diagnostics/creep_probe.py`）显示方块相对指垫以 ~0.48mm/s 匀速滑动、site
  不动、几乎不转；FN≈29N、切向力仅 0.8N（≈重力，远低于 μ=4 的摩擦上限）——不是摩擦
  耗尽/手臂下沉，而是默认求解器的软摩擦约束在持续切向载荷下缓慢渗漏（MuJoCo 文档
  称为 slow slippage）。
  - 修复分三层：`<option noslip_iterations="10"/>` 消除接触蠕滑；`PAD_CUBE_SOLIMP`
    （`0.99 0.999 0.0001`）把穿透压到 0.3~0.7mm；-12° 补偿只作用于**不可见碰撞垫**
    `pad_moving`，可见垫片 `pad_moving_visual` 保持 0°（不再穿模）。tilt=0 时
    noslip=0 的 5/5 方块滑出，noslip=10 的 5/5 保持；300s 长测中心位置 z 变化 <0.5mm。
  - 边角 2~3 触点浅夹持仍可能有缓慢侧移/转动（z 不下降），需单独留意；若长测明显，
    再考虑缩窄方块采样范围或指垫机械止挡。
  - **25s 官方评测窗口太短**：按修复前 ~1.2mm/s 要 ~33s 才跌破 0.045m，25s 的
    10/10 说明不了问题；验证保持要用 `creep_probe.py --freeze --max-seconds 60+`
    （注意该参数是整条 episode 时长，实际保持窗口约少 7~9s）。
  - 闭环 60s 里的「掉桌」大多是策略在 t≈20~35s 主动把夹爪指令从 -8° 开到 +14°
    重新抓取，不是蠕滑；判断掉落原因要看 npz 里的 `ctrl`/`ncon`/`fn`。
  - **视觉穿模**：软接触在 ~35N 夹持下会把方块压进 6mm 垫片 2~3mm。垫片/方块的
    `solimp` 从 `0.95 0.99 0.001` 改为 **`0.99 0.999 0.0001`**
    （`PAD_CUBE_SOLIMP`），穿透降到 0.3~0.7mm，GUI 里不再可见；`solref` 保持
    `"0.002 1"`（负值直接刚度会掉块/爆炸）。noslip 仍保证零蠕滑。改 solimp 后
    25s 评测三次为 6/10、9/10、9/10 保持；掉落未在闭环 60s 轨迹里复现，暂判为
    策略随机/开爪，需多进程重复再下结论。
  - 2026-11-23 修复后 15s/10 条单次：003000 9/10 抬起、9/10 保持 z=0.077；
    007500 10/10、z=0.081；003500 9/10、8/10；005500 8/10；009500 7/10。
  - 003000 同配置 25s 独立复跑两次：10/10 抬起、10/10 保持、z=0.0823；另一次
    9/10 抬起、9/10 保持、z=0.0757（失败是边缘没夹起，不是滑脱）——两次里
    **抬起的 19/20 条全部保持**。n=10 单次波动大，不要据此改 `BEST.txt`。
- **方块抽搐 / 动作抖动（2026-11-23）**：冻结手臂时边角 2~3 触点抓取会让方块摇摆
  （20s 偏移 5~10mm、|ω| 5~8rad/s，而手臂 qvel 仅 0.1°/s）。碰撞垫 -12° 后
  5/5 稳定（偏移 <0.4mm），视觉垫保持 0° 不穿模。运动抖动主要来自执行器欠阻尼：
  `ARM_KV=6.0` 把关节加速度从 6300~7200°/s² 降到 2500~6000°/s²；
  `GRIPPER_SLEW_DEG=8`，新增 `JOINT_SLEW_DEG=3`；EMA alpha 保持 0.3
  （alpha=0.2 更平滑但抬起率降到 8/10）。新场景物理与旧 100 条数据不同口径，
  重新采集时不要静默混合。
- `.bat` 文件必须 CRLF 换行：写成 LF 时 cmd 会吃掉每行开头几个字符。

## 约定

- 不要修改 `SO-ARM100/` 里的文件；所有场景改动都通过 `sim_scene.py` 注入。
- 运行日志写到 `logs/`，重要操作同步记录到 `logs/OPERATIONS.md`。
- 每次改动相机/方块位置后，先跑 `probe_cameras.py` 看图确认，再启动 GUI。
