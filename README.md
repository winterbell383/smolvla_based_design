# smolvla_based_design

SO-101 机械臂在 MuJoCo 仿真中的视觉-语言-动作（VLA）抓取项目：
脚本化 IK 采集演示数据 → 微调 `lerobot/smolvla_base` → 三路相机闭环推理抓取红色方块。

## 目录

| 路径 | 说明 |
|---|---|
| `sim_scene.py` | 场景构建（注入相机、桌面、方块、夹爪碰撞垫片） |
| `sim_so101.py` | 主程序：渲染 → SmolVLA 推理 → 驱动关节；支持无窗口评测 |
| `so101_ik.py` | 阻尼最小二乘 IK 与抓取轨迹规划 |
| `collect_demos.py` | 脚本化演示采集，输出 LeRobot 数据集 |
| `train_smolvla.py` | 微调包装器（PyAV 兼容补丁、训练暂停） |
| `eval_checkpoints.py` | 批量评测 checkpoint 并维护 `BEST.txt` |
| `SO-ARM100/` | 上游 SO-101 模型仓库（只读；仅 `Simulation/` 入库） |
| `docs/PROJECT_REPORT.md` | 项目说明 |
| `logs/OPERATIONS.md` | 操作日志 |

## 未入库内容

以下内容体积较大，已在 `.gitignore` 中排除，需本地生成或另行获取：

- `.venv/`：Python 环境（lerobot 0.7.0、mujoco 4.0.1 等）
- `cache/`：离线 HuggingFace 缓存（`smolvla_base`）
- `datasets/`：采集的 LeRobot 数据集
- `outputs/`：训练输出与 checkpoint
- `sim_assets/`：由 `sim_scene.py` 生成的场景 XML

## 运行

详细命令、参数与踩坑记录见 [`CLAUDE.md`](CLAUDE.md)。
