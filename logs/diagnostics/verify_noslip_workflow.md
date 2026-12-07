# Workflow verification: noslip creep fix

## Lens: 接触力学与 MuJoCo 数值求解（独立复算 npz + MuJoCo 4.0.1 文档/源码语义）
verdict=confirmed confidence=0.85
- **[none/supported] 冻结 60s：方块相对固定指垫匀速下滑、gripper site 不动、几乎不转**
  独立复算 D:\smolvla_work\logs\diagnostics\creep_base_freeze60_ep1.npz：cube vz=-0.481 mm/s，rel_pad_fixed x 8.80→33.90 mm（+0.478 mm/s），rel_pad_moving x 8.82→33.77 mm（+24.95 mm，与固定垫 25.11 mm 几乎相同）；site_z 全程漂移仅 0.030 mm（<0.001 mm/s），site_pos 三轴漂移 <0.02 mm；四元数首末夹角 0.00°，|ω|=0.0021 rad/s。四等分窗口 vz 分别 -0.492/-0.485/-0.482/-0.480 mm/s，是稳态匀速而非渐进脱落。
- **[none/supported] FN≈29N、FT≈0.8N，远未达到 μ=4 的摩擦上限，重力 0.78N**
  base npz：FT 均值 0.79 N，mg=0.08×9.81=0.7848 N，FT/mg=1.00（准静态匀速滑动的净力平衡特征）；FN=29.0 N，接触摩擦系数按 MuJoCo 文档为两 geom 逐元素取 max（doc/modeling.rst:452,2050），μ=4 → μFN≈116 N，FT/μFN=0.0068（仅用掉 0.7%）。noslip 后 FT 升到 11.7–24.8 N（仍仅 0.11–0.13 μFN），是合法的静摩擦，不是超限。所以确实“未到摩擦限”。
- **[none/supported] 核心根因是常规化软接触模型的摩擦约束渗漏（非摩擦耗尽）**
  MuJoCo 4.0.1 自带文档直接命名为 Slow slippage：即使切向力严格落在摩擦锥内，“regularized soft-contact model does not guarantee an exact zero-velocity stick state…persistent tangential load can produce a nonzero steady slip velocity. This is expected behavior”（doc/modeling.rst:1737-1755）；并解释 friction/elliptic 摩擦维 r≡0、k=0，参考加速度退化为纯阻尼 ari=-b(Jv)（doc/computation/index.rst:1655-1662）。数据与该阻尼模型一致：impratio=10（增大切向阻尼）使 -0.481→-0.175 mm/s，elliptic→-0.158，而 iters=300 反而 -0.594（主迭代次数无关），noslip→~0。稳态滑速 v=F_t/b 与切向力约成正比。
- **[nit/weakened] 根因被精确归因于“pyramidal 锥 + noslip=0”**
  文档明确说推荐用的 elliptic 模型同样会出现该慢滑（friction 维纯阻尼），实测 elliptic 单独仍 -0.158 mm/s、impratio 单独 -0.175 mm/s，都远在摩擦锥内。因此根因是软接触摩擦的纯阻尼正则化，pyramidal+noslip=0 只是表现最严重的配置，不是必要条件。核心结论成立，但归因措辞略窄（nit）。
- **[none/supported] 替代解释（手臂伺服下沉、法向穿透、锥近似、单侧楔形指垫、bias/迭代不足）可排除**
  手臂下沉：site_z 52s 只漂 0.030 mm，排除；法向穿透：rel_pad_fixed z 稳定在 16.70–16.77 mm，滑移纯在切向 x，排除；旋转/楔形走位：四元数 0° 变化，且相对固定垫与相对可动垫位移相同（25.11 vs 24.95 mm，双侧同步滑穿），排除单侧楔形；迭代不足：iters=300 无改善（-0.594 mm/s），排除主迭代数；锥近似：elliptic 仅降 3 倍不归零，说明是软度主导。
- **[nit/weakened] noslip=10 把 5 个位置 + 实际场景的滑移都压到 0.00–0.03 mm/s**
  复算 5 个方块位置：max|vz|=0.020、max|vrelx|=0.009 mm/s；scene_freeze ep1/ep3 ≈0。但 scene_freeze60_ep2（xy=0.280,-0.0566，ncon 仅≈2）例外：vz=+0.075 mm/s、|ω| 均值 1.405 rad/s（omega std 0.6–1.4、峰值 5.5 rad/s，但净四元数变化 0°，属高频颤振）。所以“全部如此”略夸大，多数成立但边缘 2 接触抓取存在颤振/慢漂。
- **[nit/supported] noslip=5 出现轻微向上漂移**
  creep_noslip5_ep1.npz：vz=+0.217 mm/s、rel_pad_fixed x 13.92→8.28 mm（-0.218 mm/s，向上非物理漂移）；前 26s 基本不动，ncon 由 4 降到 3 后开始上漂。说明 noslip 是收敛敏感的经验性后处理，不同迭代数/接触数会改变残余方向。
- **[none/supported] 闭环 60s 里两条“掉到桌面”是策略主动开爪，不是接触蠕滑**
  scene_closed60_ep1 两次掉落：t≈19.97 前 grip ctrl 由 -1.5° 开到 +8.6°→+14.4°（接触仍在，ncon 5、FN 28.8N），随后 FN 2.1→0、ncon→0、z 0.079→0.032→0.018；t≈51.5 同样（grip +12.4°、ncon 4→0）。ep2 t≈34.4：grip +8.3°→+14.7°、FN 6.1→0、ncon 3→0。全为开爪释放而非蠕滑掉块。
- **[nit/weakened] 闭环夹爪闭合期间方块相对指垫位置保持不变**
  scene_closed60_ep1 闭合段相对固定垫漂移仅 +0.018~+0.035 mm/s；但 ep2（ncon 3–4 的边缘抓取）闭合段为 +0.05~+0.127 mm/s，窗口平均约 +0.094 mm/s，cube 跟随 site 移动。相对基线的 0.48 mm/s 已大幅改善、且不再是掉落原因，但“保持不变”不精确，属残余慢漂 + 手臂运动/浅接触。
- **[important/weakened] noslip=10 足够、不过大、无明显稳定性风险**
  MuJoCo 文档称 noslip_iterations 通常 1–3 就够（doc/modeling.rst:1748-1750），并警告多接触过约束抓取可能 chatter（:1990）；本模型 10 高于推荐值，且 scene_freeze ep2 实测出现颤振。另外 solref="0.002 1" 的 timeconst=0.002 等于 timestep=0.002，文档要求 timeconst 至少为时间步 2 倍否则可能不稳（:362）——已处于刚度/稳定性边缘，这很可能与颤振相关。10 是经验上可用的值（5 反而上漂），但“不过大/无风险”不成立。
- **[none/supported] 官方评测 003000 seed11 n=10、25s、--hold-check 为抬起/保持 10/10，mean_end_z=0.0823**
  D:\smolvla_work\logs\eval_noslip_20261123_1215.log 第24行：EVAL_RESULT lift=10/10 held=10/10 mean_end_z=0.0823 hold_frac=1.0000；另有 007500 15s 评测 eval_noslip_007500_15s_20261123.log：10/10 held、mean_end_z=0.0808。生成 XML 确认 <option noslip_iterations="10"/>（sim_assets/so101_scene_cams.xml:28）且 pad_moving 无额外 tilt 旋转、solref/solimp 与常量一致。

Missing checks:
- 缺少 tilt0 + noslip0 的干净 A/B：现有对比是 tilt=-15+noslip0（base_freeze，-0.481mm/s）对 tilt0+noslip10（~0），无法完全排除 tilt 变化与 noslip 的混杂；建议补一次 tilt0、noslip0 冻结 60s。
- 文档推荐的组合方案（elliptic 锥 + impratio 10~100 + Newton 求解器 + tolerance 1e-10）从未联合测试，只分别测了 elliptic 或 impratio；该组合可能以更物理的方式达到同样抑滑、避免 noslip 的颤振/反向漂移。
- 未直接测量切向阻尼 b_i（由 solimp/solref 决定）或每块指垫各自的接触法向：creep_probe 记录的 contact_normal 是两块垫片法向的平均，因方向相反相互抵消（base 文件里≈1e-17），该字段不可用于楔形/法向角分析，属诊断脚本 bug。
- 闭环中 ncon≈3 的边缘抓取仍有 ~0.09 mm/s 相对滑移（scene_closed60_ep2），未在更长窗口/更多 episode 上刻画，也未区分是手臂运动导致的接触点变化还是残余蠕滑。
- 训练演示是用 noslip=0 采集的，而评测/部署场景改成 noslip=10，接触动力学（滑移/颤振）已改变；结论称‘无需重采或重训’，但未验证策略是否因接触模型改变而产生分布偏移（尤其对抓取深度/夹持力的敏感性）。
- scene_freeze60_ep2 的 2 接触颤振（|ω| 峰值 5.5 rad/s）是否为 noslip=10 引入、是否可复现、是否会在更大负载或更长保持下失稳，尚未单独复测；也未测 noslip=10 在 Newton solver 下是否更稳。
- 只读分析未验证长于 25~60s 的保持（如 120s+）在 noslip=10 下是否始终不掉；noslip 文档明确指出不保证精确零滑移。

## Lens: 评测协议与统计
verdict=partially_confirmed confidence=0.82
- **[important/refuted] 修复后「保持率」(held) 真实提升**
  新 25s 运行 held=10/10（logs/eval_noslip_20261123_1215.log:24），但 pre-fix 同口径（003000、seed 11、n=10、25s、tilt=-15）在 logs/OPERATIONS.md 23:15 也是「保持 10/10、保持比例 100%、z=0.0728」。两条 25s 保持率都是 100%，没有提升空间；唯一较差的 pre-fix 是 15s 口径（logs/eval_ckpt_003000.log，held=8/10），与新 10/10 做 Fisher 精确检验 p≈0.47，且窗口不同。真正变化的只是平均结束 z，不是保持率。
- **[blocker/weakened] mean_end_z 0.0823 vs 0.0728（25s）是修复效果、不是随机性**
  同一 checkpoint/seed/窗口/场景的 run 间漂移远大于 9.5mm：003000+seed11+15s+tilt0/noslip0 在 21:59 为 held 8/10、mean 0.0556（logs/eval_ckpt_003000.log），22:56 在完全相同的 8 个方块位置为 held 2/8、mean 0.0304（logs/diagnostics/hold_probe_003000.json），即 held 7/8→2/8、mean z 漂移约 28mm。基线 25s（0.0728）的逐条数据没有日志文件，只见于日志叙述，无法核对分布/异常条目。9.5mm 的前后差小于已观察到的 run 间漂移，单次前后对比不能归因于 noslip。
- **[important/weakened] 新评测与 11-22 的 25s 基线同口径（checkpoint/seed/n/max-seconds/hold-check）**
  可核实的部分：checkpoint 003000 有日志；seed 11 已用 numpy default_rng(11) 完整复现 10 个 xy（0.2564,-0.0001 ... 0.2908,+0.0059），确认一致；逐条都有结束 z/保持判定，说明 n=10、--hold-check 与日志格式一致。但日志不打印 seed/--max-seconds/noslip/tilt，25s 只能由耗时 12.6–13.2s（约 1.9× 实时，与 15s 运行的 7.7–8.2s 比例一致）间接推断。基线 0.0728 没有 eval 日志；且基线是 tilt=-15，新配置是 tilt=0+noslip=10，两个变量同时改变，eval 本身无法隔离 noslip。
- **[important/refuted] 25s 窗口足以证明不再蠕滑**
  sim_so101.py:321 hold_threshold=HOLD_LIFT_Z-0.005=0.045。按修复前闭环约 1.2mm/s、抬起后 z≈0.085 计算，跌到 0.045 需约 33s > 25s；所以仍以 1.2mm/s 蠕滑的方块在 25s 仍会给出 held=10/10——pre-fix 的 25s 运行正是如此（OPERATIONS.md：「保持 10/10、保持比例 100%」）。hold_frac 在 pre/post 都饱和为 1.0000，没有区分度。HOLD_CONFIRM_STEPS=10 只在 GUI 冻结分支使用（sim_so101.py:541+），run_eval 不使用。
- **[important/weakened] 60s 冻结数据支持长期稳定**
  npz 实际只记录 51–52s（creep_noslip10_tilt0_5ep_ep*.npz、creep_scene_freeze60_ep*.npz）。40–60s 段：多数位置 |vz|≤0.005mm/s，但 ep4 relZ=-0.0095mm/s、scene_freeze ep2 cube +0.10mm/s 且 relY=-0.14mm/s（非向下）。向下残余约 0–0.01mm/s ≈0.6mm/min（36mm/h），不能称「归零」；没有 >300s 数据来界定长期漂移速率。
- **[none/supported] noslip 是针对性修复（iters/impratio/elliptic 等无效）**
  logs/diagnostics/creep_results.jsonl：iters300 -0.594、impr10 -0.175、elliptic -0.158mm/s；noslip5 ~0（一例 +0.217 向上）、noslip10/20/100 ≈0。接触切向力 ft 从 0.79N 跳到 12–29N，说明静摩擦接管。base_freeze start_z=0.0688→end 0.0436（relX +0.482mm/s），noslip10 同 start_z=0.0688→0.0688（relX -0.0003mm/s）。基线虽为 tilt=-15（最好的补偿角）仍蠕滑，反而是支持 noslip 而非 tilt 起作用的逻辑证据。
- **[blocker/refuted] 单次 n=10 足以判定 flow-matching 策略的保持率**
  相同 checkpoint/seed/位置/窗口/场景的两次运行：eval 21:59 的前 8 条 7/8 held，hold_probe 22:56 的同一 8 条 2/8 held。两者代码协议一致（同 reset_episode、ActionSmoother、ctrl clip、HOLD_LIFT_Z，hold_probe 仅多诊断，见 logs/diagnostics/hold_probe.py:49-126），差别是进程级 flow 噪声。n=10 时 0 失败的 95% 上界仍是 25.9% 失败率；n=30 才降到 9.5%。必须按独立 run 重复，而不是把 10 条当同分布样本。
- **[none/supported] 平均结束 z 0.0823 不是被个别好条目拉动**
  新 10 条 end z = 0.087/0.079/0.084/0.080/0.081/0.078/0.084/0.089/0.086/0.075，sd=4.4mm，min=0.075，全部明显高于阈值 0.045，没有靠近阈值的条目。只能确认新侧不是异常值驱动；基线逐条未知，无法排除基线侧被坏条目拉动。
- **[important/supported] 闭环 60s 中 z 掉到桌面是策略主动开夹爪，而非接触蠕滑**
  creep_results.jsonl 的 scene_closed60 ep1 start 0.0679→end 0.0151 但 vz=+0.993mm/s、ep2 start 0.0530→end 0.0602 但 vz=-1.842mm/s，拟合斜率与首末位移符号相反，说明线性拟合被策略动作主导。夹爪命令/实际角需查 npz 的 ctrl；但只有 2 条，eval 日志不记录夹爪指令，无法在官方评测中自动区分。
- **[important/unverified] 最小补测方案足以把「保持率提升」从证据升级为结论**
  建议：(1) 冻结 A/B：{noslip=0, noslip=10} × 5 个方块位置 × 300s（tilt=0，同一脚本化抓取），判据为 60–300s 段 cube z 与 pad-local relX/relZ 斜率 |v|<0.01mm/s；物理确定性，每格 1 次即可（约 10 次 ×5min），同时补上现有 base_freeze 只有 tilt=-15 的对照缺口。(2) 闭环 eval：003000（可加 007500 备份），seed 11/12/13 × n=10 = 30 条/臂，--max-seconds 60 --hold-check，用 3 个独立进程各跑一次（同 seed 也重复），记录逐控制步 z(t) 与夹爪指令/实际角；报告 run 间 sd、抬起后 z 斜率、0/30 的 95% 上界 9.5%。(3) 若只保留 noslip=10 臂，至少 3 个独立进程 × seed 11 × n=10 估计 run 间波动。
- **[nit/weakened] 评测日志可用于复现/审计**
  logs/eval_noslip_20261123_1215.log 没有 EVAL_CONFIG 行：不记录 seed、max-seconds、noslip_iterations、PAD_MOVING_TILT_DEG、场景 hash；只有逐条结束 z 与最终 EVAL_RESULT，没有 z(t) 轨迹。同口径基线 0.0728 无日志文件。

Missing checks:
- tilt=0/noslip=0 的 60s 冻结对照缺失（现有 base_freeze 是 tilt=-15），noslip 与 tilt 两个变量未解耦
- 缺 ≥300s 冻结探针，无法把残余蠕滑界定到 <0.01mm/s
- pre-fix 25s（003000、seed 11、n=10）的逐条日志缺失，0.0728 仅出现在 logs/OPERATIONS.md
- eval 只记录结束 z 与阈值判定，没有抬起后 z(t) 斜率；25s 窗口 + hold_frac 饱和，几乎没有检验力
- 只有 1 个 checkpoint × 1 个 seed × 1 次 run；缺 run 间方差估计（同一配置两次运行 mean z 差 28mm、held 7/8→2/8）
- eval 不记录夹爪指令/实际角度，无法自动区分「策略开夹致掉」与接触蠕滑
- eval 日志缺 EVAL_CONFIG（seed/max-seconds/checkpoint/noslip/tilt/scene hash）
- 训练数据用 noslip=0 采集、eval 用 noslip=10，train/eval 物理不一致性未评估

## Lens: 代码改动与回归风险（sim_scene.py 的 noslip 注入 + PAD_MOVING_TILT_DEG 回 0）
verdict=partially_confirmed confidence=0.82
- **[none/supported] 新增的 _apply_solver_options 注入 <option noslip_iterations> 逻辑正确：基座无 option 时新增、已有则复用，不重复；生成 XML 可被 mujoco 4.0.1 加载且 noslip=10 生效。**
  基座 so101_new_calib_camera.xml 无 <option>（grep 无命中）；sim_assets/so101_scene_cams.xml 第 28 行只有 1 个 <option noslip_iterations="10"/>，全文 worldbody 计数=1；MjModel.from_xml_path 加载后 opt.noslip_iterations=10、cone=pyramidal、iters=100。sim_scene.py:79-85 先 root.find('option')（ElementTree 只匹配直接子节点）再 set，不会产生第二个节点。
- **[nit/weakened] 插入点（紧邻 worldbody 之前）当前合法，但对基座 XML 结构变化不稳健。**
  生成文件里 <option> 位于两个 <default> 之后、<worldbody> 之前，实测 4.0.1 可正常加载。但索引取自 sim_scene.py:83 的 list(root).index(worldbody)；若将来基座 XML 在 worldbody 前加入 <size>/<visual>/<statistics>，或 worldbody 变成首元素，option 会落到这些元素之后甚至 <compiler> 之前，与 MuJoCo 参考顺序（compiler→option→size/visual/default→worldbody）不符。更稳的写法是固定插在 <compiler> 之后。
- **[none/supported] 所有真正跑仿真的入口都经 build_scene() 获得 noslip。**
  sim_so101.py:411、collect_demos.py:180、replay_demo.py:65 以及 probe_* 均调用 build_scene()；eval_checkpoints.py:62 子进程调用 sim_so101.py --eval-episodes --hold-check，因此同样生效；watch_train.py/watch_eval.py 只轮询日志、不建场景。仅 logs/diagnostics/cube_positions.py:21 和 pad_tilt.py:16 直接加载 sim_assets/so101_scene_cams.xml，依赖磁盘文件最新（当前 mtime 11-23 12:13，内容已核对正确）。
- **[none/supported] PAD_MOVING_TILT_DEG=0.0 让可动垫朝向回到采集时的原始状态，且垫片 pos 不随 tilt 改变。**
  用基座模型复算 pad_moving 的 r_local quat = -0.5 0.5 -0.5 0.5，与生成 XML 第 128 行完全一致；pad_fixed quat = 0.707107 0 0.707107 0 也一致。pos 在 tilt 旋转之前由 mesh 内表面算出（sim_scene.py:217-225），旋转只改 quat（229-236），生成 pos -0.0093 -0.0547274 0.0190181 与复算相同。采集日志 logs/collect_100.log 为 2026-11-21 10:10，tilt 常量 11-22 23:15 才加入，故 0° 即采集时朝向。
- **[none/supported] ab_probe.py / creep_probe.py 的 --pad-tilt-deg 在 0° 基线下仍能按预期叠加绝对角度做 A/B。**
  两者都在 build_scene() 加载后对 model.geom_quat['pad_moving'] 右乘绕 [0,-1,0] 的旋转（ab_probe.py:81-89、creep_probe.py:124-127），与 sim_scene.py:232-235 同一约定。基线 0 时传 -15 得到 -15；此前基线为 -15 时传 -15 会得到 -30，本次改动反而修正了该语义。
- **[important/weakened] 诊断脚本的元数据不足以区分新旧物理：ab_probe 无法复现 noslip=0 基线，且 tilt A/B 结果不可追溯。**
  ab_probe 无 --noslip 参数；ab_results.jsonl 首行 keys 不含 noslip/cone/impratio/pad_tilt，而场景现已全局 noslip=10，重跑 11-22 的对照会静默变成另一组物理。creep_probe 的 summary 记录 noslip 但默认 label（139-146 行）不含 pad_tilt，不同倾角的 npz 会同名覆盖。建议给 ab_probe 加 --noslip 并在 summary 记录 noslip/pad_tilt。
- **[none/supported] 未改动 SO-ARM100/ 上游文件。**
  SO-ARM100/Simulation/SO101/*.xml mtime 均为 2026-10-06；在 SO-ARM100 下 grep noslip/pad_fixed/pad_moving 无命中；所有注入都在 sim_scene.py 的内存 ElementTree 与 sim_assets 输出。
- **[important/refuted] 文档与常量注释已同步。**
  CLAUDE.md:146-157 仍写 PAD_MOVING_TILT_DEG=-15.0 且标『待续/下一步不可见碰撞几何』，未提 noslip；logs/OPERATIONS.md 末条为 11-22 23:35『已固化 -15.0』，11-23 无记录（grep 2026-11-23/noslip 无命中）；docs/PROJECT_REPORT.md:570-581 同样陈旧。只有 sim_scene.py 注释是新的。项目约定要求重要操作写入 logs/OPERATIONS.md，下次会话会被旧结论误导。
- **[important/unverified] 『noslip 不改观测，因此无需重采/重训』这一注释成立。**
  渲染与关节指令确实不受 noslip 影响，tilt=0 也让画面回到采集时状态，现有 003000 在 noslip=10 下抬起/保持 10/10（logs/eval_noslip_20261123_1215.log），说明『不必重训也能评测』。但现有 100 条数据是 noslip=0 下采集（collect_100.log 11-21），而 collect_demos.py 现在也会以 noslip=10 采新数据，新旧会混两种接触求解器；datasets/so101_pick_cube/meta/info.json 无任何物理字段，无法追溯。应至少记录 noslip 版本；若要再采数据需统一口径，否则 sim_scene.py:145-146 的『无需重采或重训』是无实验支撑的断言。
- **[important/weakened] noslip=10 能普遍把 60s 冻结蠕滑压到 ~0（『5 个位置 + 场景 3 条都是如此』）。**
  creep_results.jsonl 的 scene_freeze60 ep2（实际场景、tilt0、noslip10）start_z 0.0585→end_z 0.0631（+4.6mm），vz=+0.075mm/s、slide_x=-0.065mm/s、omega_mean=1.41 rad/s（max 5.6）、ncon 仅 2.3，相对固定垫 rel_x 23.4→20.1mm、rel_y -6.9→-15.9mm（约 0.18mm/s）。这是边缘/两触点夹持下的持续转动+缓慢漂移（向上，非向下），与『3 条都≈0』不符。修复对正常抓握有效（5 位置 noslip10_tilt0_5ep 的 |vz|≤0.02mm/s），但 tilt0 保留的 9.9° 楔形+偏心夹持仍可能慢漂，需对边缘夹持单独复测并如实记录。
- **[none/supported] 闭环 60s 里方块掉到桌面是策略主动松开/重抓，不是接触蠕滑。**
  creep_scene_closed60_ep1.npz：t≈20.6s 夹爪指令由 -4° 跳到 +81.7°，同时 rel_pad_fixed_x 由 14.8mm 跳到 80.2mm、cube_z 0.091→0.0148；ep2 在 t≈34.4s 同样（rel 26.8→79.3mm）。ep1 闭合保持段 t=0→17s 内 rel_pad_fixed_x 仅 14.4→14.8mm，说明接触内无滑移。
- **[nit/weakened] sim_scene.py 注释对修复效果的表述准确。**
  sim_scene.py:145-146 写『相对滑移从 25mm 压到 <0.01mm……且 5 个不同方块位置、闭环 60s 都成立』。25mm→≈0 与 base_freeze60（0.0688→0.0436）和 noslip10_tilt0_5ep 吻合；但 scene_freeze60 ep2 漂移 0.075mm/s、ω1.4，闭环 60s 两条都出现 end_z≈0.015 的掉落（虽由策略重抓导致）。『都成立』过于绝对，建议限定为『正常抓握、冻结保持』。
- **[nit/supported] noslip 的算力开销可忽略。**
  短基准（空闲场景 2000 步，dt=0.002）：noslip0 6.6us/step、noslip10 8.2us/step（约 +24%）；相对整条评测（三相机渲染+策略推理）占比极小，官方 10 条评测约 2.5 分钟完成。

Missing checks:
- 未实际运行 build_scene()（会写文件，超出只读约束），垫片 quat/pos 通过用基座模型复算并比对现有生成 XML 验证
- 未跑完整 10 条评测（>30s 限制），依赖 logs/eval_noslip_20261123_1215.log 的现有结果
- 未重跑 ab_probe/creep_probe，仅静态审查其代码路径与结果 schema
- 未逐帧比对数据集视频确认 11-21 采集时垫片朝向，仅用采集日志/常量加入时间戳推断
- 未量化用 noslip=10 重新采集后与旧 100 条演示的轨迹差异
- 未核对 MuJoCo 官方文档的元素顺序规定，仅以 4.0.1 实际加载生成 XML 成功为准
- 未验证 noslip 对初始抓取阶段（指垫楔形挤出失败模式）是否有副作用，仅看评测 10/10 抬起

# Synthesis

# 最终裁决

## 0. 结论摘要

- **修复方向成立，可保留 `noslip_iterations=10` + `PAD_MOVING_TILT_DEG=0.0` 作为默认。** 不建议回退到 -15°（穿模、偏离采集画面，而且仍以约 0.48 mm/s 下滑）。
- **它解决的是“冻结/正常夹持下的向下蠕滑”，不是“官方评测保持率”。** 现有证据不能支持“评测保持率提升/问题已彻底解决”。
- **不需要等补实验才能保留代码；但要把结论从“很可能”升级为“确认”，必须先补 1 个干净 A/B 和 1 个长窗口测试。** 当前比较混了 `tilt -15→0` 和 `noslip 0→10` 两个变量。
- **用户看到的闭环“缓慢下滑”要分两类：** 接触蠕滑（已被 noslip 压住）与策略主动开爪（现有 60s 轨迹里的掉落全部属于后者）。

---

## 1. 逐条裁决

### 1.1 接触力学与根因（复核者 1）

- **【支持|none】** 冻结时方块相对指垫匀速下滑、site 不动、几乎不转。独立复算 `D:\smolvla_work\logs\diagnostics\creep_base_freeze60_ep1.npz`：52.0s 内 `vz=-0.484 mm/s`，`rel_pad_fixed x +0.482 mm/s`，`rel_pad_moving +0.479 mm/s`；`site_z` 漂移 0.03 mm；四元数净变化 0.00°；`|ω|=0.0026 rad/s`。
  - **修正：实际记录窗口是 52s，不是 60s。** `creep_probe.py` 的 `max_seconds` 从 episode 起点算，`t` 从抬起后算；现有“freeze60”都是抬起后约 51–52s。
- **【支持|none】** `FN≈29N`、`FT≈0.79N`，`FT/mg=1.00`，`FT/(μFN)≈0.7%`，远未到摩擦上限。
- **【支持|nit】** 根因是软接触摩擦约束的正则化泄漏；但“pyramidal 锥 + noslip=0”不是必要条件：elliptic 单独 `-0.158 mm/s`、impratio10 `-0.175 mm/s` 仍漏，`iters=300` 无改善（`-0.594 mm/s`）。应表述为“默认软接触摩擦的纯阻尼正则化泄漏”，noslip 是针对性后处理。
- **【支持|none】** 手臂下沉、法向穿透、单侧楔形、主迭代不足等替代解释可排除：site 52s 只漂 0.03 mm；`rel_pad z` 稳定在 16.7 mm；两侧垫片同步滑移；无净转动；`iters=300` 无效。
- **【削弱|important】** “noslip=10 在 5 个位置都≈0”不是普遍结论。5ep 中 4/5 位置 `|vz|≤0.002 mm/s`；但 `(0.280,-0.0566)` 位置出现 `rel_pad y -0.18 mm/s`、净转动约 39°/52s（z 仍稳定）。`scene_freeze60_ep2`（同坐标、浅夹持 2–3 触点）`vz=+0.086 mm/s`、`ω=1.24 rad/s`、高频颤振但净转动 0。
  - **正确表述：正常/较深夹持下向下蠕滑≈0；边角 2–3 触点仍有侧移、转动和颤振。**
- **【支持|nit】** noslip=5 出现向上漂移（`vz=+0.217 mm/s`，`ncon=3.65`）；但该条与另一条同 label 的 noslip5 共用同一个 npz，后运行的把先运行的覆盖了，元数据不可追溯。
- **【支持|none】** 闭环 60s 中的“掉桌”是策略主动开爪，不是蠕滑。复核 `creep_scene_closed60_ep1.npz`：t=19.3→19.83s，夹爪指令 `-8.2°→+14.4°`，实际角 `9.1°→13.8°`，`ncon 5→2→0`，z `0.0791→0.0166`；ep2 t=33.9→34.4s 同样（指令 `+4.4°→+14.7°`，实际 `10.5°→15.8°`，`ncon 3→0`）。
- **【削弱|nit】** “闭环夹持期间相对位置不变”不精确：noslip10 闭环 ep1 `rel_pad x +0.025 mm/s`；ep2 `x -0.027、y -0.138、z +0.050 mm/s`。没有向下分量，但不是零。
- **【削弱|important】** “noslip=10 足够、不过大、无风险”是无条件结论不成立：MuJoCo 文档通常建议 1–3；10 高于推荐；边角 2 触点有颤振；`solref="0.002 1"` 的 timeconst 等于 `timestep=0.002`，处于稳定性边缘。它是经验上可用的值，不是无风险。
- **【支持|none】** 官方 `003000 25s 10/10、mean 0.0823` 是真实日志；但这是事实，不是“修复有效”的因果证据。

### 1.2 评测协议与统计（复核者 2）

- **【反驳|important】** “修复后保持率真实提升”不成立。pre-fix 25s（003000、seed 11、n=10）在 `OPERATIONS.md` 也是 held 10/10、mean 0.0728；新 25s 也是 10/10。25s 的 held 没有提升空间。
  - 15s 同口径 pre-fix 是 `held 8/10、mean 0.0557`（`logs/eval_ckpt_003000.log`，11-22 21:59，tilt0/noslip0）；新 15s 是 `held 9/10、mean 0.0768`。方向一致，但 n=10 差异不显著，且新 15s 有 1 条未抬起。
- **【削弱|blocker（对因果归因）】** `mean_end_z 0.0823 vs 0.0728` 不能归因于 noslip。003000 的 pre-fix 25s 没有日志，0.0728 只见于 `OPERATIONS.md` 叙述；同配置 run 间波动很大：15s 同 8 位置在 eval 是 7/8 held、在 hold_probe 是 2/8 held；新 15s mean 0.0768 反而低于新 25s 的 0.0823（窗口更长应该更低，说明 run 噪声主导）。9.5 mm 小于已观察到的 run 间差。
- **【部分削弱|important】** “没有同口径基线日志”不完全正确：15s 的 tilt0/noslip0 日志存在（`eval_ckpt_003000.log`）；但 25s 的 003000 基线确实只有叙述，且 pre-fix 25s 用的是 tilt=-15，新的是 tilt0，两个变量同时变。
- **【支持|important】** 25s 窗口不足。阈值 `HOLD_LIFT_Z-0.005=0.045`，抬起后 z≈0.085；以修复前约 1.2 mm/s 计算，跌破阈值需约 33s。25s 的 10/10 只是窗口内没跌破；`hold_frac` 在 before/after 都饱和为 1.0000，无区分度。
- **【削弱|important】** 60s 冻结数据只覆盖 51–52s（post-lift），不能界定 >300s。正常位置残余约 0–0.02 mm/s（0.6–1.2 mm/min），边角侧移约 0.18 mm/s；不能称“归零”。
- **【支持|none】** noslip 是针对性修复：`iters300 -0.594`、`impr10 -0.175`、`elliptic -0.158`，base `-0.484`，noslip≈0。
- **【反驳|blocker（对“单次 n=10 判定”）】** 单次 n=10 不足。同 checkpoint/seed/位置，15s 两次运行 held 7/8 vs 2/8；新 003000 25s 10/10 vs 15s 9/10；补充日志 `logs/eval_noslip_003500_15s_20261123.log` 为 lift 9/10、held 8/10、mean 0.0699。必须按独立进程重复，不能把 10 条当同分布样本。
- **【支持|none】** 新 10 条 end z 为 0.075–0.089，sd 4.4 mm，无阈值附近条目；只能说明新侧不是异常值拉动，基线逐条未知。
- **【支持|none】** 闭环掉桌是策略开爪（同 1.1）；但 eval 不记录夹爪指令/z(t)，无法自动区分，只有 npz 能区分。
- **【削弱|nit】** 日志不可审计：`logs/eval_noslip_20261123_1215.log` 无 `EVAL_CONFIG`（seed、max-seconds、checkpoint、noslip、tilt、scene hash），无 z(t)，无夹爪指令。

### 1.3 代码改动与回归风险（复核者 3）

- **【支持|none】** `_apply_solver_options` 注入正确：基座无 `<option>`；生成 XML 只有 1 个 `<option noslip_iterations="10"/>`（`sim_assets\so101_scene_cams.xml:28`）；加载后 `opt.noslip_iterations=10`、cone=pyramidal、iters=100；`build_scene()` 被 `sim_so101.py`、`collect_demos.py`、`replay_demo.py` 调用。
- **【削弱|nit】** 插入点依赖 `worldbody` 索引。若上游在 worldbody 前加 `<size>/<visual>/<statistics>`，option 会落到不合参考顺序的位置。更稳的写法是固定插在 `<compiler>` 后。
- **【支持|none】** 所有真正跑仿真的入口都经 `build_scene()` 获得 noslip；但这也意味着 `collect_demos.py` 现在会用 noslip=10 采新数据，而现有 100 条是 noslip=0。
- **【支持|none】** `PAD_MOVING_TILT_DEG=0` 与采集时一致：采集日志 11-21 10:10，tilt 常量 11-22 23:15 才加入；生成 XML 的 pad_moving quat 为 `-0.5 0.5 -0.5 0.5`，pos 与基座复算一致，无额外旋转。
- **【支持|none】** `ab_probe.py` / `creep_probe.py` 的 `--pad-tilt-deg` 在 0 基线下按绝对角度叠加，语义正确。
- **【支持|important】** `ab_probe.py` 无 `--noslip`，summary 首行 keys 不含 `noslip/cone/impratio/pad_tilt`；场景现已全局 noslip=10，重跑旧对照会静默变成另一组物理。另有 label 重名覆盖 npz 的问题（`noslip5`、`noslip10`、`5ep ep1` 都有重复行指向同一文件）。
- **【支持|none】** `SO-ARM100/` 未被修改。
- **【反驳|important】** “文档与常量注释已同步”不成立：`CLAUDE.md` 146–157 仍写 `PAD_MOVING_TILT_DEG=-15.0`、“待续/下一步不可见碰撞几何”，未提 noslip；`logs\OPERATIONS.md` 末条是 11-22 23:35，11-23 无记录；`docs\PROJECT_REPORT.md` 570–581 同样陈旧。项目约定要求重要操作写入 `logs/OPERATIONS.md`。
- **【未验证|important】** “不改观测，因此无需重采/重训”作为普遍结论未验证。渲染和关节指令确实不受 noslip 影响，现有 003000 在 noslip10 下 lift 9–10/10，说明不必为评测立即重训；但现有数据是 noslip0，`collect_demos.py` 现在会采 noslip10，新旧会混两种接触求解器，dataset meta 无物理字段。
- **【削弱|important】** “noslip 普遍 5 位置 + 场景 3 条都≈0”被边角反例削弱（同 1.1）；正常抓握有效，边角浅夹持仍有转动/侧移。
- **【支持|none】** 闭环掉桌是策略主动开爪（同 1.1）。
- **【削弱|nit】** `sim_scene.py` 注释“5 个不同方块位置、闭环 60s 都成立”过于绝对；应限定为“正常抓握、冻结保持”，并注明实际窗口约 52s。
- **【支持|nit】** noslip 开销约 +24%（6.6→8.2 µs/step），相对渲染+策略推理可忽略。

---

## 2. 已验证与未验证

### 已验证

- **物理机理**：冻结时向下蠕滑是接触切向渗漏；`FT≈mg`、`FN≈29N`、`μFN≈116N`，site 不动、无净转动、主迭代数无关。
- **noslip10 的效果**：5 个位置中 4 个正常夹持的向下蠕滑压到 `|vz|≤0.002 mm/s`；边角 `(0.280,-0.0566)` 仍有侧移/转动（约 39°/52s），但 z 不下降。
- **闭环掉落归因**：现有 60s 轨迹里的两次掉落都由夹爪指令从约 -8° 开到 +14°、实际角从 9° 开到 14–16°、接触力归零导致；不是接触蠕滑。
- **代码注入**：生成的 XML 只有一个 `<option noslip_iterations="10"/>`，加载生效；tilt0 与采集画面一致。
- **日志事实**：003000 25s 10/10、mean 0.0823 真实存在；同窗口 15s pre/post 为 8/10、0.0557 → 9/10、0.0768（方向一致，但不显著）。
- **其他 checkpoint 的 pre-fix 25s 日志存在**：003500 0.0692、005500 0.0645、007500 0.0750、009500 0.0743（均 tilt=-15、noslip0）；但新 noslip 侧只有 15s 数据，不能做 25s 对照。

### 未验证

- `tilt0 + noslip0` 的干净 A/B（现有 base_freeze 是 tilt=-15 + noslip0）。
- 25s `mean_end_z` 差异的因果归因；single-run 之间的 run 间方差。
- 其他 checkpoint、seed 12/13、n=30、独立进程重复；0/30 的 95% 上界。
- >60s（尤其 300s）保持；边角浅夹持的长期稳定性与颤振。
- 策略开爪行为是否因 noslip 改变；现有 noslip0 数据与 noslip10 场景的一致性。
- 文档、数据集元数据、`ab_probe` 的物理参数记录。

---

## 3. 可采纳性判断

**可以保留，但不能宣称“问题已解决”。**

- **保留 `noslip_iterations=10` + `PAD_MOVING_TILT_DEG=0.0`**：是。理由：接触级证据强、确定性、无观测变化、开销低；-15° 补偿应回退。
- **不建议回退到 -15°**：可见垫片穿模、偏离采集画面、且 60s 仍以约 0.48 mm/s 下滑。
- **可作为默认物理设置**：是，但结论限定为“正常/较深夹持下的向下蠕滑已压到 ≈0；边角 2–3 触点仍有侧移/转动/颤振”。
- **不能宣称“官方评测保持率提升”**：否。25s pre/post 都是 10/10；15s 的 8/10→9/10 不显著；评测 held 主要受策略开爪支配。
- **不需要等实验才可保留代码**：是；但需要补 P0-A/P0-B 才能把“很可能”升级为“确认”。

---

## 4. 最小补实验清单

以下命令我未执行（受只读、单次仿真 ≤30s 约束）；均为后续可执行项。

### P0-A 干净 A/B：tilt0 × {noslip0, noslip10}

```bash
cd /d/smolvla_work
export HF_HOME='D:\smolvla_work\cache\hf'
export HF_HUB_OFFLINE=1
.venv/Scripts/python.exe logs/diagnostics/creep_probe.py --freeze --episodes 5 --seed 11 --max-seconds 70 --noslip 0  --pad-tilt-deg 0 --label ab_tilt0_noslip0
.venv/Scripts/python.exe logs/diagnostics/creep_probe.py --freeze --episodes 5 --seed 11 --max-seconds 70 --noslip 10 --pad-tilt-deg 0 --label ab_tilt0_noslip10
```

- **规模**：5 个方块位置 × 2 个 arm；每个 arm 1 次（物理确定性；如预算允许，各重复 1 次以覆盖策略抬升噪声）。`--max-seconds 70` 给约 62s post-lift。
- **判据**：取抬起后 40s；`noslip0` 预期 `vz ≤ -0.3 mm/s`、`rel_pad x ≥ +0.3 mm/s`；`noslip10` 预期 `|vz| ≤ 0.01 mm/s`、`|rel x| ≤ 0.02 mm/s` 在 ≥4/5 位置成立。边角 `(0.280,-0.0566)` 单独报告，允许侧移/转动但 z 不下降。
- **否决条件**：若 `tilt0/noslip0` 也不下滑，则“noslip 是主因”的归因不成立，需重新分析。

### P0-B 长窗口冻结保持（300s post-lift）

```bash
cd /d/smolvla_work
export HF_HOME='D:\smolvla_work\cache\hf'
export HF_HUB_OFFLINE=1
.venv/Scripts/python.exe logs/diagnostics/creep_probe.py --freeze --episodes 2 --seed 11 --max-seconds 310 --noslip 10 --pad-tilt-deg 0 --label hold300_noslip10
```

- **规模**：ep1 中心位置、ep2 边角位置；300s post-lift。
- **判据**：最后 100s `|vz| < 0.005 mm/s`，`|rel_pad x| < 0.01 mm/s`，总 z 下降 <1 mm。边角若侧移 >0.02 mm/s 或转动 >5°/min，标记为“向下已解决、侧向/转动残余”，再决定缩窄方块范围或加机械止挡。
- **时间**：约 2×5 min 仿真，墙钟约 5 min。

### P1-C 闭环独立重复（同一 checkpoint、多个进程）

```bash
cd /d/smolvla_work
export HF_HOME='D:\smolvla_work\cache\hf'
export HF_HUB_OFFLINE=1
for i in 1 2 3; do
  .venv/Scripts/python.exe sim_so101.py --checkpoint outputs/smolvla_so101/checkpoints/003000/pretrained_model --eval-episodes 10 --seed 11 --max-seconds 60 --hold-check > logs/eval_noslip_s11_r${i}.log 2>&1
done
.venv/Scripts/python.exe sim_so101.py --checkpoint outputs/smolvla_so101/checkpoints/003000/pretrained_model --eval-episodes 10 --seed 12 --max-seconds 60 --hold-check > logs/eval_noslip_s12.log 2>&1
.venv/Scripts/python.exe sim_so101.py --checkpoint outputs/smolvla_so101/checkpoints/003000/pretrained_model --eval-episodes 10 --seed 13 --max-seconds 60 --hold-check > logs/eval_noslip_s13.log 2>&1
```

- **规模**：5 个独立进程 × 10 条 = 50 条；最少可只做 3 个 seed11 进程。
- **判据**：逐 run 报告 lift/held/mean z，不把同 seed 的 10 条合并成 n=50；每个 run lift ≥9/10；若 30 条内 0 次“夹爪闭合期间掉落”，失败率 95% 上界 9.5%。若有掉落，进入 P1-D 归因。

### P1-D 闭环掉落归因（策略开爪 vs 蠕滑）

```bash
cd /d/smolvla_work
export HF_HOME='D:\smolvla_work\cache\hf'
export HF_HUB_OFFLINE=1
.venv/Scripts/python.exe logs/diagnostics/creep_probe.py --episodes 3 --seed 11 --max-seconds 60 --noslip 10 --pad-tilt-deg 0 --label closed_attr_noslip10
.venv/Scripts/python.exe logs/diagnostics/creep_probe.py --episodes 3 --seed 11 --max-seconds 60 --noslip 0  --pad-tilt-deg 0 --label closed_attr_noslip0
```

- **规模**：每个 arm 3 条，60s；保留 `ctrl`、`qpos`、`cube_z`、`rel_pad`。
- **判据**：每次掉落分类——夹爪指令先越过 +5°、实际角随后打开、接触力归零 = 策略释放；指令仍 < -5° 且 `rel_pad` 滑移 >0.1 mm/s = 蠕滑。出现任意“闭合期间蠕滑掉落”即未解决。

### P2-E 一致性/文档（无仿真）

- 给 `ab_probe.py` 增加 `--noslip`；在 `creep_results.jsonl` / eval 日志 / dataset meta 记录 `noslip、cone、iters、impratio、pad_tilt、solref`。
- 决定采集口径：要么给 `collect_demos.py` 加 `--noslip 0` 以匹配现有 100 条；要么新建 noslip=10 的数据集版本，不要静默混合。
- 更新 `D:\smolvla_work\CLAUDE.md`、`D:\smolvla_work\logs\OPERATIONS.md`、`D:\smolvla_work\docs\PROJECT_REPORT.md`，把 -15° 旧结论替换为 noslip 结论，并注明边角残余。

---

## 5. 残余风险与后续

- **边角浅夹持**：`(0.280,-0.0566)` 的 2–3 触点抓取仍会侧移/转动（39°/52s、约 9 mm 侧移），z 不下降。若长测显示明显侧移，优先缩窄方块采样范围，或考虑指垫机械止挡/贴合形状；不要再用可见垫片旋转补偿。
- **策略提前开爪**：现有闭环 60s 掉落全部是策略在 t≈20/34s 主动把夹爪从 -8° 开到 +14°。这是策略/数据问题，不是求解器问题；若要改善“抓起来后不掉”，需要检查训练演示的保持阶段，或在部署侧加“抬起后禁止开爪”的保护逻辑。
- **接触颤动**：边角 2 触点 `ω` 可达 5.6 rad/s；`solref timeconst=0.002` 等于 timestep，处于稳定性边缘。若 P0-B 仍颤，可试 `solref="0.004 1"`（2×dt）并同时复测蠕滑，但不要和 noslip 改动混在一起下结论。
- **诊断脚本**：`contact_normal` 是两块垫片法向的平均，方向相反会相互抵消（base 文件均值≈0），不能用于楔形/法向分析；`max_seconds` 是 episode 总时长，不是 post-lift 时长；同名 label 会覆盖 npz。建议一并修。

---

## 6. 关键证据路径

- `D:\smolvla_work\sim_scene.py`（`_apply_solver_options`、`PAD_MOVING_TILT_DEG`、`SOLVER_NOSLIP_ITERATIONS`）
- `D:\smolvla_work\sim_assets\so101_scene_cams.xml`
- `D:\smolvla_work\logs\diagnostics\creep_results.jsonl`
- `D:\smolvla_work\logs\diagnostics\creep_base_freeze60_ep1.npz`
- `D:\smolvla_work\logs\diagnostics\creep_noslip10_tilt0_5ep_ep2.npz`
- `D:\smolvla_work\logs\diagnostics\creep_scene_freeze60_ep2.npz`
- `D:\smolvla_work\logs\diagnostics\creep_scene_closed60_ep1.npz`
- `D:\smolvla_work\logs\diagnostics\creep_scene_closed60_ep2.npz`
- `D:\smolvla_work\logs\eval_noslip_20261123_1215.log`
- `D:\smolvla_work\logs\eval_noslip_003000_15s_20261123.log`
- `D:\smolvla_work\logs\eval_noslip_003500_15s_20261123.log`
- `D:\smolvla_work\logs\eval_ckpt_003000.log`
- `D:\smolvla_work\logs\eval_ckpt_003500.log` / `005500` / `007500` / `009500`
- `D:\smolvla_work\logs\OPERATIONS.md`
- `D:\smolvla_work\CLAUDE.md`
- `D:\smolvla_work\logs\diagnostics\creep_probe.py`
- `D:\smolvla_work\logs\diagnostics\ab_probe.py`
