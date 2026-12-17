# PROOF · Dog27 / mjlab

独立的 Dog27 仿真研究基线。支持普通地形教师预训练、11 种混合跑酷地形、踏石教师微调、CNN-GRU 学生在线蒸馏、正常和遮挡深度输入的无界面评估。

## 快速验证

本机在项目根目录运行以下命令，使用已安装的 mjlab 环境。其他机器可用 `uv sync --python 3.13` 后激活 `.venv`，需要可用的 CUDA 环境。当前验证使用本机 mjlab 1.6.0 和 rsl-rl-lib 5.5.0，未验证全新环境安装。

```bash
cd ~/桌面/proof_mjlab
source ../mjlab/.venv/bin/activate
python -m proof_mjlab.train teacher --envs 8 --iterations 1 --out logs/test
python -m proof_mjlab.train teacher --terrain stones --envs 8 --checkpoint logs/test/model_0.pt --iterations 1 --out logs/stones
python -m proof_mjlab.train student --terrain stones --envs 8 --checkpoint logs/stones/model_0.pt --iterations 2 --out logs/vision
python -m proof_mjlab.train eval --terrain stones --envs 8 --checkpoint logs/stones/model_0.pt --student logs/vision/student_2.pt --iterations 24
python -m proof_mjlab.train eval --terrain stones --envs 8 --checkpoint logs/stones/model_0.pt --student logs/vision/student_2.pt --iterations 24 --blind
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
```

重复运行会写入相同路径。正式实验请分配新的 --out 并将后续 --checkpoint 和 --student 改成对应权重。教师和学生每轮各采样 24 个控制步，eval 的 iterations 表示控制步数。跨地形只加载 actor，critic 和优化器重新初始化。当前学生权重只用于评估。--blind 用远裁剪面深度替代整帧，保留门控自主判断。gate_open 是所有环境和步数中门打开的比例。

## 实验范围

- models.py 将五帧本体历史编码、当前观测和经掩码处理的高度特征拼接。普通地形约半数回合屏蔽高度特征，踏石始终开启。分阶段训练可能导致遗忘，需对比微调前后的盲走表现。
- student.py 冻结教师本体编码和动作头，V4.1 学生另行训练动作头副本。学生从 64×48 深度图估计地形特征，损失包含特征误差、方差负对数似然、门控二分类和动作误差。rough 和 stones 训练时每段随机遮挡约 30% 环境，parkour 按地形和回合采样。学生推理只用本体和深度输入。
- 跑酷地形默认采用 Dog27 越障奖励，尚未移植官方虚拟边缘惩罚、多种退化、RSSM、Vanilla 对照和实机部署。短测试权重不能用于实机。
- 本机验证日志在 logs/checks。两轮学生训练后，正常和遮挡各 24 步的开门率都为零。后续应在充分训练后固定相同初始条件，比较开门率、跌倒率和踏石通过率。

## 来源

机器人、基础环境、轮足控制和踏石相关代码从 uw_rl_mjlab 工作区适配（基准提交 94636af，见 LICENCE）。算法参考 [PROOF](https://github.com/syw-robotics/proof-loco) 2cc6875，见 LICENSE-PROOF。运行无需导入这两个源码仓库。

## PROOF 跑酷课程

在根目录激活环境后运行以下命令。第一条跑完整课程，第二条单独验证上限。每条只更新一次。训练时约 40% 的环境用于平地控制，其余用于 11 种跑酷地形。4096 环境中平地占 1638 个。

```bash
python -m proof_mjlab.train teacher --terrain parkour --envs 48 --iterations 1 --out logs/course
python -m proof_mjlab.train student --terrain parkour --difficulty 1 --envs 48 --iterations 1 --checkpoint logs/course/model_0.pt --out logs/limit
```

依据 [PROOF 配置](https://github.com/syw-robotics/proof-loco/blob/2cc6875/source/proof_parkour/proof_parkour/utils/terrains/terrains_cfg.py) 和 [LocoLab 地形生成器](https://github.com/syw-robotics/LocoLab/tree/6366ab7/source/locolab/locolab/utils/terrains) 适配，见 LICENSE-LOCOLAB。参数在 proof_mjlab/terrains/settings.py。每块 8 m × 8 m，10 行，20 列障碍地形另加一列 control_flat。表中占比为障碍地形内部比例。第 k 行的难度在 [k/10, (k+1)/10) 内建图时抽取。固定 --difficulty 0 到 1 会只生成一行并关闭升降级，保留尺寸扰动。

| 地形 | 占比 | 难度 0 → 1 | 其他变化 |
|---|---:|---|---|
| stairs_30 | 5% | 单级 8 → 20 cm | 踏面 30 cm |
| stairs_30_inv | 10% | 单级 8 → 20 cm | 踏面 30 cm |
| slope | 5% | 坡度 0 → 45% | 中心宽 2 m |
| slope_inv | 5% | 坡度 0 → −45% | 中心宽 3 m |
| discrete | 5% | 高差幅值 5 → 20 cm | 20 个随机凸起或凹陷 |
| stairs_30_straight | 5% | 单级 8 → 20 cm | 踏面 30 cm |
| stairs_30_inv_straight | 5% | 单级 8 → 20 cm | 踏面 30 cm |
| hurdle | 5% | 高 20 → 45 cm | 高度 ±5 cm，厚 40 → 20 cm |
| gap | 30% | 宽 15 → 80 cm | 中央沟深 40–80 cm，外侧再深 3 m |
| climb | 20% | 高 30 → 70 cm | 高度 ±3 cm，厚 120 → 80 cm |
| stairs_inv_high_straight | 5% | 单级 25 → 55 cm | 踏面 100–150 cm |

从 0 级开始，重置时水平净位移超过 4 m 升一级，否则低于当前平面指令速度模长乘以半个回合时长则降一级。最低为 0，超过 9 后随机回到 0–9。倒置楼梯中心低，向外走是上楼。坡度 45% 约为 24.2°。表内为基础尺寸，坡面、离散障碍、沟壑落脚面和攀爬面另有 80% 概率叠加 Perlin 起伏，配置幅值分别为 ±8、±5、±4、±3 cm。

六种直线地形使用前进指令。跨栏、沟壑、攀爬和高落差阶梯保留感知，其他七种按回合以 40% 概率屏蔽。MuJoCo 使用箱体和高度场，粗糙表面插值、陡边碰撞和随机样本与 Isaac Lab 三角网格有差异。最高难度仅用于检验几何和流程，尚未验证 Dog27 通过率。

## Parkour V4.1

`--terrain parkour` 默认使用唯一的 V4.1 配置。旧命令中的 `--rewards dog27_v4_1` 仍然有效。`--checkpoint` 可用于迁移已有的 Teacher 策略，`--resume` 用于恢复同一配置的 V4.1 训练。

| 文件（proof_mjlab/parkour/） | 职责 |
|---|---|
| `__init__.py` | 环境配置、Teacher 检查点标记、Student 评估输入 |
| commands.py | 平地练习、速度指令、课程升降和边界终止 |
| control.py | 地形扫描、残差控制、轮速滤波和限幅 |
| obstacles.py | 越障进度、前后轮搭台、落地和恢复状态 |
| contacts.py | 平台碰撞几何、后膝保护、下楼及静止代价 |
| rewards.py | 统一注册奖励，包含速度追踪、运动姿态和越障奖励 |

Teacher 使用 39 项奖励。平地以 0.48 m 机身高度和默认关节角为参考，直行时加入左右对称约束。Student 蒸馏和独立评估沿用相同的电机标定。

```bash
./script/play.sh --model logs/v4.1/model_900.pt --terrain parkour --start climb --level 7
python script/check_tracking.py logs/v4.1/model_900.pt
python script/audit_parkour.py logs/parkour_audit logs/v4.1/model_900.pt
python script/diagnose_parkour.py parkour logs/v4.1/model_900.pt
```

在平整地面正向直行且速度指令达到 0.18 m/s 时，腿部目标相对 default 最多修正 0.045 rad，轮速目标以轮半径 0.097 m、轮距 0.3884 m 计算，策略最多修正 0.35 rad/s。实际关节角还受负载影响。地形高差从 1.5 cm 到 8 cm 时逐渐放开动作范围。倒退、停车、横移指令绝对值达到 0.10 m/s 或转向指令绝对值达到 0.25 rad/s 时沿用 V4 动作。

V4.1 Teacher 控制器另用一组抬高 0.9 m、前后覆盖各 1.2 m 的地形射线。即使使用 `--blind` 屏蔽策略视觉，这组射线仍参与控制。部署需实现等效地形输入及动作处理，单独导出策略网络不含这些步骤。

### V4.1 Student 最终动作蒸馏

带有 `dog27_v4_1` 标记的 Teacher 自动启用最终动作蒸馏。以下命令在项目根目录运行。示例使用 48 个并行环境，每 100 轮和末轮保存一次，评估只需 Student 文件。

```bash
python -m proof_mjlab.train student --terrain parkour --rewards dog27_v4_1 \
  --checkpoint logs/v4.1/model_900.pt --envs 48 --iterations 3000 \
  --out logs/student_v41
python -m proof_mjlab.train eval --student logs/student_v41/student_3000.pt \
  --envs 48 --iterations 500 --seed 27
```

- 训练时，冻结的 Teacher 在 Student 访问的仿真状态上生成标签。Teacher 单独维护五帧原始动作和轮速滤波状态，按环境重置。两组高度射线只供 Teacher 侧使用。Student 通过本体历史、当前本体观测（含速度指令）和前向深度图预测最终目标。
- 动作头从 Teacher 复制并解冻。保留 CNN、GRU、视觉特征监督、方差估计和门控。腿部和轮部的归一化均方误差各占动作损失的一半。
- 16 维输出沿用 mjlab 的关节顺序与标定。前 12 维乘 0.35 rad 后加默认角度，末 4 维乘带方向的 30 rad/s 后执行电机限幅。残差混合和轮速滤波已包含在监督标签中，Student 执行时不重复处理。执行动作历史记录这 16 维归一化输出。
- 新文件格式为 `dog27_v4_1_final_v1`。评估时移除 terrain_scan、residual_scan、critic 和 Teacher 网络，保留仿真接触传感器供奖励统计。加 `--blind` 可做深度遮挡对照。旧版 Student 仍按原方式评估。

### V4.1 Student 加速选项

在 V4.1 Student 命令后追加 `--student-fast`。4096 环境可与 `--fast-parkour --compact-contacts` 同用。该开关仅在启动新进程时生效，当前 Student 权重文件不包含优化器和课程状态。

加速模式直接载入冻结的 Teacher，省去 PPO 奖励、Critic 观测、只供奖励使用的接触传感器和按地形逐列汇总的课程日志。沟壑跌落仍按沟壑地形且相对高度低于 0.18 m 判断，课程仍按行进距离升降。相机保持 64×48，仿真步长、蒸馏损失、动作处理和保存周期不变。评估沿用原配置。
