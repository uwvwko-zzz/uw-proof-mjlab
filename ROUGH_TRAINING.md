# 4096 环境的普通地形预训练

在服务器的 proof_mjlab 根目录使用已安装的 mjlab 环境。原有命令仍使用默认配置。加 --fast-rough 可启用以下设置，仅适用于 rough teacher。

- njmax 从 1500 降到 640，保持物理步长、求解器迭代次数、控制频率和每轮 24 步采样不变。更换机器人或地形后要重新检查容量。出现约束溢出时停止该配置。
- 课程升级、降级不变，省略逐地形详细统计，保留平均等级。
- 每 20 轮保存一次。合并检查所有观测和奖励的 NaN、Inf。少数异常环境单独重置，该步标为终止并赋予 -200 × dt 的惩罚。日志搜索 Nonfinite reset。批量异常、动作异常或重置后仍异常时抛错。此措施不能修复导致异常的底层动力学问题。

同一任务续训时使用 --resume，恢复 actor、critic、优化器和步数。每个机器人的物理状态、随机流和课程等级重新初始化。--iterations 指新增迭代数。已有 model_99.pt 代表已完成 100 轮，目标 1500 轮时追加 1400 轮。请为每次运行指定独立的 --out。

```bash
/root/envs/mjlab16/bin/python -u -m proof_mjlab.train teacher \
  --terrain rough --envs 4096 --seed 27 --fast-rough \
  --resume logs/previous/model_99.pt --iterations 1400 --out logs/continued
```

从普通地形迁移到跑酷时使用 --checkpoint 加载 actor，避免恢复不同任务的 critic。

## L40 碰撞计算优化

4096 环境的普通地形教师支持同时使用 `--fast-rough --compact-contacts`。模板 qpos0 的机身放到地形上方，避免 MuJoCo 在构建模型时把未重置的机器人嵌入地面。实际 reset 使用原来的初始关键帧和地形原点。接触池由当前场景默认 524288 缩减到 131072，容量由所有环境共享。控制步长、求解器、地形、奖励和观测均沿用原配置。容量溢出时抛出异常，需用较早的正常检查点移除 --compact-contacts 后恢复。运行时检查位于控制步末尾，短测不代表所有课程等级都不会溢出。

复测时在项目根目录运行以下两条命令。最好独占 GPU，并保持其他设置相同。采样基准使用合成动作，不执行 PPO 更新，不能将结果直接当作训练轮耗时。

```bash
PYTHONPATH=. python tools/bench_rollout.py --envs 4096 --steps 48 --profile
PYTHONPATH=. python tools/bench_rollout.py --envs 4096 --steps 48 --profile --contacts 32
```

## Parkour 4096 环境续训

下例从 Parkour 的 model_100.pt 继续到 model_10000.pt。保留每 100 轮保存、逐地形课程统计和 PPO 数值检查。重启后每个环境的课程等级与回合状态重置。

```bash
python -u -m proof_mjlab.train teacher --terrain parkour --rewards dog27 \
  --seed 27 --envs 4096 --fast-parkour --compact-contacts \
  --resume logs/previous/model_100.pt --iterations 9900 --out logs/parkour_continued
```

--fast-parkour 将 njmax 设为 640，启用异常环境隔离。--compact-contacts 将共享接触池设为 131072，并在每个控制步末检查溢出。若发生溢出，先检查接触及约束数量，从此前正常的检查点恢复，必要时移除两个优化选项。初期短测不能覆盖全部课程难度。

```bash
PYTHONPATH=. python tools/bench_rollout.py --terrain parkour --envs 4096 --steps 40
PYTHONPATH=. python tools/bench_rollout.py --terrain parkour --envs 4096 --steps 40 --contacts 32
```
