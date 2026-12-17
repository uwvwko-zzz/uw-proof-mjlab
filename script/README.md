# Dog27 键盘演示

在 proof_mjlab 项目根目录运行 `./script/play.sh`。脚本优先使用项目的 .venv，其次使用同级 mjlab 的 .venv。浏览器会自动打开本地控制台。终端按 Ctrl+C 退出。

```bash
./script/play.sh --model logs/v4.1/model_900.pt --terrain parkour --start gap --level 0
./script/play.sh --model logs/rough4096_compact_1797426829912/model_1499.pt
```

W/S 前进后退，A/D 左右横移，Q/E 左右转向。支持组合键，松开归零，空格清零速度指令。R 复位，P 暂停，B 切换盲走，F 视角回中。相机始终锁定机器人基座，切换地形或复位后视角自动跟随，右键平移的偏移会在切场景时清零。地形或等级改变后自动复位。摔倒后按 R。

面板分别显示指令和实际速度。当前使用 Teacher，切换跑酷地图不会替换权重。盲走会屏蔽 Teacher 网络的地形观测，残差控制仍使用独立高度扫描。

## Student 演示

V4.1 最终动作 Student 使用独立脚本，界面操作与 Teacher 一致，增加深度盲走开关：

```bash
python script/play_student.py --model logs/student_xxx/student_3000.pt
python script/play_student.py --model logs/student_xxx/student_3000.pt --start climb --level 7 --blind
```

`--start flat` 会映射到跑酷地形里的 `control_flat` 平地控制区。演示界面右侧实时显示 Student 实际看到的深度图（近亮远暗）；开启盲走时深度图会同步变为全 1 输入。Student 演示会自动加载深度相机，无需指定 Teacher 权重。

新环境需安装项目依赖和 GUI 组件。以下为本地测试使用的 GUI 版本。

```bash
python -m pip install 'mujoco-runtime-control @ git+https://github.com/uwvwko-zzz/mujoco-gui.git@80401cb6ccaa041a6f47cd03bd3e5e2a27db142f'
```

## V4.1 本地回放

```bash
./script/play.sh --model logs/v4.1/model_900.pt --terrain parkour --start climb --level 8 --idle-hold
./script/play.sh --model logs/v4.1/model_900.pt --terrain rough --start flat --idle-hold
```

跑酷 GUI 默认对攀爬、跨栏和边缘半墙使用实体箱体。原地面噪声保留，凸起的台面改成平面。

`--idle-hold` 仅用于演示。零指令时检查最近 100 ms 是否有至少三个轮子接触过地面，轮底高度差小于 3.5 cm，机身基本水平、速度低于 0.32 m/s。条件持续 0.16 秒后，花 0.24 秒把关节目标过渡到默认角度并把轮速目标归零。收到运动指令立即退出。去掉这个选项可检查纯模型表现。辅助只改变控制目标，不锁定机器人，也不用于训练。
