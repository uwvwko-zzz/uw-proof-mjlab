"""Dog27 PROOF teacher • local MuJoCo keyboard demo."""

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import reset_root_state_uniform
from mjlab.rl import RslRlVecEnvWrapper
from runtime_control import RuntimeControl, make_runtime_config
from runtime_control.panel import encode_rgb_jpeg
from runtime_control.runtime import apply_browser_camera_moves
from proof_mjlab.train import config, dog27_blind_ppo_runner_cfg
from proof_mjlab.models import Teacher
from proof_mjlab.robot.dog27_constants import get_dog27_robot_cfg

LABELS = dict(
    flat="平地",
    pyramid_stairs="下楼梯",
    pyramid_stairs_inv="上楼梯",
    random_rough="碎石路",
    hf_pyramid_slope="下坡",
    hf_pyramid_slope_inv="上坡",
    wave_terrain="波浪路",
    high_wall="薄墙",
    stairs_30="金字塔下楼",
    stairs_30_inv="金字塔上楼",
    slope="粗糙下坡",
    slope_inv="粗糙上坡",
    discrete="离散障碍",
    stairs_30_straight="直线下楼",
    stairs_30_inv_straight="直线上楼",
    hurdle="跨栏",
    gap="沟壑",
    climb="攀爬平台",
    stairs_inv_high_straight="高落差阶梯",
)


def latest():
    candidates = list((ROOT / "logs").glob("rough*4096*/model_[0-9]*.pt"))
    return max(
        candidates,
        key=lambda p: (int(p.stem.split("_")[-1]), p.stat().st_mtime),
        default=None,
    )


def parkour_mode(paths):
    from proof_mjlab.parkour import PROFILE, checkpoint_profile

    modes = {checkpoint_profile(p) == PROFILE for p in paths}
    if len(modes) > 1:
        raise ValueError("请分开评估 V4.1 和普通 Rough 权重。")
    return True in modes


def setup(args):
    cfg = config(
        SimpleNamespace(
            terrain=args.terrain,
            stage="teacher",
            envs=1,
            difficulty=None,
            seed=27,
        ),
        preview=True,
    )
    cfg.scene.entities["robot"] = get_dog27_robot_cfg()
    cfg.events = {k: v for k, v in cfg.events.items() if v.mode == "reset"}
    cfg.events["reset_base"].func = reset_root_state_uniform
    cfg.events["reset_base"].params = {"pose_range": {}, "velocity_range": {}}
    cfg.events["reset_robot_joints"].params.update(
        position_range=(0.0, 0.0), velocity_range=(0.0, 0.0)
    )
    cfg.curriculum = {}
    cfg.terminations = {}
    cfg.rewards = {}
    cfg.metrics = {}
    cfg.episode_length_s = 1e8
    cfg.observations.pop("critic")
    for g in cfg.observations.values():
        g.enable_corruption = False
    cfg.observations["mask"].terms["valid"].params.update(
        parkour=False, probability=0.0
    )
    gen = cfg.scene.terrain.terrain_generator
    if args.terrain == "parkour":
        gen.sub_terrains = {c.name: c for c in gen.sub_terrains.values()}
        gen.num_cols = len(gen.sub_terrains)
        from proof_mjlab.parkour.contacts import solid_platforms

        solid_platforms(gen)
    if args.terrain == "parkour" or getattr(args, "v41", False):
        from proof_mjlab.parkour.control import configure_control

        configure_control(cfg)
    return cfg, list(gen.sub_terrains)


def actor(vec, checkpoint):
    params = dog27_blind_ppo_runner_cfg().actor
    net = Teacher(
        vec.get_observations(),
        {"actor": ["actor", "current", "height"]},
        "actor",
        vec.num_actions,
        hidden_dims=params.hidden_dims,
        activation=params.activation,
        obs_normalization=True,
        distribution_cfg=params.distribution_cfg,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(state["actor_state_dict"])
    return net.to(vec.device).eval()


def free_port(port):
    for value in range(port, min(65536, port + 32)):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", value))
            except OSError:
                continue
            return sock.getsockname()[1]
    raise RuntimeError("没有可用端口，请更换 --gui-port")


def robot_bound_render_loop(self, model):
    """替换 runtime_control 的渲染循环：相机始终锁定机器人基座。

    lookat = 机器人基座位置 + 右键平移偏移量。拖拽只调整方位角/俯仰/距离，
    不会再切换到自由视角，因此切换地形或复位时视角自动跟随机器人。
    """
    ui_cfg = self.config.get("runtime_ui", {})
    period = 1.0 / max(1.0, float(ui_cfg.get("fps", 120.0)))
    renderer = None
    try:
        with self.model_lock:
            render_width = int(ui_cfg.get("width", 640))
            render_height = int(ui_cfg.get("height", 480))
            model.vis.global_.offwidth = max(
                int(model.vis.global_.offwidth), render_width
            )
            model.vis.global_.offheight = max(
                int(model.vis.global_.offheight), render_height
            )
            render_data = mujoco.MjData(model)
            renderer = mujoco.Renderer(
                model,
                height=render_height,
                width=render_width,
            )
            camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(camera)
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            base_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, self.base_body_name
            )
        camera.distance = float(ui_cfg.get("camera_distance", 1.7))
        camera.azimuth = float(ui_cfg.get("camera_azimuth", 135))
        camera.elevation = float(ui_cfg.get("camera_elevation", -20))
        if not hasattr(self, "camera_pan_offset"):
            self.camera_pan_offset = np.zeros(3)
        while self.is_running():
            started = time.monotonic()
            if self.panel.wants_frames():
                moves = self.panel.consume_camera_moves()
                pans = [(dx, dy) for action, dx, dy in moves if action == "pan"]
                spins = [(a, dx, dy) for a, dx, dy in moves if a != "pan"]
                if spins:
                    apply_browser_camera_moves(camera, spins)
                for dx, dy in pans:
                    azimuth = np.radians(float(camera.azimuth))
                    elevation = np.radians(float(camera.elevation))
                    right = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
                    up = np.array([
                        -np.sin(azimuth) * np.sin(elevation),
                        np.cos(azimuth) * np.sin(elevation),
                        np.cos(elevation),
                    ])
                    scale = max(0.1, float(camera.distance)) * 1.5
                    self.camera_pan_offset += scale * (-dx * right + dy * up)
                with self.render_lock:
                    qpos = (
                        None if self.render_qpos is None
                        else self.render_qpos.copy()
                    )
                    mocap_pos = (
                        None if self.render_mocap_pos is None
                        else self.render_mocap_pos.copy()
                    )
                    mocap_quat = (
                        None if self.render_mocap_quat is None
                        else self.render_mocap_quat.copy()
                    )
                if qpos is not None:
                    with self.model_lock:
                        render_data.qpos[:] = qpos
                        if mocap_pos is not None:
                            render_data.mocap_pos[:] = mocap_pos
                            render_data.mocap_quat[:] = mocap_quat
                        mujoco.mj_forward(model, render_data)
                        camera.lookat[:] = (
                            render_data.xpos[base_id] + self.camera_pan_offset
                        )
                        renderer.update_scene(render_data, camera=camera)
                        frame = encode_rgb_jpeg(
                            renderer.render(),
                            quality=int(ui_cfg.get("jpeg_quality", 75)),
                        )
                    self.panel.set_frame(frame)
            remaining = period - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
    except Exception as exc:
        if self.is_running():
            self.browser_render_failed = True
            print(f"[UI] browser MuJoCo renderer failed: {exc}")
    finally:
        if renderer is not None:
            renderer.close()


RuntimeControl._render_loop = robot_bound_render_loop


def run(args, vec, names):
    env = vec.unwrapped
    policy = actor(vec, args.model)
    hold = None
    if args.idle_hold:
        from idle_hold import IdleHold
        hold = IdleHold(env)
    terrain = env.scene.terrain
    model = env.sim.mj_model
    # Only affect rendering. Preserve the trained wheel collision shapes.
    for i in range(model.ngeom):
        geom = model.geom(i)
        if "robot/" in geom.name and "_visual_" in geom.name:
            geom.matid[0] = -1
            if "_foot_" in geom.name:
                geom.rgba[:] = (0.09, 0.12, 0.16, 1)
            elif "base_link" in geom.name:
                geom.rgba[:] = (0.08, 0.65, 0.52, 1)
            else:
                geom.rgba[:] = (0.33, 0.40, 0.49, 1)
    data = mujoco.MjData(model)
    base = next(
        b
        for b in ("robot/base_link", "base_link")
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) >= 0
    )
    cmd = torch.zeros(3, device=vec.device)
    term = env.command_manager.get_term("twist")
    term._update_command = lambda *a, **kw: term.vel_command_b.copy_(cmd)
    cfg = make_runtime_config(
        gui=True,
        title="PROOF · Dog27",
        maps={},
        map_spawns={},
        kp=80.0,
        kd=2.0,
        torque_limit=60.0,
        initial_position=(0.0, 0.0, 0.5),
        command=(0.65, 0.2, 0.6, 0.5),
        port=free_port(args.gui_port),
        open_browser=False,
        actions={"recenter": {"label": "视角回中", "shortcut": "f"}},
        render={"width": 960, "height": 640, "fps": 30},
    )
    cfg["runtime_ui"].update(
        camera_distance=2.4,
        camera_azimuth=125,
        camera_elevation=-22,
        cameras={"tracking": "跟随"},
        default_camera="tracking",
    )
    cfg["runtime_parameters"] = {
        "tile": names.index(args.start),
        "level": args.level,
        "blind": int(args.blind),
        "paused": 0,
    }
    cfg["runtime_parameter_schema"] = {
        "commands": [
            ["linear_x", "前后", 0, 1.5, 0.05],
            ["linear_y", "横移", 0, 0.6, 0.05],
            ["yaw", "转向", 0, 1, 0.05],
            ["height", "高度", 0.2, 0.8, 0.01],
            ["tile", "地形", 0, len(names) - 1, 1],
            ["level", "等级", 0, 9, 1],
            ["blind", "盲走", 0, 1, 1],
            ["paused", "暂停", 0, 1, 1],
        ]
    }
    with (
        RuntimeControl(cfg, map_names=[], base_body_name=base) as rt,
        torch.inference_mode(),
    ):
        panel = rt.panel
        # 相机平移偏移：右键拖动累积，切换场景或按 F 时清零回中。
        rt.camera_pan_offset = np.zeros(3)
        meta = {
            "tiles": [LABELS[n] for n in names],
            "model": args.model.name + (" · V4.1" if args.v41 else "") + (" · 静止辅助已启用" if hold else ""),
            "terrain": args.terrain,
        }
        panel.html = (
            Path(__file__)
            .with_name("panel.html")
            .read_text()
            .replace(
                "__META__", json.dumps(meta, ensure_ascii=False).replace("<", "\\u003c")
            )
        )
        print(
            f"[GUI] {panel.url}  W/S 前后  A/D 横移  Q/E 转向  R 复位  空格刹停",
            flush=True,
        )
        if not args.no_open_browser:
            panel.open_browser()
        active = None
        deadline = time.monotonic()
        while rt.is_running():
            rt.update_command()
            if "recenter" in rt.consume_actions():
                rt.camera_pan_offset[:] = 0.0
            state = panel.snapshot()
            tile, level = round(state["tile"]), round(state["level"])
            c = cfg["command"]
            cmd[:] = torch.as_tensor(
                [c["linear_x"], c["linear_y"], c["yaw"]], device=vec.device
            )
            if rt.consume_reset() or active != (tile, level):
                active = (tile, level)
                with panel.lock:
                    panel.pressed_keys.clear()
                cmd.zero_()
                rt.camera_pan_offset[:] = 0.0
                terrain.terrain_types.fill_(tile)
                terrain.terrain_levels.fill_(level)
                terrain.env_origins[:] = terrain.terrain_origins[level, tile]
                obs, _ = vec.reset()
                print("重置", names[tile], level, flush=True)
            if not panel.wants_frames():
                with panel.lock:
                    panel.pressed_keys.clear()
                cmd.zero_()
                time.sleep(0.04)
                continue
            if not state["paused"]:
                obs["mask"].fill_(1.0 - round(state["blind"]))
                action = policy(obs)
                if hold is not None:
                    action = hold(env, cmd, action)
                obs, _, _, _ = vec.step(action)
            data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
            rt._publish_frame(model, data)
            if rt.browser_render_failed:
                raise RuntimeError("MuJoCo 渲染失败")
            if env.common_step_counter % 5 == 0 or state["paused"]:
                v = env.scene["robot"].data.root_link_lin_vel_b[0, :2].tolist()
                with panel.lock:
                    panel.state.update(
                        command=cmd.tolist(),
                        vx=v[0],
                        vy=v[1],
                        heading=float(env.scene["robot"].data.heading_w[0]),
                    )
            deadline = max(deadline + env.step_dt, time.monotonic())
            time.sleep(max(0.0, deadline - time.monotonic()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=latest())
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--terrain", choices=["rough", "parkour"], default="rough")
    p.add_argument("--start")
    p.add_argument("--level", type=int, choices=range(10), default=0)
    p.add_argument("--v41", action="store_true", help="试用 V4.1 平地残差控制")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--idle-hold", action="store_true", help="仅演示时在平稳零指令下渐变至默认姿态")
    p.add_argument("--gui-port", type=int, default=8776)
    p.add_argument("--no-open-browser", action="store_true")
    args = p.parse_args()
    if not args.model or not args.model.is_file():
        p.error("请通过 --model 指定 Teacher 权重")
    args.v41 = args.terrain == "parkour" or args.v41 or parkour_mode([args.model])
    cfg, names = setup(args)
    args.start = args.start or names[0]
    if args.start not in names:
        p.error("可选地形 " + ", ".join(names))
    print("Teacher", args.model, flush=True)
    vec = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
    try:
        run(args, vec, names)
    except KeyboardInterrupt:
        pass
    finally:
        vec.close()


if __name__ == "__main__":
    main()
