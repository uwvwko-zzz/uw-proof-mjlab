"""Dog27 PROOF Student • local MuJoCo keyboard demo."""

import argparse
import json
import os
import re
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
from play import LABELS, free_port  # importing play also installs the tracking camera
from proof_mjlab.final_actions import FORMAT
from proof_mjlab.robot.dog27_constants import get_dog27_robot_cfg
from proof_mjlab.robot.stones_vision import DEPTH_FAR, DEPTH_NEAR
from proof_mjlab.student import Student
from proof_mjlab.train import config

STUDENT_LABELS = dict(LABELS, control_flat="平地控制区")


def latest_student():
    candidates = list((ROOT / "logs").glob("**/student_*.pt"))

    def key(path):
        match = re.search(r"student_(\d+)", path.stem)
        return (
            int(match.group(1)) if match else -1,
            path.stat().st_mtime,
        )

    return max(candidates, key=key, default=None)


def setup(args):
    cfg = config(
        SimpleNamespace(
            terrain="parkour",
            stage="eval",
            envs=1,
            difficulty=None,
            seed=27,
            rewards="dog27_v4_1",
        )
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
    for group in cfg.observations.values():
        group.enable_corruption = False
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains = {c.name: c for c in gen.sub_terrains.values()}
    gen.num_cols = len(gen.sub_terrains)
    return cfg, list(gen.sub_terrains)


def encode_depth(depth):
    # The Student input is normalized to [DEPTH_NEAR/DEPTH_FAR, 1]; invert it
    # so nearby geometry is bright, matching a conventional depth preview.
    d = depth[0, 0].detach().float().cpu().numpy()
    low = DEPTH_NEAR / DEPTH_FAR
    gray = np.clip((1.0 - d) / max(1e-6, 1.0 - low), 0.0, 1.0)
    gray = (gray * 255).astype(np.uint8)
    return encode_rgb_jpeg(np.repeat(gray[..., None], 3, axis=2), quality=85)


def load_student(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError(
            f"需要一个 V4.1 最终动作 Student 权重（格式 {FORMAT}），"
            f"收到 {data.get('format')!r}"
        )
    model = Student(None, state=data["model"]).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model, int(data.get("iteration", 0))


def run(args, vec, names, model, iteration):
    env = vec.unwrapped
    terrain = env.scene.terrain
    mj_model = env.sim.mj_model
    # Only affect rendering. Preserve the trained wheel collision shapes.
    for i in range(mj_model.ngeom):
        geom = mj_model.geom(i)
        if "robot/" in geom.name and "_visual_" in geom.name:
            geom.matid[0] = -1
            if "_foot_" in geom.name:
                geom.rgba[:] = (0.09, 0.12, 0.16, 1)
            elif "base_link" in geom.name:
                geom.rgba[:] = (0.08, 0.65, 0.52, 1)
            else:
                geom.rgba[:] = (0.33, 0.40, 0.49, 1)
    data = mujoco.MjData(mj_model)
    base = next(
        b
        for b in ("robot/base_link", "base_link")
        if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, b) >= 0
    )
    cmd = torch.zeros(3, device=vec.device)
    term = env.command_manager.get_term("twist")
    term._update_command = lambda *a, **kw: term.vel_command_b.copy_(cmd)
    state = torch.zeros((1, 32), device=vec.device)
    opened = torch.zeros((1, 1), dtype=torch.bool, device=vec.device)
    cfg = make_runtime_config(
        gui=True,
        title="PROOF · Dog27 Student",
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
        panel.depth_frame = b""
        orig_do_get = panel.server.RequestHandlerClass.do_GET

        def do_get(handler):
            if handler.path.split("?", 1)[0] == "/api/depth.jpg":
                with panel.lock:
                    frame_bytes = panel.depth_frame
                if not frame_bytes:
                    handler.send_response(204)
                    handler.end_headers()
                    return
                try:
                    handler.send_response(200)
                    handler.send_header("Content-Type", "image/jpeg")
                    handler.send_header(
                        "Cache-Control", "no-store, no-cache, must-revalidate"
                    )
                    handler.send_header("Content-Length", str(len(frame_bytes)))
                    handler.end_headers()
                    handler.wfile.write(frame_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            orig_do_get(handler)

        panel.server.RequestHandlerClass.do_GET = do_get
        rt.camera_pan_offset = np.zeros(3)
        meta = {
            "tiles": [STUDENT_LABELS[n] for n in names],
            "model": f"{args.model.name} · V4.1 Student · iter {iteration}",
            "terrain": "parkour",
        }
        panel.html = (
            Path(__file__)
            .with_name("panel_student.html")
            .read_text()
            .replace(
                "__META__", json.dumps(meta, ensure_ascii=False).replace("<", "\\u003c")
            )
        )
        print(
            f"[GUI] {panel.url}  Student {args.model.name} "
            f"(iter {iteration})  W/S 前后  A/D 横移  Q/E 转向  R 复位  空格刹停",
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
            ui_state = panel.snapshot()
            tile, level = round(ui_state["tile"]), round(ui_state["level"])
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
                state.zero_()
                opened.zero_()
                print("重置", names[tile], level, flush=True)
            if not panel.wants_frames():
                with panel.lock:
                    panel.pressed_keys.clear()
                cmd.zero_()
                time.sleep(0.04)
                continue
            depth = (
                torch.ones_like(obs["depth"])
                if round(ui_state["blind"])
                else obs["depth"]
            )
            panel.depth_frame = encode_depth(depth)
            if not ui_state["paused"]:
                action, state, _, _, opened = model(
                    obs["actor"], obs["current"], depth, state, opened
                )
                obs, _, _, _ = vec.step(action)
            data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
            rt._publish_frame(mj_model, data)
            if rt.browser_render_failed:
                raise RuntimeError("MuJoCo 渲染失败")
            if env.common_step_counter % 5 == 0 or ui_state["paused"]:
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
    p.add_argument("--model", type=Path, default=latest_student())
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--terrain", choices=["parkour"], default="parkour")
    p.add_argument("--start", help="起始地形，如 climb、gap、control_flat；flat 等同 control_flat")
    p.add_argument("--level", type=int, choices=range(10), default=0)
    p.add_argument("--blind", action="store_true", help="用全 1 深度输入测试盲走")
    p.add_argument("--gui-port", type=int, default=8778)
    p.add_argument("--no-open-browser", action="store_true")
    args = p.parse_args()
    if not args.model or not args.model.is_file():
        p.error("请通过 --model 指定 V4.1 Student 权重")
    model, iteration = load_student(args.model, args.device)
    cfg, names = setup(args)
    if args.start == "flat" and "control_flat" in names:
        args.start = "control_flat"
    args.start = args.start or names[0]
    if args.start not in names:
        p.error("可选地形 " + ", ".join(names))
    print("Student", args.model, f"(iter {iteration})", flush=True)
    vec = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
    try:
        run(args, vec, names, model, iteration)
    except KeyboardInterrupt:
        pass
    finally:
        vec.close()


if __name__ == "__main__":
    main()
