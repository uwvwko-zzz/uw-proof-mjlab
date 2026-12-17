"""Compare Teacher checkpoints under GUI-style commands in parallel on flat terrain."""

import argparse
import csv

from play import (
    ManagerBasedRlEnv,
    Path,
    RslRlVecEnvWrapper,
    SimpleNamespace,
    actor,
    np,
    parkour_mode,
    setup,
    torch,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("models", type=Path, nargs="+")
parser.add_argument("--out", type=Path, default=Path("logs/tracking"))
parser.add_argument("--v41", action="store_true", help="试用 V4.1 平地残差控制")
args = parser.parse_args()
args.out.mkdir(exist_ok=True, parents=True)
cases = [
    (0, 0, 0),
    (0, 0, 0.6),
    (0, 0, -0.6),
    (0.65, 0, 0),
    (0.65, 0, 0.6),
    (-0.65, 0, 0),
    (0, 0.2, 0),
    (0, 0, 0.3),
    (0.8, 0, 0),
    (0.9, 0, 0),
]
v41 = args.v41 or parkour_mode(args.models)
cfg, names = setup(SimpleNamespace(terrain="rough", v41=v41))
cfg.scene.num_envs = 2 * len(cases)
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
vec = RslRlVecEnvWrapper(env)
t = env.scene.terrain
t.terrain_types.fill_(names.index("flat"))
t.terrain_levels.zero_()
t.env_origins[:] = t.terrain_origins[0, names.index("flat")]
cmd = torch.zeros((vec.num_envs, 3), device=env.device)
target = torch.tensor(cases * 2, device=env.device)
term = env.command_manager.get_term("twist")
term._update_command = lambda *a, **kw: term.vel_command_b.copy_(cmd)
robot = env.scene["robot"]
joints, _ = robot.find_joints(".*_(hip|thigh|calf)_joint")


def trial(path):
    policy = actor(vec, path)
    cmd.zero_()
    obs, _ = vec.reset()
    rows = []
    for i in range(300):
        if i == 50:
            cmd.copy_(target)
        if i == 200:
            cmd.zero_()
        obs["mask"][: len(cases)].fill_(1.0)
        obs["mask"][len(cases) :].zero_()
        obs, _, _, _ = vec.step(policy(obs))
        d = robot.data
        err = (
            (d.joint_pos[:, joints] - d.default_joint_pos[:, joints])
            .square()
            .mean(1)
            .sqrt()
        )
        rows.append(
            torch.cat(
                [
                    d.root_link_lin_vel_b[:, :2],
                    d.root_link_ang_vel_b[:, 2:3],
                    err[:, None],
                    -d.projected_gravity_b[:, 2:3],
                    d.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2],
                    d.root_link_pos_w[:, 2:3] - env.scene.env_origins[:, 2:3],
                    env.sim.data.qvel[:, [13, 9, 21, 17]]
                    .square()
                    .mean(1, keepdim=True),
                    term.vel_command_b,
                ],
                1,
            )
        )
    a = torch.stack(rows).cpu().numpy()
    print(
        "MODEL",
        path,
        "dt",
        env.step_dt,
        "cmd error",
        abs(a[100, :, -3:] - target.cpu().numpy()).max(),
        flush=True,
    )
    prefix = args.out / (path.parent.name + "_" + path.stem + ("_v41" if v41 else ""))
    np.save(str(prefix) + ".npy", a)
    with open(str(prefix) + ".csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "vision",
                "cmd_x",
                "cmd_y",
                "cmd_yaw",
                "vx",
                "vy",
                "yaw_rate",
                "peak_speed",
                "joint_rms_deg",
                "stop_speed",
                "stop_joint_rms_deg",
                "left_flat",
                "min_upright",
                "mean_height_m",
                "min_height_m",
                "stop_wheel_rms_rad_s",
            ]
        )
        for j in range(vec.num_envs):
            row = a[:, j]
            outside = np.flatnonzero(np.abs(row[:, 5:7]).max(1) > 3.5)
            end = int(outside[0]) if outside.size else len(row)
            # Ignore samples after leaving the flat test region.
            moving = row[75 : min(200, end)]
            stopped = row[250:end]

            def mean(x):
                return float(x.mean()) if len(x) else None

            writer.writerow(
                [
                    int(j < len(cases)),
                    *cases[j % len(cases)],
                    *(mean(moving[:, k]) for k in range(3)),
                    np.linalg.norm(row[50 : min(200, end), :2], axis=1).max(initial=0),
                    mean(np.rad2deg(moving[:, 3])),
                    mean(np.linalg.norm(stopped[:, :2], axis=1)),
                    mean(np.rad2deg(stopped[:, 3])),
                    int(bool(outside.size)),
                    row[:end, 4].min(initial=1.0),
                    mean(moving[:, 7]),
                    float(moving[:, 7].min()) if len(moving) else None,
                    float(np.sqrt(stopped[:, 8].mean())) if len(stopped) else None,
                ]
            )
    print("Saved", str(prefix) + ".csv", flush=True)


try:
    with torch.inference_mode():
        for path in args.models:
            trial(path)
finally:
    vec.close()
