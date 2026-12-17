"""Log GUI-equivalent Dog27 rollouts at each physics step."""

import sys

import warp as wp
from play import (
    ManagerBasedRlEnv,
    Path,
    RslRlVecEnvWrapper,
    SimpleNamespace,
    actor,
    mujoco,
    np,
    parkour_mode,
    setup,
    torch,
)

mode = sys.argv[1]
path = Path(sys.argv[2])
variant = sys.argv[3] if len(sys.argv) > 3 else "default"
out = path.parent / ("diagnostic_" + mode + "_" + variant)
if variant not in ("default", "box", "matched", "hold"):
    raise ValueError(variant)
cfg, names = setup(SimpleNamespace(terrain=mode, v41=parkour_mode([path])))
if mode == "parkour":
    cases = (
        [("climb", k, v) for k in range(4, 10) for v in (0.65, 0.9, 1.1)]
        + [
            (n, 9, v)
            for n in ("stairs_30", "stairs_30_straight")
            for v in (0.65, 0.9, 1.1)
        ]
        + [("stairs_30", 0, 0.0)]
    )
else:
    cases = [("flat", 0, 0.0)] * 6
if variant == "box":
    for k in ("stairs_30", "stairs_30_straight"):
        cfg.scene.terrain.terrain_generator.sub_terrains[k].fixed = 1.0
cfg.scene.num_envs = len(cases)
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
vec = RslRlVecEnvWrapper(env)
t = env.scene.terrain
dev = env.device
m = env.sim.mj_model
mujoco.mj_saveModel(m, str(out) + ".mjb", None)
cmd = torch.zeros(len(cases), 3, device=dev)
term = env.command_manager.get_term("twist")
term._update_command = lambda *a, **kw: term.vel_command_b.copy_(cmd)
t.terrain_types[:] = torch.tensor([names.index(n) for n, l, v in cases], device=dev)
t.terrain_levels[:] = torch.tensor([l for n, l, v in cases], device=dev)
t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
if mode == "parkour":
    print("climb", cfg.scene.terrain.terrain_generator.sub_terrains["climb"].targets)
d = env.sim.wp_data
raw = [
    wp.to_torch(z)
    for z in (
        d.qpos,
        d.qvel,
        d.ctrl,
        d.overflow,
        d.nacon,
        d.contact.geom,
        d.contact.dist,
        d.contact.worldid,
    )
]
old = env.sim.step
frames = []


def step():
    old()
    frames.append([z[:512].clone() for z in raw])


env.sim.step = step
try:
    with torch.inference_mode():
        net = actor(vec, path)
        obs, _ = vec.reset()
        acts = []
        if variant == "hold":
            from idle_hold import IdleHold

            hold = IdleHold(env)
        for i in range(300):
            if i == 50:
                cmd[:, 0] = torch.tensor([v for n, l, v in cases], device=dev)
            obs["mask"].fill_(1.0)
            if mode == "rough":
                obs["mask"][1] = 0
                cmd[5, 0] = 0.65 if 50 <= i < 120 else 0.0
            a = net(obs)
            if variant == "hold":
                a = hold(env, cmd, a)
            elif mode == "rough" and i >= 100:
                a[2] = 0.0
                a[3] = acts[-1][3] * 0.75 + a[3] * 0.25
                a[4, 12:] = 0.0
            acts.append(a.clone())
            obs, _, _, _ = vec.step(a)
        data = {
            k: torch.stack(z).cpu().numpy()
            for k, z in zip(
                ["q", "v", "ctrl", "overflow", "nc", "geom", "dist", "world"],
                zip(*frames),
            )
        }
        np.savez_compressed(
            str(out) + ".npz",
            **data,
            actions=torch.stack(acts).cpu().numpy(),
            cases=cases,
            dt=env.physics_dt,
            origin=t.env_origins.cpu().numpy(),
        )
        print(
            "peaks",
            abs(data["v"][:, :, 2]).max(0),
            "overflow",
            data["overflow"].max(),
            "maxcontacts",
            data["nc"].max(),
        )
finally:
    vec.close()
