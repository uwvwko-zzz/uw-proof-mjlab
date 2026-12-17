"""Re-evaluate Dog27 reward rates on controlled trials without episode termination."""

import sys

from play import (
    ManagerBasedRlEnv,
    Path,
    RslRlVecEnvWrapper,
    SimpleNamespace,
    actor,
    mujoco,
    np,
    setup,
    torch,
)

from proof_mjlab.locomotion.mdp.wheel_geometry import wheel_geometry
from proof_mjlab.parkour.contacts import contacts
from proof_mjlab.terrains import Course
from proof_mjlab.train import config

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
tiles = [
    "climb",
    "stairs_inv_high_straight",
    "stairs_30_inv",
    "stairs_30_inv_straight",
    "gap",
]
cases = [(n, l, v) for l in (0, 4) for n in tiles for v in (0.7, 0.9, 1.1)]
cases += [
    (n, 9, v) for n in ("stairs_30", "stairs_30_straight") for v in (0.65, 0.9, 1.1)
]
cases += [("climb", level, v) for level in (6, 7, 8, 9) for v in (0.65, 0.9, 1.1)]
cases += [("stairs_30", 0, 0.0)]
cfg, names = setup(SimpleNamespace(terrain="parkour"))
contacts(cfg)
gen = cfg.scene.terrain.terrain_generator
gen.sub_terrains["control_flat"] = Course(name="control_flat", proportion=0.4)
gen.num_cols += 1
names.append("control_flat")
cases.extend(("control_flat", 0, v) for v in (0.0, 0.65, 0.8, 0.9))
cfg.rewards = config(
    SimpleNamespace(
        stage="teacher",
        terrain="parkour",
        difficulty=None,
        envs=len(cases),
        seed=27,
    )
).rewards

cfg.scene.num_envs = len(cases)
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
vec = RslRlVecEnvWrapper(env)
t = env.scene.terrain
dev = env.device
mujoco.mj_saveModel(env.sim.mj_model, str(out / "scene.mjb"), None)
cmd = torch.tensor([[0.0, 0.0, 0.0] for c in cases], device=dev)
term = env.command_manager.get_term("twist")
term._update_command = lambda *a, **kw: term.vel_command_b.copy_(cmd)
sensor = env.scene["wheel_ground_contact"]
ids = [
    next(
        i
        for i, n in enumerate(sensor.primary_names)
        if n.split("/")[-1] == leg + "_foot"
    )
    for leg in ("FR", "FL", "RR", "RL")
]


def trial(path):
    policy = actor(vec, path)
    t.terrain_types[:] = torch.tensor([names.index(n) for n, l, v in cases], device=dev)
    t.terrain_levels[:] = torch.tensor([l for n, l, v in cases], device=dev)
    t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
    cmd.zero_()
    obs, _ = vec.reset()
    rows = []
    rewards = []
    if hasattr(env, "_dog27_progress"):
        del env._dog27_progress
    if hasattr(env, "_dog27_landings"):
        del env._dog27_landings
    print("rates", env.reward_manager.active_terms, env.reward_manager._scale_by_dt)
    for i in range(round(7 / env.step_dt)):
        if i == round(0.5 / env.step_dt):
            cmd[:, 0] = torch.tensor([v for n, l, v in cases], device=dev)
        obs["mask"].fill_(1.0)
        obs, _, _, _ = vec.step(policy(obs))
        rewards.append(env.reward_manager._step_reward.clone())
        contacts = sensor.data.found.reshape(len(cases), 4, -1).gt(0).any(-1)[:, ids]
        bottom = wheel_geometry(env)[-1]
        rows.append(
            torch.cat(
                [
                    env.sim.data.qpos[:],
                    env.scene["robot"].data.root_link_lin_vel_b,
                    contacts,
                    bottom,
                    env.sim.data.qvel[:, [13, 9, 21, 17]],
                ],
                1,
            )
        )
    x = torch.stack(rows).cpu().numpy()
    q = env.sim.mj_model.nq
    np.savez_compressed(
        out / (path.stem + ".npz"),
        q=x[:, :, :q],
        vel=x[:, :, q : q + 3],
        contact=x[:, :, q + 3 : q + 7],
        bottom=x[:, :, q + 7 : q + 11],
        omega=x[:, :, -4:],
        rates=torch.stack(rewards).cpu().numpy(),
        terms=env.reward_manager.active_terms,
        cases=cases,
        dt=env.step_dt,
    )
    print(
        path,
        env.step_dt,
        "max forward",
        np.round((x[:, :, 0] - x[0, :, 0]).max(0), 2),
        flush=True,
    )


try:
    with torch.inference_mode():
        for path in sys.argv[2:]:
            trial(Path(path))
finally:
    vec.close()
