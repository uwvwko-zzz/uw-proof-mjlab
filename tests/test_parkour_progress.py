import torch

from proof_mjlab.parkour.obstacles import Progress


def batch():
    return Progress(torch.tensor([True, False]), torch.tensor([False, True]), 0.02)


def tick(p, x, reset=(False, False), speed=1.0, height=0.0):
    p.update(
        torch.tensor([[x, 0.0]] * 2),
        torch.zeros(2),
        torch.tensor([[speed, 0.0]] * 2),
        torch.tensor(reset),
        torch.full((2,), height),
        torch.ones(2, dtype=torch.bool),
    )


def test_frontier_no_replay_and_window_reset():
    p = batch()
    tick(p, 0.0, (True, True))
    for i in range(1, 21):
        tick(p, 0.02 * i)
    assert (p.progress > 0.99).all()
    for i in range(80):
        tick(p, 0.2 if i % 2 == 0 else 0.4)
        assert not p.progress.any()
    assert (p.stall == 1).all()
    tick(p, 50.0, (True, False))
    assert p.stall.tolist() == [0.0, 0.0]
    assert p.progress[0] == 0
    assert p.progress[1] <= 1.3
    tick(p, 50.0, speed=0.0)
    assert not p.stall.any()
    assert not p.progress.any()


def test_turn_reverse_and_stair_height():
    p = batch()
    tick(p, 0.0, (True, True))
    tick(p, 0.01, height=0.15)
    torch.testing.assert_close(p.rise, torch.tensor([0.0, 7.5]))
    tick(p, 0.02, height=0.15)
    assert not p.rise.any()
    tick(p, 0.01, height=0.3)
    assert not p.rise.any()
    assert not p.reverse.any()
    for i in range(14):
        tick(p, -i * 0.02)
    assert p.reverse.all()
    tick(p, -0.3, speed=-1.0)
    tick(p, -0.32, speed=-1.0)
    assert p.progress[1] > 0.99 and not p.reverse[1]
    tick(p, 0.0, (False, True))
    assert not p.height.any()


def test_high_step_targets_match_geometry():
    import mujoco
    import numpy as np
    from mjlab.terrains.terrain_generator import TerrainGenerator

    from proof_mjlab.terrains import COLUMNS, generator

    cfg = generator()
    cfg.seed = 27
    scene = TerrainGenerator(cfg)
    spec = mujoco.MjSpec()
    scene.compile(spec)
    m = spec.compile()
    data = mujoco.MjData(m)
    mujoco.mj_forward(m, data)
    col = COLUMNS.index("stairs_inv_high_straight")
    course = list(cfg.sub_terrains.values())[col]
    for row, (x, y, z) in enumerate(scene.terrain_origins[:, col]):
        for start, end, _, _, top in course.targets[row]:
            assert top > z and start < end
            p = np.array([x + (start + end) / 2, y, 8.0])
            dist = mujoco.mj_ray(
                m,
                data,
                p,
                np.array([0.0, 0.0, -1.0]),
                None,
                1,
                -1,
                np.zeros(1, dtype=np.int32),
            )
            assert abs(8 - dist - top) < 1.0e-5
            z = top


def test_high_step_lift_paid_once_then_rearmed_on_reset(monkeypatch):
    from types import SimpleNamespace as NS

    from proof_mjlab.parkour import obstacles as rew

    class Scene(dict):
        pass

    scene = Scene()
    scene.env_origins = torch.tensor([[0.0, 0.0, -0.6]])
    tile = NS(
        name="stairs_inv_high_straight", targets={0: [(0.9, 2.0, 0.0, 2.0, -0.3)]}
    )
    scene.terrain = NS(
        cfg=NS(terrain_generator=NS(num_rows=1, sub_terrains={"s": tile})),
        terrain_levels=torch.tensor([0]),
        terrain_types=torch.tensor([0]),
    )
    scene["robot"] = NS(
        data=NS(
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
            heading_w=torch.zeros(1),
        )
    )
    scene["wheel_ground_contact"] = NS(
        primary_names=["FR_foot", "FL_foot", "RR_foot", "RL_foot"],
        data=NS(found=torch.tensor([[0, 0, 1, 1]])),
    )
    env = NS(
        scene=scene,
        device="cpu",
        num_envs=1,
        step_dt=0.02,
        common_step_counter=1,
        episode_length_buf=torch.ones(1),
    )
    pos = torch.zeros(1, 4, 3)
    pos[:, :2, 0] = 0.75
    bottom = torch.tensor([[0.16, 0.16, 0.0, 0.0]])
    monkeypatch.setattr(
        rew, "wheel_geometry", lambda env: (pos, None, None, None, bottom)
    )

    def step():
        state = rew.landing(env)
        env.common_step_counter += 1
        env.episode_length_buf += 1
        return state

    assert step().lift.item() == 50
    assert step().lift.item() == 0
    env.episode_length_buf.fill_(1)
    assert step().lift.item() == 50
    pos[:, :2, 0] = 1.1
    bottom[:, :2] = 0.3
    scene["wheel_ground_contact"].data.found.fill_(1)
    assert step().ascent.item() == 50
    pos[:, 2:, 0] = 1.0
    bottom[:, 2:] = 0.3
    assert step().ascent.item() == 75
    for _ in range(3):
        assert step().ascent.item() == 0
    assert step().ascent.item() == 150
    assert step().ascent.item() == 0
