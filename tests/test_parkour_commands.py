from types import SimpleNamespace as NS

import numpy as np
import torch
from mjlab.terrains.terrain_entity import _proportional_counts

from proof_mjlab.parkour.rewards import default_cost, progress_score, velocity_terms
from proof_mjlab.train import config


def make_cfg(profile):
    return config(
        NS(
            stage="teacher",
            terrain="parkour",
            difficulty=None,
            envs=4096,
            seed=27,
            rewards=profile,
        )
    )


def test_four_command_groups_and_partial_resample():
    class Scene(dict):
        pass

    cfg = make_cfg(None)
    gen = cfg.scene.terrain.terrain_generator
    counts = _proportional_counts(
        4096, np.array([c.proportion for c in gen.sub_terrains.values()])
    )
    assert gen.num_cols == 21 and counts[-1] == 1638 and counts[:-1].sum() == 2458
    scene = Scene(robot=NS(data=NS(heading_w=torch.zeros(4096))))
    scene.terrain = NS(
        cfg=cfg.scene.terrain,
        terrain_types=torch.from_numpy(np.repeat(np.arange(21), counts)),
    )
    env = NS(scene=scene, num_envs=4096, device="cpu", step_dt=0.02)
    cmd = cfg.commands["twist"].build(env)
    cmd.reset(torch.arange(4096))
    cmd._update_command()
    before = cmd.command.clone()
    flat = scene.terrain.terrain_types == 20
    stop = flat & (before.abs().sum(1) == 0)
    spin = flat & (before[:, :2].abs().sum(1) == 0) & ~stop
    assert 409 <= stop.sum() <= 410 and 409 <= spin.sum() <= 410
    assert not cmd.is_heading_env[flat].any()
    assert (before[spin, 2].abs() >= 0.25).all()
    assert (before[spin, 2] > 0.3).any() and (before[spin, 2] < -0.3).any()
    assert (before[scene.terrain.terrain_types == 19, 2].abs() <= 0.3).all()
    cmd._resample(stop.nonzero().flatten())
    cmd._update_command()
    assert (cmd.command[stop, 2].abs() >= 0.25).all()
    torch.testing.assert_close(cmd.command[~stop], before[~stop])
    assert "overspeed" in cfg.rewards
    assert list(cfg.rewards) == list(make_cfg("dog27_v4_1").rewards)


def test_progress_and_speed_rewards_peak_at_command():
    for cross in (False, True):
        cmd = torch.tensor([[0.65, 0.0, 0.6]] * 4)
        v = torch.tensor([[0.65, 0.0], [0.85, 0.0], [1.5, 0.0], [3.53, 0.0]])
        mask = torch.full((4,), cross)
        lin, yaw, cost = velocity_terms(
            cmd, v, torch.tensor([0.6, 0.2, 0.0, -0.6]), ~mask & False, mask
        )
        bonus = progress_score(v.norm(dim=1), cmd[:, :2], v, mask)
        assert (lin.diff() < 0).all() and (yaw.diff() < 0).all()
        assert (bonus.diff() < 0).all() and cost[-1] > lin[-1] + yaw[-1] + bonus[-1]
        assert cost[0] == 0 and (cost.diff() >= 0).all()


def test_stop_and_spin():
    cmd = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.6], [0.0, 0.0, 0.6]])
    v = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.3, 0.0]])
    spin = torch.tensor([0.0, 0.6, 0.0])
    lin, yaw, cost = velocity_terms(
        cmd, v, spin, cmd[:, 2] == 0, torch.zeros(3, dtype=torch.bool)
    )
    assert yaw[1] > yaw[2] and lin[1] > lin[2] and cost[2] > 0
    data = NS(joint_pos=torch.full((3, 12), 0.24), default_joint_pos=torch.zeros(3, 12))
    env = NS(
        scene={"robot": NS(data=data)}, command_manager=NS(get_command=lambda _: cmd)
    )
    cfg = NS(name="robot", joint_ids=slice(None))
    penalty = default_cost(env, cfg, "twist", 0.1)
    assert penalty[0] > 0 and not penalty[1:].any()
    data.joint_pos.zero_()
    assert not default_cost(env, cfg, "twist", 0.1).any()


def test_stall_does_not_suppress_hold_or_pivot():
    from proof_mjlab.parkour.rewards import tracking_credit

    stall = torch.tensor([1.0, 1.0, 1.0, 0.0])
    practice = torch.tensor([False, False, True, False])
    speed = torch.tensor([0.9, 0.0, 0.8, 0.9])
    torch.testing.assert_close(
        tracking_credit(stall, practice, speed), torch.tensor([0.3, 1.0, 1.0, 1.0])
    )
