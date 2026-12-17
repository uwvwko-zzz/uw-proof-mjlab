from types import SimpleNamespace

import torch

from proof_mjlab.parkour import PROFILE
from proof_mjlab.parkour.control import (
    LegCfg,
    ResidualWheelCfg,
    flat_weight,
    leg_target,
    wheel_target,
)
from proof_mjlab.train import config


def test_residual_config():
    cfg = config(
        SimpleNamespace(
            stage="teacher",
            terrain="parkour",
            difficulty=None,
            envs=100,
            seed=27,
            rewards=PROFILE,
        )
    )
    assert isinstance(cfg.actions["joint_pos"], LegCfg)
    assert isinstance(cfg.actions["wheel_vel"], ResidualWheelCfg)


def test_terrain_blending():
    scan = torch.tensor(
        [[0.48, 0.48], [0.48, 0.44], [0.48, 0.38], [0.48, 5.0], [5.0, 5.0]]
    )
    w = flat_weight(scan, torch.tensor([[0.9, 0.0, 0.0]]).expand(5, 3))
    assert w[0] == 1 and 0 < w[1] < 1 and not w[2:].any()
    delta = torch.full((5, 12), 0.7)
    targets = leg_target(delta, w)
    assert targets[0].abs().max() <= 0.045
    torch.testing.assert_close(targets[2:], delta[2:])


def test_non_forward_passthrough():
    cmd = torch.tensor(
        [[0.0, 0.0, 0.0], [-0.7, 0.0, 0.0], [0.8, 0.2, 0.0], [0.8, 0.0, 0.6]]
    )
    w = flat_weight(torch.full((4, 17), 0.48), cmd)
    assert not w.any()
    raw = torch.randn(4, 4)
    scale = torch.tensor([[-30.0, 30.0, -30.0, 30.0]])
    torch.testing.assert_close(wheel_target(raw, scale, cmd, w), raw * scale)


def test_wheel_direction_and_bound():
    scale = torch.tensor([[-30.0, 30.0, -30.0, 30.0]])
    cmd = torch.tensor([[0.97, 0.0, 0.0]])
    w = torch.ones(1, 1)
    base = wheel_target(torch.zeros_like(scale), scale, cmd, w)
    torch.testing.assert_close(base, scale.sign() * 10)
    assert (wheel_target(scale, scale, cmd, w) - base).abs().max() < 0.351


def test_high_platform():
    from proof_mjlab.parkour.control import RaisedGrid

    offsets, directions = RaisedGrid(size=(2.4, 0.6), resolution=0.2).generate_rays(
        None, "cpu"
    )
    assert offsets[:, 2].min() > 0.73
    assert offsets[:, 0].max() > 1.1
    assert (directions[:, 2] == -1).all()
    scan = torch.tensor([[0.48, -0.22]])
    assert not flat_weight(scan, torch.tensor([[0.9, 0.0, 0.0]])).any()


def test_profile_detection(tmp_path):
    from proof_mjlab.parkour import checkpoint_profile

    path = tmp_path / "model.pt"
    torch.save({"infos": {"proof_profile": PROFILE}}, path)
    assert checkpoint_profile(path) == PROFILE
