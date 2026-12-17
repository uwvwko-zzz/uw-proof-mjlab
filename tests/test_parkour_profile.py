from types import SimpleNamespace

import pytest
import torch
from mjlab.rl import MjlabOnPolicyRunner

from proof_mjlab.parkour import PROFILE, ParkourRunner, checkpoint_profile
from proof_mjlab.parkour.control import ResidualWheelCfg, split_scan, wheel_step
from proof_mjlab.parkour.rewards import CONTROL_TERMS, flat_costs, wheel_costs
from proof_mjlab.train import config


def test_profile():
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
    assert isinstance(cfg.actions["wheel_vel"], ResidualWheelCfg)
    assert all(cfg.rewards[k].weight == w for k, w in CONTROL_TERMS)
    assert next(
        s for s in cfg.scene.sensors if s.name == "terrain_scan"
    ).include_geom_groups == (0,)
    assert (
        cfg.observations["height"].terms["scan"].func
        is cfg.observations["critic"].terms["height_scan"].func
    )


def test_scan():
    x = torch.tensor([[0.3, 0.4, 0.5], [0.6, 0.7, 0.8]])
    out = split_scan(x)
    torch.testing.assert_close(out[:, 0], x.mean(1))
    torch.testing.assert_close(out[0, 1:], out[1, 1:])
    torch.testing.assert_close(out[:, 1:] - 0.48 + out[:, :1], x[:, 1:])


def test_wheel():
    x = torch.tensor([100.0, -100.0, 1.0])
    torch.testing.assert_close(
        wheel_step(x * 0, x, 0.02), torch.tensor([6.0, -6.0, 0.3])
    )
    raw = torch.ones(3, 4)
    cmd = torch.zeros(3, 3)
    cmd[1, 2] = 1
    change, reverse, acc, idle = wheel_costs(
        raw, -raw, raw, torch.tensor([1, 2, 3]), cmd
    )
    assert change.tolist() == [0, 4, 4]
    assert reverse.tolist() == [0, 1, 1]
    assert acc.tolist() == [0, 0, 6]
    assert idle.tolist() == [1, 0, 1]


def test_flat():
    delta = torch.ones(3, 12) * 0.1
    delta[0] = torch.tensor([0.1, -0.1] * 6)
    cmd = torch.zeros(3, 3)
    cmd[2, 2] = 1
    height, _, motion, sym = flat_costs(
        torch.tensor([0.48, 0.34, 0.48]), delta, delta * 0, cmd
    )
    assert height[0] == 0 and height[1] > 0 and not motion.any()
    assert sym[0] == sym[2] == 0 and sym[1] > 0


def test_tag(tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    torch.save({}, path)
    assert checkpoint_profile(path) is None
    monkeypatch.setattr(
        MjlabOnPolicyRunner,
        "save",
        lambda self, path, infos: torch.save({"infos": infos}, path),
    )
    object.__new__(ParkourRunner).save(path, {"other": 1})
    assert checkpoint_profile(path) == PROFILE
    assert torch.load(path, weights_only=True)["infos"]["other"] == 1


def test_removed_profiles_are_rejected():
    with pytest.raises(ValueError, match="only supports"):
        config(
            SimpleNamespace(
                stage="teacher",
                terrain="parkour",
                envs=48,
                difficulty=None,
                rewards="obsolete",
            )
        )
