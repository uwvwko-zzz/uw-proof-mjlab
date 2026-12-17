from types import SimpleNamespace

import torch
from mjlab.envs.mdp.actions.actions import (
    JointPositionActionCfg,
    JointVelocityActionCfg,
)
from tensordict import TensorDict

from proof_mjlab.final_actions import TeacherTargets, normalized_targets
from proof_mjlab.models import Teacher
from proof_mjlab.student import Student
from proof_mjlab.train import config


def settings(stage):
    return config(
        SimpleNamespace(
            stage=stage,
            terrain="parkour",
            envs=48,
            difficulty=None,
            seed=27,
            rewards="dog27_v4_1",
        )
    )


def test_direct_no_rays_or_second_controller():
    for stage in ("student", "eval"):
        cfg = settings(stage)
        sensors = {s.name for s in cfg.scene.sensors}
        assert "front_depth" in sensors
        for name in ("residual_scan", "terrain_scan"):
            assert (name in sensors) == (stage == "student")
        if stage == "eval":
            assert set(cfg.observations) == {"actor", "current", "depth"}
        assert type(cfg.actions["wheel_vel"]) is JointVelocityActionCfg
        assert type(cfg.actions["joint_pos"]) is JointPositionActionCfg


def test_filtered_targets_in_normalized_motor_coordinates():
    scale = torch.tensor([[-30.0, 30.0, -30.0, 30.0]])
    raw = torch.full((3, 16), 2.0)
    cmd = torch.tensor([[0.97, 0.0, 0.0]]).expand(3, -1)
    clip = torch.tensor([-40.0, 40.0]).expand(3, 4, 2)
    weight = torch.tensor([[1.0], [0.0], [0.5]])
    label, wheels = normalized_targets(
        raw, weight, cmd, 0.35, scale, clip, torch.zeros(3, 4), 0.02
    )
    torch.testing.assert_close(label[:, 12:] * scale, wheels)
    torch.testing.assert_close(
        wheels[0], scale[0].sign() * 0.3 * (10 + 0.35 * raw[0, 12:].tanh())
    )
    torch.testing.assert_close(wheels[1], scale[0].sign() * 6)
    assert (label[0, :12] * 0.35).abs().max() <= 0.045
    torch.testing.assert_close(label[1, :12], raw[1, :12])
    torch.testing.assert_close(label[2, :12], label[:2, :12].mean(0))


def test_shadow_reset():
    labels = TeacherTargets.__new__(TeacherTargets)
    labels.history = torch.ones(3, 5, 16)
    labels.previous = torch.ones(3, 4)
    labels.keep(torch.tensor([[False], [True], [False]]))
    for values in (labels.history, labels.previous):
        assert values[1].all() and not values[[0, 2]].any()


def test_policy_copy_and_standalone_round_trip():
    obs = TensorDict(
        {
            k: torch.randn(3, n)
            for k, n in zip(("actor", "current", "height"), (265, 53, 187), strict=True)
        },
        batch_size=[3],
    )
    teacher = (
        Teacher(
            obs,
            {"actor": ["actor", "current", "height"]},
            "actor",
            16,
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        )
        .eval()
        .requires_grad_(False)
    )
    student = Student(teacher, final=True)
    args = (
        obs["actor"],
        obs["current"],
        torch.rand(3, 1, 48, 64),
        torch.zeros(3, 32),
        torch.zeros(3, 1, dtype=torch.bool),
    )
    out = student(*args)
    out[0].square().mean().backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is not None for p in student.policy.parameters())
    restored = Student(None, state=student.state_dict())
    torch.testing.assert_close(restored(*args), out)
