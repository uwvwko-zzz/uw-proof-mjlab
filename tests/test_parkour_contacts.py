from types import SimpleNamespace as NS

import torch

from proof_mjlab.parkour.contacts import TERMS, contact_costs, idle_costs
from proof_mjlab.train import config
from script.idle_hold import IdleHold


def test_idle_excludes_turn_and_episode_boundary():
    cmd = torch.zeros(4, 3)
    cmd[1, 2] = 0.6
    cmd[2, 0] = 0.65
    a = torch.ones(4, 16)
    costs = idle_costs(
        cmd, a[:, :12], a[:, 12:], a, -a, a, torch.tensor([10, 10, 10, 1])
    )
    for c in costs:
        assert c[0] > 0 and not c[1:3].any() and torch.isfinite(c).all()
    assert costs[2][-1] == 0
    assert (
        idle_costs(cmd, a[:, :12], a[:, 12:], a, a, a, torch.full((4,), 5))[2].sum()
        == 0
    )


def test_knee_drag_and_descent_substeps():
    force = torch.zeros(3, 2, 4, 3)
    force[0:2, :, 1, 2] = 360.0
    velocity = torch.ones(3, 2, 3)
    velocity[1] = 0.0
    clearance = torch.zeros(3, 2)
    clearance[-1] = 0.1
    leg, knee, drag, impact, low = contact_costs(
        force, force, velocity, force, torch.tensor([True, False, True]), clearance
    )
    assert knee.tolist() == [0.5, 0.5, 0.0] and leg.tolist() == [0.25, 0.25, 0.0]
    assert drag[0] > 0 and not drag[1:].any()
    assert impact[0] > 0 and not impact[1:].any()
    assert low.tolist() == [1.0, 0.0, 0.0]


def test_hold_release_and_uneven_ground():
    h = IdleHold(NS(num_envs=2, device="cpu", step_dt=0.02))
    cmd = torch.zeros(2, 3)
    z = torch.zeros(2, 4)
    z[1, 0] = 0.2
    a = torch.ones(2, 16)

    def step(i):
        return h.apply(
            a,
            cmd,
            torch.tensor([[True, False, True, False], [True] * 4]).roll(i, 1),
            z,
            torch.zeros(2),
            torch.ones(2),
            torch.zeros(2, dtype=torch.bool),
        )

    for i in range(25):
        result = step(i)
    assert not result[0].any() and result[1].eq(1).all()
    cmd[0, 2] = 0.6
    assert step(0).eq(1).all()
    cmd.zero_()
    assert step(0).eq(1).all()


def test_contact_protection_is_default():
    def cfg(profile):
        return config(
            NS(
                stage="teacher",
                terrain="parkour",
                envs=4096,
                rewards=profile,
                difficulty=None,
                seed=27,
            )
        )

    new = cfg(None)
    assert all(new.rewards[key].weight == weight for key, weight in TERMS)
    assert {
        c.name
        for c in new.scene.terrain.terrain_generator.sub_terrains.values()
        if c.solid_walls
    } == {"climb", "hurdle"}
    sensors = {c.name: c for c in new.scene.sensors}
    for name in ["wheel_ground_contact", "leg_ground", "knee_ground"]:
        assert sensors[name].history_length == new.decimation
