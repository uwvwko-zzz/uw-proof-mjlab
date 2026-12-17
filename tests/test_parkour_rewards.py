from types import SimpleNamespace as NS

import torch

from proof_mjlab.parkour import obstacles, rewards


def test_rolling_mirrors_and_airborne():
    cmd = torch.tensor([[0.97, 0.0, 0.0]])
    vel = torch.tensor([[10.0, -10.0, 10.0, -10.0]])
    contact = torch.ones_like(vel, dtype=torch.bool)

    def score():
        return rewards.rolling_score(vel, cmd, contact, 0.097, 0.3884, 8.0).item()

    assert score() == 1
    contact[0, 0] = False
    vel[0, 0] = 100.0
    assert score() == 0.75
    contact[:] = False
    assert score() == 0


def test_pitch_relief_preserves_roll_and_nose_down():
    gravity = torch.tensor([[-0.6, 0.0, -0.8], [0.6, 0.0, -0.8], [0.0, 0.6, -0.8]])
    torch.testing.assert_close(
        rewards.posture(gravity, torch.ones(3)), torch.tensor([0.0, 0.36, 0.36])
    )
    torch.testing.assert_close(
        rewards.posture(gravity, torch.zeros(3)), torch.full((3,), 0.36)
    )


def test_contact_order_landing_and_partial_reset(monkeypatch):
    class Scene(dict):
        pass

    scene = Scene()
    scene.env_origins = torch.zeros(2, 3)
    scene.terrain = NS(
        cfg=NS(
            terrain_generator=NS(
                num_rows=1,
                sub_terrains={
                    "a": NS(name="climb", targets={0: [(0.8, 1.8, 0.0, 3.0, 0.5)]}),
                    "b": NS(name="gap", targets={0: [(1.5, 3.0, 0.0, 0.6, 0.0)]}),
                },
            )
        ),
        terrain_levels=torch.zeros(2, dtype=torch.long),
        terrain_types=torch.arange(2),
    )
    contact = torch.ones(2, 4)
    scene["wheel_ground_contact"] = NS(
        primary_names=["RL_foot", "FL_foot", "RR_foot", "FR_foot"],
        data=NS(found=contact),
    )
    scene["robot"] = NS(
        data=NS(
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 2),
            heading_w=torch.zeros(2),
        )
    )
    env = NS(
        scene=scene,
        device="cpu",
        num_envs=2,
        step_dt=0.02,
        common_step_counter=0,
        episode_length_buf=torch.zeros(2),
    )
    pos = torch.zeros(2, 4, 3)
    pos[0, :, 0] = 1.1
    pos[1, :, 0] = 2.1
    bottom = torch.zeros(2, 4)
    monkeypatch.setattr(
        obstacles, "wheel_geometry", lambda env: (pos, None, None, None, bottom)
    )

    def tick():
        env.common_step_counter += 1
        env.episode_length_buf += 1
        return obstacles.landing(env)

    assert tick().ascent[0] == 0  # Face or ground contact below the top.
    bottom[0, :] = 0.5
    contact[0, [0, 2]] = 0
    s = tick()
    torch.testing.assert_close(s.ascent[0], torch.tensor(50.0))
    assert not s.rear.any()
    assert s.crossing[1] == 0
    contact[:] = 1
    s = tick()
    assert s.crossing[1] == 50
    assert s.ascent[0] == 75
    assert obstacles.landing(env).hold[0, 0] == 1
    for _ in range(4):
        s = tick()
    assert s.ascent[0] == 150 and s.crossing[1] == 0
    assert tick().ascent[0] == 0
    env.episode_length_buf[1] = 0
    s = tick()
    assert s.done[:, 0].tolist() == [True, False]
    assert s.recovery[1] == 0


def test_speed_error_is_symmetric_even_on_obstacles():
    cmd = torch.tensor([[1.0, 0.0, 0.0]] * 2)
    v = torch.tensor([[2.0, 0.0], [0.0, 0.0]])
    lin, _, cost = rewards.velocity_terms(
        cmd,
        v,
        torch.zeros(2),
        torch.zeros(2, dtype=torch.bool),
        torch.ones(2, dtype=torch.bool),
    )
    torch.testing.assert_close(lin, 1.5 * torch.full((2,), -4.0).exp())
    assert cost[0] > cost[1]
