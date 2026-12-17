from types import SimpleNamespace as NS

import torch

from proof_mjlab.parkour.commands import curriculum
from proof_mjlab.student_fast import gap_fall, terrain_levels
from proof_mjlab.train import config


def test_lean_config():
    args = NS(
        stage="student",
        terrain="parkour",
        rewards="dog27_v4_1",
        envs=4096,
        difficulty=None,
        seed=27,
    )
    original = config(args)
    args.student_fast = True
    lean = config(args)
    assert len(original.rewards) == 39 and not lean.rewards
    assert set(lean.observations) == set(original.observations) - {"critic"}
    assert set(lean.terminations) == set(original.terminations)
    assert set(lean.curriculum) == set(original.curriculum)
    assert lean.actions == original.actions
    assert lean.sim == original.sim
    sensors = {s.name: s for s in lean.scene.sensors}
    assert {
        "nonwheel_ground_touch",
        "terrain_scan",
        "residual_scan",
        "front_depth",
    } <= sensors.keys()
    assert (sensors["front_depth"].width, sensors["front_depth"].height) == (64, 48)
    assert not {"wheel_ground_contact", "knee_ground", "leg_ground"} & sensors.keys()
    assert lean.decimation == original.decimation


def test_curriculum_and_gap_match():
    class Scene(dict):
        pass

    gen = NS(
        size=(8.0, 8.0),
        sub_terrains={s: NS(name=s) for s in ("gap", "control_flat", "slope")},
    )
    calls = []
    terrain = NS(
        cfg=NS(terrain_generator=gen),
        terrain_types=torch.tensor([0, 0, 1, 2, 2]),
        terrain_levels=torch.zeros(5),
        terrain_origins=torch.zeros(10, 3, 3),
        env_origins=torch.zeros(5, 3),
        update_env_origins=lambda *a: calls.append(a),
    )
    pos = torch.tensor(
        [
            [1.0, 0.0, 0.17],
            [5.0, 0.0, 0.25],
            [6.0, 0.0, 0.1],
            [4.0, 0.0, 0.1],
            [2.0, 0.0, 0.1],
        ]
    )
    scene = Scene(robot=NS(data=NS(root_link_pos_w=pos)))
    scene.terrain = terrain
    scene.env_origins = terrain.env_origins
    env = NS(
        scene=scene,
        device="cpu",
        common_step_counter=0,
        max_episode_length_s=10.0,
        command_manager=NS(get_command=lambda name: torch.ones(5, 3)),
    )
    assert gap_fall(env).tolist() == [True, False, False, False, False]
    for step in [0, 1]:
        env.common_step_counter = step
        for ids in [torch.arange(5), torch.tensor([4, 0, 2]), torch.tensor([2])]:
            curriculum(env, ids, "twist")
            terrain_levels(env, ids, "twist")
            torch.testing.assert_close(calls[-1], calls[-2])
