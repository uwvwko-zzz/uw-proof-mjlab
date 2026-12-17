from collections import Counter

import mujoco
import numpy as np
import pytest
from mjlab.terrains.terrain_generator import TerrainGenerator

from proof_mjlab.terrains import COLUMNS, PARAMS, generator


def test_weights():
    assert len(COLUMNS) == 20
    assert len(PARAMS) == 11
    assert Counter(COLUMNS) == {
        name: round(20 * p["proportion"]) for name, p in PARAMS.items()
    }


@pytest.mark.parametrize("fixed", [None, 0.0, 1.0])
def test_surface(fixed):
    cfg = generator(fixed)
    cfg.seed = 19
    scene = TerrainGenerator(cfg)
    spec = mujoco.MjSpec()
    scene.compile(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def height(x, y):
        dist = mujoco.mj_ray(
            model,
            data,
            np.array([x, y, 8.0]),
            np.array([0.0, 0.0, -1.0]),
            None,
            1,
            -1,
            np.zeros(1, dtype=np.int32),
        )
        assert dist > 0
        return 8 - dist

    for row in scene.terrain_origins:
        for name, (x, y, z) in zip(COLUMNS, row, strict=True):
            assert abs(height(x, y) - z) < 0.012, (name, x, y, z, height(x, y))
            if fixed is None:
                continue
            if name == "gap":
                width = 0.15 + 0.65 * fixed
                assert -0.801 <= height(x + 1 + width - 0.001, y) <= -0.399
                assert height(x + 1 + width + 0.001, y) > -0.1
            if name in ("hurdle", "climb"):
                nominal = (
                    (0.2 + 0.25 * fixed) if name == "hurdle" else (0.3 + 0.4 * fixed)
                )
                assert abs(height(x + 0.95, y) - nominal) < 0.061
            if name.startswith("stairs"):
                h = 0.25 + 0.30 * fixed if "high" in name else 0.08 + 0.12 * fixed
                assert abs(z / h - round(z / h)) < 1e-5
                assert (z < 0) == ("inv" in name)
                assert abs(height(x + 3.95, y)) < 1e-6


def test_curriculum_boundaries():
    from types import MethodType
    from types import SimpleNamespace as NS

    import torch
    from mjlab.terrains.terrain_entity import TerrainEntity

    from proof_mjlab.terrains.task import terrain_levels_vel

    class Scene:
        def __getitem__(self, key):
            assert key == "robot"
            return self.robot

    scene = Scene()
    scene.env_origins = torch.zeros(6, 3)
    positions = torch.zeros(6, 3)
    positions[:, 0] = torch.tensor([4.01, 4.0, 1.99, 2.0, 0.0, 4.1])
    scene.robot = NS(data=NS(root_link_pos_w=positions))
    t = scene.terrain = NS(
        cfg=NS(terrain_generator=generator()),
        terrain_levels=torch.tensor([8, 3, 3, 3, 0, 9]),
        terrain_types=torch.arange(6),
        terrain_origins=torch.zeros(10, 20, 3),
        env_origins=scene.env_origins,
        max_terrain_level=10,
    )
    t.update_env_origins = MethodType(TerrainEntity.update_env_origins, t)
    cmd = torch.zeros(6, 3)
    cmd[:, 0] = 0.2
    env = NS(
        scene=scene,
        command_manager=NS(get_command=lambda _: cmd),
        max_episode_length_s=20.0,
        common_step_counter=0,
    )
    terrain_levels_vel(env, torch.arange(6), "twist")
    assert t.terrain_levels.tolist() == [8, 3, 3, 3, 0, 9]
    env.common_step_counter = 1
    terrain_levels_vel(env, torch.arange(6), "twist")
    assert t.terrain_levels[:5].tolist() == [9, 3, 2, 3, 0]
    assert 0 <= t.terrain_levels[5] < 10


def test_mask_by_terrain():
    from types import SimpleNamespace as NS

    import torch

    from proof_mjlab.train import mask

    env = NS(
        num_envs=20,
        device="cpu",
        episode_length_buf=torch.zeros(20),
        scene=NS(terrain=NS(terrain_types=torch.arange(20))),
    )
    active = mask(env, 1.0, parkour=True).flatten()
    assert active.tolist() == [
        float(n in {"gap", "hurdle", "climb", "stairs_inv_high_straight"})
        for n in COLUMNS
    ]
