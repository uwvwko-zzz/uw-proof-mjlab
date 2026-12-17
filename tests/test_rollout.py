from types import SimpleNamespace as NS

import torch

from proof_mjlab.locomotion.mdp.stair_lane import update_wall_progress


def test_wall_crossing_order_and_validity():
    class Scene(dict):
        pass

    scene = Scene()
    scene.env_origins = torch.zeros(3, 3)
    scene.terrain = NS(
        cfg=NS(
            terrain_generator=NS(
                sub_terrains={"high_wall": NS(fixed_height=0.2), "flat": NS()},
                num_rows=10,
            )
        ),
        terrain_types=torch.tensor([0, 0, 1]),
        terrain_levels=torch.zeros(3),
    )
    pos = torch.zeros(3, 4, 3)
    scene["robot"] = NS(
        data=NS(
            body_link_pos_w=pos,
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 3),
        ),
        find_bodies=lambda *a, **kw: (list(range(4)), None),
    )
    scene["wheel_ground_contact"] = NS(data=NS(found=torch.ones(3, 4)))
    env = NS(scene=scene, num_envs=3, device="cpu", step_dt=0.02, common_step_counter=0)

    def step(x, z):
        env.common_step_counter += 1
        pos[:, :, 0] = x
        pos[:, :, 2] = z
        pos[1, 0, 2] = 0.097
        state = update_wall_progress(env)
        assert update_wall_progress(env) is state
        return state["pulse"].tolist()

    for edge in [1.2, 3.0, 4.8]:
        step(edge - 0.1, 0.35)
        step(edge + 0.1, 0.35)
        for _ in range(5):
            assert step(edge + 0.25, 0.097) == [0.0, 0.0, 0.0]
        assert step(edge + 0.25, 0.097) == [1.0, 0.0, 0.0]
        assert step(edge + 0.25, 0.097) == [0.0, 0.0, 0.0]
    assert env._wall_progress["done"].tolist() == [[True] * 3, [False] * 3, [False] * 3]
