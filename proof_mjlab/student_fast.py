"""Lean V4.1 distillation environment. Teacher and evaluation configs stay intact."""

import torch


def gap_fall(env):
    # Same condition as parkour.gap_fall, without updating the landing
    # state machine used exclusively by PPO rewards. Only levels change on reset.
    terrain = env.scene.terrain
    if not hasattr(terrain, "_student_gap_columns"):
        columns = terrain.cfg.terrain_generator.sub_terrains.values()
        terrain._student_gap_columns = torch.tensor(
            [tile.name == "gap" for tile in columns], device=env.device
        )
    height = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return terrain._student_gap_columns[terrain.terrain_types] & (height < 0.18)


def terrain_levels(env, env_ids, command_name, **kwargs):
    """Parkour curriculum without per-column GPU-to-host reductions on each reset."""
    from .parkour.commands import flat

    terrain = env.scene.terrain
    ids = env_ids[~flat(env)[env_ids]]
    delta = (
        env.scene["robot"].data.root_link_pos_w[ids, :2]
        - env.scene.env_origins[ids, :2]
    )
    distance = delta.norm(dim=1)
    speed = env.command_manager.get_command(command_name)[ids, :2].norm(dim=1)
    up = distance > terrain.cfg.terrain_generator.size[0] / 2
    down = (distance < speed * env.max_episode_length_s * 0.5) & ~up
    if env.common_step_counter == 0:
        up.zero_()
        down.zero_()
    terrain.update_env_origins(ids, up, down)


def curriculum_log(env):
    """Return a compact occasional summary without touching training metrics."""
    terrain = env.scene.terrain
    names = [tile.name for tile in terrain.cfg.terrain_generator.sub_terrains.values()]
    types = terrain.terrain_types
    levels = terrain.terrain_levels.float()
    masks = {
        name: torch.tensor([n == name for n in names], device=env.device)[types]
        for name in dict.fromkeys(names)
    }
    keep = ~masks.pop("control_flat", torch.zeros_like(types, dtype=torch.bool))
    mean = float(levels[keep].mean()) if keep.any() else 0.0
    max_level = float(levels[keep].max()) if keep.any() else 0.0
    parts = [
        f"{name}={float(levels[mask].mean()):.2f}"
        for name, mask in masks.items()
        if mask.any()
    ]
    return f"curriculum mean={mean:.2f} max={max_level:.1f} | " + " ".join(parts)


def configure(cfg):
    if "terrain_levels" in cfg.curriculum:
        cfg.curriculum["terrain_levels"].func = terrain_levels
    cfg.terminations["gap_fall"].func = gap_fall
    cfg.rewards.clear()
    cfg.metrics.clear()
    del cfg.observations["critic"]
    cfg.scene.sensors = tuple(
        sensor
        for sensor in cfg.scene.sensors
        if sensor.name not in {"wheel_ground_contact", "leg_ground", "knee_ground"}
    )


def load_teacher(env, path):
    from .locomotion.rl_cfg import dog27_blind_ppo_runner_cfg
    from .models import Teacher

    params = dog27_blind_ppo_runner_cfg().actor
    net = Teacher(
        env.get_observations(),
        {"actor": ["actor", "current", "height"]},
        "actor",
        env.num_actions,
        hidden_dims=params.hidden_dims,
        activation=params.activation,
        obs_normalization=True,
        distribution_cfg=params.distribution_cfg,
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state["actor_state_dict"])
    if "env_state" in (state.get("infos") or {}):
        env.unwrapped.common_step_counter = state["infos"]["env_state"][
            "common_step_counter"
        ]
    return net.to(env.device).eval().requires_grad_(False)
