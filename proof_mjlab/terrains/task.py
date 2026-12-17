"""Parkour task wiring, including terrain-specific headings and sensor masking."""

import math
from dataclasses import dataclass

import torch
from mjlab.envs.mdp import reset_root_state_uniform
from mjlab.tasks.velocity.mdp.curriculums import terrain_levels_vel
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

from . import COLUMNS, FORWARD, generator


def selected(env, names):
    terrain = env.scene.terrain
    attr = "_proof_forward" if names == FORWARD else "_proof_parkour"
    if not hasattr(terrain, attr):
        gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
        columns = [c.name for c in gen.sub_terrains.values()] if gen else COLUMNS
        lookup = torch.tensor([n in names for n in columns], device=env.device)
        setattr(terrain, attr, lookup[terrain.terrain_types])
    return getattr(terrain, attr)


class Command(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = env_ids[selected(self._env, FORWARD)[env_ids]]
        self.vel_command_b[ids, 0] = torch.empty_like(ids, dtype=torch.float).uniform_(
            0.7, 1.1
        )
        self.vel_command_b[ids, 1] = 0.0
        self.heading_target[ids] = torch.empty_like(ids, dtype=torch.float).uniform_(
            -0.4, 0.4
        )

    def _update_command(self, env_ids=None):
        super()._update_command(env_ids)
        yaw = self.vel_command_b[:, 2]
        yaw.copy_(torch.where(selected(self._env, FORWARD), yaw.clamp(-0.3, 0.3), yaw))


@dataclass(kw_only=True)
class CommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return Command(self, env)


def configure(cfg, fixed=None):
    cfg.scene.terrain.terrain_generator = generator(fixed)
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum.pop("command_vel", None)
    cfg.curriculum["terrain_levels"].func = terrain_levels_vel
    if fixed is not None:
        cfg.curriculum.clear()
    cfg.events["reset_base"].func = reset_root_state_uniform
    cfg.events["reset_base"].params = {
        "pose_range": {"x": (-0.1, 0.1), "y": (-0.05, 0.05), "yaw": (-0.15, 0.15)},
        "velocity_range": {},
    }
    cfg.metrics.pop("course_performance")
    for key in ("wall_completion", "commanded_uphill_progress"):
        cfg.rewards.pop(key)
    cfg.commands["twist"] = CommandCfg(
        entity_name="robot",
        resampling_time_range=(4.0, 6.0),
        heading_command=True,
        heading_control_stiffness=0.8,
        ranges=CommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.1),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.5, 1.5),
            heading=(-math.pi, math.pi),
        ),
    )
