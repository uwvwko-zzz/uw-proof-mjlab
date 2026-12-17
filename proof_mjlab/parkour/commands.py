"""Mixed flat-ground control practice and Dog27 obstacle training."""

from dataclasses import dataclass, fields

import torch
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.mdp.curriculums import terrain_levels_vel

from ..terrains import Course
from ..terrains.task import Command, CommandCfg


def flat(env):
    t = env.scene.terrain
    if not hasattr(t, "_control_flat"):
        flags = torch.tensor(
            [
                c.name == "control_flat"
                for c in t.cfg.terrain_generator.sub_terrains.values()
            ],
            device=env.device,
        )
        t._control_flat = flags[t.terrain_types]
    return t._control_flat


def practice_commands(mode, sample):
    """Cycle through stop, turn, direct twist and single-axis / moving turn."""
    x, y, w = sample.unbind(1)
    turn = w.sign().masked_fill(w == 0, 1.0) * (0.25 + 0.75 * w.abs())
    zero = torch.zeros_like(x)
    drive = mode >= 2
    return torch.stack(
        (
            torch.where(drive, x, zero),
            torch.where(mode == 2, y, zero),
            torch.where(mode == 1, turn, torch.where(drive, w, zero)),
        ),
        dim=1,
    )


class MixedCommand(Command):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = env_ids[flat(self._env)[env_ids]]
        # Phase-shifted slots let the same policy see drive-to-stop transitions.
        phase = (ids + self.command_counter[ids]) % 4
        sample = torch.rand((len(ids), 3), device=self.device) * 2 - 1
        sample[:, 0] *= 0.95
        sample[:, 1] *= 0.45
        # Include straight W/S and combined W+Q/E in addition to full twists.
        sample[:, 2] = torch.where(
            (phase == 3) & (sample[:, 2].abs() < 0.4), 0.0, sample[:, 2]
        )
        self.vel_command_b[ids] = practice_commands(phase, sample)
        self.is_heading_env[ids] = False
        self.is_standing_env[ids] = phase == 0
        self.time_left[ids] = 2.0 + torch.rand(len(ids), device=self.device)


@dataclass(kw_only=True)
class MixedCommandCfg(CommandCfg):
    def build(self, env):
        return MixedCommand(self, env)


def curriculum(env, env_ids, command_name, **kwargs):
    """Only the original parkour environments contribute to course statistics."""
    keep = ~flat(env)
    result = terrain_levels_vel(env, env_ids[keep[env_ids]], command_name, **kwargs)
    levels = env.scene.terrain.terrain_levels.float()
    result.pop("control_flat", None)
    result["mean"] = (levels * keep).sum() / keep.sum().clamp_min(1)
    result["max"] = (levels * keep).max()
    return result


def boundary(env):
    delta = (
        env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    )
    return flat(env) & (delta.abs().amax(1) > 3.5)


def configure(cfg, envs):
    gen = cfg.scene.terrain.terrain_generator
    # mjlab reserves one slot per column before allocating the remaining slots.
    n = len(gen.sub_terrains)
    free = envs - n - 1
    p = (round(0.40 * envs) - 1) / free if free > 0 else 0.4
    p = min(0.999, max(0.0, p))
    for tile in gen.sub_terrains.values():
        tile.proportion *= 1 - p
    gen.sub_terrains["control_flat"] = Course(name="control_flat", proportion=p)
    gen.num_cols += 1
    if "terrain_levels" in cfg.curriculum:
        cfg.curriculum["terrain_levels"].func = curriculum
    cfg.terminations["control_boundary"] = TerminationTermCfg(
        func=boundary, time_out=True
    )
    old = cfg.commands["twist"]
    cfg.commands["twist"] = MixedCommandCfg(
        **{f.name: getattr(old, f.name) for f in fields(old) if f.init}
    )
