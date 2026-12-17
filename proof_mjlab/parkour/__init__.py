"""Single Dog27 V4.1 Parkour configuration and checkpoint contract."""

import torch
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner

from . import commands, contacts, rewards
from .control import configure_control
from .obstacles import landing

PROFILE = "dog27_v4_1"


class ParkourRunner(MjlabOnPolicyRunner):
    def save(self, path, infos=None):
        super().save(path, {**(infos or {}), "proof_profile": PROFILE})


def checkpoint_profile(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return (state.get("infos") or {}).get("proof_profile")


def gap_fall(env):
    z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return landing(env).gap & (z < 0.18)


def configure(cfg, envs):
    cfg.terminations["gap_fall"] = TerminationTermCfg(func=gap_fall)
    commands.configure(cfg, envs)
    contacts.solid_platforms(cfg.scene.terrain.terrain_generator)
    contacts.contacts(cfg)
    rewards.configure(cfg)


def configure_policy(cfg, stage):
    if stage == "eval":
        cfg.scene.sensors = tuple(
            s for s in cfg.scene.sensors if s.name != "terrain_scan"
        )
        for name in ("mask", "critic", "height"):
            del cfg.observations[name]
    else:
        configure_control(cfg, teacher=stage == "teacher")
