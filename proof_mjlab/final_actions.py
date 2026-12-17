"""V4.1 privileged labels in the ordinary position/velocity action coordinates."""

import torch

from .locomotion.mdp.observations import finite_height_scan
from .parkour.control import flat_weight, leg_target, wheel_step, wheel_target

FORMAT = "dog27_v4_1_final_v1"


def normalized_targets(raw, weight, cmd, leg_scale, wheel_scale, clip, previous, dt):
    legs = leg_target(raw[:, :12] * leg_scale, weight) / leg_scale
    request = wheel_target(raw[:, 12:], wheel_scale, cmd, weight)
    request = request.clamp(clip[:, :, 0], clip[:, :, 1])
    wheels = wheel_step(previous, request, dt)
    return torch.cat((legs, wheels / wheel_scale), dim=1), wheels


class TeacherTargets:
    """Shadow Teacher action history and filter, separate from executed Student actions."""

    def __init__(self, env):
        self.env = env
        self.legs = env.action_manager.get_term("joint_pos")
        self.wheels = env.action_manager.get_term("wheel_vel")
        self.previous = torch.zeros_like(self.wheels.raw_action)
        group = env.cfg.observations["actor"]
        if any(
            list(env.cfg.observations[k].terms)[-1] != "actions"
            for k in ("actor", "current")
        ):
            raise ValueError("Teacher action history must be the last observation term")
        self.history = self.previous.new_zeros((env.num_envs, group.history_length, 16))

    @torch.no_grad()
    def step(self, teacher, obs, valid):
        # mjlab concatenates each term's chronological history separately.
        inputs = obs.select("actor", "current", "height").clone()
        inputs["actor"][:, -self.history.shape[1] * 16 :] = self.history.flatten(1)
        inputs["current"][:, -16:] = self.history[:, -1]
        p, c, target = teacher.features(inputs)
        raw = teacher.mlp(torch.cat((p, c, target * valid), dim=-1))
        self.history = torch.cat((self.history[:, 1:], raw[:, None]), dim=1)
        cmd = self.env.command_manager.get_command("twist")
        scan = finite_height_scan(self.env, "residual_scan")
        label, self.previous = normalized_targets(
            raw,
            flat_weight(scan, cmd),
            cmd,
            self.legs.scale,
            self.wheels.scale,
            self.wheels._clip,
            self.previous,
            self.env.step_dt,
        )
        return target, label

    def keep(self, keep):
        self.history.mul_(keep[:, :, None])
        self.previous.mul_(keep)
