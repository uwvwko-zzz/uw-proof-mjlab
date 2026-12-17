"""V4.1 terrain observations and residual position/velocity control."""

from dataclasses import dataclass, fields, replace

import torch
from mjlab.envs.mdp.actions.actions import (
    JointPositionAction,
    JointPositionActionCfg,
    JointVelocityAction,
    JointVelocityActionCfg,
)
from mjlab.sensor.raycast_sensor import GridPatternCfg

from ..locomotion.mdp.observations import finite_height_scan

HEIGHT = 0.48

RADIUS = 0.097
HALF_TRACK = 0.3884 / 2


class RaisedGrid(GridPatternCfg):
    """See platform tops higher than the base without changing policy observations."""

    def generate_rays(self, mj_model, device):
        offsets, directions = super().generate_rays(mj_model, device)
        offsets[:, 2] = 0.9
        return offsets, directions


def ramp(x):
    t = x.clamp(0, 1)
    return t * t * (3 - 2 * t)


def flat_weight(scan, cmd):
    # Yaw-aligned grid extends 120 cm ahead and behind. A miss can indicate a gap.
    span = scan.amax(1) - scan.amin(1)
    clear = (1 - ramp((span - 0.015) / 0.065)) * (scan.amax(1) < 4.99)
    x, y, w = cmd.unbind(1)
    return (
        clear * ramp(x / 0.18) * (1 - ramp(y.abs() / 0.10)) * (1 - ramp(w.abs() / 0.25))
    )[:, None]


def leg_target(delta, weight):
    return torch.lerp(delta, 0.045 * torch.tanh(delta / 0.35), weight)


def wheel_target(raw, scale, cmd, weight):
    # Derive motor polarity from the configured action order, not URDF indices.
    sign = scale.sign()
    base = (cmd[:, :1] + HALF_TRACK * cmd[:, 2:3] * sign) / RADIUS
    residual = 0.35 * raw.tanh()
    return torch.lerp(raw * scale, sign * (base + residual), weight)


def wheel_step(previous, requested, dt):
    # Units are rad/s after the original per-leg sign, gain and motor limits.
    return previous + (0.30 * (requested - previous)).clamp(-300.0 * dt, 300.0 * dt)


def split_scan(scan):
    # A level floor at the nominal posture keeps the Rough input scale.
    # The first channel carries mean distance. The remaining deviations
    # determine the omitted deviation too, as their total must sum to zero.
    mean = scan.mean(dim=-1, keepdim=True)
    return torch.cat((mean, HEIGHT + scan[..., 1:] - mean), dim=-1)


def terrain_scan(env, sensor_name, offset=0.0):
    return split_scan(finite_height_scan(env, sensor_name, offset))


class Legs(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.weight = torch.zeros((env.num_envs, 1), device=env.device)

    def process_actions(self, actions):
        super().process_actions(actions)
        cmd = self._env.command_manager.get_command("twist")
        scan = finite_height_scan(self._env, "residual_scan")
        self.weight.copy_(flat_weight(scan, cmd))
        self._processed_actions = self._offset + leg_target(
            self._processed_actions - self._offset, self.weight
        )

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.weight[env_ids] = 0


class Wheels(JointVelocityAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.filtered = torch.zeros_like(self._processed_actions)
        self.dt = env.step_dt

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        weight = self._env.action_manager.get_term("joint_pos").weight
        cmd = self._env.command_manager.get_command("twist")
        target = wheel_target(actions, self._scale, cmd, weight)
        target = target.clamp(self._clip[:, :, 0], self._clip[:, :, 1])
        self.filtered.copy_(wheel_step(self.filtered, target, self.dt))
        self._processed_actions.copy_(self.filtered)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.filtered[ids] = 0.0
        self._processed_actions[ids] = 0.0


@dataclass(kw_only=True)
class LegCfg(JointPositionActionCfg):
    def build(self, env):
        return Legs(self, env)


@dataclass(kw_only=True)
class ResidualWheelCfg(JointVelocityActionCfg):
    def build(self, env):
        return Wheels(self, env)


def configure_control(cfg, *, teacher=True):
    for sensor in cfg.scene.sensors:
        if sensor.name == "terrain_scan":
            sensor.include_geom_groups = (0,)
            break
    else:
        raise ValueError("V4.1 requires terrain_scan")
    cfg.observations["height"].terms["scan"].func = terrain_scan
    if "critic" in cfg.observations:
        cfg.observations["critic"].terms["height_scan"].func = terrain_scan
    cfg.scene.sensors = (
        *cfg.scene.sensors,
        replace(
            sensor,
            name="residual_scan",
            pattern=RaisedGrid(size=(2.4, 0.6), resolution=0.2),
            debug_vis=False,
        ),
    )
    if not teacher:
        return
    # ActionManager processes legs before wheels and stores original PPO actions.
    if list(cfg.actions) != ["joint_pos", "wheel_vel"]:
        raise ValueError("V4.1 requires joint_pos then wheel_vel")
    for key, cls in (("joint_pos", LegCfg), ("wheel_vel", ResidualWheelCfg)):
        old = cfg.actions[key]
        cfg.actions[key] = cls(
            **{f.name: getattr(old, f.name) for f in fields(old) if f.init}
        )
