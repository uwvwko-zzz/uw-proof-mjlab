from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def uphill_terrain_mask(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Select the inverted-stair type in mjlab's one-column-per-type layout.

  Proportions control robot counts, not column indices. Random-layout play
  scenes have no reliable column-to-type mapping, so disable this term there.
  """
  terrain = env.scene.terrain
  assert terrain is not None and terrain.cfg.terrain_generator is not None
  generator = terrain.cfg.terrain_generator
  names = list(generator.sub_terrains)
  if not generator.curriculum or "pyramid_stairs_inv" not in names:
    return torch.zeros_like(terrain.terrain_types, dtype=torch.bool)
  return terrain.terrain_types == names.index("pyramid_stairs_inv")


def track_planar_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track commanded planar velocity without penalizing stair-climbing height gain."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  error = torch.sum(torch.square(command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]), dim=1)
  return torch.exp(-error / std**2)


def commanded_uphill_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward actual ascent only when the command points out of the stair bowl."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  command_w = quat_apply(
    asset.data.root_link_quat_w,
    torch.cat((command[:, :2], torch.zeros_like(command[:, :1])), dim=1),
  )
  displacement = asset.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  outward = torch.sum(command_w[:, :2] * displacement, dim=1)
  moving_outward = outward > 0.1 * torch.norm(displacement, dim=1)
  ascent = asset.data.root_link_lin_vel_w[:, 2].clamp(min=-1.0, max=1.0)
  return ascent * moving_outward.float() * uphill_terrain_mask(env).float()


def _total_command_magnitude(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  return linear_norm + angular_norm


def wheel_roll_tracking(
  env: ManagerBasedRlEnv,
  command_name: str,
  wheel_radius: float,
  wheel_track: float,
  std: float,
  lateral_fade_speed: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward rolling for forward/yaw commands, but not for sideways stepping."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  wheel_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  # FR, FL, RR, RL: convert mirrored native axes to forward rolling speed.
  wheel_vel = wheel_vel * wheel_vel.new_tensor([1.0, -1.0, 1.0, -1.0])
  side_signs = torch.tensor(
    [1.0, -1.0, 1.0, -1.0],
    device=env.device,
    dtype=wheel_vel.dtype,
  ).unsqueeze(0)

  lin_vel_x = command[:, 0:1]
  ang_vel_z = command[:, 2:3]
  target_wheel_vel = (
    lin_vel_x + 0.5 * wheel_track * side_signs * ang_vel_z
  ) / wheel_radius

  err = torch.mean(torch.square(wheel_vel - target_wheel_vel), dim=1)
  reward = torch.exp(-err / (std**2))
  env.extras["log"]["Metrics/wheel_roll_error_mean"] = torch.mean(torch.sqrt(err))
  # Wheels cannot directly create lateral motion.  Fade this reward during a
  # sideways command so it does not oppose the leg stepping needed to track vy.
  lateral_gate = torch.clamp(
    1.0 - torch.abs(command[:, 1]) / max(lateral_fade_speed, 1.0e-6),
    min=0.0, max=1.0,
  )
  return reward * lateral_gate


def wheel_speed_limit_penalty(
  env: ManagerBasedRlEnv,
  max_abs_speed: float,
  command_name: str | None = None,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize wheel speeds above the configured limit."""
  asset: Entity = env.scene[asset_cfg.name]
  wheel_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  excess = torch.clamp(torch.abs(wheel_vel) - max_abs_speed, min=0.0)
  cost = torch.mean(torch.square(excess), dim=1)

  if command_name is not None:
    active = (_total_command_magnitude(env, command_name) > command_threshold).float()
    cost = cost * active

  env.extras["log"]["Metrics/wheel_speed_excess_mean"] = torch.mean(
    torch.mean(excess, dim=1)
  )
  return cost


def leg_motion_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize leg motion while the robot is commanded to move."""
  asset: Entity = env.scene[asset_cfg.name]
  leg_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  cost = torch.mean(torch.square(leg_vel), dim=1)
  active = (_total_command_magnitude(env, command_name) > command_threshold).float()
  return cost * active


def adaptive_leg_motion_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  command_threshold: float = 0.05,
  tilt_relax_start: float = 0.08,
  tilt_relax_end: float = 0.30,
  contact_target: float = 0.85,
  min_penalty_scale: float = 0.2,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize leg motion less when tilt or wheel contact suggests recovery."""
  asset: Entity = env.scene[asset_cfg.name]
  leg_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  base_cost = torch.mean(torch.square(leg_vel), dim=1)
  active = (_total_command_magnitude(env, command_name) > command_threshold).float()

  tilt_xy = torch.norm(asset.data.projected_gravity_b[:, :2], dim=1)
  tilt_relax = torch.clamp(
    (tilt_xy - tilt_relax_start) / max(tilt_relax_end - tilt_relax_start, 1.0e-6),
    min=0.0,
    max=1.0,
  )

  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_contact = (sensor.data.found > 0).float()
  contact_fraction = torch.mean(in_contact, dim=1)
  if contact_fraction.ndim > 1:
    contact_fraction = torch.mean(contact_fraction, dim=1)
  contact_relax = torch.clamp(
    (contact_target - contact_fraction) / max(contact_target, 1.0e-6),
    min=0.0,
    max=1.0,
  )

  relax = torch.maximum(tilt_relax, contact_relax)
  penalty_scale = 1.0 - (1.0 - min_penalty_scale) * relax
  env.extras["log"]["Metrics/leg_penalty_scale_mean"] = torch.mean(penalty_scale)
  return base_cost * active * penalty_scale


def contact_fraction_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Reward persistent wheel-ground contact."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_contact = (sensor.data.found > 0).float()
  return torch.mean(in_contact, dim=1)
