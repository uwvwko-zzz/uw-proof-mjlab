"""YQZ-000 terrain curriculum: climbing, not just displacement, earns promotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .wheel_rewards import uphill_terrain_mask

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def terrain_levels_with_stair_success(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Require measurable elevation gain before promoting uphill episodes."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None and terrain.cfg.terrain_generator is not None
  command = env.command_manager.get_command(command_name)
  assert command is not None

  displacement = asset.data.root_link_pos_w[env_ids] - env.scene.env_origins[env_ids]
  distance = torch.norm(displacement[:, :2], dim=1)
  move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
  uphill = uphill_terrain_mask(env)[env_ids]
  # Measure elevation above this robot's configured spawn height, rather
  # than counting its standing base clearance as terrain ascent.
  spawn_height = asset.cfg.init_state.pos[2]
  climbed = displacement[:, 2] - spawn_height > 0.12
  move_up &= ~uphill | climbed

  move_down = distance < (
    torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  )
  move_down &= ~move_up
  terrain.update_env_origins(env_ids, move_up, move_down)
  return torch.mean(terrain.terrain_levels.float())
