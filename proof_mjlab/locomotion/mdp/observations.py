"""Finite privileged observations for the Dog27 critic.

The blind actor never consumes these terms.  A cumulative counter is exposed
for every term so rare sensor failures can be identified without synchronizing
the GPU on every environment step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs import mdp as envs_mdp
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _finite(
  env: ManagerBasedRlEnv,
  values: torch.Tensor,
  name: str,
  *,
  posinf: float = 0.0,
  neginf: float = 0.0,
) -> torch.Tensor:
  """Replace non-finite critic values and maintain a GPU-side diagnostic count."""
  invalid_count = (~torch.isfinite(values)).sum().to(dtype=torch.float32)

  counters = getattr(env, "_dog27_critic_nonfinite_counts", None)
  if counters is None:
    counters = {}
    setattr(env, "_dog27_critic_nonfinite_counts", counters)
  if name not in counters:
    counters[name] = torch.zeros((), device=values.device, dtype=torch.float32)
  counters[name].add_(invalid_count)

  log = env.extras.setdefault("log", {})
  log[f"Diagnostics/critic_nonfinite_{name}_total"] = counters[name]
  return torch.nan_to_num(values, nan=0.0, posinf=posinf, neginf=neginf)


def finite_base_lin_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _finite(env, envs_mdp.base_lin_vel(env), "base_lin_vel")


def finite_height_scan(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  offset: float = 0.0,
) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  max_distance = float(sensor.cfg.max_distance)
  values = envs_mdp.height_scan(
    env,
    sensor_name=sensor_name,
    offset=offset,
    miss_value=max_distance,
  )
  return _finite(
    env,
    values,
    "height_scan",
    posinf=max_distance,
    neginf=0.0,
  )


def finite_wheel_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  values = sensor.data.current_air_time
  assert values is not None
  return _finite(env, values, "wheel_air_time")


def finite_wheel_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  values = sensor.data.found
  assert values is not None
  return _finite(env, (values > 0).float(), "wheel_contact")


def finite_wheel_contact_forces(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  forces = sensor.data.force
  assert forces is not None
  forces_flat = forces.flatten(start_dim=1)
  values = torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))
  return _finite(env, values, "wheel_contact_forces")
