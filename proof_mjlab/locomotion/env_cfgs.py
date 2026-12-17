"""Blind Dog27 velocity environment configurations.

The actor receives only deployable proprioception and a short observation
history.  The critic keeps privileged simulator observations during training.
"""

from copy import deepcopy
from dataclasses import replace, fields
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from proof_mjlab.robot.dog27_constants import (
  DOG27_LEG_JOINT_NAMES,
  DOG27_WHEEL_JOINT_NAMES,
  get_dog27_robot_cfg,
)
from proof_mjlab.base.velocity_env_cfg import make_velocity_env_cfg

from . import mdp
from .mdp import stair_lane
from .mdp.performance_curriculum import collect_performance, performance_curriculum


_WHEEL_BODY_NAMES = (
  "FR_foot",
  "FL_foot",
  "RR_foot",
  "RL_foot",
)

_WHEEL_COLLISION_GEOM_NAMES = (
  "FR_wheel_collision",
  "FL_wheel_collision",
  "RR_wheel_collision",
  "RL_wheel_collision",
)


def dog27_rough_blind_env_cfg(
  play: bool = False, *, include_phase: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create a blind, history-based Dog27 rough-terrain task."""
  cfg = make_velocity_env_cfg()
  cfg.observations["actor"] = deepcopy(cfg.observations["actor"])

  cfg.sim.mujoco.ccd_iterations = 100
  cfg.sim.contact_sensor_maxmatch = 128
  cfg.sim.nconmax = None
  cfg.scene.entities = {"robot": get_dog27_robot_cfg()}
  if not play:
    robot_cfg = cfg.scene.entities['robot']
    robot_cfg.articulation.actuators = tuple(
      replace(actuator, delay_min_lag=0, delay_max_lag=4,
              delay_update_period=4)
      for actuator in robot_cfg.articulation.actuators
    )  # Physics dt=5 ms: command latency 0..20 ms, resampled each control step.
    # Apply density variation before COM offsets; pseudo_inertia restores
    # nominal COM while scaling mass and inertia consistently.
    com_event = cfg.events.pop('base_com')
    cfg.events['mass_inertia'] = EventTermCfg(
      mode='startup', func=dr.pseudo_inertia,
      params={'asset_cfg': SceneEntityCfg('robot', body_names=('.*',)),
              'alpha_range': (math.log(0.9) / 2, math.log(1.1) / 2)},
    )
    cfg.events['base_com'] = com_event
    cfg.events['motor_parameters'] = EventTermCfg(
      mode='startup', func=mdp.randomize_motors,
      params={'kp_range': (0.8, 1.2), 'kd_range': (0.8, 1.2),
              'strength_range': (0.9, 1.1)},
    )

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "base_link"

  wheel_ground_cfg = ContactSensorCfg(
    name="wheel_ground_contact",
    primary=ContactMatch(
      mode="body",
      pattern=_WHEEL_BODY_NAMES,
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  nonwheel_ground_cfg = ContactSensorCfg(
    name="nonwheel_ground_touch",
    primary=ContactMatch(
      mode="body",
      pattern="base_link",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    wheel_ground_cfg,
    nonwheel_ground_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    terrain_generator = cfg.scene.terrain.terrain_generator
    terrain_generator.curriculum = True
    terrain_generator.difficulty_range = (0.0, 0.65)
    cfg.scene.terrain.max_init_terrain_level = 2
    terrain_generator.sub_terrains["flat"].proportion = 0.20
    terrain_generator.sub_terrains["random_rough"].proportion = 0.20
    terrain_generator.sub_terrains["random_rough"].noise_range = (0.01, 0.05)
    terrain_generator.sub_terrains["random_rough"].noise_step = 0.01
    terrain_generator.sub_terrains["hf_pyramid_slope"].proportion = 0.10
    terrain_generator.sub_terrains["hf_pyramid_slope"].slope_range = (0.0, 0.25)
    terrain_generator.sub_terrains["wave_terrain"].proportion = 0.05
    terrain_generator.sub_terrains["wave_terrain"].amplitude_range = (0.0, 0.06)
    terrain_generator.sub_terrains["wave_terrain"].num_waves = 2
    terrain_generator.sub_terrains["pyramid_stairs"].proportion = 0.10
    terrain_generator.sub_terrains["pyramid_stairs_inv"].proportion = 0.35
    # Stair height is interpolated by terrain difficulty.  Keep the 0.65 cap
    # for rough ground and slopes, while reaching 20 cm at the hardest stair
    # row (the final generated row is just below this upper bound).
    min_stair_height = 0.025
    target_max_stair_height = 0.20
    max_difficulty = terrain_generator.difficulty_range[1]
    stair_range_upper = min_stair_height + (
      target_max_stair_height - min_stair_height
    ) / max_difficulty
    for name in ("pyramid_stairs", "pyramid_stairs_inv"):
      stairs = terrain_generator.sub_terrains[name]
      stairs.step_height_range = (min_stair_height, stair_range_upper)
      stairs.step_width = 0.30
    terrain_generator.sub_terrains["hf_pyramid_slope_inv"].proportion = 0.0
    # Allocate 10% to thin walls, preserving relative weights of existing terrain.
    for terrain_cfg in terrain_generator.sub_terrains.values():
      terrain_cfg.proportion *= .9
    terrain_generator.sub_terrains['high_wall'] = stair_lane.HighWallCfg(proportion=.10)

  leg_joint_cfg = SceneEntityCfg(
    "robot", joint_names=DOG27_LEG_JOINT_NAMES, preserve_order=True
  )
  wheel_joint_cfg = SceneEntityCfg(
    "robot", joint_names=DOG27_WHEEL_JOINT_NAMES, preserve_order=True
  )

  cfg.actions["joint_pos"] = JointPositionActionCfg(
    entity_name="robot",
    actuator_names=DOG27_LEG_JOINT_NAMES,
    preserve_order=True,
    scale=0.35,
    use_default_offset=True,
  )
  cfg.actions["wheel_vel"] = JointVelocityActionCfg(
    entity_name="robot",
    actuator_names=DOG27_WHEEL_JOINT_NAMES,
    preserve_order=True,
    scale={r"(FR|RR)_foot_joint": 30.0, r"(FL|RL)_foot_joint": -30.0},
    clip={".*": (-42.9351, 42.9351)},
    offset=0.0,
    use_default_offset=False,
  )

  # Keep only deployable proprioception in the actor.  Five frames let the
  # MLP infer velocity, contact changes, and local terrain response.
  actor_terms = cfg.observations["actor"].terms
  actor_terms.pop("height_scan")
  actor_terms["base_ang_vel"].func = envs_mdp.base_ang_vel
  actor_terms["base_ang_vel"].params = {}
  actor_terms["joint_pos"].params = {"asset_cfg": leg_joint_cfg}
  actor_terms["joint_vel"].params = {"asset_cfg": leg_joint_cfg}
  actions_term = actor_terms.pop("actions")
  actor_terms["wheel_joint_vel"] = ObservationTermCfg(
    func=velocity_mdp.joint_vel_rel,
    params={"asset_cfg": wheel_joint_cfg},
    noise=Unoise(n_min=-1.0, n_max=1.0),
  )
  actor_terms["actions"] = actions_term
  cfg.observations["actor"].history_length = 5

  # The critic is asymmetric: simulator velocity, height scan, contact state,
  # and forces are used only to improve the value estimate during training.
  critic_terms = cfg.observations["critic"].terms
  critic_terms["base_ang_vel"].func = envs_mdp.base_ang_vel
  critic_terms["base_ang_vel"].params = {}
  critic_terms["base_lin_vel"].func = mdp.finite_base_lin_vel
  critic_terms["base_lin_vel"].params = {}
  critic_terms["joint_pos"].params = {"asset_cfg": leg_joint_cfg}
  critic_terms["joint_vel"].params = {"asset_cfg": leg_joint_cfg}
  critic_terms.pop("foot_height")
  critic_terms["height_scan"].func = mdp.finite_height_scan
  critic_actions_term = critic_terms.pop("actions")
  critic_terms["wheel_joint_vel"] = ObservationTermCfg(
    func=velocity_mdp.joint_vel_rel,
    params={"asset_cfg": wheel_joint_cfg},
  )
  critic_terms["actions"] = critic_actions_term
  critic_terms["foot_air_time"].func = mdp.finite_wheel_air_time
  critic_terms["foot_contact"].func = mdp.finite_wheel_contact
  critic_terms["foot_contact_forces"].func = mdp.finite_wheel_contact_forces
  for term_name in ("foot_air_time", "foot_contact", "foot_contact_forces"):
    critic_terms[term_name].params = {"sensor_name": wheel_ground_cfg.name}

  if not include_phase:
    for group in ("actor", "critic"):
      cfg.observations[group].terms.pop("phase", None)

  original_command = cfg.commands['twist']
  cfg.commands['twist'] = stair_lane.LaneCommandCfg(**{
    field.name: getattr(original_command, field.name) for field in fields(original_command)
  })
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.ranges.lin_vel_x = (-0.3, 0.8)
  twist_cmd.ranges.lin_vel_y = (-0.2, 0.2)
  twist_cmd.ranges.ang_vel_z = (-0.8, 0.8)
  if "command_vel" in cfg.curriculum:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": (-0.3, 0.8), "lin_vel_y": (-0.2, 0.2), "ang_vel_z": (-0.8, 0.8)},
      {"step": 2500 * 24, "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.4, 0.4), "ang_vel_z": (-0.9, 0.9)},
      {"step": 6000 * 24, "lin_vel_x": (-0.8, 1.5), "lin_vel_y": (-0.6, 0.6), "ang_vel_z": (-1.0, 1.0)},
    ]

  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  cfg.events["foot_friction"].params["asset_cfg"] = SceneEntityCfg(
    "robot", geom_names=_WHEEL_COLLISION_GEOM_NAMES
  )
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  cfg.rewards["pose"].params["asset_cfg"] = leg_joint_cfg
  cfg.rewards["pose"].params["std_standing"] = {
    r"^(FR|FL|RR|RL)_hip_joint$": 0.05,
    r"^(FR|FL|RR|RL)_thigh_joint$": 0.10,
    r"^(FR|FL|RR|RL)_calf_joint$": 0.15,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r"^(FR|FL|RR|RL)_hip_joint$": 0.15,
    r"^(FR|FL|RR|RL)_thigh_joint$": 0.35,
    r"^(FR|FL|RR|RL)_calf_joint$": 0.50,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r"^(FR|FL|RR|RL)_hip_joint$": 0.15,
    r"^(FR|FL|RR|RL)_thigh_joint$": 0.35,
    r"^(FR|FL|RR|RL)_calf_joint$": 0.50,
  }
  cfg.rewards["joint_acc_l2"].params["asset_cfg"] = leg_joint_cfg
  cfg.rewards["joint_pos_limits"].params["asset_cfg"] = leg_joint_cfg
  cfg.rewards["stand_still"].params["asset_cfg"] = leg_joint_cfg
  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_orientation_l2"].weight = -2.5
  cfg.rewards["body_ang_vel"].weight = -0.1
  cfg.rewards["track_linear_velocity"].func = mdp.track_planar_velocity
  cfg.rewards["pose"].weight = 0.5
  cfg.curriculum["terrain_levels"].func = mdp.terrain_levels_with_stair_success

  for name in (
    "angular_momentum",
    "foot_gait",
    "foot_clearance",
    "foot_slip",
    "soft_landing",
  ):
    cfg.rewards.pop(name, None)

  cfg.rewards["wheel_roll_tracking"] = RewardTermCfg(
    func=mdp.wheel_roll_tracking,
    weight=0.35,
    params={
      "command_name": "twist",
      "wheel_radius": 0.097,
      "wheel_track": 0.3884,
      "std": 8.0,
      "lateral_fade_speed": 0.25,
      "asset_cfg": wheel_joint_cfg,
    },
  )
  cfg.rewards["wheel_contact_bonus"] = RewardTermCfg(
    func=mdp.contact_fraction_reward,
    weight=0.05,
    params={"sensor_name": wheel_ground_cfg.name},
  )
  cfg.rewards["leg_motion_penalty"] = RewardTermCfg(
    func=mdp.adaptive_leg_motion_penalty,
    weight=-0.01,
    params={
      "command_name": "twist",
      "sensor_name": wheel_ground_cfg.name,
      "command_threshold": 0.05,
      "tilt_relax_start": 0.08,
      "tilt_relax_end": 0.30,
      "contact_target": 0.85,
      "min_penalty_scale": 0.2,
      "asset_cfg": leg_joint_cfg,
    },
  )
  cfg.rewards["commanded_uphill_progress"] = RewardTermCfg(
    func=mdp.commanded_uphill_progress,
    weight=3.0,
    params={"command_name": "twist"},
  )
  cfg.rewards['wall_completion'] = RewardTermCfg(
    func=stair_lane.wall_completion_reward, weight=1.0)
  cfg.events['reset_base'].func = stair_lane.reset_lane_root
  cfg.curriculum['terrain_levels'].func = performance_curriculum
  cfg.metrics['course_performance'] = MetricsTermCfg(func=collect_performance, reduce='last')

  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=velocity_mdp.illegal_contact,
    params={
      "sensor_name": nonwheel_ground_cfg.name,
      "force_threshold": 10.0,
    },
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_cols = 5
      cfg.scene.terrain.terrain_generator.num_rows = 5
      cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def dog27_flat_blind_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create a blind Dog27 flat task for staged training and debugging."""
  cfg = dog27_rough_blind_env_cfg(play=play, include_phase=True)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = tuple(
    sensor for sensor in (cfg.scene.sensors or ()) if sensor.name != "terrain_scan"
  )
  cfg.observations["critic"].terms.pop("height_scan")
  cfg.curriculum.pop("terrain_levels", None)
  cfg.metrics.pop("course_performance", None)
  cfg.rewards.pop("commanded_uphill_progress", None)
  cfg.rewards.pop('yaw_rate_error', None)
  for name in ('lane_alignment', 'lane_stall', 'lane_completion', 'wall_completion'):
    cfg.rewards.pop(name, None)

  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.rewards["leg_motion_penalty"].weight = -0.15

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
  twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)

  return cfg
