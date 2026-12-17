"""Narrow, full-staircase training with a fixed forward command and lane metrics."""
from dataclasses import dataclass
import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers.scene_entity_config import SceneEntityCfg
from .shared_curriculums import terrain_levels_with_stair_success
from .terrain_diagnostics import log_terrain_progress


@dataclass(kw_only=True)
class StairLaneCfg(SubTerrainCfg):
    fixed_height: float | None = None

    def function(self, difficulty, spec, rng):
        del rng
        height = self.fixed_height if self.fixed_height is not None else .05 + .15 * difficulty / .65
        body = spec.body('terrain')
        geoms = []
        def box(name, pos, size):
            # Generator assigns globally unique names across rows and columns.
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size)
            geoms.append(TerrainGeometry(geom=geom))
        # Coordinates are local to an 8 x 8 m patch. No guard walls.
        box('lane_floor', [4., 4., -.05], [4., 4., .05])
        for i in range(10):
            h = (i + 1) * height
            box(f'lane_step_{i}', [2.2 + (i + .5) * .3, 4., h / 2], [.15, .6, h / 2])
        box('lane_landing', [6.6, 4., 5 * height], [1.4, .6, 5 * height])
        return TerrainOutput(origin=np.array([1., 4., 0.]), geometries=geoms)


WALL_X = (1.2, 3.0, 4.8)  # Relative to spawn origin; 1.8 m between walls.


@dataclass(kw_only=True)
class HighWallCfg(SubTerrainCfg):
    """Thin wall: 800 mm wide, 80 mm thick; curriculum height 50..300 mm."""
    fixed_height: float | None = None

    def function(self, difficulty, spec, rng):
        del rng
        height = self.fixed_height if self.fixed_height is not None else .05 + .25 * np.clip(difficulty / .65, 0., 1.)
        body = spec.body('terrain')
        floor = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=[4.,4.,-.05], size=[4.,4.,.05])
        walls = [body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=[1.+x,4.,height/2],size=[.04,.4,height/2])
                 for x in WALL_X]
        return TerrainOutput(origin=np.array([1.,4.,0.]),
                             geometries=[TerrainGeometry(geom=g) for g in (floor,*walls)])


def wall_mask(env):
    terrain = env.scene.terrain
    if terrain is None or terrain.cfg.terrain_generator is None:
        return torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    if 'high_wall' not in names:
        return torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    return terrain.terrain_types == names.index('high_wall')


def wall_height(env):
    generator=env.scene.terrain.cfg.terrain_generator
    cfg=generator.sub_terrains.get('high_wall')
    fixed=getattr(cfg,'fixed_height',None)
    level=env.scene.terrain.terrain_levels.float()
    return torch.full_like(level,fixed) if fixed is not None else .05+.25*level/max(generator.num_rows-1,1)


def update_wall_progress(env):
    """Track each wheel crossing the wall plane inside its span and above it."""
    if not hasattr(env, '_wall_progress'):
        n = env.num_envs
        env._wall_progress = dict(
            passed=torch.zeros((n,3,4),dtype=torch.bool,device=env.device),
            invalid=torch.zeros((n,3),dtype=torch.bool,device=env.device),
            done=torch.zeros((n,3),dtype=torch.bool,device=env.device),
            hold=torch.zeros((n,3),dtype=torch.long,device=env.device),
            previous=torch.full((n,4,3),float('nan'),device=env.device),
            pulse=torch.zeros(n,device=env.device), step=-1)
    state = env._wall_progress
    if state['step'] == env.common_step_counter:
        return state
    state['step'] = env.common_step_counter
    state['pulse'].zero_()
    robot = env.scene['robot']
    ids, _ = robot.find_bodies(('FR_foot','FL_foot','RR_foot','RL_foot'),preserve_order=True)
    pos = robot.data.body_link_pos_w[:,ids] - env.scene.env_origins[:,None,:]
    previous = state['previous']
    active = wall_mask(env)
    terrain = env.scene.terrain
    if not active.any():
        previous.copy_(pos)
        return state
    generator = terrain.cfg.terrain_generator
    height = wall_height(env)
    for j, x in enumerate(WALL_X):
        cross = (previous[:,:,0] < x) & (pos[:,:,0] >= x) & active[:,None]
        fraction = ((x-previous[:,:,0]) / (pos[:,:,0]-previous[:,:,0]).clamp_min(1e-8)).clamp(0,1)
        at_plane = previous + fraction[:,:,None] * (pos-previous)
        valid = (at_plane[:,:,1].abs() < .35) & (at_plane[:,:,2]-.097 >= height[:,None]-.03)
        state['invalid'][:,j] |= (cross & ~valid).any(1)
        state['passed'][:,j] |= cross & valid
        grounded = ((pos[:,:,2]-.097).abs()<.035).all(1)
        sensor = env.scene['wheel_ground_contact'].data.found
        grounded &= (sensor.reshape(env.num_envs,4,-1)>0).any(-1).all(-1)
        complete = (active & state['passed'][:,j].all(1) & ~state['invalid'][:,j]
                    & (pos[:,:,0]>x+.137).all(1) & grounded
                    & (-robot.data.projected_gravity_b[:,2]>.85))
        # Later walls only count after preceding walls have been completed.
        if j:
            complete &= state['done'][:,j-1]
        state['hold'][:,j] = torch.where(complete,state['hold'][:,j]+1,0)
        newly_done = (state['hold'][:,j]*env.step_dt >= .1) & ~state['done'][:,j]
        state['done'][:,j] |= newly_done
        state['pulse'] += newly_done.float()
    previous.copy_(pos)
    return state


def wall_crossed(env):
    return update_wall_progress(env)['done'].all(1) & wall_mask(env)


def wall_completion_reward(env):
    # Reward manager multiplies by dt: one successful wall contributes +1 total.
    return update_wall_progress(env)['pulse'] / env.step_dt


def lane_mask(env):
    terrain = env.scene.terrain
    if terrain is None or terrain.cfg.terrain_generator is None or not terrain.cfg.terrain_generator.curriculum:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    mask = torch.zeros_like(terrain.terrain_types, dtype=torch.bool)
    for name in ('stair_lane', 'stair_lane20'):
        if name in names:
            mask |= terrain.terrain_types == names.index(name)
    return mask


def lane_height(env):
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    names = list(generator.sub_terrains)
    height = .05 + .15 * terrain.terrain_levels.float() / max(generator.num_rows - 1, 1)
    if 'stair_lane20' in names:
        height = torch.where(terrain.terrain_types == names.index('stair_lane20'), .20, height)
    return height


def lane_top(env):
    robot = env.scene['robot']
    ids, _ = robot.find_bodies(('FR_foot', 'FL_foot', 'RR_foot', 'RL_foot'), preserve_order=True)
    pos = robot.data.body_link_pos_w[:, ids] - env.scene.env_origins[:, None, :]
    top = ((pos[:, :, 0] > 4.25).all(1) & (pos[:, :, 1].abs() < .55).all(1)
           & (pos[:, :, 2] - .097 > 10 * lane_height(env)[:, None] - .04).all(1)
           & (pos[:, :, 2] - .097 < 10 * lane_height(env)[:, None] + .08).all(1)
           & (-robot.data.projected_gravity_b[:, 2] > .8))
    return top & lane_mask(env)


class LaneCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = env_ids[(lane_mask(self._env) | wall_mask(self._env))[env_ids]]
        self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(.25, .55)
        self.vel_command_b[ids, 1:] = 0.
        self.is_standing_env[ids] = False
        self.is_world_env[ids] = False
        self.is_heading_env[ids] = False

    def _update_command(self, env_ids=None):
        super()._update_command(env_ids)
        if self._env.scene.terrain is not None and self._env.scene.terrain.cfg.terrain_generator is not None:
            self.vel_command_b[lane_top(self._env) | wall_crossed(self._env)] = 0.


@dataclass(kw_only=True)
class LaneCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return LaneCommand(self, env)


def reset_lane_root(env, env_ids, pose_range, velocity_range, asset_cfg=SceneEntityCfg('robot')):
    from .performance_curriculum import reset_performance
    reset_performance(env, env_ids)
    reset_root_state_uniform(env, env_ids, pose_range, velocity_range, asset_cfg)
    if hasattr(env, '_wall_progress'):
        state = env._wall_progress
        for name in ('passed','invalid','done','hold','pulse'):
            state[name][env_ids] = 0
        state['previous'][env_ids] = float('nan')

    ids = env_ids[(lane_mask(env) | wall_mask(env))[env_ids]]
    if len(ids):
        reset_root_state_uniform(env, ids, {'x': (-.1, .1), 'y': (-.06, .06), 'yaw': (-.05, .05)}, {}, asset_cfg)


def lane_alignment(env):
    robot = env.scene['robot']
    lateral = robot.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
    yaw = robot.data.heading_w
    return (lateral.square() / .3**2 + 2 * (1 - torch.cos(yaw))) * lane_mask(env)


def lane_stall(env, command_name):
    command = env.command_manager.get_command(command_name)
    speed = command[:, 0]
    vx = env.scene['robot'].data.root_link_lin_vel_b[:, 0]
    cost = ((.5 * speed - vx) / (.5 * speed).clamp_min(.05)).clamp(0, 1)
    return cost * lane_mask(env) * (speed > .1) * (env.episode_length_buf * env.step_dt > .5)


def lane_metrics_reward(env):
    top = lane_top(env)
    mask = lane_mask(env)
    env.extras['log']['Metrics/lane_top_fraction'] = top.float().sum() / mask.sum().clamp_min(1)
    # Reward stable completion; zero command on top retains the standing reward.
    return top.float()


def lane_curriculum(env, env_ids, command_name, asset_cfg=SceneEntityCfg('robot')):
    previous_levels = env.scene.terrain.terrain_levels[env_ids].clone()
    mask = lane_mask(env)[env_ids]
    wall = wall_mask(env)[env_ids]
    ordinary = env_ids[~(mask | wall)]
    if len(ordinary):
        terrain_levels_with_stair_success(env, ordinary, command_name, asset_cfg)
    ids = env_ids[mask]
    if len(ids):
        success = lane_top(env)[ids]
        # Only all-wheel completion promotes; falling off or partial climbs don't.
        env.scene.terrain.update_env_origins(ids, success, ~success)
        env.extras['log']['Metrics/lane_completed_at_reset'] = success.float().mean()
    wall_ids = env_ids[wall]
    if len(wall_ids):
        success = wall_crossed(env)[wall_ids]
        env.scene.terrain.update_env_origins(wall_ids, success, ~success)
        env.extras['log']['Metrics/wall_crossed_at_reset'] = success.float().mean()
    terrain = env.scene.terrain
    heights = .05 + .25 * terrain.terrain_levels.float() / max(terrain.cfg.terrain_generator.num_rows - 1, 1)
    walls = wall_mask(env)
    env.extras['log']['Curriculum/wall_height_m'] = heights[walls].mean() if walls.any() else heights.new_zeros(())
    log_terrain_progress(env, env_ids, previous_levels)
    return terrain.terrain_levels.float().mean()
