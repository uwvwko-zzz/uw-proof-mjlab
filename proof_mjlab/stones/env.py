"""Dog27 front-camera stepping stones, with asymmetric privileged critic."""
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg,ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import CameraSensorCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg,FlatPatchSamplingCfg
from ..locomotion.env_cfgs import dog27_rough_blind_env_cfg
from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg
from .mdp import stones_vision as stones
from proof_mjlab.robot.stones_vision import (
    CAMERA_NAME,CAMERA_POS,CAMERA_FOVY,CAMERA_WIDTH,CAMERA_HEIGHT,camera_quat)


def dog27_stones_vision_env_cfg(play=False):
    cfg=dog27_rough_blind_env_cfg(play=play)
    cfg.scene.num_envs=128
    cfg.episode_length_s=25.
    cfg.scene.terrain.terrain_generator=TerrainGeneratorCfg(
        size=(8.,8.),num_rows=1 if play else 8,num_cols=1 if play else 4,curriculum=True,
        difficulty_range=(0.,1.),color_scheme='height',sub_terrains={
            ('stepping_stones' if play else f'stepping_stones_{i}'):stones.SteppingStonesCfg(
                proportion=1.,fixed_difficulty=1. if play else None,position_jitter=0. if play else .025,
                flat_patch_sampling={'stone_centres':FlatPatchSamplingCfg(num_patches=6,patch_radius=0.)})
            for i in range(1 if play else 4)})
    cfg.scene.terrain.max_init_terrain_level=0
    camera=CameraSensorCfg(name=CAMERA_NAME,parent_body='robot/base_link',pos=CAMERA_POS,
        quat=camera_quat(),fovy=CAMERA_FOVY,width=CAMERA_WIDTH,height=CAMERA_HEIGHT,
        data_types=('depth',),enabled_geom_groups=(0,2,3),use_textures=False,use_shadows=False)
    cfg.scene.sensors=(cfg.scene.sensors or ())+(camera,)
    cfg.observations['depth']=ObservationGroupCfg(
        terms={'image':ObservationTermCfg(func=stones.depth_observation,params={'noise':not play})},
        concatenate_terms=True,enable_corruption=False)
    cfg.observations['critic'].terms['goal_relative']=ObservationTermCfg(func=stones.goal_relative)
    cfg.observations['critic'].terms['course_progress']=ObservationTermCfg(func=stones.course_progress_observation)
    cfg.commands['twist']=stones.StonesCommandCfg(entity_name='robot',resampling_time_range=(4.,6.),
        heading_command=False,rel_standing_envs=0.,ranges=stones.StonesCommandCfg.Ranges(
            lin_vel_x=(.15,.35),lin_vel_y=(0.,0.),ang_vel_z=(0.,0.)))
    cfg.events['reset_base'].func=stones.reset
    cfg.events['reset_base'].params['pose_range']={'x':(-.03,.03),'y':(-.02,.02),'yaw':(-.03,.03)}
    cfg.events['reset_base'].params['velocity_range']={}
    for k in ('commanded_uphill_progress','wall_completion'):cfg.rewards.pop(k,None)
    cfg.rewards['track_linear_velocity'].params['std']=.19
    cfg.rewards['stone_approach']=RewardTermCfg(func=stones.stone_approach_bonus,weight=2.)
    cfg.rewards['stone_touch']=RewardTermCfg(func=stones.stone_contact_bonus,weight=.25)
    cfg.rewards['stones_finish']=RewardTermCfg(func=stones.finish_bonus,weight=2.)
    cfg.metrics.pop('course_performance',None)
    cfg.metrics['stones_completed']=MetricsTermCfg(func=stones.completed,reduce='last')
    cfg.metrics['stones_xy_contact']=MetricsTermCfg(func=stones.stone_xy_contact,reduce='mean')
    cfg.metrics['stones_height_rejected']=MetricsTermCfg(func=stones.stone_height_rejected,reduce='mean')
    cfg.terminations['stepped_on_floor']=TerminationTermCfg(func=stones.ground_failure)
    cfg.terminations['stones_boundary']=TerminationTermCfg(func=stones.boundary)
    cfg.curriculum={} if play else {'stones_difficulty':CurriculumTermCfg(func=stones.curriculum)}
    if play:cfg.events={k:v for k,v in cfg.events.items() if v.mode=='reset'}
    return cfg


