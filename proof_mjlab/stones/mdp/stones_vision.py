"""Camera observations and contact-verified stepping-stone course."""
from dataclasses import dataclass
import numpy as np
import mujoco
import torch
from mjlab.terrains.terrain_generator import SubTerrainCfg,TerrainGeometry,TerrainOutput
from mjlab.tasks.velocity.mdp import UniformVelocityCommand,UniformVelocityCommandCfg
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers.scene_entity_config import SceneEntityCfg
from proof_mjlab.robot.stones_vision import DEPTH_NEAR,DEPTH_FAR,DEPTH_HISTORY_LAGS,stone_layout


RC27_BACK_EXTENSIONS=(.30,.225,.15,.075,0.)
RC27_FIRST_BACK_LIMIT=.10


@dataclass(kw_only=True)
class SteppingStonesCfg(SubTerrainCfg):
    fixed_difficulty: float | None = None
    position_jitter: float = 0.
    rc_size_curriculum: bool = False

    def function(self,difficulty,spec,rng):
        d=difficulty if self.fixed_difficulty is None else self.fixed_difficulty
        centres,size,height=stone_layout(d)
        centres=np.asarray(centres,dtype=float)+rng.uniform(-self.position_jitter,self.position_jitter,(6,2))
        body=spec.body('terrain');geoms=[]
        def box(pos,half,green=False):
            g=body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,pos=pos,size=half)
            geoms.append(TerrainGeometry(geom=g,color=(.35,.62,.2,1.) if green else (.22,.22,.22,1.)))
        box([4,4,-.05],[4,4,.05])
        # Local obstacle coordinates have their entry left edge at x=1m.
        box([1.4,4,height/2],[.4,.4,height/2],True)
        box([4.1,4,height/2],[.4,.4,height/2],True)
        extension=RC27_BACK_EXTENSIONS[round(difficulty*(len(RC27_BACK_EXTENSIONS)-1))] if self.rc_size_curriculum else 0.
        for i,(x,y) in enumerate(centres):
            back=extension*(RC27_FIRST_BACK_LIMIT/RC27_BACK_EXTENSIONS[0]) if i==0 else extension
            box([1+x-back/2,4+y,height/2],[(size+back)/2,size/2,height/2],True)
        patches=np.column_stack((centres[:,0]+1,centres[:,1]+4,np.full(6,height)))
        return TerrainOutput(origin=np.array([1.4,4,height]),geometries=geoms,flat_patches={'stone_centres':patches})


def preprocess_depth(depth):
    depth=torch.nan_to_num(depth,nan=DEPTH_FAR,posinf=DEPTH_FAR,neginf=DEPTH_FAR)
    depth=torch.where(depth>0,depth,DEPTH_FAR)
    return depth.clamp(DEPTH_NEAR,DEPTH_FAR)/DEPTH_FAR


def depth_observation(env,noise=False):
    depth=env.scene['front_depth'].data.depth.permute(0,3,1,2)
    image=preprocess_depth(depth)
    if noise:
        image=(image+torch.randn_like(image)*(.005/DEPTH_FAR)).clamp(DEPTH_NEAR/DEPTH_FAR,1.)
        image=torch.where(torch.rand_like(image)<.01,torch.ones_like(image),image)
    return image


def depth_history_observation(env,noise=False):
    image=depth_observation(env,noise)[:,0]
    if not hasattr(env,'_stones_depth_history'):
        history=image[:,None].expand(-1,DEPTH_HISTORY_LAGS[-1]+1,-1,-1).clone()
        env._stones_depth_history=history
        env._stones_depth_valid=torch.ones(env.num_envs,device=env.device,dtype=torch.bool)
        env._stones_depth_head=0
        env._stones_depth_step=env.common_step_counter
    history=env._stones_depth_history
    if env._stones_depth_step!=env.common_step_counter:
        env._stones_depth_head=(env._stones_depth_head+1)%history.shape[1]
        env._stones_depth_step=env.common_step_counter
        history[:,env._stones_depth_head]=image
    # Reset observations must never carry images from the previous episode.
    ids=(~env._stones_depth_valid).nonzero(as_tuple=True)[0]
    history[ids]=image[ids,None]
    env._stones_depth_valid[ids]=True
    return history[:,[(env._stones_depth_head-lag)%history.shape[1] for lag in DEPTH_HISTORY_LAGS]]


def goal_relative(env):
    """Training-only goal vector. Actor gets direction through velocity commands."""
    p=env.scene['robot'].data.root_link_pos_w-env.scene.env_origins
    return torch.stack((2.7-p[:,0],-p[:,1],-p[:,2]),1)


def course_state(env):
    if not hasattr(env,'_stones_state'):
        n=env.num_envs;dev=env.device
        env._stones_state=dict(visited=torch.zeros((n,6),dtype=torch.bool,device=dev),
            pulse=torch.zeros(n,device=dev),done=torch.zeros(n,dtype=torch.bool,device=dev),
            finish_pulse=torch.zeros(n,device=dev),
            best_distance=torch.full((n,),torch.inf,device=dev),
            order=torch.tensor([0,3,1,4,2,5],device=dev),env_idx=torch.arange(n,device=dev),
            # Default standing foot positions, not hip offsets or nominal wheel track.
            rc_waypoints=torch.tensor([[x-.4-.279,y-(.1697 if y>0 else -.1697)]
                                       for x,y in stone_layout(1.)[0]]+[[2.7,0.]],device=dev),
            approach=torch.zeros(n,device=dev),
            xy_contact=torch.zeros(n,dtype=torch.bool,device=dev),
            rejected_height=torch.zeros(n,dtype=torch.bool,device=dev),
            assisted=torch.zeros(n,dtype=torch.bool,device=dev),
            assist_probability=torch.tensor(.5,device=dev),
            assist_right_one_ema=torch.zeros((),device=dev),
            assist_samples=torch.zeros((),dtype=torch.long,device=dev),
            wins=torch.zeros(n,device=dev),losses=torch.zeros(n,device=dev),step=-1)
    return env._stones_state


def course_progress_observation(env):
    return course_state(env)['visited'].float()


def stone_parameters(env):
    terrain=env.scene.terrain;g=terrain.cfg.terrain_generator
    fixed=next(iter(g.sub_terrains.values())).fixed_difficulty
    d=torch.full_like(terrain.terrain_levels,float(fixed),dtype=torch.float32) if fixed is not None else terrain.terrain_levels.float()/max(g.num_rows-1,1)
    return .5-.3*d,.02+.08*d


def rc_size_curriculum_enabled(env):
    gen=env.scene.terrain.cfg.terrain_generator
    return next(iter(gen.sub_terrains.values())).rc_size_curriculum


def stone_back_extensions(env,size):
    if not rc_size_curriculum_enabled(env):
        return torch.zeros_like(size[:,None])
    levels=env.scene.terrain.terrain_levels
    back=size.new_tensor(RC27_BACK_EXTENSIONS)[levels]
    return torch.cat((back[:,None]*(RC27_FIRST_BACK_LIMIT/RC27_BACK_EXTENSIONS[0]),
                      back[:,None].expand(-1,5)),dim=1)


def wheel_state(env):
    robot=env.scene['robot']
    ids,_=robot.find_bodies(('FR_foot','FL_foot','RR_foot','RL_foot'),preserve_order=True)
    pos=robot.data.body_link_pos_w[:,ids]-env.scene.env_origins[:,None,:]
    contact=(env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs,4,-1)>0).any(-1)
    return pos,contact


def update_course(env):
    state=course_state(env)
    if state['step']==env.common_step_counter:return state
    state['step']=env.common_step_counter
    pos,contact=wheel_state(env);size,_=stone_parameters(env)
    terrain=env.scene.terrain
    patches=getattr(terrain,'flat_patches',{}).get('stone_centres')
    if patches is not None:
        centres=patches[terrain.terrain_levels,terrain.terrain_types,:6,:2]-env.scene.env_origins[:,None,:2]
    else:
        centres=torch.tensor([[x-.4,y] for x,y in stone_layout(1.)[0]],device=env.device)[None].expand(env.num_envs,-1,-1)
    xy=pos[:,:,:2,None].transpose(2,3)-centres[:,None,:,:]
    back=stone_back_extensions(env,size)[:,None,:]
    half=size[:,None,None]/2-.005
    on_stone=((xy[...,0]>-half-back)&(xy[...,0]<half)&(xy[...,1].abs()<half))
    _,height=stone_parameters(env)
    tolerance=torch.minimum(torch.full_like(height,.03),height*.4)
    on_top=(pos[:,:,2]-.097).abs()<tolerance[:,None]
    # Layout stores the left row first. Traverse in increasing course X.
    order=state['order']
    target_step=state['visited'].sum(1)
    target=order[target_step.clamp_max(5)]
    # Wheel order is FR, FL, RR, RL. Lead with the front wheel on the target side.
    lead=(target<3).long()
    env_idx=state['env_idx']
    landed=(on_stone&contact[:,:,None]&on_top[:,:,None])[env_idx,lead,target]
    advance=landed&(target_step<6)
    state['visited'][env_idx,target]|=advance
    state['pulse']=advance.float()
    robot=env.scene['robot'];upright=-robot.data.projected_gravity_b[:,2]>.8
    # All wheels must reach the exit deck; ground-level bypasses cannot finish.
    at_exit=((pos[:,:,0]>2.3).all(1)&(pos[:,:,0]<3.1).all(1)&(pos[:,:,1].abs()<.37).all(1)
             &on_top.all(1)&contact.all(1)&upright&state['visited'].all(1))
    # Score only new closest approaches. Rebase when the set of targets changes.
    inset=size[:,None,None]/2-.015
    gap=torch.stack((torch.maximum(xy[...,0],-xy[...,0]-back)-inset,
                     xy[...,1].abs()-inset),dim=-1).clamp_min(0.)
    distance=gap[env_idx,lead,target].norm(dim=1)
    root=robot.data.root_link_pos_w-env.scene.env_origins
    exit_delta=root.new_tensor([2.7,0.])-root[:,:2]
    exit_distance=exit_delta.norm(dim=1)
    distance=torch.where(state['visited'].all(1),exit_distance,distance)
    best=state['best_distance']
    rebase=~torch.isfinite(best)|advance
    command=env.command_manager.get_command('twist')[:,0]
    active=(command>.05)&~state['done']&~rebase
    # Other wheels should still support the body while the lead wheel advances.
    supporting=contact&on_top
    other_support=supporting.sum(1)-supporting[env_idx,lead].long()
    support_scale=(other_support.float()*.5).clamp(max=1.)
    support_scale=torch.where(target_step==6,1.,support_scale)
    state['approach']=torch.where(active,(best-distance).clamp(0.,.04)*support_scale,0.)
    state['best_distance']=torch.where(rebase,distance,torch.minimum(best,distance))
    state["best_distance"].masked_fill_(advance,torch.inf)
    xy_contact=on_stone&contact[:,:,None]
    state['xy_contact']=(xy_contact.any((1,2)))
    state['rejected_height']=(xy_contact&~on_top[:,:,None]).any((1,2))
    newly_done=at_exit&~state['done']
    state['done']|=newly_done;state['finish_pulse']=newly_done.float()
    return state


def _parkour_goal_delta(env):
    state=course_state(env)
    step=state['visited'].sum(1)
    target=torch.where(step<6,state['order'][step.clamp_max(5)],6)
    robot=env.scene['robot']
    root=robot.data.root_link_pos_w-env.scene.env_origins
    return state['rc_waypoints'][target]-root[:,:2]


def parkour_goal_observation(env):
    delta=_parkour_goal_delta(env)
    yaw=env.scene['robot'].data.heading_w
    c,s=yaw.cos(),yaw.sin()
    return torch.stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1]),dim=1)


def parkour_goal_velocity(env):
    state=update_course(env)
    delta=_parkour_goal_delta(env)
    direction=delta/delta.norm(dim=1,keepdim=True).clamp_min(.02)
    velocity=env.scene['robot'].data.root_link_lin_vel_w[:,:2]
    cmd=env.command_manager.get_command('twist')[:,0]
    score=((direction*velocity).sum(1)/cmd.clamp_min(.05)).clamp(-1.,1.)
    # After success the commanded forward motion still has a tracking signal,
    # so continuing onto the floor does not rely only on wheel-speed tracking.
    forward=env.scene['robot'].data.root_link_lin_vel_b[:,0]
    after_finish=torch.exp(-((forward-cmd)/.19).square())
    return torch.where(state['done'],after_finish,torch.where(cmd>.05,score,0.))


def parkour_goal_yaw(env):
    state=update_course(env)
    delta=_parkour_goal_delta(env)
    # A waypoint is a guide for a wheel landing, not a turn-around instruction
    # when the chassis has passed its nominal position before the wheel lands.
    target=torch.atan2(delta[:,1],delta[:,0].clamp_min(.10))
    error=target-env.scene['robot'].data.heading_w
    score=torch.exp(-torch.atan2(error.sin(),error.cos()).abs())
    cmd=env.command_manager.get_command('twist')[:,0]
    return torch.where((cmd>.05)&~state['done'],score,0.)


def stone_contact_bonus(env):return update_course(env)['pulse']/env.step_dt

def stone_approach_bonus(env):return update_course(env)['approach']/env.step_dt

def stone_xy_contact(env):return update_course(env)['xy_contact'].float()

def stone_height_rejected(env):return update_course(env)['rejected_height'].float()

def finish_bonus(env):return update_course(env)['finish_pulse']/env.step_dt

def completed(env):
    state=update_course(env)
    official=~state['assisted']
    if rc_size_curriculum_enabled(env):
        official=official&(env.scene.terrain.terrain_levels==len(RC27_BACK_EXTENSIONS)-1)
    return (state['done']&official).float()

def stones_visited(env):return course_state(env)['visited'].sum(1).float()


def ground_failure(env):
    pos,contact=wheel_state(env)
    # A wheel may not roll on the lower floor to circumvent the stepping stones.
    _,height=stone_parameters(env)
    threshold=(height*.55).clamp(.008,.045)
    floor_contact=contact&(pos[:,:,2]-.097 < -threshold[:,None])
    return floor_contact.any(1)&(env.episode_length_buf*env.step_dt>.75)&~course_state(env)['done']


def boundary(env):
    p=env.scene['robot'].data.root_link_pos_w-env.scene.env_origins
    return (p[:,0]<-.65)|(p[:,0]>3.4)|(p[:,1].abs()>.65)


class StonesCommand(UniformVelocityCommand):
    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        self.vel_command_b[env_ids,0]=torch.empty(len(env_ids),device=self.device).uniform_(.15,.35)
        self.vel_command_b[env_ids,1:]=0
        self.is_standing_env[env_ids]=False;self.is_world_env[env_ids]=False;self.is_heading_env[env_ids]=False

@dataclass(kw_only=True)
class StonesCommandCfg(UniformVelocityCommandCfg):
    def build(self,env):return StonesCommand(self,env)


def reset(env,env_ids,pose_range,velocity_range,asset_cfg=SceneEntityCfg('robot')):
    reset_root_state_uniform(env,env_ids,pose_range,velocity_range,asset_cfg)
    if hasattr(env,'_stones_depth_valid'):
        env._stones_depth_valid[env_ids]=False
    if hasattr(env,'_stones_state'):
        state=env._stones_state
        for k in ('visited','pulse','done','finish_pulse','approach','xy_contact','rejected_height','assisted'):state[k][env_ids]=0
        state['best_distance'][env_ids]=torch.inf


def curriculum(env,env_ids):
    state=course_state(env);success=state['done'][env_ids]
    failure=(env.termination_manager.terminated[env_ids]|(env.episode_length_buf[env_ids]*env.step_dt>=10))&~success
    state['wins'][env_ids]=torch.where(success,state['wins'][env_ids]+1,torch.where(failure,0.,state['wins'][env_ids]))
    state['losses'][env_ids]=torch.where(failure,state['losses'][env_ids]+1,torch.where(success,0.,state['losses'][env_ids]))
    terrain=env.scene.terrain;levels=terrain.terrain_levels[env_ids];top=terrain.cfg.terrain_generator.num_rows-1
    up=state['wins'][env_ids]>=2;down=state['losses'][env_ids]>=3
    terrain.update_env_origins(env_ids,up&(levels<top),down&(levels>0))
    state['wins'][env_ids]=torch.where(up,0.,state['wins'][env_ids]);state['losses'][env_ids]=torch.where(down,0.,state['losses'][env_ids])
    env.extras['log']['Stones/completed_at_reset']=success.float().mean()
    env.extras['log']['Stones/visited_at_reset']=state['visited'][env_ids].sum(1).float().mean()
    size,height=stone_parameters(env)
    env.extras['log']['Stones/mean_stone_size_m']=size.mean();env.extras['log']['Stones/mean_height_m']=height.mean()
    return terrain.terrain_levels.float().mean()


# IK solution on the RC27 scene, in FR, FL, RR, RL order, relative to the entry origin.
RC27_RIGHT_ONE_START = (.193999, 0., .466069)
RC27_RIGHT_ONE_JOINTS = (
    .000871, .892003, -1.093811, -.035656, -.357356, 1.172042,
    -.000859, -.581232, 1.270525, .000859, .581232, -1.270525,
)


def reset_rc27_right_one(env,env_ids):
    """Mix a supported left-one start into Teacher training; do not move the terrain."""
    state=course_state(env)
    ids=env_ids[torch.rand(len(env_ids),device=env.device)<state['assist_probability']]
    state['assisted'][ids]=True
    state['visited'][ids,0]=True  # Start at the next target; no left-one reward pulse.
    robot=env.scene['robot']
    root=env.scene.env_origins.new_zeros((len(ids),13))
    root[:,:3]=env.scene.env_origins[ids]+root.new_tensor(RC27_RIGHT_ONE_START)
    root[:,3]=1.
    robot.write_root_state_to_sim(root,env_ids=ids)
    names=tuple(f'{leg}_{joint}_joint' for leg in ('FR','FL','RR','RL')
                for joint in ('hip','thigh','calf'))
    joint_ids,_=robot.find_joints(names,preserve_order=True)
    q=root.new_tensor(RC27_RIGHT_ONE_JOINTS).expand(len(ids),-1)
    robot.write_joint_state_to_sim(q,torch.zeros_like(q),joint_ids=joint_ids,env_ids=ids)


def rc27_start_curriculum(env,env_ids):
    """Reduce the assisted share as the assisted right-one landing rate improves."""
    state=course_state(env)
    assisted=state['assisted'][env_ids]
    valid=(env.episode_length_buf[env_ids]>0)
    assisted=assisted&valid
    terrain=env.scene.terrain
    levels=terrain.terrain_levels[env_ids]
    top=len(RC27_BACK_EXTENSIONS)-1
    final=levels==top
    official=valid&~state['assisted'][env_ids]&final
    assisted_final=assisted&final
    n=assisted_final.sum()
    landed=state['visited'][env_ids,3]
    batch_rate=(landed&assisted_final).sum()/n.clamp_min(1)
    alpha=1.-torch.exp(-n.float()/256.)
    state['assist_right_one_ema'].lerp_(batch_rate,alpha)
    state['assist_samples']+=n
    ema=state['assist_right_one_ema']
    # 50% at start, then taper to 0% as assisted landing rises from 50% to 80%.
    fraction=.5*((.8-ema)/.3).clamp(0.,1.)
    probability=torch.where(state['assist_samples']>=256,fraction,.5)
    state['assist_probability'].copy_(torch.minimum(state['assist_probability'],probability))
    visited=state['visited'][env_ids].sum(1)
    passed=valid&torch.where(final,state['done'][env_ids],visited>=levels+2)
    failed=valid&~passed
    wins=state['wins'][env_ids]
    losses=state['losses'][env_ids]
    wins=torch.where(passed,wins+1,torch.where(failed,0.,wins))
    losses=torch.where(failed,losses+1,torch.where(passed,0.,losses))
    up=(wins>=2)&~final
    down=(losses>=3)&(levels>0)
    terrain.update_env_origins(env_ids,up,down)
    state['wins'][env_ids]=torch.where(up,0.,wins)
    state['losses'][env_ids]=torch.where(down,0.,losses)
    assisted_count=assisted.sum()
    return dict(terrain_level=terrain.terrain_levels.float().mean(),
                rc_terrain_fraction=(terrain.terrain_levels==top).float().mean(),
                assisted_right_one_rate=(landed&assisted).sum()/assisted_count.clamp_min(1),
                assisted_fraction=state['assist_probability'].clone(),
                assisted_right_one_ema=ema.clone(),
                assisted_resets=assisted_count.float(),
                assisted_rc_resets=n.float(),
                standard_resets=official.sum().float(),
                standard_completion=(state['done'][env_ids]&official).sum()/official.sum().clamp_min(1))
