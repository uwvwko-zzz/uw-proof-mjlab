"""Direction-aware stair and terrain-specific tracking curricula (v2)."""
import math
import torch
from .terrain_diagnostics import log_terrain_progress


def state_for(env):
    if not hasattr(env, '_performance_course'):
        n=env.num_envs;device=env.device
        zeros=lambda:torch.zeros(n,device=device)
        env._performance_course=dict(valid=zeros(),good=zeros(),age=zeros(),upright=zeros(),elapsed=zeros(),
            previous_command=torch.full((n,3),float('nan'),device=device),
            reference=torch.full((n,),float('nan'),device=device),steps=zeros(),hold=zeros(),attempt=zeros(),
            ascending=torch.zeros(n,dtype=torch.bool,device=device),
            down_reference=torch.full((n,),float('nan'),device=device),down_steps=zeros(),down_hold=zeros(),
            descending=torch.zeros(n,dtype=torch.bool,device=device),stall=zeros(),stall_peak=zeros(),
            vertical_anchor=torch.full((n,),float('nan'),device=device),
            filtered_error=torch.zeros((n,3),device=device),error_integral=torch.zeros((n,3),device=device),
            wins=zeros(),losses=zeros(),last_step=-1)
    return env._performance_course


def record_stair_steps(s, bottoms, height, stable, dt):
    """Count new all-wheel support levels, separately uphill and downhill.

    Initialise only on ground: spawn/landing must not count as a descent.
    After the first event, each direction retains its extreme support level,
    so oscillating across one step cannot farm three completed steps.
    """
    for reference, count_key, hold_key, started, support in (
        ('reference','steps','hold','ascending',bottoms.amin(1)),
        ('down_reference','down_steps','down_hold','descending',-bottoms.amax(1))):
        old=s[reference]
        initialized=torch.isfinite(old)
        old=torch.where(~initialized&stable,support,old)
        old=torch.where(stable&~s[started],torch.minimum(old,support),old)
        progress=support-old
        ready=stable&initialized&(progress>=.8*height)
        s[hold_key]=torch.where(ready,s[hold_key]+dt,torch.zeros_like(s[hold_key]))
        count=torch.floor(progress/height+.2).clamp_min(0)
        achieved=ready&(s[hold_key]>=.1)
        delta=torch.where(achieved,count,torch.zeros_like(count))
        s[count_key]+=delta
        s[reference]=torch.where(achieved,old+delta*height,old)
        s[started] |= achieved
        s[hold_key]=torch.where(achieved,torch.zeros_like(s[hold_key]),s[hold_key])


def update_stall(s, encounter, progressing, dt):
    """Only consecutive command-without-progress time is a stall."""
    s['stall']=torch.where(encounter&~progressing,s['stall']+dt,torch.zeros_like(s['stall']))
    s['stall_peak']=torch.maximum(s['stall_peak'],s['stall'])


def collect_performance(env):
    """Called after rewards, before reset; command is the one used this step."""
    s=state_for(env)
    if s['last_step']==env.common_step_counter:return s['steps'].clone()
    s['last_step']=env.common_step_counter
    robot=env.scene['robot'];command=env.command_manager.get_command('twist');dt=env.step_dt
    changed=(command-s['previous_command']).abs().amax(1)>1e-5
    changed |= ~torch.isfinite(s['previous_command']).all(1)
    s['age']=torch.where(changed,torch.zeros_like(s['age']),s['age']+dt)
    s['previous_command'].copy_(command)
    upright=-robot.data.projected_gravity_b[:,2]>.85
    error=(robot.data.root_link_lin_vel_b[:,:2]-command[:,:2]).abs()
    yaw_error=(robot.data.root_link_ang_vel_b[:,2]-command[:,2]).abs()
    signed_error=torch.cat((robot.data.root_link_lin_vel_b[:,:2]-command[:,:2],
                            (robot.data.root_link_ang_vel_b[:,2]-command[:,2])[:,None]),1)
    alpha=1-math.exp(-dt/.2)
    s['filtered_error']=torch.where(changed[:,None],signed_error,
        s['filtered_error']+alpha*(signed_error-s['filtered_error']))
    valid=s['age']>=.5
    s['error_integral']+=s['filtered_error'].abs()*valid[:,None]*dt
    good=(error[:,0]<=.2)&(error[:,1]<=.15)&(yaw_error<=.25)&upright
    s['valid']+=valid*dt;s['good']+=(good&valid)*dt
    s['elapsed']+=dt;s['upright']+=upright*dt
    terrain=env.scene.terrain;generator=terrain.cfg.terrain_generator
    names=list(generator.sub_terrains)
    stairs=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    for name in ('pyramid_stairs','pyramid_stairs_inv'):
        if name in names:stairs |= terrain.terrain_types==names.index(name)
    ids,_=robot.find_bodies(('FR_foot','FL_foot','RR_foot','RL_foot'),preserve_order=True)
    bottoms=robot.data.body_link_pos_w[:,ids,2]-.097-env.scene.env_origins[:,2,None]
    support=bottoms.amin(1)
    contact=env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs,4,-1).amax(-1)>0
    difficulty=generator.difficulty_range[0]+(generator.difficulty_range[1]-generator.difficulty_range[0])*terrain.terrain_levels/max(generator.num_rows-1,1)
    # Both configured stair types share their height range.
    cfg=generator.sub_terrains['pyramid_stairs']
    height=cfg.step_height_range[0]+difficulty*(cfg.step_height_range[1]-cfg.step_height_range[0])
    # 20cm rise / 30cm tread is a 34-degree slope: allow climbing pitch.
    stair_upright=(-robot.data.projected_gravity_b[:,2]>.7)&(robot.data.projected_gravity_b[:,1].abs()<.35)
    stable=stairs&contact.all(1)&stair_upright
    record_stair_steps(s, bottoms, height, stable, dt)
    force=env.scene['wheel_ground_contact'].data.force.reshape(env.num_envs,4,-1,3).sum(2)
    obstructed=(force[:,:,:2].norm(dim=-1).amax(1)>20)&(robot.data.root_link_lin_vel_b[:,:2].norm(dim=1)<.1)
    approaching=command[:,:2].norm(dim=1)>.1
    encounter=stairs&approaching&((bottoms.amax(1)-support>.5*height)|obstructed)
    # Split support on a normal staircase is not itself a stall.
    projected_speed=(robot.data.root_link_lin_vel_b[:,:2]*command[:,:2]).sum(1)/command[:,:2].norm(dim=1).clamp_min(.01)
    anchor=s['vertical_anchor']
    anchor=torch.where(torch.isfinite(anchor),anchor,support)
    vertical_progress=(support-anchor).abs()>=.25*height
    s['vertical_anchor']=torch.where(vertical_progress,support,anchor)
    progressing=(projected_speed>.03)|vertical_progress
    update_stall(s,encounter,progressing,dt)
    if 'high_wall' in names:
        wall=terrain.terrain_types==names.index('high_wall')
        xs=torch.tensor([1.2,3.,4.8],device=env.device)
        relative=robot.data.body_link_pos_w[:,ids]-env.scene.env_origins[:,None,:]
        near=((relative[:,:,0,None]-xs).abs()<.25)&(relative[:,:,1,None].abs()<.5)
        encounter |= wall&near.any(-1).any(-1)&approaching
    s['attempt']+=encounter*dt
    return s['steps'].clone()


def outcome(valid, fraction, upright_fraction, failed, stairs, steps, attempted, wall, walls_done,
            rough=None, mean_error=None):
    """Pure classification for reproducible boundary tests."""
    ordinary=~(stairs|wall)
    tracking_success=ordinary&(valid>=5)&(fraction>=.8)&(upright_fraction>=.9)&~failed
    tracking_failure=ordinary&(failed|((valid>=5)&((fraction<.5)|(upright_fraction<.9))))
    if rough is not None:
        acceptable=(mean_error<=mean_error.new_tensor([.2,.15,.25])).all(1)
        excessive=(mean_error>mean_error.new_tensor([.35,.2625,.4375])).any(1)
        tracking_success=torch.where(rough,(valid>=5)&acceptable&(upright_fraction>=.9)&~failed,tracking_success)
        tracking_failure=torch.where(rough,failed|((valid>=5)&(excessive|(upright_fraction<.9))),tracking_failure)
    stair_success=stairs&(steps>=3)&~failed
    stair_failure=stairs&~stair_success&(failed|(attempted>=6))
    wall_success=wall&(walls_done>=2)&~failed
    wall_failure=wall&~wall_success&(failed|((attempted>=.5)&(valid>=5)))
    return tracking_success|stair_success|wall_success,tracking_failure|stair_failure|wall_failure


def performance_curriculum(env,env_ids,command_name='twist',asset_cfg=None,detailed_logs=True):
    del command_name,asset_cfg
    s=state_for(env);terrain=env.scene.terrain;g=terrain.cfg.terrain_generator
    names=list(g.sub_terrains);types=terrain.terrain_types[env_ids]
    before=terrain.terrain_levels[env_ids].clone()
    stairs=torch.zeros_like(types,dtype=torch.bool)
    for name in ('pyramid_stairs','pyramid_stairs_inv'):
        if name in names:stairs |= types==names.index(name)
    wall=types==names.index('high_wall') if 'high_wall' in names else torch.zeros_like(stairs)
    done=torch.zeros(len(env_ids),device=env.device);attempted=s['attempt'][env_ids].clone()
    if hasattr(env,'_wall_progress'):
        progress=env._wall_progress;done=progress['done'][env_ids].sum(1)
        # Any wheel reaching the crossing plane is an actual wall attempt.
        wall_attempt=progress['passed'][env_ids].any(-1).any(-1)|progress['invalid'][env_ids].any(-1)
        attempted=torch.where(wall,torch.maximum(attempted,wall_attempt.float()),attempted)
    # Pyramid starts on top (downstairs); inverted pyramid starts at the bottom.
    down_type=types==names.index('pyramid_stairs') if 'pyramid_stairs' in names else torch.zeros_like(stairs)
    qualified_steps=torch.where(down_type,s['down_steps'][env_ids],s['steps'][env_ids])
    attempted=torch.where(stairs,s['stall_peak'][env_ids],attempted)
    rough=types==names.index('random_rough') if 'random_rough' in names else torch.zeros_like(stairs)
    mean_error=s['error_integral'][env_ids]/s['valid'][env_ids,None].clamp_min(.001)
    failed=env.termination_manager.terminated[env_ids]
    fraction=s['good'][env_ids]/s['valid'][env_ids].clamp_min(.001)
    upright=s['upright'][env_ids]/s['elapsed'][env_ids].clamp_min(.001)
    success,failure=outcome(s['valid'][env_ids],fraction,upright,failed,stairs,qualified_steps,attempted,wall,done,rough,mean_error)
    # Neutral episodes do not change streaks; opposite outcomes clear the other streak.
    s['wins'][env_ids]=torch.where(success,s['wins'][env_ids]+1,torch.where(failure,0.,s['wins'][env_ids]))
    s['losses'][env_ids]=torch.where(failure,s['losses'][env_ids]+1,torch.where(success,0.,s['losses'][env_ids]))
    up=s['wins'][env_ids]>=2;down=s['losses'][env_ids]>=3
    # Clamp instead of randomly redistributing mastered maximum-level environments.
    terrain.update_env_origins(env_ids,up&(before<g.num_rows-1),down&(before>0))
    s['wins'][env_ids]=torch.where(up,0.,s['wins'][env_ids]);s['losses'][env_ids]=torch.where(down,0.,s['losses'][env_ids])
    if not detailed_logs:
        return terrain.terrain_levels.float().mean()
    if not hasattr(env,'_course_outcomes'):
        env._course_outcomes=torch.zeros((len(names),11),device=env.device)
    reasons=torch.stack((success,failure,~(success|failure),failed,
        ~(stairs|wall)&(s['valid'][env_ids]<5),stairs&(attempted<6)&(qualified_steps<3)&~failed,
        wall&(attempted<.5)&~failed,
        ~(stairs|wall)&(s['valid'][env_ids]>=5)&torch.where(rough,(mean_error>mean_error.new_tensor([.35,.2625,.4375])).any(1),fraction<.5),
        ~(stairs|wall)&(s['valid'][env_ids]>=5)&(upright<.9),
        stairs&(attempted>=6)&(qualified_steps<3)&~failed,
        wall&(attempted>=.5)&(done<2)&(s['valid'][env_ids]>=5)&~failed),1).float()
    env._course_outcomes.index_add_(0,types,reasons)
    for i,name in enumerate(names):
        total=env._course_outcomes[i,:3].sum().clamp_min(1)
        for j,key in enumerate(('success','failure','unassessed','terminated','tracking_insufficient_time','stairs_no_qualified_progress','wall_not_attempted','tracking_error','upright_time_low','stairs_stalled','wall_incomplete')):
            env.extras['log'][f'Course/{name}/{key}_fraction_total']=env._course_outcomes[i,j]/total
        selected=(types==i).float();den=selected.sum().clamp_min(1)
        env.extras['log'][f'Course/{name}/up_steps_at_reset']=(s['steps'][env_ids]*selected).sum()/den
        env.extras['log'][f'Course/{name}/down_steps_at_reset']=(s['down_steps'][env_ids]*selected).sum()/den
        env.extras['log'][f'Course/{name}/max_continuous_stall_s_at_reset']=(s['stall_peak'][env_ids]*selected).sum()/den
        for j,key in enumerate(('vx','vy','yaw')):
            env.extras['log'][f'Course/{name}/filtered_{key}_mae_at_reset']=(mean_error[:,j]*selected).sum()/den
    log_terrain_progress(env,env_ids,before)
    walls=terrain.terrain_types==names.index('high_wall') if 'high_wall' in names else torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    heights=.05+.25*terrain.terrain_levels/max(g.num_rows-1,1)
    env.extras['log']['Curriculum/wall_height_m']=(heights*walls).sum()/walls.sum().clamp_min(1)
    return terrain.terrain_levels.float().mean()


def reset_performance(env,env_ids):
    if not hasattr(env,'_performance_course'):return
    s=env._performance_course
    for key in ('valid','good','age','upright','elapsed','steps','hold','attempt','ascending','down_steps','down_hold','descending','stall','stall_peak','filtered_error','error_integral'):s[key][env_ids]=0
    for key in ('reference','down_reference','vertical_anchor','previous_command'):s[key][env_ids]=float('nan')
