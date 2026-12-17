"""Dog27 Parkour reward terms, in training and audit order."""

import math

import torch
from mjlab.managers.reward_manager import RewardTermCfg

from ..base.mdp.rewards import variable_posture
from ..robot.dog27_constants import DOG27_LEG_JOINT_NAMES
from ..terrains import PARKOUR
from ..terrains.task import selected
from . import contacts
from .commands import flat
from .control import HEIGHT
from .obstacles import landing, state


def rolling_score(vel, cmd, contact, radius, track, std):
    signs = vel.new_tensor([1.0, -1.0, 1.0, -1.0])
    target = (cmd[:, :1] + 0.5 * track * signs * cmd[:, 2:3]) / radius
    squared = (vel * signs - target).square()
    # Average over four slots so lifting a poorly tracking wheel cannot raise the score.
    return (torch.exp(-squared / std**2) * contact).mean(1)


def rolling(
    env, command_name, wheel_radius, wheel_track, std, lateral_fade_speed, asset_cfg
):
    state = landing(env)
    cmd = env.command_manager.get_command(command_name)
    vel = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    score = rolling_score(vel, cmd, state.contacts, wheel_radius, wheel_track, std)
    lateral = (1 - cmd[:, 1].abs() / lateral_fade_speed).clamp_min(0)
    return score * lateral * (1 - state.allowance)


def cheat(env):
    return (
        selected(env, PARKOUR) & (env.scene["robot"].data.heading_w.abs() > 0.8)
    ).float()


def ascent(env):
    return landing(env).ascent


def crossing(env):
    return landing(env).crossing


def recovery(env):
    data = env.scene["robot"].data
    vertical = (data.root_link_lin_vel_w[:, 2] / 0.35).square().clamp_max(1.0)
    angular = data.root_link_ang_vel_b[:, :2].square().sum(1).clamp_max(1.0)
    return (vertical + angular) * (landing(env).recovery > 0)


def posture(gravity, scale):
    gx, gy = gravity[:, :2].unbind(1)
    nose_up = (-gx).clamp(0, 1)
    excess = (nose_up.asin() - math.radians(70) * scale).clamp_min(0).sin()
    return gy.square() + gx.clamp_min(0).square() + excess.square()


def orientation(env, asset_cfg):
    return posture(
        env.scene[asset_cfg.name].data.projected_gravity_b, landing(env).pitch_scale
    )


def angular(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    wx, wy = data.root_link_ang_vel_w[:, :2].unbind(1)
    yaw = data.heading_w
    pitch = (wy * yaw.cos() - wx * yaw.sin()).abs()
    return (wx * yaw.cos() + wy * yaw.sin()).square() + (
        pitch - landing(env).allowance
    ).clamp_min(0).square()


def progress_term(env, field):
    return getattr(state(env), field)


def front_lift(env):
    return landing(env).lift


def modes(env):
    # Only soften posture constraints near real obstacles or supported height changes.
    if getattr(env, "_parkour_mode_step", None) == env.common_step_counter:
        return env._parkour_modes
    cmd = env.command_manager.get_command("twist")
    still = cmd.abs().amax(1) < 1e-5
    land = landing(env)
    uneven = (
        (land.bottom.amax(1) - land.bottom.amin(1) > 0.065)
        & land.contacts[:, :2].any(1)
        & land.contacts[:, 2:].any(1)
    )
    obstacle = (
        (~flat(env))
        & (cmd[:, :2].norm(dim=1) > 0.1)
        & ((land.allowance > 0) | uneven | (land.recovery > 0))
    )
    env._parkour_mode_step = env.common_step_counter
    env._parkour_modes = (still, obstacle)
    return env._parkour_modes


def tracking_credit(stall, practice, speed):
    # A stalled course should not pay full yaw, pose and instantaneous speed
    # bonuses while repeatedly covering the same ground. Preserve spin and stop.
    return 1.0 - 0.7 * stall * (~practice) * (speed > 0.1)


def credit(env):
    if getattr(env, "_parkour_credit_step", None) != env.common_step_counter:
        speed = env.command_manager.get_command("twist")[:, :2].norm(dim=1)
        env._parkour_credit = tracking_credit(state(env).stall, flat(env), speed)
        env._parkour_credit_step = env.common_step_counter
    return env._parkour_credit


def scale(env, stop, drive, cross):
    still, obstacle = modes(env)
    return torch.where(still, stop, torch.where(obstacle, cross, drive))


def velocity_terms(cmd, v, w, still, obstacle):
    """Never clip away tracking error, including in flight and on tall steps."""
    speed = cmd[:, :2].norm(dim=1)
    err = (cmd[:, :2] - v).square().sum(1)
    lin = torch.exp(-err / 0.25) * torch.where(
        still, 3.0, torch.where(obstacle, 1.5, 2.5)
    )
    yaw = torch.exp(-((w - cmd[:, 2]) / 0.5).square()) * torch.where(obstacle, 1.0, 2.0)
    margin = torch.where(obstacle, 0.25, torch.where(speed < 0.01, 0.02, 0.08))
    excess = (v.norm(dim=1) - speed - margin).clamp_min(0)
    # Pseudo-Huber: quadratic near the target, linear at high speeds.
    cost = 2 * ((1 + (excess / 0.5).square()).sqrt() - 1)
    return lin, yaw, cost


def velocity(env, index):
    if getattr(env, "_parkour_speed_step", None) != env.common_step_counter:
        d = env.scene["robot"].data
        env._parkour_speed_terms = velocity_terms(
            env.command_manager.get_command("twist"),
            d.root_link_lin_vel_b[:, :2],
            d.root_link_ang_vel_b[:, 2],
            *modes(env),
        )
        env._parkour_speed_step = env.common_step_counter
    value = env._parkour_speed_terms[index]
    return value if index == 2 else value * credit(env)


def default_cost(env, asset_cfg, command_name, command_threshold):
    del command_threshold
    d = env.scene[asset_cfg.name].data
    deviation = (
        d.joint_pos[:, asset_cfg.joint_ids]
        - d.default_joint_pos[:, asset_cfg.joint_ids]
    )
    zero = env.command_manager.get_command(command_name).abs().amax(1) < 1e-5
    return zero * 2 * ((1 + (deviation / 0.07).square()).sqrt() - 1).mean(1)


def wheels(env, **params):
    return rolling(env, **params) * scale(env, 0.5, 0.4, 0.1) * credit(env)


def progress_score(rate, cmd, actual, obstacle):
    speed = cmd.norm(dim=1)
    # No extra credit for overspeed. Lateral drift and wrong-way motion lose credit.
    quality = torch.exp(-(actual - cmd).square().sum(1) / 0.25)
    return torch.minimum(rate, speed) * quality * torch.where(obstacle, 1.5, 0.3)


def progress(env):
    cmd = env.command_manager.get_command("twist")[:, :2]
    v = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
    return progress_score(state(env).progress, cmd, v, modes(env)[1])


class Pose(variable_posture):
    def __call__(self, env, **kw):
        return super().__call__(env, **kw) * scale(env, 2.0, 1.5, 0.15) * credit(env)


def robust(x):
    return 2 * ((1 + x.square()).sqrt() - 1)


def flat_costs(height, delta, velocity, cmd):
    # Signed joint conventions mirror all three angles between left/right.
    pairs = delta.reshape(-1, 2, 2, 3)
    straight = (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.1)
    symmetry = robust(pairs.sum(2) / 0.22).mean((1, 2)) * straight
    return (
        robust((height - HEIGHT) / 0.075).clamp_max(4),
        robust(delta / 0.23).mean(1).clamp_max(5),
        robust(velocity / 3.0).mean(1).clamp_max(4),
        symmetry.clamp_max(4),
    )


def wheel_costs(raw, prev, older, age, cmd):
    # Penalize the request upstream of filtering so that the filter cannot
    # hide a policy alternating between large opposite targets.
    moving = (raw - prev).square().mean(1) * (age > 1)
    reverse = (-raw * prev).clamp_min(0).mean(1) * (age > 1)
    alternating = (raw - 2 * prev + older).square().mean(1) * (age > 2)
    idle = raw.square().mean(1) * (cmd.abs().amax(1) < 1e-5)
    return tuple(x.clamp_max(6.0) for x in (moving, reverse, alternating, idle))


def control_cost(env, index):
    if getattr(env, "_parkour_flat_step", None) != env.common_step_counter:
        robot = env.scene["robot"]
        if not hasattr(env, "_parkour_flat_ids"):
            env._parkour_flat_ids = robot.find_joints(
                DOG27_LEG_JOINT_NAMES, preserve_order=True
            )[0]
        ids = env._parkour_flat_ids
        d = robot.data
        cmd = env.command_manager.get_command("twist")
        height = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        penalties = flat_costs(
            height,
            d.joint_pos[:, ids] - d.default_joint_pos[:, ids],
            d.joint_vel[:, ids],
            cmd,
        )
        mask = flat(env)
        am = env.action_manager
        wheel = wheel_costs(
            am.action[:, 12:],
            am.prev_action[:, 12:],
            am.prev_prev_action[:, 12:],
            env.episode_length_buf,
            cmd,
        )
        env._parkour_flat_values = tuple(x * mask for x in penalties) + wheel
        env._parkour_flat_step = env.common_step_counter
    return env._parkour_flat_values[index]


CONTROL_TERMS = (
    ("flat_height_error", -2.0),
    ("flat_leg_deviation", -0.65),
    ("flat_leg_motion", -0.18),
    ("flat_asymmetry", -0.35),
    ("wheel_target_change", -0.15),
    ("wheel_target_reversal", -0.45),
    ("wheel_target_acceleration", -0.08),
    ("idle_wheel_target", -0.65),
)


def configure(cfg):
    rewards = cfg.rewards
    rewards["action_rate_l2"].weight = -0.01
    rewards["is_terminated"].weight = -100.0
    rewards["body_orientation_l2"].func = orientation
    rewards["body_ang_vel"].func = angular
    rewards["stuck"] = RewardTermCfg(
        func=progress_term, weight=-2.0, params={"field": "stall"}
    )
    rewards["cheat"] = RewardTermCfg(func=cheat, weight=-1.0)
    rewards["gap_crossing"] = RewardTermCfg(func=crossing, weight=2.0)
    rewards["gap_landing_recovery"] = RewardTermCfg(func=recovery, weight=-1.0)
    rewards["platform_ascent"] = RewardTermCfg(func=ascent, weight=1.0)
    rewards["forward_progress"] = RewardTermCfg(func=progress, weight=1.0)
    rewards["sustained_reverse"] = RewardTermCfg(
        func=progress_term, weight=-0.5, params={"field": "reverse"}
    )
    rewards["stair_rise"] = RewardTermCfg(
        func=progress_term, weight=2.0, params={"field": "rise"}
    )
    rewards["front_lift"] = RewardTermCfg(func=front_lift, weight=0.3)
    for index, key in enumerate(
        ("track_linear_velocity", "track_angular_velocity", "overspeed")
    ):
        rewards[key] = RewardTermCfg(
            func=velocity, params={"index": index}, weight=-1.0 if index == 2 else 1.0
        )
    rewards["pose"].func = Pose
    rewards["pose"].weight = 1.0
    rewards["stand_still"].func = default_cost
    rewards["stand_still"].weight = -0.35
    rewards["wheel_roll_tracking"].func = wheels
    rewards["wheel_roll_tracking"].weight = 1.0
    for terms, func in (
        (contacts.TERMS, contacts.measure),
        (CONTROL_TERMS, control_cost),
    ):
        for i, (name, weight) in enumerate(terms):
            rewards[name] = RewardTermCfg(func=func, weight=weight, params={"index": i})
