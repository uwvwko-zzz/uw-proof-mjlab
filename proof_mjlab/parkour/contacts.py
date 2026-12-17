"""Wheel contact, descent and idle costs. No extra policy inputs."""

from dataclasses import replace

import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg

from ..robot.dog27_constants import DOG27_LEG_JOINT_NAMES, DOG27_WHEEL_JOINT_NAMES
from .obstacles import landing


def solid_platforms(gen):
    for tile in gen.sub_terrains.values():
        if tile.name in ("climb", "hurdle"):
            tile.solid_walls = True


def contacts(cfg):
    # Record all four substeps; a stair-edge strike can end before the next action.
    ground = ContactMatch(mode="body", pattern="terrain")

    def sensor(name, mode, pattern):
        return ContactSensorCfg(
            name=name,
            primary=ContactMatch(mode=mode, pattern=pattern, entity="robot"),
            secondary=ground,
            fields=("force",),
            reduce="netforce",
            num_slots=1,
            history_length=cfg.decimation,
        )

    cfg.scene.sensors = tuple(
        replace(c, history_length=cfg.decimation)
        if c.name == "wheel_ground_contact"
        else c
        for c in cfg.scene.sensors
    ) + (
        sensor("leg_ground", "body", r".*_(thigh|calf)"),
        sensor("knee_ground", "geom", ("RR_thigh_2_collision", "RL_thigh_2_collision")),
    )


def idle_costs(cmd, legs, wheels, action, prev, older, age):
    still = cmd.abs().amax(1) < 1e-5
    # Bounded penalties keep one impact from dominating the whole trajectory.
    wheel = (wheels / 5.0).square().mean(1).clamp_max(4)
    leg = (legs / 2.0).square().mean(1).clamp_max(4)
    diff = (action - 2 * prev + older).square()
    # Separate normalizations for positions and wheel velocities.
    accel = (diff[:, :12].mean(1) + diff[:, 12:].mean(1)).clamp_max(8)
    return wheel * still, leg * still, accel * still * (age > 2)


def contact_costs(leg_force, knee_force, knee_vel, wheel_force, descending, clearance):
    # Force history [world, body, substep, xyz]. Penalize contact duration
    # as well as sliding, with a dead band for very light touches.
    leg = (leg_force.norm(dim=-1) - 3.0).div(20.0).clamp(0, 1).amax(1).mean(1)
    load = (knee_force.norm(dim=-1) - 3.0).div(20.0).clamp(0, 1).mean(2)
    knee = load.sum(1)
    drag = (load * knee_vel[:, :, :2].norm(dim=-1).clamp_max(1.5)).sum(1)
    peak = wheel_force[:, :, :, 2].abs().amax((1, 2))
    impact = ((peak - 180.0) / 180.0).clamp(0, 2).square() * descending
    # Rear knee cylinder bottom above the upper wheel support plane.
    low = ((0.06 - clearance) / 0.06).clamp(0, 1).mean(1) * descending
    return leg, knee, drag, impact, low


class Costs:
    def __init__(self, env):
        robot = env.scene["robot"]
        self.legs = robot.find_joints(DOG27_LEG_JOINT_NAMES, preserve_order=True)[0]
        self.wheels = robot.find_joints(DOG27_WHEEL_JOINT_NAMES, preserve_order=True)[0]
        names = [n.split("/")[-1] for n in env.scene["knee_ground"].primary_names]
        if set(names) != {"RR_thigh_2_collision", "RL_thigh_2_collision"}:
            raise RuntimeError(f"Unexpected rear knee geometry: {names}")
        self.calves = robot.find_bodies(
            [n[:2] + "_calf" for n in names], preserve_order=True
        )[0]
        ids = robot.find_geoms(names, preserve_order=True)[0]
        self.knees = robot.indexing.geom_ids[ids]
        t = env.scene.terrain
        cols = list(t.cfg.terrain_generator.sub_terrains.values())
        self.down = torch.tensor(
            [c.name in ("stairs_30", "stairs_30_straight") for c in cols],
            device=env.device,
        )[t.terrain_types]
        self.step = -1

    def update(self, env):
        if self.step == env.common_step_counter:
            return self.values
        scene = env.scene
        d = scene["robot"].data
        am = env.action_manager
        idle = idle_costs(
            env.command_manager.get_command("twist"),
            d.joint_vel[:, self.legs],
            d.joint_vel[:, self.wheels],
            am.action,
            am.prev_action,
            am.prev_prev_action,
            env.episode_length_buf,
        )
        land = landing(env)
        z = land.bottom
        descending = self.down & (z[:, 2:].mean(1) - z[:, :2].mean(1) > 0.045)
        upper = z[:, 2:].amax(1) + scene.env_origins[:, 2]
        knee_bottom = d.data.geom_xpos[:, self.knees, 2] - 0.038
        collision = contact_costs(
            scene["leg_ground"].data.force_history,
            scene["knee_ground"].data.force_history,
            d.body_link_lin_vel_w[:, self.calves],
            scene["wheel_ground_contact"].data.force_history,
            descending,
            knee_bottom - upper[:, None],
        )
        self.values = idle + collision
        self.step = env.common_step_counter
        return self.values


def measure(env, index):
    if not hasattr(env, "_dog27_contact_costs"):
        env._dog27_contact_costs = Costs(env)
    return env._dog27_contact_costs.update(env)[index]


TERMS = (
    ("idle_wheel_speed", -0.65),
    ("idle_leg_speed", -0.35),
    ("idle_action_accel", -0.18),
    ("leg_contact", -0.6),
    ("rear_knee_contact", -1.25),
    ("rear_knee_drag", -1.0),
    ("down_step_impact", -0.65),
    ("down_knee_clearance", -0.7),
)
