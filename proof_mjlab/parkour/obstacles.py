"""Per-environment landing milestones and forward progress."""

import torch

from ..locomotion.mdp.wheel_geometry import wheel_geometry
from ..terrains import FORWARD


def target_table(cfg, device):
    cols = list(cfg.sub_terrains.values())
    count = max(len(t) for c in cols for t in c.targets.values())
    table = torch.zeros(cfg.num_rows, len(cols), count, 5)
    for j, col in enumerate(cols):
        if col.name not in ("climb", "gap", "stairs_inv_high_straight"):
            continue
        for i in range(cfg.num_rows):
            targets = col.targets[i]
            if not targets:
                raise ValueError(f"Missing {col.name} geometry at row {i}")
            table[i, j, : len(targets)] = torch.tensor(targets)
    return table.to(device)


def milestones(top, inside, upright, climb, gap, front, rear, hold, done, dt):
    """Require sustained four-wheel support and reward each landing only once."""
    f = climb & top[:, :, :2].all(-1) & ~front
    r = climb & (front | f) & top[:, :, 2:].all(-1) & ~rear
    stable = top.all(-1) & inside.all(-1) & upright[:, None]
    hold = torch.where(stable, hold + 1, 0)
    pulse = ~done & ((gap & (hold >= 3)) | (climb & (hold >= round(0.10 / dt))))
    return f, r, hold, pulse


class Landings:
    def __init__(self, env):
        terrain = env.scene.terrain
        cfg = terrain.cfg.terrain_generator
        self.table = target_table(cfg, env.device)
        names = [c.name for c in cfg.sub_terrains.values()]
        self.gap = torch.tensor([n == "gap" for n in names], device=env.device)[
            terrain.terrain_types
        ]
        self.climb = torch.tensor([n == "climb" for n in names], device=env.device)[
            terrain.terrain_types
        ]
        self.high = torch.tensor(
            [n == "stairs_inv_high_straight" for n in names], device=env.device
        )[terrain.terrain_types]
        self.climb |= self.high
        order = env.scene["wheel_ground_contact"].primary_names
        self.ids = [
            next(i for i, n in enumerate(order) if n.split("/")[-1] == leg + "_foot")
            for leg in ("FR", "FL", "RR", "RL")
        ]
        self.hold = torch.zeros(env.num_envs, self.table.size(2), device=env.device)
        self.done = self.hold.bool()
        self.front = self.hold.bool()
        self.rear = self.hold.bool()
        self.lifted = self.hold.bool()
        self.recovery = torch.zeros(env.num_envs, device=env.device)
        self.step = -1

    def update(self, env):
        if self.step == env.common_step_counter:
            return self
        self.step = env.common_step_counter
        fresh = env.episode_length_buf <= 1
        for val in (self.hold, self.done, self.front, self.rear, self.lifted):
            val.masked_fill_(fresh[:, None], 0)
        self.recovery.masked_fill_(fresh, 0)
        t = env.scene.terrain
        start, end, cy, half, h = self.table[t.terrain_levels, t.terrain_types].unbind(
            -1
        )
        active = end > start
        pos, _, _, _, bottom = wheel_geometry(env)
        x, y = pos[:, None, :, 0], pos[:, None, :, 1]
        # Target heights use the tile datum. Wheel coordinates use the spawn datum.
        z = bottom + env.scene.env_origins[:, 2:3]
        contacts = (
            env.scene["wheel_ground_contact"]
            .data.found.reshape(env.num_envs, 4, -1)
            .gt(0)
            .any(-1)[:, self.ids]
        )
        self.contacts = contacts
        inside = (
            (x > start[:, :, None] + 0.04)
            & (x < end[:, :, None])
            & ((y - cy[:, :, None]).abs() < half[:, :, None])
        )
        top = (
            inside
            & contacts[:, None, :]
            & ((z[:, None, :] - h[:, :, None]).abs() < 0.06)
        )
        data = env.scene["robot"].data
        upright = -data.projected_gravity_b[:, 2] > 0.8
        climb = active & self.climb[:, None]
        gap = active & self.gap[:, None]
        f, r, self.hold, pulse = milestones(
            top,
            inside,
            upright,
            climb,
            gap,
            self.front,
            self.rear,
            self.hold,
            self.done,
            env.step_dt,
        )
        self.front |= f
        self.rear |= r
        self.done |= pulse
        self.crossing = (pulse & gap).float().sum(1) / env.step_dt
        self.recovery = torch.where(
            self.crossing > 0, 0.30, (self.recovery - env.step_dt).clamp_min(0.0)
        )
        near = (x[:, :, :2].amax(-1) >= start - 0.4) & (
            x[:, :, 2:].amin(-1) < start + 0.06
        )
        approaching = near & climb & ~self.done & (data.heading_w.abs() < 0.8)[:, None]
        self.bottom = bottom
        # Each high step is measured from the previous tread, not sea level.
        previous = torch.cat((env.scene.env_origins[:, 2:3], h[:, :-1]), dim=1)
        base = torch.where(self.high[:, None], previous, env.scene.env_origins[:, 2:3])
        rise = (h - base).clamp_min(0)
        ready = z[:, :2].amin(1)[:, None] >= base + 0.45 * rise
        aligned = (y[:, :, :2] - cy[:, :, None]).abs().amax(-1) < half
        lift = (
            approaching
            & aligned
            & ready
            & ~self.lifted
            & upright[:, None]
            & (x[:, :, :2].amin(-1) > start - 0.4)
            & (x[:, :, :2].amax(-1) < end)
            & contacts[:, 2:].any(1)[:, None]
        )
        self.lifted |= lift | self.front
        self.lift = lift.float().sum(1) / env.step_dt
        self.ascent = (f.float() + 1.5 * r.float() + 3 * (pulse & climb).float()).sum(
            1
        ) / env.step_dt
        self.allowance = (approaching * (rise / 0.45).clamp(0, 1)).amax(1)
        self.pitch_scale = (approaching * (rise / 0.75).clamp(0, 1)).amax(1)
        return self


def landing(env):
    if not hasattr(env, "_dog27_landings"):
        env._dog27_landings = Landings(env)
    return env._dog27_landings.update(env)


class Progress:
    """Track one frontier per straight course or free-direction command segment."""

    def __init__(self, straight, stairs, dt):
        self.straight, self.stairs, self.dt = straight, stairs, dt
        z = torch.zeros_like(straight, dtype=torch.float)
        self.direction = z[:, None].repeat(1, 2)
        self.last = self.direction.clone()
        self.best = z.clone()
        self.height = z.clone()
        self.back_time = z.clone()
        self.age = z.long()
        self.window = max(1, round(1.2 / dt))
        self.history = z.repeat(self.window, 1)
        self.index = 0
        self.step = -1

    def update(self, xy, yaw, cmd, fresh, support, upright):
        speed = cmd.norm(dim=1)
        active = speed > 0.1
        c, s = yaw.cos(), yaw.sin()
        x, y = cmd.unbind(1)
        direction = torch.stack((c * x - s * y, s * x + c * y), 1) / speed[
            :, None
        ].clamp_min(0.1)
        direction[:, 0] = torch.where(self.straight, 1.0, direction[:, 0])
        direction[:, 1] = torch.where(self.straight, 0.0, direction[:, 1])
        # A turn or a pause starts a new segment on omnidirectional terrain.
        changed = (self.direction * direction).sum(1) < 0.5
        segment = fresh | (changed & ~self.straight)
        self.direction = torch.where(segment[:, None], direction, self.direction)
        pos = (xy * self.direction).sum(1)
        prev = (self.last * self.direction).sum(1)
        self.last = xy.clone()
        old = torch.where(segment, pos, self.best)
        self.best = torch.maximum(pos, old)
        gain = (self.best - old).clamp_min(0)
        self.progress = (gain / self.dt).minimum(1.3 * speed) * active * upright
        # The ring stores historical maxima. Returning to an old position
        # does not count as progress, even if instantaneous speed is high.
        self.age = torch.where(segment | ~active, 0, self.age + 1)
        recent = self.best - self.history[self.index]
        self.history[self.index].copy_(self.best)
        self.index = (self.index + 1) % self.window
        target = (0.2 * speed * self.window * self.dt).clamp(0.04, 0.24)
        self.stall = (1 - recent / target).clamp(0, 1) * (self.age >= self.window)
        backwards = active & ~segment & ((pos - prev) < -0.15 * self.dt)
        self.back_time = torch.where(backwards, self.back_time + self.dt, 0.0)
        self.reverse = (self.back_time >= 0.18).float()
        # Use the lowest tire with support on both axles. Body heave alone earns nothing.
        self.height = torch.where(fresh, 0.0, self.height)
        valid = self.stairs & active & upright & (gain > 0) & ~fresh
        increment = (support - self.height).clamp_min(0) * valid
        self.height = self.height + increment
        self.rise = increment / self.dt


def state(env):
    if not hasattr(env, "_dog27_progress"):
        t = env.scene.terrain
        names = [c.name for c in t.cfg.terrain_generator.sub_terrains.values()]
        flags = torch.tensor(
            [
                [n in FORWARD, n in ("stairs_30_inv", "stairs_30_inv_straight")]
                for n in names
            ],
            device=env.device,
        )
        env._dog27_progress = Progress(*flags[t.terrain_types].unbind(1), env.step_dt)
    obj = env._dog27_progress
    if obj.step != env.common_step_counter:
        obj.step = env.common_step_counter
        d = env.scene["robot"].data
        land = landing(env)
        both_axles = land.contacts[:, :2].any(1) & land.contacts[:, 2:].any(1)
        support = land.bottom.amin(1) * both_axles
        obj.update(
            d.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2],
            d.heading_w,
            env.command_manager.get_command("twist")[:, :2],
            env.episode_length_buf <= 1,
            support,
            -d.projected_gravity_b[:, 2] > 0.8,
        )
    return obj
