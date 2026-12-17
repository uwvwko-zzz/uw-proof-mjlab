"""Optional GUI aid. Never used by training or raw policy evaluations."""

import torch


class IdleHold:
    def __init__(self, env):
        self.age = torch.zeros(env.num_envs, device=env.device)
        self.dt = env.step_dt
        self.last_touch = torch.ones((env.num_envs, 4), device=env.device)

    def __call__(self, env, cmd, action):
        from proof_mjlab.locomotion.mdp.wheel_geometry import wheel_geometry

        d = env.scene["robot"].data
        support = (
            env.scene["wheel_ground_contact"]
            .data.found.reshape(env.num_envs, 4, -1)
            .gt(0)
            .any(2)
        )
        z = wheel_geometry(env)[-1]
        return self.apply(
            action,
            cmd.reshape(-1, 3),
            support,
            z,
            d.root_link_lin_vel_b.norm(dim=1),
            -d.projected_gravity_b[:, 2],
            env.episode_length_buf <= 1,
        )

    def apply(self, action, cmd, support, z, speed, upright, fresh):
        # Require level wheel support and a settled base before returning to
        # default joint targets. Any joystick input releases the hold immediately.
        self.last_touch = torch.where(
            fresh[:, None], 1.0, torch.where(support, 0.0, self.last_touch + self.dt)
        )
        recent = (self.last_touch < 0.10).sum(1)
        safe = (
            (cmd.abs().amax(1) < 1e-5)
            & (recent >= 3)
            & (z.amax(1) - z.amin(1) < 0.035)
            & (speed < 0.32)
            & (upright > 0.985)
            & ~fresh
        )
        self.age = torch.where(safe, self.age + self.dt, 0.0)
        weight = ((self.age - 0.16) / 0.24).clamp(0.0, 1.0)
        return action * (1 - weight[:, None])
