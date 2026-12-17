"""Command-relative tracking costs for rough-terrain locomotion."""

import torch


def yaw_rate_error(env, command_name: str, scale: float = .3):
    """Huber cost on body yaw-rate error, including commanded turns."""
    actual = env.scene['robot'].data.root_link_ang_vel_b[:, 2]
    desired = env.command_manager.get_command(command_name)[:, 2]
    error = ((actual - desired) / scale).abs()
    return torch.where(error <= 1., .5 * error.square(), error - .5)
