"""Dog27 tire extents and full lateral wheel span."""

import torch

WHEELS = tuple(f"{leg}_wheel_collision" for leg in ("FR", "FL", "RR", "RL"))


def cylinder_extent(axle_projection, radius=0.097, half_thickness=0.0245):
    """Exact support radius of a cylinder along a given unit direction."""
    c = axle_projection.clamp(-1.0, 1.0)
    return radius * (1.0 - c.square()).clamp_min(0.0).sqrt() + half_thickness * c.abs()


def wheel_geometry(env):
    robot = env.scene["robot"]
    if not hasattr(env, "_bridge_geom_ids"):
        ids, _ = robot.find_geoms(WHEELS, preserve_order=True)
        env._bridge_geom_ids = robot.indexing.geom_ids[ids]
    ids = env._bridge_geom_ids
    pos = robot.data.data.geom_xpos[:, ids] - env.scene.env_origins[:, None, :]
    # A MuJoCo cylinder's local Z axis is its axle; matrices are row major.
    mat = robot.data.data.geom_xmat[:, ids].reshape(env.num_envs, 4, 3, 3)
    axle = mat[..., :, 2]
    yaw = robot.data.heading_w
    lateral = torch.stack((-yaw.sin(), yaw.cos(), torch.zeros_like(yaw)), -1)
    extent = cylinder_extent((axle * lateral[:, None]).sum(-1))
    center = (pos * lateral[:, None]).sum(-1)
    span = (center + extent).amax(1) - (center - extent).amin(1)
    ey = cylinder_extent(axle[..., 1])
    ez = cylinder_extent(axle[..., 2])
    return pos, span, pos[..., 1] - ey, pos[..., 1] + ey, pos[..., 2] - ez
