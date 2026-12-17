"""Dog27 DC motor gain and output-strength randomization."""
import torch
from mjlab.actuator import DcMotorActuator


def randomize_motors(env, env_ids, kp_range=(0.8, 1.2),
                     kd_range=(0.8, 1.2), strength_range=(0.9, 1.1)):
    """Independent per-motor draws, always relative to nominal parameters.

    Strength multiplies both the PD torque and its torque-speed envelope;
    no-load speed stays fixed. Assign in place to preserve fused tensor views.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    for actuator in env.scene['robot'].actuators:
        if not isinstance(actuator, DcMotorActuator):
            raise TypeError('Dog27 motor randomization requires DcMotorActuator')
        shape = actuator.default_stiffness[env_ids].shape
        def sample(bounds):
            return torch.empty(shape, device=env.device).uniform_(*bounds)
        strength = sample(strength_range)
        actuator.set_gains(
            env_ids,
            kp=actuator.default_stiffness[env_ids] * sample(kp_range) * strength,
            kd=actuator.default_damping[env_ids] * sample(kd_range) * strength,
        )
        actuator.set_effort_limit(
            env_ids, effort_limit=actuator.default_force_limit[env_ids] * strength,
        )
        actuator.saturation_effort[env_ids] = actuator.cfg.saturation_effort * strength
