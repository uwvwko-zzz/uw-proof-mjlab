"""dog27_3.0 URDF adapter and hybrid position/velocity control (mjlab 1.6).

Leg gains are user-specified 80/2. RobStride 03 drives thighs; 02 drives all others.
Armature and crouched stance are provisional. Hip inertias use bounding-box estimates.
The bundled URDF supplies masses, inertias, collision shapes and joint limits.
"""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import mujoco
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

RESOURCE_DIR = Path(__file__).resolve().parent
from .pose import DEFAULT_ANGLES, LEG_ORDER
DOG27_LEG_JOINT_NAMES = tuple(
    f'{leg}_{joint}_joint' for leg in LEG_ORDER for joint in ('hip', 'thigh', 'calf')
)
DOG27_WHEEL_JOINT_NAMES = tuple(f'{leg}_foot_joint' for leg in LEG_ORDER)
RS02_TORQUE = 17.0
RS03_TORQUE = 60.0
RS02_SPEED = 410.0 * 2.0 * math.pi / 60.0
RS03_SPEED = 200.0 * 2.0 * math.pi / 60.0



def get_spec() -> mujoco.MjSpec:
    """Load the portable source URDF and add a floating base and named geoms."""
    source = ET.parse(RESOURCE_DIR / 'urdf/dog27_3.0.urdf').getroot()
    for mesh in source.iter('mesh'):
        mesh.set('filename', Path(mesh.attrib['filename']).name)
    extension = ET.SubElement(source, 'mujoco')
    ET.SubElement(extension, 'compiler', meshdir=str(RESOURCE_DIR / 'meshes'),
                  discardvisual='false', fusestatic='false')
    # Wheels rotate continuously.
    for joint in source.findall('joint'):
        if joint.attrib['name'] in DOG27_WHEEL_JOINT_NAMES:
            joint.set('type', 'continuous')
    spec = mujoco.MjSpec.from_string(ET.tostring(source, encoding='unicode'))
    base = spec.body('base_link')
    base.add_freejoint(name='floating_base')
    for body in spec.bodies:
        collision_index = 0
        for index, geom in enumerate(body.geoms):
            if geom.contype:
                if body.name.endswith('_foot'):
                    geom.name = body.name[:2] + '_wheel_collision'
                else:
                    suffix = "" if collision_index == 0 else f"_{collision_index}"
                    geom.name = f"{body.name}{suffix}_collision"
                collision_index += 1
                geom.group = 3
                geom.contype, geom.conaffinity = 1, 0
                geom.friction[:] = (1.0, 0.005, 0.0001)
            else:
                geom.name = f'{body.name}_visual_{index}'
                geom.group = 2
    return spec


def get_dog27_robot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.50),
            joint_pos={**dict(zip(DOG27_LEG_JOINT_NAMES, DEFAULT_ANGLES)),
                       **dict.fromkeys(DOG27_WHEEL_JOINT_NAMES, 0.0)},
            joint_vel={'.*': 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                DcMotorActuatorCfg(
                    target_names_expr=(r'.*_(hip|calf)_joint',),
                    stiffness=80.0, damping=2.0, effort_limit=RS02_TORQUE,
                    saturation_effort=RS02_TORQUE, velocity_limit=RS02_SPEED, armature=0.01,
                ),
                DcMotorActuatorCfg(
                    target_names_expr=(r'.*_thigh_joint',),
                    stiffness=80.0, damping=2.0, effort_limit=RS03_TORQUE,
                    saturation_effort=RS03_TORQUE, velocity_limit=RS03_SPEED, armature=0.01,
                ),
                DcMotorActuatorCfg(
                    target_names_expr=DOG27_WHEEL_JOINT_NAMES,
                    stiffness=0.0, damping=2.0, effort_limit=RS02_TORQUE,
                    saturation_effort=RS02_TORQUE, velocity_limit=RS02_SPEED, armature=0.01,
                ),
            ),
            soft_joint_pos_limit_factor=0.9,
        ),
        collisions=(CollisionCfg(
            geom_names_expr=('.*_collision',), contype=1, conaffinity=0,
            condim=3, priority=1,
        ),),
    )
