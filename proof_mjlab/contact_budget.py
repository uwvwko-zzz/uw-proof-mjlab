"""Reduce idle collision work without changing the robot reset keyframe."""


def separate_template(spec):
    # MuJoCo evaluates qpos0 before mjlab applies the actual reset keyframe.
    # At the world origin the folded robot intersects the terrain.
    spec.body("robot/base_link").pos[2] = 6.0


def compact_contacts(cfg, capacity=32):
    if cfg.scene.spec_fn is not None:
        raise ValueError("Existing scene callback must be preserved")
    cfg.scene.spec_fn = separate_template
    cfg.sim.nconmax = capacity


def check_overflow(flags):
    if flags.any():
        raise RuntimeError(
            "MuJoCo Warp capacity exceeded. Resume from a clean checkpoint "
            "without --compact-contacts and inspect contact/constraint counts."
        )
