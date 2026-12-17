"""Shared Dog27 pose contract; dependency-free for CPU sim2sim.

FR/FL front knees bend toward -X; RR/RL rear knees bend toward +X,
matching YQZ's physical folding pattern with Dog27's clockwise-positive axes.
Default angles retain the existing Dog27 stance. On 2026-10-31 its simulation
joint limits were expanded to match YQZ; this does not change the default pose.
"""
LEG_ORDER = ("FR", "FL", "RR", "RL")
DEFAULT_ANGLES = (
    0.0, 0.6, -1.2,   # FR
    0.0, -0.6, 1.2,   # FL
    0.0, -0.6, 1.2,   # RR
    0.0, 0.6, -1.2,   # RL
)
