"""PROOF parkour grid. Geometry adapted from LocoLab 6366ab7 (LICENSE-LOCOLAB)."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import mujoco
import numpy as np
from mjlab.terrains.primitive_terrains import (
    BoxInvertedPyramidStairsTerrainCfg,
    BoxFlatTerrainCfg,
    BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainGeometry,
    TerrainOutput,
)

from .noise import _sample_fractal_perlin_noise
from .settings import PARAMS

SIZE = 8.0
ROWS = 10
COLUMNS = tuple(
    name for name, p in PARAMS.items() for _ in range(round(20 * p["proportion"]))
)
FORWARD = {
    "stairs_30_straight",
    "stairs_30_inv_straight",
    "hurdle",
    "climb",
    "gap",
    "stairs_inv_high_straight",
}
PARKOUR = {"hurdle", "gap", "climb", "stairs_inv_high_straight"}


class Tile:
    def __init__(self, spec, rng, name, d):
        self.spec, self.rng, self.d = spec, rng, d
        self.name = name
        self.body = spec.body("terrain")
        self.c = SimpleNamespace(**PARAMS[name])
        self.geoms = []
        self.targets = []
        self.origin = np.array([4.0, 4.0, 0.0])
        self.noise = None
        c = self.c
        if getattr(c, "apply_roughness", 0) and rng.random() < c.apply_roughness:
            strength = rng.choice(c.roughness_strengths)
            raw = _sample_fractal_perlin_noise(
                rng, (81, 81), 0.1, 0.2 * 2 ** rng.random()
            )
            self.noise = (
                np.rint(raw * c.noise_range[1] * strength / c.noise_step) * c.noise_step
            )
            self.noise[[0, -1], :] = 0
            self.noise[:, [0, -1]] = 0
            self.origin[2] = self.noise[40, 40]

    def box(self, x, y, w, l, top, bottom):
        geom = self.body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, (top + bottom) / 2],
            size=[w / 2, l / 2, (top - bottom) / 2],
        )
        self.geoms.append(TerrainGeometry(geom=geom))

    def field(self, x, y, w, l, z, bottom):
        lo = float(z.min())
        span = max(float(np.ptp(z)), 0.001)
        hf = self.spec.add_hfield(
            name=f"proof_{len(self.spec.hfields)}",
            size=[w / 2, l / 2, span, lo - bottom],
            nrow=z.shape[0],
            ncol=z.shape[1],
            userdata=((z - lo) / span).flatten().tolist(),
        )
        g = self.body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=hf.name, pos=[x, y, lo]
        )
        self.geoms.append(TerrainGeometry(geom=g, hfield=hf))

    def surface(self, x, y, w, l, top, bottom):
        if self.noise is None:
            return self.box(x, y, w, l, top, bottom)
        # Keep metric edges even for noisy landing pads.
        from scipy.ndimage import map_coordinates

        xs = np.linspace(x - w / 2, x + w / 2, int(np.ceil(w * 10)) + 1)
        ys = np.linspace(y - l / 2, y + l / 2, int(np.ceil(l * 10)) + 1)
        z = top + map_coordinates(
            self.noise,
            np.array(np.meshgrid(ys, xs, indexing="ij")) * 10,
            order=1,
            mode="nearest",
        )
        self.field(x, y, w, l, z, bottom)

    def rough(self, name):
        c, r = self.c, self.rng
        z = np.zeros((81, 81))
        if name == "discrete":
            h = int(np.interp(self.d, [0, 1], c.obstacle_height_range) * 100)
            for _ in range(c.num_obstacles):
                w, l = r.choice(
                    np.arange(
                        round(c.obstacle_width_range[0] * 10),
                        round(c.obstacle_width_range[1] * 10) + 1,
                        4,
                    ),
                    2,
                )
                i, j = (
                    r.choice(np.arange(0, 79 - w, 4)),
                    r.choice(np.arange(0, 79 - l, 4)),
                )
                z[1 + i : 1 + i + w, 1 + j : 1 + j + l] = (
                    r.choice([-h, -h // 2, h // 2, h]) * 0.01
                )
            half = round(c.center_platform_width * 5)
            z[40 - half : 40 + half, 40 - half : 40 + half] = 0
        else:
            slope = np.interp(self.d, [0, 1], c.slope_range)
            a = 1 - abs(np.arange(79) - 39) / 39
            peak = int(slope * 390) * 0.01
            z[1:-1, 1:-1] = np.minimum(
                np.outer(a, a) * peak, peak * a[int(c.center_platform_width * 5)] ** 2
            )
            if name == "slope_inv":
                z *= -1
        if self.noise is not None:
            z += self.noise
        z = np.round(z, 2)
        self.origin[2] = z[40, 40]
        self.field(4, 4, 8, 8, z, z.min() - 0.1)

    def stairs(self, inverted):
        c, r = self.c, self.rng
        h = np.interp(self.d, [0, 1], c.stair_height_range)
        w = c.stair_width
        if hasattr(c, "stair_width_noise_range"):
            w += (
                r.integers(
                    0,
                    1 + round(c.stair_width_noise_range[1] / c.stair_width_noise_step),
                )
                * c.stair_width_noise_step
            )
        b = c.border_width
        length = 8 - 2 * b
        span = min(length, r.uniform(*c.stair_length_range)) if inverted else length
        center = r.uniform(*c.center_platform_width_range)
        cap = int((length - center) / (2 * w) + 1e-9) + int(inverted)
        low, high = c.num_stairs_range
        n = (
            int(r.integers(min(low, cap), min(high, cap + 1)))
            if inverted
            else min(cap, high - 1)
        )
        steps = n - int(inverted)
        self.origin[2] = (-1 if inverted else 1) * n * h
        if self.name == "stairs_inv_high_straight":
            # Positive-X lane. Store absolute tile heights, including the final lip.
            for k in reversed(range(steps)):
                end = length / 2 - k * w
                self.targets.append((end - w, end, 0.0, span / 2, -(k + 1) * h))
            self.targets.append((length / 2, 4.0, 0.0, span / 2, 0.0))
        for s in (-1, 1):
            self.box(4, 4 + s * (8 + span) / 4, 8, (8 - span) / 2, 0, -h)
            self.box(4 + s * (4 - b / 2), 4, b, span, 0, -h)
            if inverted:
                self.box(4, 4 + s * (span / 2 + 0.1), length, 0.2, 0, -n * h)
            for k in range(steps):
                top = (-1 if inverted else 1) * (k + 1) * h
                self.box(
                    4 + s * (length / 2 - (k + 0.5) * w),
                    4,
                    w,
                    span,
                    top,
                    top - h if inverted else 0,
                )
        self.box(
            4,
            4,
            length - 2 * steps * w,
            span,
            self.origin[2],
            self.origin[2] - h if inverted else 0,
        )

    def walls(self, solid=False):
        c, r = self.c, self.rng
        h = np.interp(self.d, [0, 1], c.wall_height_range) + r.uniform(
            *c.wall_height_noise_range
        )
        w = np.interp(self.d, [0, 1], c.wall_width_range[::-1])
        length = r.uniform(*c.wall_length_range)
        start = r.uniform(*c.center_platform_width_range) / 2
        spacing = r.uniform(*c.spacing_range)
        self.surface(4, 4, 8, 8, 0, -0.12)
        # Keep floor noise, sampled dimensions and RNG order. A tall vertical
        # edge must not be a height-field side wall in the convex CCD solver.
        raised = self.box if solid else self.surface
        while start + w + spacing / 2 <= 4 + 1e-8:
            for s in (-1, 1):
                raised(4 + s * (start + w / 2), 4, w, length, h, -0.05)
            self.targets.append((start, start + w, 0.0, length / 2, h))
            start += w + spacing
        if start + w / 2 <= 4:
            for s in (-1, 1):
                if r.random() < c.apply_edge_half_wall:
                    raised(4 + s * (4 - w / 4), 4, w / 2, length, h, -0.05)

    def gap(self):
        c, r = self.c, self.rng
        width = np.interp(self.d, [0, 1], c.gap_width_range)
        depth = r.uniform(*c.gap_depth_range)
        lane = r.uniform(*c.gap_bottom_width_range)
        outer = depth + r.uniform(*c.gap_outer_bottom_depth_range)
        self.box(4, 4, 8, 8, -outer, -outer - 0.1)
        self.box(4, 4, 8, lane, -depth, -outer)
        half = r.uniform(*c.center_platform_width_range) / 2

        def pad(x, w, y=4.0, z=0.0):
            l = r.uniform(*c.island_width_range)
            if x > 4:
                self.targets.append((x - 4 - w / 2, x - 4 + w / 2, y - 4, l / 2, z))
            self.surface(
                x, y, w, l, z, -outer if abs(y - 4) + l / 2 > lane / 2 else -depth
            )

        pad(4, 2 * half)
        for s in (-1, 1):
            end = 4 - r.uniform(*c.island_width_range) / 2
            start = half + width
            while end - start - width >= c.island_width_range[0]:
                w = min(r.uniform(*c.island_width_range), end - start - width)
                pad(
                    4 + s * (start + w / 2),
                    w,
                    4 + r.uniform(*c.island_y_offset_range),
                    r.uniform(*c.island_height_offset_range),
                )
                start += w + width
            pad(4 + s * (4 + start) / 2, 4 - start)


@dataclass(kw_only=True)
class Course(SubTerrainCfg):
    name: str
    fixed: float | None = None
    solid_walls: bool = False
    # Geometry for reward evaluation, indexed by actual curriculum row.
    targets: dict = field(default_factory=dict, init=False, repr=False)

    def function(self, difficulty, spec, rng):
        # mjlab supplies row/(rows-1); LocoLab jitters within each row.
        d = (
            self.fixed
            if self.fixed is not None
            else (round(difficulty * (ROWS - 1)) + rng.random()) / ROWS
        )
        name = self.name
        if name == "control_flat":
            return BoxFlatTerrainCfg(size=self.size).function(d, spec, rng)
        if name in ("stairs_30", "stairs_30_inv"):
            c = SimpleNamespace(**PARAMS[name])
            cls = (
                BoxPyramidStairsTerrainCfg
                if name == "stairs_30"
                else BoxInvertedPyramidStairsTerrainCfg
            )
            return cls(
                size=self.size,
                border_width=c.border_width,
                step_height_range=c.stair_height_range,
                step_width=c.stair_width,
                platform_width=c.center_platform_width,
                holes=c.holes,
            ).function(d, spec, rng)
        tile = Tile(spec, rng, name, d)
        if name in ("slope", "slope_inv", "discrete"):
            tile.rough(name)
        elif name == "gap":
            tile.gap()
        elif name in ("hurdle", "climb"):
            tile.walls(self.solid_walls)
        else:
            tile.stairs("inv" in name)
        row = 0 if self.fixed is not None else round(difficulty * (ROWS - 1))
        self.targets[row] = tile.targets
        return TerrainOutput(origin=tile.origin, geometries=tile.geoms)


def generator(fixed=None):
    if fixed is not None and not 0 <= fixed <= 1:
        raise ValueError("difficulty must be in [0, 1]")
    return TerrainGeneratorCfg(
        size=(SIZE, SIZE),
        border_width=20.0,
        num_rows=ROWS if fixed is None else 1,
        num_cols=len(COLUMNS),
        curriculum=True,
        color_scheme="height",
        sub_terrains={
            f"{i:02}_{name}": Course(
                name=name, proportion=1 / len(COLUMNS), fixed=fixed, size=(SIZE, SIZE)
            )
            for i, name in enumerate(COLUMNS)
        },
    )
