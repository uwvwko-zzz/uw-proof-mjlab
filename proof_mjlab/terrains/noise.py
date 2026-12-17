# Adapted from LocoLab 6366ab7, see LICENSE-LOCOLAB.
"""Shared roughness sampling used by height-field and mesh terrains."""

from __future__ import annotations

import numpy as np


def _sample_perlin_noise(rng, shape: tuple[int, int], cell_size: float) -> np.ndarray:
    """Sample 2-D gradient Perlin noise directly on the target grid."""
    x = np.arange(shape[0])[:, None] / cell_size
    y = np.arange(shape[1]) / cell_size
    ix, iy = x.astype(np.int32), y.astype(np.int32)
    x -= ix
    y -= iy

    angles = rng.uniform(0.0, 2.0 * np.pi, size=(ix.max() + 2, iy.max() + 2))
    gx, gy = np.cos(angles), np.sin(angles)
    # Project each corner gradient onto the displacement from that corner.
    n00 = x * gx[ix, iy] + y * gy[ix, iy]
    n10 = (x - 1) * gx[ix + 1, iy] + y * gy[ix + 1, iy]
    n01 = x * gx[ix, iy + 1] + (y - 1) * gy[ix, iy + 1]
    n11 = (x - 1) * gx[ix + 1, iy + 1] + (y - 1) * gy[ix + 1, iy + 1]

    fade_x = 6.0 * x**5 - 15.0 * x**4 + 10.0 * x**3
    fade_y = 6.0 * y**5 - 15.0 * y**4 + 10.0 * y**3
    noise_x0 = n00 * (1.0 - fade_x) + n10 * fade_x
    noise_x1 = n01 * (1.0 - fade_x) + n11 * fade_x
    return np.sqrt(2.0) * (noise_x0 * (1.0 - fade_y) + noise_x1 * fade_y) * 0.5 + 0.5


def _sample_fractal_perlin_noise(
    rng, shape: tuple[int, int], horizontal_scale: float, downsampled_scale: float
) -> np.ndarray:
    """Sample InstinctLab-style two-octave Perlin noise, centered around zero."""
    cell_size = 2.0 * downsampled_scale / horizontal_scale
    fine_weight = 0.25
    noise = _sample_perlin_noise(rng, shape, cell_size)
    noise += fine_weight * _sample_perlin_noise(rng, shape, cell_size / 2.0)
    noise -= noise.mean()
    return np.clip(noise / (0.5 * (1.0 + fine_weight)), -1.0, 1.0)
