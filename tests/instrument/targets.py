"""Synthetic samples for the calibration tests."""

from collections.abc import Sequence

import numpy as np

Vector = np.ndarray | Sequence[float]


class Target:
    """A sample of random blobs between two corners of stage space, imaged exactly by any camera."""

    def __init__(self, rng: np.random.Generator, low_um: Vector, high_um: Vector, blobs: int) -> None:
        self.centres = rng.uniform(low_um, high_um, size=(blobs, 3))
        self.widths = rng.uniform(2.0, 5.0, size=blobs)
        self.heights = rng.uniform(200.0, 1000.0, size=blobs)

    def volume(
        self,
        shape: tuple[int, int, int],
        start_um: Vector,
        camera_to_stage: np.ndarray,
        *,
        stored_to_sensor: np.ndarray | None = None,
        offset_um: Vector = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """The stored strip of a camera whose frame 0 is at ``start_um``.

        ``stored_to_sensor`` is the 4x4 map from a stored voxel to (frame, sensor row, sensor column), the
        identity by default, and ``offset_um`` the camera's offset in stage space.
        """
        grid = np.stack(np.meshgrid(*(np.arange(size, dtype=np.float64) for size in shape), indexing="ij"), axis=-1)
        sensor = grid.reshape(-1, 3)
        if stored_to_sensor is not None:
            sensor = sensor @ stored_to_sensor[:3, :3].T + stored_to_sensor[:3, 3]
        points = np.asarray(start_um) + sensor @ camera_to_stage.T + np.asarray(offset_um)
        out = np.full(len(points), 100.0)
        for centre, width, height in zip(self.centres, self.widths, self.heights, strict=True):
            out += height * np.exp(-np.sum((points - centre) ** 2, axis=1) / (2 * width**2))
        return out.reshape(shape).astype(np.float32)
