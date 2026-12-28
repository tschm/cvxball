"""Checking the point cloud a solver is handed.

Shared by both shipped solvers and owned by neither, so that they refuse the same
inputs with the same messages without one having to import the other.
"""

import numpy as np


def _validate(points: np.ndarray) -> np.ndarray:
    """Check that ``points`` is a usable point cloud, and return it as floats.

    Every rejection here is one a solver would otherwise take: a 1-D array used to
    fail when ``points.shape`` was unpacked into two names, and an empty or
    non-finite cloud used to reach the cone solver and come back as
    ``DualInfeasible`` or ``NumericalError`` -- a status describing the program
    rather than the input that produced it.  Refusing the same cases with the
    reason keeps the caller's error about the caller's data.  The Clarabel route in
    ``experiments/clarabel_ball.py`` imports this function for that reason.

    Args:
        points: The candidate array of shape ``(n, d)``.

    Returns:
        ``points`` as a float64 array, ready for the solver.

    Raises:
        ValueError: If ``points`` is not two-dimensional, holds no points, has
                    no coordinates, or contains a NaN or an infinity.
    """
    array = np.asarray(points, dtype=np.float64)

    if array.ndim != 2:
        raise ValueError(f"points must be a 2-D (n, d) array, got {array.ndim}-D of shape {array.shape}")  # noqa: TRY003
    if array.shape[0] == 0:
        raise ValueError("points is empty: the smallest enclosing ball of no points is undefined")  # noqa: TRY003
    if array.shape[1] == 0:
        raise ValueError("points has no coordinates: shape (n, 0) describes no ambient space")  # noqa: TRY003
    if not np.isfinite(array).all():
        bad = int(np.count_nonzero(~np.isfinite(array)))
        raise ValueError(f"points must be finite: found {bad} NaN or infinite coordinate(s)")  # noqa: TRY003

    return array
