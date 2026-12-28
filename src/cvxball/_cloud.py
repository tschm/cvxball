"""Checking and normalising the point cloud a solver is handed.

Shared by both shipped solvers and owned by neither, so that they refuse the same
inputs with the same messages, and work in the same coordinates, without one having
to import the other.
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


def _normalise(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Move a cloud to the origin and scale it to unit extent, exactly.

    Recentring makes every later quantity -- a Gram matrix, a squared distance, a
    rounding floor -- depend on the *extent* of the cloud rather than on its distance
    from an arbitrary origin.  Without it, a cloud of extent 1 sitting a million units
    out gets a rounding floor of the same order as its own radius, and an optimality
    test then accepts a ball that is visibly too small.

    That fixes the origin but not the magnitude, and both solvers square everything
    they touch.  Squaring halves the usable exponent range, so a cloud of extent
    1e-160 -- whose coordinates are ordinary doubles -- has a Gram matrix deep in the
    subnormals, and past 1e+154 the squares overflow.  The failures are quiet: a radius
    of zero, or an infinite one.

    So the extent is scaled to order one, by a *power of two*, which is exact in binary
    floating point: not one bit of the answer moves, and representable answers still
    come back bit-for-bit.  The extent is measured as a largest coordinate rather than
    a largest norm to keep the measurement itself in range -- a norm would already have
    squared.

    Args:
        points: A validated ``(n, d)`` cloud. Not modified.

    Returns:
        The triple ``(cloud, shift, exponent)`` with
        ``points == ldexp(cloud, exponent) + shift`` up to the rounding of the
        subtraction.  When every point is the same point ``cloud`` is all zeros.
    """
    shift: np.ndarray = points.mean(axis=0)
    centred = points - shift
    exponent = int(np.frexp(np.abs(centred).max())[1])
    return np.ldexp(centred, -exponent), shift, exponent
