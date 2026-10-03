import numpy as np


def _validate_fractions(blood_fraction, lymphatic_fraction):
    if blood_fraction < 0 or lymphatic_fraction < 0:
        raise ValueError("Proportions cannot be negative.")

    if blood_fraction + lymphatic_fraction > 1.0:
        raise ValueError("The sum of the proportions cannot be greater than 1.")


def draw_vessel_indices(
    n_points,
    blood_fraction,
    lymphatic_fraction,
    seed=42,
):
    """Draw two disjoint sets of point indices.

    Parameters
    ----------
    n_points : int
        Total number of available points.
    blood_fraction : float
        Fraction of points tagged as blood vessels.
    lymphatic_fraction : float
        Fraction of points tagged as lymphatic vessels.
    seed : int
        Seed used by NumPy's random generator.

    Returns
    -------
    dict
        Dictionary containing the selected indices for each vessel type.
    """
    _validate_fractions(blood_fraction, lymphatic_fraction)

    if n_points < 0:
        raise ValueError("n_points cannot be negative.")

    blood_number = round(blood_fraction * n_points)
    lymphatic_number = round(lymphatic_fraction * n_points)

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        n_points,
        size=blood_number + lymphatic_number,
        replace=False,
    )

    # rng.choice already returns the selected entries in random order.
    indices_blood = np.asarray(indices[:blood_number], dtype=np.int64)
    indices_lymphatic = np.asarray(indices[blood_number:], dtype=np.int64)

    return {
        "blood": indices_blood,
        "lymphatic": indices_lymphatic,
    }


def draw_vessel_points(
    points,
    blood_fraction,
    lymphatic_fraction,
    seed=42,
):
    """Draw two disjoint sets of points and return indices and coordinates."""
    vessels = draw_vessel_indices(
        n_points=len(points),
        blood_fraction=blood_fraction,
        lymphatic_fraction=lymphatic_fraction,
        seed=seed,
    )

    indices_blood = vessels["blood"]
    indices_lymphatic = vessels["lymphatic"]

    return {
        "blood": {
            "indices": indices_blood,
            "points": points[indices_blood],
        },
        "lymphatic": {
            "indices": indices_lymphatic,
            "points": points[indices_lymphatic],
        },
    }
