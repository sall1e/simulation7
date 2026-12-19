"""Dimensional disk loading and wake measurements in the axial plane."""

import numpy as np


def dimensional_load(mean_force_over_rho_u2_d2, benchmark_cd, axial_projection=1., *, disk_count=1):
    """Convert total force into drag and a pressure jump averaged over all disks."""
    diameter_m = 1.0
    freestream_m_s = 1.0
    density_kg_m3 = 1.225  # Standard sea-level air at 15 °C.
    area = np.pi * diameter_m**2 / 4
    dynamic_pressure = 0.5 * density_kg_m3 * freestream_m_s**2
    drag = mean_force_over_rho_u2_d2 * density_kg_m3 * freestream_m_s**2 * diameter_m**2
    projected_area = area * axial_projection * disk_count
    jump = drag / projected_area
    load = dict(diameter_m=diameter_m, freestream_m_s=freestream_m_s,
                density_kg_m3=density_kg_m3, projected_area_m2=projected_area,
                dynamic_pressure_pa=dynamic_pressure, mean_drag_n=drag, mean_pressure_jump_pa=jump)
    if benchmark_cd is not None:
        benchmark_jump = benchmark_cd * dynamic_pressure
        load.update(benchmark_equivalent_pressure_jump_pa=benchmark_jump,
                    benchmark_drag_n=benchmark_jump*area, pressure_jump_difference_pa=jump-benchmark_jump)
    return load


def crossing(x0, x1, v0, v1):
    return float(x0 - v0*(x1-x0)/(v1-v0))


def width(y, profile, level):
    """Width between first outward crossings, starting on the centreline."""
    mid = len(y)//2
    residual = profile - level
    if residual[mid] >= 0:
        return None
    ends = []
    for side in (np.arange(mid, -1, -1), np.arange(mid, len(y))):
        outside = np.flatnonzero(residual[side] >= 0)
        if not len(outside):
            return None
        i, j = side[outside[0]-1:outside[0]+1]
        ends.append(crossing(y[i], y[j], residual[i], residual[j]))
    return ends[1] - ends[0]


def reversed_intervals(x, axis):
    """All downstream intervals of negative mean axial velocity on the axis."""
    negative = (x > 0) & (axis < 0)
    starts = np.flatnonzero(negative & ~np.r_[False, negative[:-1]])
    stops = np.flatnonzero(negative & ~np.r_[negative[1:], False])
    intervals = []
    for first, last in zip(starts, stops):
        if first and axis[first-1] >= 0:
            left = max(0., crossing(x[first-1], x[first], axis[first-1], axis[first]))
        else:
            left = 0.
        right = None
        if last+1 < len(axis):
            right = crossing(x[last], x[last+1], axis[last], axis[last+1])
        intervals.append(dict(start_D=left, end_D=right, samples=int(last-first+1)))
    return intervals


def measurements(x, y, u):
    axis = u[len(y)//2]
    # Select the first reversed interval close to the disk. Ignore later
    # isolated patches when finding the end of the near-wake bubble.
    candidates = np.flatnonzero((x > 0) & (x <= 0.5) & (axis < 0))
    start = end = None
    if len(candidates):
        i = candidates[0]
        start = float(x[i])
        downstream = np.flatnonzero((np.arange(len(x)) > i) & (axis >= 0))
        if len(downstream):
            j = downstream[0]
            end = crossing(x[j-1], x[j], axis[j-1], axis[j])
    stations = {}
    for station in (1, 2, 3, 4):
        if not x[0] <= station <= x[-1]:
            continue
        profile = np.array([np.interp(station, x, row) for row in u])
        uc = float(profile[len(y)//2])
        stations[str(station)] = {
            "centerline_u": uc,
            "reverse_full_width_D": width(y, profile, 0),
            "half_deficit_full_width_D": width(y, profile, (1+uc)/2),
        }
    return {"first_reversed_axis_sample_D": start, "recirculation_length_D": end,
            "reversed_axis_intervals": reversed_intervals(x, axis), "stations": stations}
