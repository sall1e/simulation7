"""Collect a time-resolved rim-wake run and its disk pressure measurements."""

import json
from pathlib import Path

import numpy as np

from wake_metrics import dimensional_load, measurements


def window_mean(times, values, start, end):
    """Integrate the piecewise-linear time history on an arbitrary subinterval."""
    times, values = np.asarray(times), np.asarray(values)
    if not times[0] <= start < end <= times[-1]:
        raise ValueError("averaging interval must lie within the sampled time history")
    left = np.maximum(times[:-1], start)
    right = np.minimum(times[1:], end)
    included = right > left
    dt = np.diff(times)[included]
    elapsed = right[included] - left[included]
    # Linear interpolation at interval midpoints integrates the interpolant exactly.
    fraction = ((right[included] + left[included]) / 2 - times[:-1][included]) / dt
    a = elapsed * (1 - fraction) / (end - start)
    b = elapsed * fraction / (end - start)
    return (np.tensordot(a, values[:-1][included], axes=1)
            + np.tensordot(b, values[1:][included], axes=1))


def pressure_profile(face, nr):
    """Azimuthally average the pressure at each sampled radius, in pascals."""
    face = np.asarray(face, dtype=float)
    if face.ndim == 2 and face.shape[0] == nr:
        face = face.mean(axis=1)
    if face.shape != (nr,) or not np.isfinite(face).all():
        raise ValueError("expected a finite pressure profile for each disk face")
    return face.copy()


def pressure_figure(radius, front, back, start, end, output):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
    ax.plot(radius, front, "o-", label="Upstream face", color="#b36130")
    ax.plot(radius, back, "s-", label="Downstream face", color="#267787")
    ax.plot(radius, front - back, "^-", label="Front minus back", color="#302c57")
    ax.axhline(0, lw=.7, color="#55636a")
    ax.set(xlim=(0, .5), xlabel="Radius  $r/D$", ylabel="Pressure [Pa]",
           title=f"Mean disk-face pressures,  {start:g} ≤ tU∞/D ≤ {end:g}")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#d5dbdc", linewidth=.6)
    try:
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def run_rim(resolution, nphi, dt, duration, average_from, stride, output):
    from rim_wake import RimWake

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(duration) or not 0 <= average_from < duration:
        raise ValueError("require 0 <= average-from < duration")
    steps = round(duration / dt)
    if steps < 1 or not np.isclose(steps * dt, duration, rtol=0, atol=1e-9):
        raise ValueError("duration must be a positive integer multiple of dt")
    if stride < 1:
        raise ValueError("frame-stride must be positive")
    wake = RimWake(resolution=resolution, nphi=nphi, dt=dt)
    output = Path(output)
    radii = np.asarray(wake.radii)
    x = np.arange(-12, 73) / 16
    y = np.arange(-32, 33) / 16
    station_x = np.arange(1, 5)
    station_indices = np.searchsorted(x, station_x)
    times = np.arange(steps + 1, dtype=float) * dt
    times[-1] = duration
    middle = (average_from + duration) / 2
    frames = set(range(0, steps + 1, stride)) | {steps}
    # Keep both enclosing states at each boundary of the reported time means.
    for boundary in (average_from, middle):
        index = int(np.searchsorted(times, boundary))
        frames.update((max(0, index - 1), index))

    ux, uy, points, strengths, frame_times = [], [], [], [], []
    cd, front, back, impulses, path_cd = [], [], [], [], []
    for step, time in enumerate(times):
        if step:
            wake.advance()
        cd.append(float(wake.cd))
        impulses.append(wake.impulse())
        path_cd.append(wake.pressure.euler_path_cd)
        front.append(pressure_profile(wake.pressure_front, len(radii)))
        back.append(pressure_profile(wake.pressure_back, len(radii)))
        if step in frames:
            section_x, section_y = wake.flow_plane(x, y)
            if not np.isfinite(section_x).all() or not np.isfinite(section_y).all():
                raise FloatingPointError(f"nonfinite velocity at tU/D = {time:g}")
            ux.append(np.array(section_x, dtype=np.float32))
            uy.append(np.array(section_y, dtype=np.float32))
            points.append(np.array(wake.particles(), dtype=np.float32))
            strengths.append(np.array(wake.gamma, dtype=float))
            frame_times.append(time)
        if step % max(1, steps // 8) == 0 or step == steps:
            print(f"tU/D = {time:6.2f}   rings = {len(wake.gamma)}", flush=True)

    frame_times, ux, uy = np.asarray(frame_times), np.asarray(ux), np.asarray(uy)
    cd, front, back = np.asarray(cd), np.asarray(front), np.asarray(back)
    if not np.isfinite(cd).all():
        raise FloatingPointError("nonfinite pressure-drag history")
    mean_u = window_mean(frame_times, ux, average_from, duration)
    mean_v = window_mean(frame_times, uy, average_from, duration)
    mean_cd = float(window_mean(times, cd, average_from, duration))
    mean_front = window_mean(times, front, average_from, duration)
    mean_back = window_mean(times, back, average_from, duration)
    max_rings = max(map(len, points))
    packed = np.full((len(points), max_rings, nphi, 3), np.nan, np.float32)
    gamma = np.full((len(points), max_rings), np.nan)
    for index, (ring, circulation) in enumerate(zip(points, strengths)):
        packed[index, :len(ring)] = ring
        gamma[index, :len(ring)] = circulation

    mean_force = mean_cd * np.pi / 8
    load = dimensional_load(mean_force, 1.17)
    summary = dict(config=dict(model="rim shedding", resolution=resolution, nphi=nphi, dt=dt),
                   duration=duration, average_from=average_from, frame_stride=stride,
                   mean_force_over_rho_U2_D2=mean_force,
                   mean_CD_p=mean_cd, mean_CD=mean_cd, benchmark_CD=1.17,
                   impulse_CD=float(-(impulses[-1]-np.interp(average_from,times,impulses))
                                    /((duration-average_from)*np.pi/8)),
                   euler_path_CD=float(window_mean(times,path_cd,average_from,duration)),
                   signed_difference_percent=100 * (mean_cd / 1.17 - 1),
                   load_si=load, **measurements(x, y, mean_u))
    summary["subwindows"] = []
    for left, right in ((average_from, middle), (middle, duration)):
        field = window_mean(frame_times, ux, left, right)
        summary["subwindows"].append(dict(start=left, end=right,
            mean_CD_p=float(window_mean(times, cd, left, right)), **measurements(x, y, field)))
    data = dict(x=x, y=y, u=ux, v=uy, mean_u=mean_u, mean_v=mean_v, t=frame_times,
                rim_points=packed, rim_gamma=gamma, t_start=average_from, t_end=duration,
                station_y=y, station_x=station_x, station_mean_u=mean_u[:, station_indices],
                force_t=times, cd=cd, force=cd * np.pi / 8, cd_mean=mean_cd,
                impulse=np.asarray(impulses), euler_path_cd=np.asarray(path_cd),
                pressure_radii_D=radii, pressure_front_pa=front, pressure_back_pa=back,
                mean_pressure_front_pa=mean_front, mean_pressure_back_pa=mean_back)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "wake.npz", **data)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    np.savetxt(output / "drag.csv", np.column_stack((times, data["force"], cd)),
               delimiter=",", header="t_U_over_D,Fx_over_rho_U2_D2,CD_p", comments="")
    np.savetxt(output / "pressure.csv",
               np.column_stack((radii, mean_front, mean_back, mean_front - mean_back)),
               delimiter=",", header="r_over_D,mean_front_Pa,mean_back_Pa,mean_jump_Pa", comments="")
    import matplotlib
    matplotlib.use("Agg")
    from wake_plot import mean_figure
    mean_figure(data, output / "mean_wake.png")
    pressure_figure(radii, mean_front, mean_back, average_from, duration, output / "pressure.png")
    print(f"Mean pressure drag coefficient = {mean_cd:.5f} "
          f"({summary['signed_difference_percent']:+.1f}% vs 1.17)")
    print(f"Disk-average pressure difference = {load['mean_pressure_jump_pa']:.5f} Pa")
    print(f"Centreline closure x/D = {summary['recirculation_length_D']}")
    print(f"Results written to {output.resolve()}")
    return summary
