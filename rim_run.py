"""Collect a time-resolved rim-wake run and its disk pressure measurements."""

import json
from pathlib import Path

import numpy as np

from rim_wake import DEFAULT_PERTURBATION, RimWake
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


def azimuth_figure(data, output):
    """Follow the same material point until its first remesh or export."""
    import matplotlib.pyplot as plt

    times = data["t"]
    middle = (data["t_start"]+data["t_end"])/2
    start = max(1, np.searchsorted(times, middle))
    birth = data["rim_birth"]
    released = np.nanmax(birth[start])
    frame, row = np.where((birth == released) & ~data["rim_remeshed"])
    if len(frame) < 2:
        return
    lines = data["rim_points"][frame, row].astype(float)
    j = lines.shape[1]//4
    track = lines[:, j]
    angle = np.degrees(np.unwrap(np.arctan2(track[:, 2], track[:, 1])))
    fig, (cross, history) = plt.subplots(1, 2, figsize=(10, 4.5),
                                         gridspec_kw={"width_ratios": (1, 1.4)}, layout="constrained")
    fig.suptitle(f"Вортон j = {j}   ·   випуск на {released:g} с   ·   "
                 f"кут від {angle[0]:.1f}° до {angle[-1]:.1f}°", fontsize=15, weight="bold")
    for k, color in ((0, "#778993"), (-1, "#116965")):
        y, z = np.vstack((lines[k], lines[k, 0]))[:, 1:].T
        cross.plot(y, z, "o-", ms=3, lw=1, color=color, label=f"{times[frame[k]]:g} с")
        cross.plot([0, y[j]], [0, z[j]], "--", color=color, lw=1.2)
        cross.scatter(y[j], z[j], color="#b54a21", s=50, zorder=3)
    cross.set(title="Проєкція нитки на площину диска", xlabel="y/D", ylabel="z/D", aspect="equal")
    cross.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.15))
    history.plot(times[frame], angle, "o-", color="#b54a21", lw=1.6, ms=3)
    if np.ptp(angle) < 1:
        history.set_ylim(angle[0]-1, angle[0]+1)
    history.set(title="Кут тієї самої частинки", xlabel="Час, с", ylabel="θ, градуси")
    for ax in (cross, history):
        ax.grid(color="#d5dbdc", lw=.6)
        ax.spines[["right", "top"]].set_visible(False)
    try:
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def run_rim(resolution, nphi, dt, duration, average_from, stride, output, *,
            perturbation=DEFAULT_PERTURBATION, backend="auto"):

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(duration) or not 0 <= average_from < duration:
        raise ValueError("require 0 <= average-from < duration")
    steps = round(duration / dt)
    if steps < 1 or not np.isclose(steps * dt, duration, rtol=0, atol=1e-9):
        raise ValueError("duration must be a positive integer multiple of dt")
    if stride < 1:
        raise ValueError("frame-stride must be positive")
    wake = RimWake(resolution=resolution, nphi=nphi, dt=dt,
                   perturbation=perturbation, backend=backend)
    print(f"3D rim wake  |  {wake.backend}  |  startup Uy/U = {perturbation:g}", flush=True)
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

    ux, uy, points, strengths, births, remeshed, frame_times = [], [], [], [], [], [], []
    cd, front, back, impulses, path_cd = [], [], [], [], []
    forces, head, front_maps, back_maps = [], [], [], []
    max_residual = 0.
    # Independent equal-area probes between collocation rays and radii.
    check_r = .5*np.sqrt((np.arange(2*resolution)+.5)/(2*resolution))
    probes = check_r[:, None, None]*wake.disk.radial(wake.phi+np.pi/nphi)
    normal_mse = []
    for step, time in enumerate(times):
        if step:
            wake.advance()
        cd.append(float(wake.cd))
        forces.append(wake.force_n)
        head.append(wake.shed_head)
        impulses.append(wake.impulse())
        path_cd.append(wake.pressure.euler_path_cd)
        front_maps.append(wake.front_map)
        back_maps.append(wake.back_map)
        front.append(pressure_profile(wake.front_map, len(radii)))
        back.append(pressure_profile(wake.back_map, len(radii)))
        if step in frames:
            residual = wake.flow3d(wake.disk.targets)[..., 0]
            max_residual = max(max_residual, float(np.max(abs(residual))))
            normal_mse.append(float(np.mean(wake.flow3d(probes)[..., 0]**2)))
            section_x, section_y = wake.flow_plane(x, y)
            if not np.isfinite(section_x).all() or not np.isfinite(section_y).all():
                raise FloatingPointError(f"nonfinite velocity at tU/D = {time:g}")
            ux.append(np.array(section_x, dtype=np.float32))
            uy.append(np.array(section_y, dtype=np.float32))
            points.append(np.array(wake.particles(), dtype=np.float32))
            strengths.append(np.array(wake.gamma, dtype=float))
            births.append(wake.birth.copy())
            remeshed.append(wake.remeshed.copy())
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
    birth = np.full_like(gamma, np.nan)
    regridded = np.zeros_like(gamma, dtype=bool)
    for index, (ring, circulation) in enumerate(zip(points, strengths)):
        packed[index, :len(ring)] = ring
        gamma[index, :len(ring)] = circulation
        birth[index, :len(ring)] = births[index]
        regridded[index, :len(ring)] = remeshed[index]

    mean_force = mean_cd * np.pi / 8
    load = dimensional_load(mean_force, 1.17)
    summary = dict(config=dict(model="3D rim shedding", resolution=resolution, nphi=nphi, dt=dt,
                               perturbation=perturbation, backend=wake.backend),
                   duration=duration, average_from=average_from, frame_stride=stride,
                   released_particles=steps*nphi, remesh_events=wake.remesh_count,
                   loop_wall_corrections=wake.wall_shifts, max_wall_translation_D=wake.max_wall_shift,
                   max_collocation_residual=max_residual,
                   off_collocation_rms_u_normal=float(np.sqrt(
                       window_mean(frame_times, normal_mse, average_from, duration))),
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
                rim_points=packed, rim_gamma=gamma, rim_birth=birth, t_start=average_from, t_end=duration,
                rim_remeshed=regridded,
                station_y=y, station_x=station_x, station_mean_u=mean_u[:, station_indices],
                force_t=times, cd=cd, force=cd * np.pi / 8, cd_mean=mean_cd,
                force_n=np.asarray(forces), shed_head=np.asarray(head),
                impulse=np.asarray(impulses), euler_path_cd=np.asarray(path_cd),
                pressure_phi_rad=wake.phi, pressure_front_map_pa=np.asarray(front_maps),
                pressure_back_map_pa=np.asarray(back_maps),
                pressure_radii_D=radii, pressure_front_pa=front, pressure_back_pa=back,
                mean_pressure_front_pa=mean_front, mean_pressure_back_pa=mean_back)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "wake.npz", **data)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    np.savetxt(output / "drag.csv", np.column_stack((times, data["force"], cd, forces)),
               delimiter=",", header="t_U_over_D,Fx_over_rho_U2_D2,CD_p,Fx_N", comments="")
    np.savetxt(output / "pressure.csv",
               np.column_stack((radii, mean_front, mean_back, mean_front - mean_back)),
               delimiter=",", header="r_over_D,mean_front_Pa,mean_back_Pa,mean_jump_Pa", comments="")
    rr, phi = np.meshgrid(radii, wake.phi, indexing="ij")
    pf = window_mean(times, front_maps, average_from, duration)
    pb = window_mean(times, back_maps, average_from, duration)
    np.savetxt(output / "pressure_map.csv", np.column_stack(
        [v.ravel() for v in (rr, phi, pf, pb, pf-pb)]), delimiter=",",
        header="r_over_D,phi_rad,mean_front_Pa,mean_back_Pa,mean_jump_Pa", comments="")
    import matplotlib
    matplotlib.use("Agg")
    from wake_plot import mean_figure
    mean_figure(data, output / "mean_wake.png")
    pressure_figure(radii, mean_front, mean_back, average_from, duration, output / "pressure.png")
    azimuth_figure(data, output / "azimuth.png")
    print(f"Mean pressure drag coefficient = {mean_cd:.5f} "
          f"({summary['signed_difference_percent']:+.1f}% vs 1.17)")
    print(f"Disk-average pressure difference = {load['mean_pressure_jump_pa']:.5f} Pa")
    print(f"Mean force = {load['mean_drag_n']:.5f} N")
    print(f"Centreline closure x/D = {summary['recirculation_length_D']}")
    print(f"Results written to {output.resolve()}")
    return summary
