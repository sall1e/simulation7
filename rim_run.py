"""Collect a time-resolved rim-wake run and its disk pressure measurements."""

import json
from pathlib import Path

import numpy as np

from rim_wake import DEFAULT_PERTURBATION, RimWake, disk_rotation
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
    if face.ndim == 3:
        return np.stack([pressure_profile(disk, nr) for disk in face])
    if face.ndim == 2 and face.shape[0] == nr:
        face = face.mean(axis=1)
    if face.shape != (nr,) or not np.isfinite(face).all():
        raise ValueError("expected a finite pressure profile for each disk face")
    return face.copy()


def pressure_figure(radius, front, back, start, end, output):
    import matplotlib.pyplot as plt

    front, back = np.atleast_2d(front, back)
    fig, axes = plt.subplots(1, len(front), figsize=(7.2 if len(front) == 1 else 11, 4.6),
                             sharey=True, layout="constrained", squeeze=False)
    fig.suptitle(f"Mean disk-face pressures,  {start:g} ≤ tU∞/D ≤ {end:g}")
    for i, (ax, pf, pb) in enumerate(zip(axes[0], front, back)):
        ax.plot(radius, pf, "o-", label="Upstream face", color="#b36130")
        ax.plot(radius, pb, "s-", label="Downstream face", color="#267787")
        ax.plot(radius, pf-pb, "^-", label="Front minus back", color="#302c57")
        ax.axhline(0, lw=.7, color="#55636a")
        ax.set(xlim=(0, .5), xlabel="Radius  $r/D$")
        if len(front) > 1:
            ax.set_title(["Upstream disk", "Downstream disk"][i])
        ax.legend(frameon=False)
        ax.grid(axis="y", color="#d5dbdc", linewidth=.6)
    axes[0, 0].set_ylabel("Pressure [Pa]")
    try:
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def azimuth_figure(data, output):
    """Follow one vorton from its release until it leaves the domain."""
    import matplotlib.pyplot as plt

    times = data["t"]
    middle = (data["t_start"]+data["t_end"])/2
    start = max(1, np.searchsorted(times, middle))
    birth = data["rim_birth"]
    released = np.nanmax(birth[start])
    selected = birth == released
    if "rim_disk" in data:
        selected &= data["rim_disk"] == 1
    j = len(data["pressure_phi_rad"])//4
    frame, row = np.where(selected & (data["rim_index"] == j))
    if len(frame) < 2:
        return
    rotation = disk_rotation(float(data["tilt_deg"]))
    track = data["rim_points"][frame, row] @ rotation
    angle = np.degrees(np.unwrap(np.arctan2(track[:, 2], track[:, 1])))
    fig, (cross, history) = plt.subplots(1, 2, figsize=(10, 4.5),
                                         gridspec_kw={"width_ratios": (1, 1.4)}, layout="constrained")
    fig.suptitle(f"Вортон j = {j}   ·   випуск на {released:g} с   ·   "
                 f"кут від {angle[0]:.1f}° до {angle[-1]:.1f}°", fontsize=15, weight="bold")
    for k, color in ((0, "#778993"), (-1, "#116965")):
        peers = data["rim_points"][frame[k], selected[frame[k]]] @ rotation
        cross.scatter(*peers[:, 1:].T, s=10, color=color, label=f"{times[frame[k]]:g} с")
        y, z = track[k, 1:]
        cross.plot([0, y], [0, z], "--", color=color, lw=1.2)
        cross.scatter(y, z, color="#b54a21", s=50, zorder=3)
    cross.set(title="Проєкція вортонів на площину диска", xlabel="y/D",
              ylabel="z′/D" if data["tilt_deg"] else "z/D", aspect="equal")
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
            perturbation=DEFAULT_PERTURBATION, backend="auto", tilt_deg=0., distance=None,
            stretching=True, bounds=None):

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
                   perturbation=perturbation, backend=backend, tilt_deg=tilt_deg, distance=distance,
                   stretching=stretching, bounds=bounds)
    tandem = distance is not None
    label = f"Tandem disks, spacing {distance:g} D" if tandem else "3D rim wake"
    print(f"{label}  |  {wake.backend}  |  tilt = {tilt_deg:g} deg  |  "
          f"startup Uy/U = {perturbation:g}", flush=True)
    output = Path(output)
    radii = np.asarray(wake.radii)
    origin = distance if tandem else 0.
    x = wake.section_x(16)
    y = np.arange(-32, 33) / 16
    station_x = np.arange(1, 5)
    times = np.arange(steps + 1, dtype=float) * dt
    times[-1] = duration
    middle = (average_from + duration) / 2
    frames = set(range(0, steps + 1, stride)) | {steps}
    # Keep both enclosing states at each boundary of the reported time means.
    for boundary in (average_from, middle):
        index = int(np.searchsorted(times, boundary))
        frames.update((max(0, index - 1), index))

    ux, uy, points, strengths, births, indices, frame_times = [], [], [], [], [], [], []
    cd, front, back, impulses, path_cd = [], [], [], [], []
    forces, head, front_maps, back_maps = [], [], [], []
    disk_ids, disk_cd, disk_forces, moments = [], [], [], []
    max_residual = 0.
    # check_r gives one radius per equal-area ring. Since enclosed area grows
    # as r², the square root converts each midpoint area fraction to a radius fraction.
    check_r = .5*np.sqrt((np.arange(2*resolution)+.5)/(2*resolution))
    # probes holds (x, y, z) points at each radius, offset by half a sector
    # to check normal velocity between the rays used by the disk solver.
    probes = check_r[:, None, None]*wake.disk.radial(wake.phi+np.pi/nphi)
    probes = probes+wake.centers[:, None, None, :]
    normal_mse, stretch = [], []
    for step, time in enumerate(times):
        if step:
            wake.advance()
        cd.append(float(wake.cd))
        forces.append(wake.force_n)
        head.append(wake.shed_head)
        impulses.append(wake.impulse())
        path_cd.append(sum(p.euler_path_cd for p in wake.pressures)*wake.axial_projection)
        disk_cd.append(wake.cd_by_disk)
        disk_forces.append(wake.force_n_by_disk)
        front_maps.append(wake.front_map)
        back_maps.append(wake.back_map)
        front.append(pressure_profile(wake.front_map, len(radii)))
        back.append(pressure_profile(wake.back_map, len(radii)))
        if step in frames:
            residual = wake.flow_disk(wake.disk.targets)[..., 0]
            max_residual = max(max_residual, float(np.max(abs(residual))))
            normal_mse.append(float(np.mean(wake.flow_disk(probes)[..., 0]**2)))
            section_x, section_y = wake.flow_plane(x, y)
            if not np.isfinite(section_x).all() or not np.isfinite(section_y).all():
                raise FloatingPointError(f"nonfinite velocity at tU/D = {time:g}")
            ux.append(np.array(section_x, dtype=np.float32))
            uy.append(np.array(section_y, dtype=np.float32))
            points.append(np.array(wake.particles(), dtype=np.float32))
            strengths.append(np.array(wake.gamma, dtype=float))
            births.append(wake.birth.copy())
            indices.append(wake.rim_index.copy())
            moments.append(wake.to_world(wake.moments()).astype(np.float32))
            disk_ids.append(wake.rim_disk.copy())
            stretch.append(wake.max_stretch_ratio())
            frame_times.append(time)
        if step % max(1, steps // 8) == 0 or step == steps:
            print(f"tU/D = {time:6.2f}   vortons = {len(wake.gamma)}   "
                  f"max stretch = {wake.max_stretch_ratio():.3g}", flush=True)

    frame_times, ux, uy = np.asarray(frame_times), np.asarray(ux), np.asarray(uy)
    cd, front, back = np.asarray(cd), np.asarray(front), np.asarray(back)
    if not np.isfinite(cd).all():
        raise FloatingPointError("nonfinite pressure-drag history")
    mean_u = window_mean(frame_times, ux, average_from, duration)
    mean_v = window_mean(frame_times, uy, average_from, duration)
    mean_cd = float(window_mean(times, cd, average_from, duration))
    mean_front = window_mean(times, front, average_from, duration)
    mean_back = window_mean(times, back, average_from, duration)
    shape = (len(points), max(map(len, points)))
    packed = np.full((*shape, 3), np.nan, np.float32)
    vectors = np.full_like(packed, np.nan)
    gamma = np.full(shape, np.nan)
    birth = np.full(shape, np.nan)
    rim_index = np.full(shape, -1, dtype=np.int32)
    origins = np.zeros(shape, dtype=np.int8)
    for i, positions in enumerate(points):
        count = len(positions)
        packed[i, :count] = positions
        vectors[i, :count] = moments[i]
        gamma[i, :count] = strengths[i]
        birth[i, :count] = births[i]
        rim_index[i, :count] = indices[i]
        origins[i, :count] = disk_ids[i]

    mean_force = mean_cd * np.pi / 8
    benchmark = not tilt_deg and not tandem
    load = dimensional_load(mean_force, 1.17 if benchmark else None, wake.axial_projection,
                            disk_count=len(wake.centers))
    summary = dict(config=dict(model="3D rim shedding", integrator="RK1", stretching=stretching,
                               bounds_D=wake.bounds.tolist(),
                               resolution=resolution, nphi=nphi, dt=dt,
                               perturbation=perturbation, backend=wake.backend, tilt_deg=tilt_deg),
                   section_plane="y=0" if tilt_deg else "z=0",
                   duration=duration, average_from=average_from, frame_stride=stride,
                   released_particles=steps*nphi*len(wake.centers),
                   max_sampled_stretch_ratio=max(stretch),
                   particle_wall_corrections=wake.wall_shifts, max_wall_translation_D=wake.max_wall_shift,
                   max_collocation_residual=max_residual,
                   off_collocation_rms_u_normal=float(np.sqrt(
                       window_mean(frame_times, normal_mse, average_from, duration))),
                   mean_force_over_rho_U2_D2=mean_force,
                   mean_CD_p=mean_cd, mean_CD=mean_cd,
                   impulse_CD=float(-(impulses[-1]-np.interp(average_from,times,impulses))
                                    /((duration-average_from)*np.pi/8)),
                   euler_path_CD=float(window_mean(times,path_cd,average_from,duration)),
                   load_si=load, **measurements(x-origin, y, mean_u))
    if tandem:
        summary["config"].update(model="3D tandem rim shedding", distance_D=distance)
        summary["station_origin_x_D"] = distance
        summary["CD_reference_area_D2"] = np.pi/4
        disk_means = window_mean(times, disk_cd, average_from, duration)
        summary["disks"] = [
            dict(disk=i+1, x_D=i*distance, mean_CD_p=float(value),
                 load_si=dimensional_load(float(value)*np.pi/8, None, wake.axial_projection))
            for i, value in enumerate(disk_means)]
    if benchmark:
        summary.update(benchmark_CD=1.17, signed_difference_percent=100 * (mean_cd / 1.17 - 1))
    summary["subwindows"] = []
    for left, right in ((average_from, middle), (middle, duration)):
        field = window_mean(frame_times, ux, left, right)
        summary["subwindows"].append(dict(start=left, end=right,
            mean_CD_p=float(window_mean(times, cd, left, right)), **measurements(x-origin, y, field)))
    profiles = np.array([np.interp(station_x, x-origin, row) for row in mean_u])
    data = dict(x=x, y=y, u=ux, v=uy, mean_u=mean_u, mean_v=mean_v, t=frame_times,
                bounds_D=wake.bounds, rim_points=packed, rim_gamma=gamma, rim_birth=birth, t_start=average_from, t_end=duration,
                rim_index=rim_index, rim_moments=vectors, tilt_deg=tilt_deg,
                max_stretch_ratio=np.asarray(stretch),
                station_y=y, station_x=station_x, station_mean_u=profiles,
                force_t=times, cd=cd, force=cd * np.pi / 8, cd_mean=mean_cd,
                force_n=np.asarray(forces), shed_head=np.asarray(head),
                impulse=np.asarray(impulses), euler_path_cd=np.asarray(path_cd),
                pressure_phi_rad=wake.phi, pressure_front_map_pa=np.asarray(front_maps),
                pressure_back_map_pa=np.asarray(back_maps),
                pressure_radii_D=radii, pressure_front_pa=front, pressure_back_pa=back,
                mean_pressure_front_pa=mean_front, mean_pressure_back_pa=mean_back)
    if tandem:
        data.update(distance_D=distance, disk_centers_D=wake.to_world(wake.centers), rim_disk=origins,
                    cd_by_disk=np.asarray(disk_cd), force_n_by_disk=np.asarray(disk_forces),
                    cd_mean_by_disk=disk_means, station_origin_x_D=origin)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "wake.npz", **data)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    columns = [times, data["force"], cd, forces]
    header = "t_U_over_D,Fx_over_rho_U2_D2,CD_p,Fx_N"
    if tandem:
        columns.extend((disk_cd, disk_forces))
        header += ",CD_p_1,CD_p_2,Fx_1_N,Fx_2_N"
    np.savetxt(output / "drag.csv", np.column_stack(columns), delimiter=",", header=header, comments="")

    def save_pressures(filename, coords, header, pf, pb):
        columns = [np.broadcast_to(a, pf.shape) for a in coords]
        if tandem:
            columns.insert(0, np.repeat([1, 2], pf[0].size))
            header = "disk,"+header
        columns.extend((pf, pb, pf-pb))
        np.savetxt(output/filename, np.column_stack([a.ravel() for a in columns]),
                   delimiter=",", header=header+",mean_front_Pa,mean_back_Pa,mean_jump_Pa", comments="")

    save_pressures("pressure.csv", [radii], "r_over_D", mean_front, mean_back)
    rr, phi = np.meshgrid(radii, wake.phi, indexing="ij")
    pf = window_mean(times, front_maps, average_from, duration)
    pb = window_mean(times, back_maps, average_from, duration)
    save_pressures("pressure_map.csv", [rr, phi], "r_over_D,phi_rad", pf, pb)
    import matplotlib
    matplotlib.use("Agg")
    from wake_plot import mean_figure
    mean_figure(data, output / "mean_wake.png")
    pressure_figure(radii, mean_front, mean_back, average_from, duration, output / "pressure.png")
    azimuth_figure(data, output / "azimuth.png")
    comparison = f" ({summary['signed_difference_percent']:+.1f}% vs 1.17)" if benchmark else ""
    if tandem:
        for item in summary["disks"]:
            print(f"Disk {item['disk']}   CD = {item['mean_CD_p']:.5f}   "
                  f"force = {item['load_si']['mean_drag_n']:.5f} N")
    print(f"Mean pressure drag coefficient = {mean_cd:.5f}{comparison}")
    print(f"Disk-average pressure difference = {load['mean_pressure_jump_pa']:.5f} Pa")
    print(f"Mean force = {load['mean_drag_n']:.5f} N")
    for region in summary["reversed_axis_intervals"]:
        end = region["end_D"]
        limit = f"{end:.3f}" if end is not None else "beyond section"
        print(f"Reverse flow x/D = {region['start_D']:.3f} to {limit} "
              f"({region['samples']} axis samples)")
    print(f"Results written to {output.resolve()}")
    return summary
