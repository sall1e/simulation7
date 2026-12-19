"""Run the disk wake, replay an existing solution, or export an animation."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from disk_wake import Config, Wake
from rim_wake import DEFAULT_DT, DEFAULT_PERTURBATION
from wake_metrics import dimensional_load, measurements


def step_number(time, dt, name):
    if not np.isfinite(time):
        raise ValueError(f"{name} must be finite")
    n = round(time/dt)
    if not np.isclose(n*dt, time, rtol=0, atol=1e-8):
        raise ValueError(f"{name} must be an integer multiple of dt")
    return n


def integral_mean(fields, times):
    weights = np.diff(times) / (times[-1]-times[0])
    return np.einsum("i,ijk->jk", weights/2, fields[1:]+fields[:-1])


def run(cfg, end_time, start_time, stride, output):
    steps = step_number(end_time, cfg.dt, "duration")
    first = step_number(start_time, cfg.dt, "average-from")
    if not 0 <= first < steps or stride < 1:
        raise ValueError("require 0 <= average-from < duration and a positive frame stride")
    if start_time < cfg.ramp_time:
        raise ValueError("begin averaging after the freestream reaches its final speed")
    x = np.arange(-12, 73)/16
    y = np.arange(-24, 25)/16
    xx, yy = np.meshgrid(x, y)
    plane = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    # Independent normal-velocity probes between collocation locations.
    radius = 0.5*np.sqrt((np.arange(10)+0.5)/10)
    theta = (np.arange(19)+0.25)*2*np.pi/19
    probes = np.stack(np.broadcast_arrays(np.zeros((10, 19)),
                      radius[:, None]*np.cos(theta), radius[:, None]*np.sin(theta)),
                      axis=-1).reshape(-1, 3)
    wake = Wake(cfg)
    impulses = []
    station_y = np.arange(-128, 129)/16
    sx, sy = np.meshgrid(np.arange(1, 5), station_y)
    section_probes = np.column_stack((sx.ravel(), sy.ravel(), np.zeros(sx.size)))
    frame_steps, nodes, gammas, us, vs, profiles = [], [], [], [], [], []
    face_rms, collocation_error = [], []
    split = (steps+first)//2
    for step in range(steps+1):
        if step:
            wake.advance()
        impulses.append(wake.impulse())
        if step % stride == 0 or step in (first, split, steps):
            frame_steps.append(step)
            u = wake.flow(plane).reshape(*xx.shape, 3)
            us.append(u[:, :, 0])
            vs.append(u[:, :, 1])
            active = wake.gamma != 0
            nodes.append(wake.nodes[active].astype(np.float32))
            gammas.append(wake.gamma[active].copy())
            profiles.append(wake.flow(section_probes)[:, 0].reshape(sx.shape))
            if step >= first:
                face_rms.append(float(np.mean(wake.flow(probes)[:, 0]**2)))
                residual = wake.flow(wake.disk.targets)[:, 0]
                collocation_error.append(np.max(abs(residual)))
        if step % max(1, steps//8) == 0:
            print(f"tU/D = {step*cfg.dt:6.2f}   active loops = {len(wake.gamma)}", flush=True)

    t = np.array(frame_steps)*cfg.dt
    us, vs = np.array(us), np.array(vs)
    include = np.array(frame_steps) >= first
    u_mean, v_mean = (integral_mean(f[include], t[include]) for f in (us, vs))
    impulse = np.array(impulses)
    force = -np.diff(impulse)/cfg.dt
    cd = force/(np.pi/8)
    mean_cd = cd[first:].mean()
    maxrings = max(len(snapshot) for snapshot in nodes)
    packed = np.full((len(nodes), maxrings, cfg.nphi, 3), np.nan, dtype=np.float32)
    strengths = np.full((len(nodes), maxrings), np.nan)
    for index, rings in enumerate(nodes):
        packed[index, :len(rings)] = rings
        strengths[index, :len(rings)] = gammas[index]
    profiles = np.array(profiles)
    station_means = integral_mean(profiles[include], t[include])

    def wake_summary(field, sampled_profiles):
        stats = measurements(x, y, field)
        stats["stations"] = measurements(sx[0], station_y, sampled_profiles)["stations"]
        return stats

    data = dict(x=x, y=y, t=t, u=us.astype(np.float32), v=vs.astype(np.float32),
                nodes=packed, gamma=strengths, mean_u=u_mean, mean_v=v_mean, t_start=start_time,
                station_y=station_y, station_x=sx[0], station_mean_u=station_means,
                t_end=end_time, force_t=(np.arange(steps)+0.5)*cfg.dt,
                cd=cd, cd_mean=mean_cd, impulse=impulse, force=force)
    summary = dict(config=asdict(cfg), duration=end_time, average_from=start_time,
                   frame_stride=stride, mean_field_samples=int(include.sum()),
                   mean_force_over_rho_U2_D2=float(force[first:].mean()),
                   mean_CD=float(mean_cd), benchmark_CD=1.17,
                   signed_difference_percent=float(100*(mean_cd/1.17-1)),
                   max_collocation_residual=float(max(collocation_error)),
                   off_collocation_rms_u_normal=float(np.sqrt(np.mean(face_rms))),
                   loop_wall_corrections=wake.wall_shifts, max_wall_translation_D=wake.max_wall_shift,
                   **wake_summary(u_mean, station_means))
    load = dimensional_load(summary["mean_force_over_rho_U2_D2"], summary["benchmark_CD"])
    summary["load_si"] = load
    summary["subwindows"] = []
    for left, right in ((first, split), (split, steps)):
        if left == right:
            continue
        sel = (np.asarray(frame_steps) >= left) & (np.asarray(frame_steps) <= right)
        window = integral_mean(us[sel], t[sel])
        summary["subwindows"].append(dict(start=left*cfg.dt, end=right*cfg.dt,
            mean_CD=float(cd[left:right].mean()),
            **wake_summary(window, integral_mean(profiles[sel], t[sel]))))
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"wake.npz", **data)
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                       encoding="utf-8")
    np.savetxt(output/"drag.csv", np.column_stack((data["force_t"], force, cd)),
               delimiter=",", header="t_mid_U_over_D,Fx_over_rho_U2_D2,CD", comments="")
    import matplotlib
    matplotlib.use("Agg")
    from wake_plot import mean_figure
    mean_figure(data, output/"mean_wake.png")
    print(f"Mean CD = {mean_cd:.5f} ({summary['signed_difference_percent']:+.1f}% vs 1.17)")
    print(f"Mean front-to-back pressure difference from drag = {load['mean_pressure_jump_pa']:.4f} Pa"
          f" (benchmark equivalent {load['benchmark_equivalent_pressure_jump_pa']:.4f} Pa)")
    print(f"Centreline closure x/D = {summary['recirculation_length_D']}")
    print(f"Results written to {output.resolve()}")


def main(*, tandem=False):
    description = "Two identical disks in tandem along the x-axis." if tandem else __doc__
    parser = argparse.ArgumentParser(description=description)
    sub = parser.add_subparsers(dest="command", required=True)
    default_results = Path(__file__).resolve().parent / "results" / ("tandem" if tandem else "rim3d")
    live = sub.add_parser("live", help="display the rim-shed vortons and pressure drag as they evolve")
    batch = sub.add_parser("run", help="save the rim-shedding wake, pressure and drag")
    for command in (live, batch):
        if tandem:
            command.add_argument("--distance", type=float, default=1.,
                                 help="center-to-center distance along x in disk diameters (default 1)")
        command.add_argument("--bounds", type=float, nargs=6,
                             metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
                             help="fixed 3D view and vorton removal limits in world coordinates (D)")
        command.add_argument("--no-stretching", dest="stretching", action="store_false",
                             help="keep each vorton moment fixed at its release value")
        command.add_argument("--dt", "--delta-tau", type=float, default=DEFAULT_DT,
                             help="dimensionless time per physical step (default %(default)g)")
        command.add_argument("--duration", type=float, default=40., help="final tU/D (default 40)")
        command.add_argument("--average-from", type=float, help="start of averaging (default halfway)")
        command.add_argument("--resolution", type=int, default=12, help="disk resolution (default 12)")
        command.add_argument("--nphi", type=int, default=32, help="vortons per disk per step (default 32)")
        command.add_argument("--tilt-deg", type=float, default=0.,
                             help="rotate the disk about y, moving +z toward +x (default 0)")
        command.add_argument("--perturbation", type=float, default=DEFAULT_PERTURBATION,
                             help="peak startup crossflow Uy/U (default %(default)g, 0 for axial inflow)")
        command.add_argument("--backend", choices=("auto", "numpy", "cuda"), default="auto",
                             help="direct induction solver (auto uses CUDA when CuPy is available)")
    batch.add_argument("--output", type=Path, help=f"output directory (default: results/{default_results.name})")
    batch.add_argument("--frame-stride", type=int, default=4, help="steps per archived frame")
    if not tandem:
        solver = sub.add_parser("legacy-run", help="run the earlier filament impulse model")
        solver.add_argument("--duration", type=float, default=72.)
        solver.add_argument("--average-from", type=float, default=36.)
        solver.add_argument("--frame-stride", type=int, default=4, help="time steps per saved frame")
        solver.add_argument("--dt", "--delta-tau", type=float, default=Config.dt)
        solver.add_argument("--nphi", type=int, default=Config.nphi, help="vortons per free loop")
        solver.add_argument("--radial", type=int, default=Config.radial, help="radial disk panel rows")
        solver.add_argument("--core", type=float, default=Config.core, help="wake core radius / D")
        solver.add_argument("--outlet", type=float, default=Config.outlet, help="wake truncation x/D")
        solver.add_argument("--output", type=Path, default=default_results.parent / "legacy")
    for command in ("animate", "gif"):
        view = sub.add_parser(command, help="replay or export a saved run")
        view.add_argument("data", nargs="?", type=Path,
                          default=default_results / "wake.npz",
                          help=f"saved wake (default: results/{default_results.name}/wake.npz)")
        if command == "gif":
            view.add_argument("--output", type=Path, help="default: GIF beside the input archive")
    args = parser.parse_args()
    if args.command in ("live", "run"):
        average_from = args.duration / 2 if args.average_from is None else args.average_from
        distance = args.distance if tandem else None
        try:
            if args.command == "live":
                from wake_plot import live_mesh
                live_mesh(args.resolution, args.duration, average_from, delta_tau=args.dt, nphi=args.nphi,
                          perturbation=args.perturbation, backend=args.backend, tilt_deg=args.tilt_deg,
                          distance=distance, stretching=args.stretching, bounds=args.bounds)
            else:
                from rim_run import run_rim
                name = default_results.name
                if tandem and distance != 1.:
                    name += f"_{distance:g}D"
                if args.tilt_deg:
                    name += f"_tilt_{args.tilt_deg:g}"
                output = args.output or default_results.with_name(name)
                run_rim(args.resolution, args.nphi, args.dt, args.duration, average_from,
                        args.frame_stride, output, perturbation=args.perturbation,
                        backend=args.backend, tilt_deg=args.tilt_deg, distance=distance,
                        stretching=args.stretching, bounds=args.bounds)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.command == "legacy-run":
        try:
            cfg = Config(dt=args.dt, nphi=args.nphi, radial=args.radial,
                         core=args.core, outlet=args.outlet)
            run(cfg, args.duration, args.average_from, args.frame_stride, args.output)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        if not args.data.is_file():
            parser.error(f"no saved wake at {args.data}. Run 'python {parser.prog} run' first.")
        output = None
        if args.command == "gif":
            import matplotlib
            matplotlib.use("Agg")
            output = args.output or args.data.with_suffix(".gif")
            output.parent.mkdir(parents=True, exist_ok=True)
        from wake_plot import animate
        with np.load(args.data, allow_pickle=False) as data:
            animate(data, output)


if __name__ == "__main__":
    main()
