"""Matplotlib views of a disk-wake simulation in diameter/freestream units."""

import matplotlib.pyplot as plt
from matplotlib import animation, colors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np

from rim_wake import DEFAULT_PERTURBATION, RimWake
from wake_metrics import dimensional_load, width


# Keep one scale for every frame and for the mean. Cream denotes freestream.
LEVELS = np.linspace(-1, 2, 31)
VELOCITY_MAP = colors.LinearSegmentedColormap.from_list(
    "disk_velocity",
    [(0, "#943547"), (1/3, "#e89a75"), (2/3, "#faf8ed"), (1, "#448ba7")],
)
NORM = colors.Normalize(LEVELS[0], LEVELS[-1])
INK = "#253744"
TEAL = "#116965"
REVERSE = "#84293f"


def _colorbar(fig, axis):
    bar = fig.colorbar(
        ScalarMappable(norm=NORM, cmap=VELOCITY_MAP), cax=axis,
        orientation="horizontal", ticks=[-1, -.5, 0, .5, 1, 1.5, 2], extend="both",
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, length=3)
    bar.set_label(r"Axial velocity  $u_x/U_\infty$", fontsize=10)


def _streamlines(ax, x, y, u, v):
    # Integrating each side separately also prevents a streamline integrator
    # from bridging across a zero-thickness disk when it takes a large step.
    for side in (x <= 0, x >= 0):
        if np.count_nonzero(side) < 2:
            continue
        xs = x[side]
        # streamplot needs equally spaced coordinates. Interpolate if the
        # solver sampled the plane with a stretched or locally refined grid.
        gx = np.linspace(xs[0], xs[-1], len(xs))
        gy = np.linspace(y[0], y[-1], len(y))
        components = []
        for field in (u[:, side], v[:, side]):
            rows = np.array([np.interp(gx, xs, row) for row in field])
            uniform = np.array([np.interp(gy, y, col) for col in rows.T]).T
            components.append(uniform)
        ux, uy = components
        density_x = max(.33, 1.35 * np.ptp(xs) / np.ptp(x))
        # Pair seeds on the open part of x=0 so the two integrations join
        # smoothly around the rim. Interior seeds sample separated eddies.
        lateral = np.linspace(gy[0], gy[-1], 26)[1:-1]
        outside = lateral[np.abs(lateral) > .5]
        seeds = [(0, yy) for yy in outside if xs[0] <= 0 <= xs[-1]]
        for xx in np.linspace(gx[0], gx[-1], 9)[1:-1]:
            seeds.extend((xx, yy) for yy in lateral)
        ax.streamplot(gx, gy, ux, uy, color=INK, density=(density_x, .84),
                      linewidth=.57, arrowsize=.65, minlength=.08, zorder=3,
                      start_points=np.asarray(seeds))


def _slice(ax, x, y, u, v):
    ax.contourf(x, y, u, LEVELS, cmap=VELOCITY_MAP, norm=NORM, extend="both")
    _streamlines(ax, x, y, u, v)
    if np.nanmin(u) < 0 < np.nanmax(u):
        ax.contour(x, y, u, [0], colors=[REVERSE], linewidths=1.5, zorder=4)
    ax.plot([0, 0], [-.5, .5], color=INK, lw=3.6, solid_capstyle="butt", zorder=5)
    ax.set(xlabel=r"$x/D$", ylabel=r"$y/D$", xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=9, length=3)
    for spine in ax.spines.values():
        spine.set_color("#a5afb3")


def _key():
    return [
        Line2D([0], [0], color=INK, lw=3.6, label="Disk"),
        Line2D([0], [0], color=REVERSE, lw=1.5, label=r"$u_x=0$"),
    ]


def _disk_axes(ax, x, y):
    theta = np.linspace(0, 2*np.pi, 129)
    rim = np.column_stack((np.zeros_like(theta), .5*np.cos(theta), .5*np.sin(theta)))
    # From the upstream camera the disk occludes the released sheet. Give
    # its face a stable order as 3-D collections otherwise sort as a whole.
    ax.add_collection3d(Poly3DCollection([rim], facecolor="#e8c9a2", zorder=5,
                                         edgecolor="#5b4539", linewidth=.9))
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(y[0], y[-1]),
           xlabel=r"$x/D$", ylabel=r"$y/D$", zlabel=r"$z/D$")
    ax.set_box_aspect((np.ptp(x), np.ptp(y), np.ptp(y)), zoom=.94)
    ax.view_init(elev=20, azim=-115)
    if x[0] < 0:
        ax.quiver(.95*x[0], 0, 0, -.7*x[0], 0, 0, color=INK,
                  linewidth=1.5, arrow_length_ratio=.30, zorder=7)
    ax.tick_params(labelsize=8, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=4, integer=True, min_n_ticks=3))
        axis.pane.set_facecolor("#f6f8f7")
        axis.pane.set_edgecolor("#cdd6d7")
    ax.grid(False)


def _filaments(ax, nodes, bounds):
    # Preserve the azimuthal connectivity. Mark each vorton midpoint.
    rings = nodes[np.isfinite(nodes).all(axis=(1, 2))]
    if len(rings):
        segments = np.stack((rings, np.roll(rings, -1, axis=1)), axis=2).reshape(-1, 2, 3)
        mid = segments.mean(axis=1)
        inside = ((segments >= bounds[0]) & (segments <= bounds[1])).all(axis=(1, 2))
        if np.any(inside):
            ax.add_collection3d(Line3DCollection(segments[inside], colors=TEAL, zorder=2,
                                                 linewidths=.58, alpha=.4))
            ax.scatter(*mid[inside].T, color=TEAL, s=2.5, alpha=.7, depthshade=False,
                       linewidths=0, zorder=3)


def _particles(ax, positions, strength, bounds, scale):
    inside = ((positions >= bounds[0]) & (positions <= bounds[1])).all(axis=1)
    valid = inside & np.isfinite(strength)
    # Particles upstream of the disk can cover its face from this viewpoint.
    for side, order in ((positions[:, 0] >= 0, 3), (positions[:, 0] < 0, 6)):
        take = valid & side
        if np.any(take):
            ax.scatter(*positions[take].T, c=strength[take], cmap=scale.cmap, norm=scale.norm,
                       s=6, alpha=.80, depthshade=False, linewidths=0, zorder=order)


class WakeAxes3D(Axes3D):
    """Use a wide viewport with the same projected scale in both directions."""

    def apply_aspect(self, position=None):
        box = self.get_position(original=True) if position is None else position
        self._set_position(box, "active")
        pixels = box.transformed(self.figure.transFigure)
        ratio = pixels.width / pixels.height
        self.set_top_view()
        # Allow vertical space for the disk and rotated coordinate labels
        # even on ultrawide displays.
        self.viewLim.intervalx *= max(1., ratio/1.5)
        self.viewLim.intervaly *= max(1./ratio, 1./1.5)


def _animation_axes(fig, x, y):
    """Give the 3D wake the left two thirds of the animation window."""
    wake = fig.add_axes([.005, .10, .65, .68], axes_class=WakeAxes3D, computed_zorder=False)
    _disk_axes(wake, x, y)
    section = fig.add_axes([.68, .25, .30, .43])
    _colorbar(fig, fig.add_axes([.71, .115, .24, .014]))
    return wake, section


def _rim_points(ax, rings):
    """Display all released vortons at the actual coordinates advanced by the solver."""
    finite = np.isfinite(rings).all(axis=(1, 2))
    rings = rings[finite]
    if not len(rings):
        return
    flat = rings.reshape(-1, 3)
    # A ring can leave the displayed axial section. Keep such rings in the
    # 3D view and expand in half-diameter increments without resetting rotation.
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    extended = np.column_stack((np.minimum(limits[:, 0], np.floor(2*flat.min(axis=0))/2),
                                np.maximum(limits[:, 1], np.ceil(2*flat.max(axis=0))/2)))
    if np.any(extended != limits):
        ax.set(xlim=extended[0], ylim=extended[1], zlim=extended[2])
        ax.set_box_aspect(extended[:, 1]-extended[:, 0], zoom=.94)
    for points, color, size, alpha, order in (
            (rings[:-1].reshape(-1, 3), TEAL, 4, .62, 3),
            (rings[-1], "#bf592f", 12, 1., 4)):
        if len(points):
            ax.scatter(*points.T, color=color, s=size, alpha=alpha, depthshade=False,
                       linewidths=0, zorder=order)


def _release_legend(fig):
    handles = [Line2D([], [], marker="o", ls="", color=color, ms=size, label=label)
               for color, size, label in [("#bf592f", 5, "Latest rim release"),
                                          (TEAL, 4, "Earlier releases")]]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.045, .061),
               frameon=False, ncol=2, fontsize=10, handlelength=1.0)


def live_mesh(resolution, duration, average_from, delta_tau=None, nphi=32, *,
              perturbation=DEFAULT_PERTURBATION, backend="auto"):
    """Advance each physical rim-release step and display the native vortex positions."""
    dt = .1 if delta_tau is None else delta_tau
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("--delta-tau must be finite and positive")
    if not np.isfinite(duration) or not 0 <= average_from < duration:
        raise ValueError("require finite 0 <= average-from < duration")
    wake = RimWake(resolution=resolution, nphi=nphi, dt=dt,
                   perturbation=perturbation, backend=backend)
    steps = round(duration/wake.dt)
    if steps*wake.dt <= average_from:
        raise ValueError("averaging requires at least one step after the start time")
    x = np.arange(-9, 55)/12
    y = np.arange(-18, 19)/12
    fig = plt.figure(figsize=(14, 8))
    fig.canvas.manager.set_window_title("Live circular disk simulation")
    fig.text(.045, .94, f"3D circular disk wake  ·  {wake.backend.upper()}",
             fontsize=19, fontweight="bold", color=INK)
    clock = fig.text(.96, .94, "", ha="right", fontsize=12)
    current = fig.text(.045, .872, "", fontsize=12)
    running = fig.text(.045, .822, f"Mean begins at {average_from:g} s", fontsize=12)
    physical = dimensional_load(0., 1.17)
    q = physical["dynamic_pressure_pa"]
    fig.text(.96, .872, f"Benchmark  1.17     Equivalent Δp = {1.17*q:.3f} Pa", ha="right")
    fig.text(.68, .766, "Instantaneous streamlines  ·  z = 0", fontsize=11, fontweight="bold")
    ax3, plane = _animation_axes(fig, x, y)
    static_collections = len(ax3.collections)
    _release_legend(fig)
    fig.legend(handles=_key(), loc="lower left", bbox_to_anchor=(.68, .695),
               frameon=False, ncol=2, fontsize=9)
    fig.canvas.manager.full_screen_toggle()
    plt.show(block=False)
    integral = 0.
    last_cd = float(wake.cd)
    for index in range(steps+1):
        fig.canvas.flush_events()
        if not plt.fignum_exists(fig.number):
            return
        if index:
            wake.advance()
        t = wake.step*wake.dt
        cd = float(wake.cd)
        if index and t > average_from:
            # Integrate the linearly interpolated force endpoints even when
            # the requested averaging start falls inside the current step.
            weight = min(wake.dt, t-average_from)
            start_cd = cd + (last_cd-cd)*weight/wake.dt
            integral += .5*(start_cd+cd)*weight
            mean = integral/(t-average_from)
            running.set_text(f"Mean since {average_from:g} s     "
                             f"$C_{{D,p}}$ = {mean:.3f}     Δp = {q*mean:.3f} Pa")
        last_cd = cd
        clock.set_text(f"Simulated time  {t:.3f} / {steps*wake.dt:g} s    ·    Δτ = {wake.dt:g}")
        current.set_text(f"Pressure drag  $C_{{D,p}}$ = {cd:.3f}     "
                         f"Disk-average front − back  {q*cd:.3f} Pa")
        for artist in ax3.collections[static_collections:]:
            artist.remove()
        _rim_points(ax3, wake.particles())
        plane.clear()
        ux, uy = wake.flow_plane(x, y)
        _slice(plane, x, y, ux, uy)
        fig.canvas.draw()
        fig.canvas.flush_events()
    print(f"Mean pressure CD = {mean:.5f}, mean pressure jump = {q*mean:.5f} Pa", flush=True)
    plt.show(block=True)


def animate(data, output=None):
    """Show interactive playback, or write all sampled frames to a GIF file."""
    x, y = data["x"], data["y"]
    times = data["t"]
    # Indexing an NpzFile inside draw would decompress the entire series for
    # each displayed frame. Extract the arrays once.
    u, v = data["u"], data["v"]
    bounds = np.array([[x[0], y[0], y[0]], [x[-1], y[-1], y[-1]]])
    particle_mesh = "vorton_points" in data
    rim_wake = "rim_points" in data
    coefficient = "C_{D,p}" if rim_wake or particle_mesh else "C_D"
    fig = plt.figure(figsize=(14, 8))
    title = "Rim vorton replay" if rim_wake else (
        "Vorton mesh replay" if particle_mesh else "Filament model replay")
    fig.canvas.manager.set_window_title(title)
    fig.text(.045, .92, title, fontsize=20, fontweight="bold", color=INK)
    clock = fig.text(.96, .925, "", ha="right", fontsize=12, color=INK)
    force_times = np.asarray(data["force_t"])
    drag_history = np.asarray(data["cd"])
    mean_drag = float(data["cd_mean"])
    average_start = float(data["t_start"])
    drag_label = fig.text(.045, .863, "", fontsize=10, color=INK)
    fig.text(.96, .863,
             rf"Mean ${coefficient}={mean_drag:.3f}$  ($tU_\infty/D \geq {average_start:g}$)"
             r"     Benchmark $C_D\approx 1.17$",
             ha="right", fontsize=10, color=INK)
    q = dimensional_load(0., 1.17)["dynamic_pressure_pa"]
    if rim_wake:
        positions = data["rim_points"]
        heading = "Vortons released at the disk rim"
        _release_legend(fig)
    elif particle_mesh:
        positions, strengths = data["vorton_points"], data["vorton_strength"]
        finite = np.isfinite(strengths) & np.isfinite(positions).all(axis=-1)
        maximum = float(np.max(strengths, where=finite, initial=0.0))
        scale = ScalarMappable(norm=colors.PowerNorm(.5, vmin=0, vmax=maximum or 1),
                               cmap="viridis_r")
        bar = fig.colorbar(scale, cax=fig.add_axes([.16, .07, .34, .014]),
                           orientation="horizontal")
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8, length=3)
        bar.set_label(r"Vorticity magnitude  $|\omega|D/U_\infty$", fontsize=10)
        heading = "Sampled vortons before remeshing"
    else:
        nodes = data["nodes"]
        heading = "Vortons in 3D"
    fig.text(.045, .811, heading, fontsize=12, fontweight="bold")
    fig.text(.68, .811, "Instantaneous streamlines  ·  z = 0",
             fontsize=12, fontweight="bold")
    ax3, plane = _animation_axes(fig, x, y)
    static_collections = len(ax3.collections)
    fig.legend(handles=_key(), loc="lower left", bbox_to_anchor=(.68, .737),
               frameon=False, ncol=2, fontsize=9)

    def draw(index):
        for artist in ax3.collections[static_collections:]:
            artist.remove()
        plane.clear()
        if rim_wake:
            _rim_points(ax3, positions[index])
        elif particle_mesh:
            _particles(ax3, positions[index], strengths[index], bounds, scale)
        else:
            _filaments(ax3, nodes[index], bounds)
        _slice(plane, x, y, u[index], v[index])
        clock.set_text(r"$tU_\infty/D$" + f" = {times[index]:.2f}")
        if force_times[0] <= times[index] <= force_times[-1]:
            current_drag = np.interp(times[index], force_times, drag_history)
            value = rf"Instantaneous ${coefficient}={current_drag:.3f}$"
            if rim_wake or particle_mesh:
                value += f"     Disk-average Δp = {q*current_drag:.3f} Pa"
            drag_label.set_text(value)
        else:
            drag_label.set_text(rf"Instantaneous ${coefficient}$ = —")

    movie = animation.FuncAnimation(fig, draw, frames=len(times), interval=110,
                                    cache_frame_data=False)
    if output is None:
        fig.canvas.manager.full_screen_toggle()
        plt.show()
    else:
        try:
            movie.save(output, writer=animation.PillowWriter(fps=9), dpi=90)
        finally:
            plt.close(fig)
    return movie


def mean_figure(data, output):
    """Save the mean flow, matched experimental widths and streamwise drag."""
    x, y = data["x"], data["y"]
    start, mean = float(data["t_start"]), float(data["cd_mean"])
    end = float(data["t"][-1])
    times, cd = data["force_t"], data["cd"]
    fig = plt.figure(figsize=(12, 8.3))
    fig.text(.065, .933, "Circular disk wake and drag", fontsize=21, fontweight="bold", color=INK)
    fig.text(.065, .891, rf"Averaged over  ${start:g}\leq tU_\infty/D\leq {end:g}$",
             fontsize=11)
    particle_mesh = "vorton_points" in data
    rim_wake = "rim_points" in data
    coefficient = "C_{D,p}" if particle_mesh or rim_wake else "C_D"
    if particle_mesh or rim_wake:
        load = dimensional_load(mean * np.pi/8, 1.17)
        fig.text(.65, .951, "Mean front-to-back pressure jump", fontsize=10, color=INK)
        fig.text(.65, .925, f"Simulation  {load['mean_pressure_jump_pa']:.3f} Pa     "
                 f"Benchmark  {load['benchmark_equivalent_pressure_jump_pa']:.3f} Pa",
                 fontsize=10, fontweight="bold", color=INK)
        fig.text(.65, .898, rf"$U_\infty={load['freestream_m_s']:g}$ m/s, "
                 rf"$\rho={load['density_kg_m3']:g}$ kg/m³", fontsize=9, color=INK)
    fig.text(.065, .823, "Mean flow in the axial plane", fontsize=12, fontweight="bold")
    plane = fig.add_axes([.065, .440, .49, .34])
    _slice(plane, x, y, data["mean_u"], data["mean_v"])
    fig.legend(handles=_key(), loc="center right", bbox_to_anchor=(.555, .83),
               frameon=False, ncol=2, fontsize=9)
    _colorbar(fig, fig.add_axes([.17, .350, .28, .014]))

    fig.text(.65, .823, "Full width at half the centreline deficit", fontsize=12,
             fontweight="bold")
    spread = fig.add_axes([.65, .466, .31, .288])
    sy = data["station_y"]
    model_widths = []
    for profile in data["station_mean_u"].T:
        level = (1 + profile[len(sy)//2]) / 2
        value = width(sy, profile, level)
        model_widths.append(np.nan if value is None else value)
    spread.plot(data["station_x"], model_widths, "o-", color=TEAL, markersize=5,
                label="Simulation")
    spread.errorbar([1, 2, 3, 4], [1.40, 1.31, 1.32, 1.51], yerr=.05,
                    fmt="s--", color="#a66439", mfc="white", ms=5, capsize=3,
                    lw=1.2, label="Carmody (1964)")
    spread.set(xlabel=r"Downstream position  $x/D$", ylabel=r"Full width / $D$",
               xticks=[1, 2, 3, 4], xlim=(.8, 4.2))
    spread.set_ylim(bottom=0)
    spread.grid(axis="y", color="#d3dcde", lw=.55)
    spread.spines[["top", "right"]].set_visible(False)
    spread.legend(loc="lower left", bbox_to_anchor=(0, 1.015), frameon=False, ncol=2,
                  fontsize=9, borderaxespad=0)
    fig.text(.65, .358, "Measurements read from Carmody's velocity profiles,\n"
             "reproduced in ORNL Fig. 99. Reading precision ≈ ±0.05 D.",
             fontsize=9, linespacing=1.45, color=INK)

    drag = fig.add_axes([.065, .082, .895, .145])
    drag_title = "Drag from face pressures" if rim_wake else (
        "Drag from disk-normal reaction" if particle_mesh else "Drag from vortex impulse")
    drag.set_title(drag_title, loc="left", fontsize=12, fontweight="bold", pad=10)
    drag.axvspan(start, end, color=TEAL, alpha=.065, label="Averaging interval")
    drag.plot(times, cd, color=TEAL, lw=1.1, label=rf"Instantaneous ${coefficient}$")
    drag.plot([start, end], [mean, mean], color=INK, lw=1.6, ls="--",
              label=rf"Mean ${coefficient}={mean:.3f}$")
    drag.axhline(1.17, color="#a66439", ls=":", lw=1.75, label="Benchmark 1.17")
    drag.set(xlabel=r"$tU_\infty/D$", ylabel=rf"${coefficient}$", xlim=(0, end))
    drag.grid(axis="y", color="#d3dcde", lw=.55)
    drag.spines[["top", "right"]].set_visible(False)
    drag.legend(loc="lower right", bbox_to_anchor=(1, 1.035), ncol=4,
                frameon=False, fontsize=9, columnspacing=1.4, handlelength=2)
    try:
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)
