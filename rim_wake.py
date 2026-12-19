"""Independent 3D rim vortons (D=U_inf=1)."""
import numpy as np

from rim_induction import DiskPanels, TandemPanels, select_velocity
from rim_pressure import FacePressure


DEFAULT_DT = .05

# A reproducible seed for azimuthal instability, relative to final U_inf.
DEFAULT_PERTURBATION = 0.


def disk_rotation(tilt_deg):
    """Map disk coordinates to world coordinates, with +z tilting toward +x."""
    sine, cosine = np.sin(np.deg2rad(tilt_deg)), np.cos(np.deg2rad(tilt_deg))
    return np.array([[cosine, 0., sine], [0., 1., 0.], [-sine, 0., cosine]])


class RingKernel:
    """Axisymmetric reference kernel for comparison with a circular release."""

    def __init__(self, count):
        theta = 2*np.pi*np.arange(count)/count
        cosine = np.cos(theta)
        # All rings share their angular grid. Tabulate only the dimensionless
        # geometric factor, retaining the actual discrete particle quadrature.
        self.logq = np.linspace(-25, 0, 8193)
        ratio = np.exp(self.logq[:, None])
        distance = ratio + (1-ratio)*np.sin(theta/2)**2
        weights = distance**-1.5
        self.total = weights.mean(axis=1)
        self.difference = (weights*(1-cosine)).mean(axis=1)

    def influence(self, x, r, sx, sr, core):
        dx = x[:, None]-sx
        r = r[:, None]
        d2 = dx*dx + core**2
        scale = d2 + (r+sr)**2
        logq = np.log((d2+(r-sr)**2)/scale)
        total = np.interp(logq, self.logq, self.total)
        diff = np.interp(logq, self.logq, self.difference)
        factor = .5*sr/(scale*np.sqrt(scale))
        axial = factor*((sr-r)*total + r*diff)
        radial = factor*dx*(total-diff)
        radial = np.where(r == 0, 0, radial)
        return axial, radial


class RimWake:
    """Release nphi independent vortons per disk per step into a common flow."""

    def __init__(self, resolution=12, nphi=32, dt=DEFAULT_DT, *,
                 perturbation=DEFAULT_PERTURBATION, backend="auto", tilt_deg=0., distance=None,
                 stretching=True, bounds=None):
        if (not isinstance(resolution, (int, np.integer)) or not isinstance(nphi, (int, np.integer))
                or resolution < 4 or nphi < 8):
            raise ValueError("use at least 4 radial panels and 8 vortons around the rim")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("delta-tau must be finite and positive")
        if not np.isfinite(perturbation):
            raise ValueError("perturbation must be finite")
        if not np.isfinite(tilt_deg) or abs(tilt_deg) >= 90.:
            raise ValueError("tilt-deg must be finite and between -90 and 90 degrees")
        if distance is not None and (not np.isfinite(distance) or distance <= 0):
            raise ValueError("distance must be finite and positive, in disk diameters")
        self.dt, self.nphi, self.step = dt, nphi, 0
        self.perturbation = perturbation
        # The disk panel solve, release, wall and pressure paths use disk coordinates.
        self.tilt_deg = tilt_deg
        self.rotation = disk_rotation(tilt_deg)
        self.axial_projection = float(self.rotation[0, 0])
        self.backend, self.induce = select_velocity(backend)
        self.phi = 2*np.pi*np.arange(nphi)/nphi
        self.rim = .5*DiskPanels.radial(self.phi)
        # Tangent times the arc length represented by one release site.
        self.rim_dl = np.cross([1., 0., 0.], self.rim)*(2*np.pi/nphi)
        self.distance = distance
        self.centers = np.zeros((1, 3))
        # Fixed world-frame limits, shared by the solver and the 3-D view.
        if bounds is None:
            bounds = (-.75, (distance or 0.)+8., -2., 2., -2., 2.)
        self.bounds = np.array(bounds, dtype=float).reshape(3, 2)
        lo, hi = self.bounds.T
        if not np.isfinite(self.bounds).all() or np.any(lo >= hi):
            raise ValueError("bounds must be finite, with each minimum below its maximum")
        radius = .5*np.linalg.norm(self.rotation[:, 1:], axis=1)
        if np.any(lo > -radius) or np.any(hi < radius+[distance or 0., 0., 0.]):
            raise ValueError("bounds must contain all disk rims")
        self.outlet = hi[0]
        if distance is None:
            self.disk = DiskPanels(resolution, self.phi)
        else:
            # Keep the centers on the world x-axis even when both disks tilt.
            self.centers = self.to_disk(np.array([[0., 0., 0.], [distance, 0., 0.]]))
            self.disk = TandemPanels(resolution, self.phi, self.centers[1])
        self.rims = self.rim + self.centers[:, None]
        self.collocation = self.disk.collocation
        self.core = .1
        self.stretching = stretching
        self.nodes = np.empty((0, 3))
        self.dl = np.empty((0, 3))
        self.rim_index = np.empty(0, dtype=int)
        self.gamma = np.empty(0)
        self.birth = np.empty(0)
        self.rim_disk = np.empty(0, dtype=np.int8)
        self.shed_head = 0. if distance is None else np.zeros(2)
        self.exported_impulse = 0.
        self.wall_shifts = 0
        self.max_wall_shift = 0.
        # If the second pressure axis would pierce the first disk, start it
        # on the first rear trace instead. Keep both traces inside the gap.
        self.gap_path = distance is not None and abs(self.centers[1, 2]) <= .5
        offset = min(self.disk.dr/2, self.centers[1, 0]/4) if self.gap_path else self.disk.dr/2
        self.pressures = [FacePressure(resolution, nphi=nphi, trace_offset=offset)]
        if distance is not None:
            start = offset-self.centers[1, 0] if self.gap_path else -8.
            self.pressures.append(FacePressure(resolution, nphi=nphi, trace_offset=offset,
                                               axis_start=start))
        self.pressure = self.pressures[0]
        self.bound = np.zeros(self.disk.targets.shape[:-1])
        self._sources = self.sources(self.bound, 0.)
        self._load()

    @staticmethod
    def bulk(t):
        return np.sin(.5*np.pi*min(t/2, 1))**2

    def stream(self, t):
        # Uniform transverse startup gust. It ends with the axial ramp and
        # does not change the positions or spacing of any newborn particles.
        gust = self.perturbation*np.sin(.5*np.pi*t)**2 if 0 < t < 2 else 0.
        return np.array([self.bulk(t), gust, 0.])

    def to_world(self, vectors):
        return vectors @ self.rotation.T if self.tilt_deg else vectors

    def to_disk(self, vectors):
        return vectors @ self.rotation if self.tilt_deg else vectors

    @property
    def theta(self):
        points = self.to_world(self.nodes)
        return np.arctan2(points[..., 2], points[..., 1]) % (2*np.pi)

    def particles(self):
        return self.to_world(self.nodes.copy())

    def moments(self):
        # Circulation stays fixed while the independent material vector evolves.
        return self.gamma[:, None]*self.dl

    def max_stretch_ratio(self):
        """Largest active material length relative to its value at release."""
        return float(np.linalg.norm(self.dl, axis=1).max(initial=0.)/(np.pi/self.nphi))

    def cores(self, t):
        return np.sqrt(self.core**2 + 4*.002*np.maximum(0., t-self.birth))

    def free_sources(self, t):
        return self.nodes, self.moments(), self.cores(t)

    def _enforce_wall(self, nodes, previous):
        # Check the intersection of each Euler trajectory with the disk.
        # A particle starting on a face can leave on its shedding side.
        for number, center in enumerate(self.centers, 1):
            before = previous[:, 0]-center[0]
            after = nodes[:, 0]-center[0]
            upstream = before < 0
            if number == 2:
                upstream |= (before == 0) & ((self.rim_disk == 1) | (self.gamma > 0))
            crossing = np.flatnonzero(np.where(upstream, after > 0, after < 0))
            if not len(crossing):
                continue
            fraction = before[crossing]/(before[crossing]-after[crossing])
            start = previous[crossing, 1:]
            yz = start + fraction[:, None]*(nodes[crossing, 1:]-start)
            hit = crossing[np.linalg.norm(yz-center[1:], axis=1) < .5]
            if len(hit):
                self.wall_shifts += len(hit)
                self.max_wall_shift = max(self.max_wall_shift, float(abs(after[hit]).max()))
                nodes[hit, 0] = center[0]

    def sources(self, bound, t):
        positions, moment, core = self.free_sources(t)
        disk, weights = self.disk.sources(bound)
        return (np.concatenate((positions, disk)), np.concatenate((moment, weights)),
                np.concatenate((core, np.full(len(disk), self.disk.core))))

    def bound_solution(self, t):
        incident = self.velocity(self.disk.targets, self.free_sources(t), t)
        return self.disk.solve(incident[..., 0])

    def velocity(self, points, sources, t, probe_core=0.):
        positions, moment, core = sources
        if probe_core:
            core = np.hypot(core, probe_core)
        u = self.induce(points.reshape(-1, 3), positions, moment, core)
        return u.reshape(points.shape) + self.to_disk(self.stream(t))

    def flow_disk(self, points):
        """Velocity at disk-frame points, in disk-frame components."""
        return self.velocity(points, self._sources, self.step*self.dt)

    def flow3d(self, points):
        """World-frame velocity at arbitrary (..., 3) world-frame points."""
        return self.to_world(self.flow_disk(self.to_disk(np.asarray(points, dtype=float))))

    def flow(self, x, r):
        """Compatibility probes at y=r, z=0, including signed y."""
        x, r = np.broadcast_arrays(x, r)
        u = self.flow3d(np.stack((x, r, np.zeros_like(x)), axis=-1))
        return u[..., 0], u[..., 1]

    def section_x(self, samples_per_diameter):
        """Display both centers and the same 4.5D wake after the last one.

        This function creates an array of X coordinates where the program 
            will calculate the airflow velocity for visualization."""
        end = (self.distance or 0.)+4.5
        intervals = min(1024, int(np.ceil((end+.75)*samples_per_diameter)))
        return np.linspace(-.75, end, intervals+1)

    def flow_plane(self, x, y):
        if self.tilt_deg:
            x, z = np.meshgrid(x, y)
            u = self.flow3d(np.stack((x, np.zeros_like(x), z), axis=-1))
            return u[..., 0], u[..., 2]
        return self.flow(*np.meshgrid(x, y))

    def convection(self, nodes, sources, t, directions=None):
        """Particle velocities and optionally their derivatives along material vectors."""
        if not len(nodes):
            return nodes.copy() if directions is None else (nodes.copy(), directions.copy())
        # The separating layer leaves tangentially to the front face within
        # one core of the rim. Keep its actual circumferential velocity.
        front = self.rims.copy()
        front[..., 0] -= self.core*np.where(np.atleast_1d(self.shed_head) < 0, -1., 1.)[:, None]
        probe = self.velocity(front, sources, t)
        if directions is None:
            u = self.velocity(nodes, sources, t)
        else:
            u, du = self.induce(nodes, *sources, directions=directions)
            u += self.to_disk(self.stream(t))
        probe_r = (probe*2*self.rim).sum(axis=-1)
        speed = .5*np.hypot(probe[..., 0], probe_r)
        # Each separating layer uses the velocity at its own rim.
        for number, center in enumerate(self.centers, 1):
            rows = self.rim_disk == number
            x, y, z = np.moveaxis(nodes[rows]-center, -1, 0)
            r = np.hypot(y, z)
            angle = np.arctan2(z, y)
            radial = DiskPanels.radial(angle)
            edge = np.exp(-(x*x+(r-.5)**2)/self.core**2)
            outward = np.interp(angle, self.phi, speed[number-1], period=2*np.pi)
            local = u[rows]
            correction = outward-(local*radial).sum(axis=1)
            if directions is not None:
                # Differentiate the same rim correction used for advection.
                # The probe speeds stay fixed when varying a target position.
                v = directions[rows]
                dr = (v*radial).sum(axis=1)
                tangent = np.cross([1., 0., 0.], radial)
                dphi = np.divide((v*tangent).sum(axis=1), r, out=np.zeros_like(r), where=r > 0)
                d_radial = dphi[:, None]*tangent
                d_edge = -2*edge*(x*v[:, 0]+(r-.5)*dr)/self.core**2
                # Symmetric slope at the knots of the periodic linear interpolant.
                h = 1.e-6
                slope = (np.interp(angle+h, self.phi, speed[number-1], period=2*np.pi)
                         - np.interp(angle-h, self.phi, speed[number-1], period=2*np.pi))/(2*h)
                grad = du[rows]
                d_corr = slope*dphi-(grad*radial + local*d_radial).sum(axis=1)
                grad[:, 0] = (1-edge)*grad[:, 0]-d_edge*local[:, 0]
                grad += (d_edge*correction+edge*d_corr)[:, None]*radial
                grad += (edge*correction)[:, None]*d_radial
                du[rows] = grad
            local[:, 0] *= 1-edge
            local += (edge*correction)[:, None]*radial
            u[rows] = local
        return u if directions is None else (u, du)

    @staticmethod
    def _impulse(p, moment):
        return float(.5*np.sum(p[..., 1]*moment[..., 2]-p[..., 2]*moment[..., 1]))

    def impulse(self):
        p, moment = self._sources[:2]
        return self.exported_impulse + self._impulse(self.to_world(p), self.to_world(moment))

    def _load(self):
        t = self.step*self.dt
        stream = self.to_disk(self.stream(t))
        loads = []
        for pressure, center, head in zip(self.pressures, self.centers, np.atleast_1d(self.shed_head)):
            reference = self.pressure.rear_pressure(center[2]) if self.gap_path and loads else None
            loads.append(pressure.update(
                lambda points: self.flow_disk(points+center), t, self.dt, stream[0],
                transverse=stream[1:], wake_head_defect=head, reference_pressure=reference))
        self.radii = self.pressure.radii
        front = np.stack([load[1] for load in loads])
        back = np.stack([load[2] for load in loads])
        self.cd_by_disk = np.array([load[3] for load in loads])*self.axial_projection
        self.force_n_by_disk = ((front-back).mean(axis=-1) @ self.pressure.areas
                                * self.axial_projection)
        self.cd = float(self.cd_by_disk.sum())
        self.force_n = float(self.force_n_by_disk.sum())
        self.front_map, self.back_map = (front[0], back[0]) if self.distance is None else (front, back)
        self.pressure_front = self.front_map.mean(axis=-1)
        self.pressure_back = self.back_map.mean(axis=-1)

    def advance(self):
        t, dt = self.step*self.dt, self.dt
        # Forward Euler (RK1) uses the flow at the start of the step.
        if self.stretching:
            velocity, rate = self.convection(self.nodes, self._sources, t, self.dl)
            dl = self.dl + dt*rate
            if not np.isfinite(dl).all():
                raise FloatingPointError("nonfinite vorton moment, reduce --dt")
        else:
            velocity = self.convection(self.nodes, self._sources, t)
            dl = self.dl
        nodes = self.nodes + dt*velocity
        if not np.isfinite(nodes).all():
            raise FloatingPointError("nonfinite particle position, reduce --dt")
        self._enforce_wall(nodes, self.nodes)
        self.nodes, self.dl = nodes, dl
        self.step += 1
        t = self.step*dt

        world = self.to_world(self.nodes)
        lo, hi = self.bounds.T
        leaving = np.any((world < lo) | (world > hi), axis=1)
        if leaving.any():
            self.exported_impulse += self._impulse(
                world[leaving], self.to_world(self.moments()[leaving]))
            keep = ~leaving
            self.nodes = self.nodes[keep]
            self.dl = self.dl[keep]
            self.gamma = self.gamma[keep]
            self.birth = self.birth[keep]
            self.rim_disk = self.rim_disk[keep]
            self.rim_index = self.rim_index[keep]

        # Evaluate the local shedding flux before adding any new vortons.
        bound = self.bound_solution(t)
        edge = self.velocity(self.rims, self.sources(bound, t), t, probe_core=self.core)
        radial = (edge*2*self.rim).sum(axis=-1)
        flux = 2*(edge[..., 0]**2 + radial**2)
        if self.distance is not None:
            # In the recirculating gap the rear rim can see reversed flow.
            # Reversing the incident side reverses the sense of the shear
            # layer locally.
            flux[1] *= np.sign(edge[1, :, 0])
        heads = flux.mean(axis=1)
        self.shed_head = float(heads[0]) if self.distance is None else heads
        self.gamma = np.append(self.gamma, -dt*flux.ravel())
        self.birth = np.append(self.birth, np.full(flux.size, t))
        disk_ids = np.arange(1, len(heads)+1, dtype=np.int8)
        self.rim_disk = np.append(self.rim_disk, np.repeat(disk_ids, self.nphi))
        self.rim_index = np.append(self.rim_index, np.tile(np.arange(self.nphi), len(heads)))
        self.nodes = np.concatenate((self.nodes, self.rims.reshape(-1, 3)))
        self.dl = np.concatenate((self.dl, np.tile(self.rim_dl, (len(heads), 1))))
        self.bound = self.bound_solution(t)
        self._sources = self.sources(self.bound, t)
        self._load()
