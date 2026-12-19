"""Deformable 3D rim-vorton wake (D=U_inf=1)."""
import numpy as np

from disk_wake import area_vectors, disk_chords, match_area, redistribute, wall_clearance
from rim_induction import DiskPanels, TandemPanels, select_velocity
from rim_pressure import FacePressure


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
    """Release one material vortex line per disk per step into a common flow."""

    def __init__(self, resolution=12, nphi=32, dt=.1, *,
                 perturbation=DEFAULT_PERTURBATION, backend="auto", tilt_deg=0., distance=None):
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
        self.distance = distance
        self.centers = np.zeros((1, 3))
        self.outlet = 8.
        if distance is None:
            self.disk = DiskPanels(resolution, self.phi)
        else:
            # Keep the centers on the world x-axis even when both disks tilt.
            self.centers = self.to_disk(np.array([[0., 0., 0.], [distance, 0., 0.]]))
            self.outlet += distance
            self.disk = TandemPanels(resolution, self.phi, self.centers[1])
        self.rims = self.rim + self.centers[:, None]
        self.collocation = self.disk.collocation
        self.core = .1
        self.nodes = np.empty((0, nphi, 3))
        self.gamma = np.empty(0)
        self.birth = np.empty(0)
        self.rim_disk = np.empty(0, dtype=np.int8)
        self.shed_head = 0. if distance is None else np.zeros(2)
        self.exported_impulse = 0.
        self.remesh_count = 0
        self.remeshed = np.empty(0, dtype=bool)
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
        self._sources = self.sources(self.nodes, self.bound, 0.)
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

    def moments(self, nodes):
        # Centered material derivative includes both tilting and stretching.
        # Normalize the stencil to exactly integrate a circular release's
        # tangent times arc length. The sum on each closed line is zero.
        delta = (np.roll(nodes, -1, axis=1)-np.roll(nodes, 1, axis=1))/2
        return delta*(self.gamma[:, None, None]/np.sinc(2/self.nphi))

    def cores(self, t):
        return np.sqrt(self.core**2 + 4*.002*np.maximum(0., t-self.birth))

    def free_sources(self, nodes, t):
        # Composite trapezoid on stretched edges only. Interior quadrature
        # points are temporary, carry no independent circulation and exactly
        # preserve both the integrated tangent and impulse of each chord.
        core = self.cores(t)
        delta = np.roll(nodes, -1, axis=1)-nodes
        length = np.linalg.norm(delta, axis=-1)
        parts = np.maximum(1, np.ceil(length/(1.5*core[:, None])).astype(int))
        dl = delta/parts[..., None]
        weights = dl*(self.gamma[:, None, None]/np.sinc(2/self.nphi))
        moments = .5*(weights+np.roll(weights, 1, axis=1))
        p, m, c = nodes.reshape(-1, 3), moments.reshape(-1, 3), np.repeat(core, self.nphi)
        row, edge = np.where(parts > 1)
        if len(row):
            counts = parts[row, edge]-1
            starts = np.cumsum(counts)-counts
            offset = np.arange(counts.sum())-np.repeat(starts, counts)+1
            i, j = np.repeat(row, counts), np.repeat(edge, counts)
            interior = nodes[i, j]+offset[:, None]*dl[i, j]
            p = np.concatenate((p, interior))
            m = np.concatenate((m, weights[i, j]))
            c = np.concatenate((c, core[i]))
        return p, m, c

    def _remesh(self, t):
        # Reparameterize only under-resolved, nonuniform lines. The area
        # correction preserves the three components of vortex impulse.
        length = np.linalg.norm(self.nodes-np.roll(self.nodes, 1, axis=1), axis=-1)
        longest = length.max(axis=1)
        refine = (longest > self.cores(t)) & (longest > 1.25*length.mean(axis=1))
        if refine.any():
            old = self.nodes[refine]
            self.nodes[refine] = match_area(redistribute(old), area_vectors(old))
            self.remeshed[refine] = True
            self.remesh_count += int(refine.sum())

    def _enforce_wall(self, nodes, previous=None):
        # A finite step can cross the slip boundary between collocation
        # points. Translate only intersecting lines, preserving vector area.
        if self.distance is None or not len(nodes):
            if np.any(nodes[..., 0] < 0):
                self._record_shift(wall_clearance(nodes, 0.))
            return
        # A deformed loop may wrap around the second rim. Determine the
        # incident side per clipped chord, then choose the smallest rigid
        # translation that keeps all chords on their respective sides.
        center = self.centers[1]
        xmin, xmax, fraction = disk_chords(nodes-center)
        prior = (nodes if previous is None else previous)[..., 0]-center[0]
        before = prior + fraction*(np.roll(prior, -1, axis=1)-prior)
        upstream = before < 0
        on_face = (self.rim_disk == 1) | (self.gamma > 0)
        upstream |= (before == 0) & on_face[:, None]
        first_limit = -disk_chords(nodes)[0].min(axis=1)
        lower = np.maximum(first_limit, np.where(upstream, -np.inf, -xmin).max(axis=1))
        upper = np.where(upstream, -xmax, np.inf).min(axis=1)
        shift = np.clip(0., lower, upper)
        # If deformation closes a gap between chords, find the closest
        # feasible translation among the endpoints of the blocked intervals.
        for i in np.flatnonzero(lower > upper):
            candidates = np.r_[0., first_limit[i], -xmin[i], -xmax[i]]
            cross = ((candidates[:, None] > -xmax[i]) & (candidates[:, None] < -xmin[i]))
            valid = candidates[(candidates >= first_limit[i]) & ~cross.any(axis=1)]
            shift[i] = valid[np.argmin(abs(valid))]
        nodes[..., 0] += shift[:, None]
        self._record_shift(abs(shift))

    def _record_shift(self, shift):
        self.wall_shifts += int(np.count_nonzero(shift))
        self.max_wall_shift = max(self.max_wall_shift, float(shift.max()))

    def sources(self, nodes, bound, t):
        positions, moment, core = self.free_sources(nodes, t)
        disk, weights = self.disk.sources(bound)
        return (np.concatenate((positions, disk)), np.concatenate((moment, weights)),
                np.concatenate((core, np.full(len(disk), self.disk.core))))

    def bound_solution(self, nodes, t):
        incident = self.velocity(self.disk.targets, self.free_sources(nodes, t), t)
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

    def convection(self, nodes, sources, t):
        if not len(nodes):
            return nodes.copy()
        # The separating layer leaves tangentially to the front face within
        # one core of the rim. Keep its actual circumferential velocity.
        front = self.rims.copy()
        front[..., 0] -= self.core*np.where(np.atleast_1d(self.shed_head) < 0, -1., 1.)[:, None]
        points = np.concatenate((nodes, front))
        velocity = self.velocity(points, sources, t)
        u, probe = velocity[:len(nodes)], velocity[len(nodes):]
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
            local[..., 0] *= 1-edge
            local += (edge*(outward-(local*radial).sum(axis=-1)))[..., None]*radial
            u[rows] = local
        return u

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

    def _clip_outlet(self):
        if self.tilt_deg:
            x = self.nodes @ self.rotation[0]
            self.nodes -= np.maximum(x-self.outlet, 0.)[..., None]*self.rotation[0]
        else:
            np.minimum(self.nodes[..., 0], self.outlet, out=self.nodes[..., 0])

    def advance(self):
        t, dt = self.step*self.dt, self.dt
        # Explicit midpoint, including a new disk solve with the deformed
        # material tangents at the intermediate stage.
        mid = self.nodes + .5*dt*self.convection(self.nodes, self._sources, t)
        self._enforce_wall(mid, self.nodes)
        tm = t+.5*dt
        sources = self.sources(mid, self.bound_solution(mid, tm), tm)
        self.nodes += dt*self.convection(mid, sources, tm)
        if not np.isfinite(self.nodes).all():
            raise FloatingPointError("nonfinite particle position, reduce --dt")
        self._enforce_wall(self.nodes, mid)
        self.step += 1
        t = self.step*dt
        # get coordinated, based if disk is tilted
        x = self.nodes @ self.rotation[0] if self.tilt_deg else self.nodes[..., 0]
        # check if vorton is leaving simulation
        leaving = x.min(axis=1) >= self.outlet
        if leaving.any():
            self.exported_impulse += self._impulse(
                self.to_world(self.nodes[leaving]), self.to_world(self.moments(self.nodes)[leaving]))
            self.nodes = self.nodes[~leaving]
            self.gamma, self.birth = self.gamma[~leaving], self.birth[~leaving]
            self.remeshed = self.remeshed[~leaving]
            self.rim_disk = self.rim_disk[~leaving]
        # Close partially exported lines at the outlet. Projection along x
        # preserves axial impulse and avoids arbitrarily long trailing edges.
        self._clip_outlet()
        self._remesh(t)
        self._enforce_wall(self.nodes)
        self._clip_outlet()

        # One circulation per closed line. Average the local vorticity flux,
        # excluding velocity parallel to the rim. The stagnant inner-side
        # closure gives U_outer = 2 |u_sheet| and dGamma/dt = -U_outer²/2.
        bound = self.bound_solution(self.nodes, t)
        edge = self.velocity(self.rims, self.sources(self.nodes, bound, t), t, probe_core=self.core)
        radial = (edge*2*self.rim).sum(axis=-1)
        flux = 2*(edge[..., 0]**2 + radial**2)
        if self.distance is not None:
            # In the recirculating gap the rear rim can see reversed flow.
            # Reversing the incident side reverses the sense of the shear
            # layer. Sum signed fluxes to retain one circulation per line.
            flux[1] *= np.sign(edge[1, :, 0])
        heads = flux.mean(axis=1)
        self.shed_head = float(heads[0]) if self.distance is None else heads
        self.gamma = np.append(self.gamma, -dt*self.shed_head)
        self.birth = np.append(self.birth, np.full(len(heads), t))
        self.remeshed = np.append(self.remeshed, np.zeros(len(heads), dtype=bool))
        self.rim_disk = np.append(self.rim_disk, np.arange(1, len(heads)+1, dtype=np.int8))
        self.nodes = np.concatenate((self.nodes, self.rims))
        self.bound = self.bound_solution(self.nodes, t)
        self._sources = self.sources(self.nodes, self.bound, t)
        self._load()
