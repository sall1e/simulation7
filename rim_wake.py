"""Deformable 3D rim-vorton wake (D=U_inf=1)."""
import numpy as np

from disk_wake import area_vectors, match_area, redistribute, wall_clearance
from rim_induction import DiskPanels, select_velocity
from rim_pressure import FacePressure


# A reproducible seed for azimuthal instability, relative to final U_inf.
DEFAULT_PERTURBATION = 1.e-6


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
    """One closed material vortex line of N moving quadrature points per step."""

    def __init__(self, resolution=12, nphi=32, dt=.1, *,
                 perturbation=DEFAULT_PERTURBATION, backend="auto"):
        if (not isinstance(resolution, (int, np.integer)) or not isinstance(nphi, (int, np.integer))
                or resolution < 4 or nphi < 8):
            raise ValueError("use at least 4 radial panels and 8 vortons around the rim")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("delta-tau must be finite and positive")
        if not np.isfinite(perturbation):
            raise ValueError("perturbation must be finite")
        self.dt, self.nphi, self.step = dt, nphi, 0
        self.perturbation = perturbation
        self.backend, self.induce = select_velocity(backend)
        self.phi = 2*np.pi*np.arange(nphi)/nphi
        self.rim = .5*DiskPanels.radial(self.phi)
        self.disk = DiskPanels(resolution, self.phi)
        self.collocation = self.disk.collocation
        self.core = .1
        self.nodes = np.empty((0, nphi, 3))
        self.gamma = np.empty(0)
        self.birth = np.empty(0)
        self.shed_head = self.exported_impulse = 0.
        self.remesh_count = 0
        self.remeshed = np.empty(0, dtype=bool)
        self.wall_shifts = 0
        self.max_wall_shift = 0.
        self.pressure = FacePressure(resolution, nphi=nphi)
        self.bound = np.zeros((resolution, nphi))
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

    @property
    def theta(self):
        return np.arctan2(self.nodes[..., 2], self.nodes[..., 1]) % (2*np.pi)

    def particles(self):
        return self.nodes.copy()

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

    def _enforce_wall(self, nodes):
        # A finite step can cross the slip boundary between collocation
        # points. Translate only intersecting lines, preserving vector area.
        if np.any(nodes[..., 0] < 0):
            shift = wall_clearance(nodes, 0.)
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
        return u.reshape(points.shape) + self.stream(t)

    def flow3d(self, points):
        """Cartesian velocity at arbitrary (..., 3) locations."""
        return self.velocity(np.asarray(points, dtype=float), self._sources, self.step*self.dt)

    def flow(self, x, r):
        """Compatibility probes at y=r, z=0, including signed y."""
        x, r = np.broadcast_arrays(x, r)
        u = self.flow3d(np.stack((x, r, np.zeros_like(x)), axis=-1))
        return u[..., 0], u[..., 1]

    def flow_plane(self, x, y):
        return self.flow(*np.meshgrid(x, y))

    def convection(self, nodes, sources, t):
        if not len(nodes):
            return nodes.copy()
        # The separating layer leaves tangentially to the front face within
        # one core of the rim. Keep its actual circumferential velocity.
        front = self.rim.copy()
        front[:, 0] = -self.core
        points = np.concatenate((nodes, front[None]))
        velocity = self.velocity(points, sources, t)
        u, probe = velocity[:-1], velocity[-1]
        probe_r = (probe*2*self.rim).sum(axis=-1)
        speed = .5*np.hypot(probe[:, 0], probe_r)
        x, y, z = np.moveaxis(nodes, -1, 0)
        r = np.hypot(y, z)
        angle = np.arctan2(z, y)
        radial = DiskPanels.radial(angle)
        edge = np.exp(-(x*x+(r-.5)**2)/self.core**2)
        outward = np.interp(angle, self.phi, speed, period=2*np.pi)
        u[..., 0] *= 1-edge
        u += (edge*(outward-(u*radial).sum(axis=-1)))[..., None]*radial
        return u

    @staticmethod
    def _impulse(p, moment):
        return float(.5*np.sum(p[..., 1]*moment[..., 2]-p[..., 2]*moment[..., 1]))

    def impulse(self):
        return self.exported_impulse + self._impulse(*self._sources[:2])

    def _load(self):
        t = self.step*self.dt
        self.radii, self.front_map, self.back_map, self.cd = self.pressure.update(
            self.flow3d, t, self.dt, self.bulk(t), transverse=self.stream(t)[1:],
            wake_head_defect=self.shed_head)
        self.pressure_front = self.front_map.mean(axis=1)
        self.pressure_back = self.back_map.mean(axis=1)
        self.force_n = float((self.pressure_front-self.pressure_back) @ self.pressure.areas)

    def advance(self):
        t, dt = self.step*self.dt, self.dt
        # Explicit midpoint, including a new disk solve with the deformed
        # material tangents at the intermediate stage.
        mid = self.nodes + .5*dt*self.convection(self.nodes, self._sources, t)
        self._enforce_wall(mid)
        tm = t+.5*dt
        sources = self.sources(mid, self.bound_solution(mid, tm), tm)
        self.nodes += dt*self.convection(mid, sources, tm)
        if not np.isfinite(self.nodes).all():
            raise FloatingPointError("nonfinite particle position, reduce --dt")
        self._enforce_wall(self.nodes)
        self.step += 1
        t = self.step*dt
        leaving = self.nodes[..., 0].min(axis=1) >= 8
        if leaving.any():
            self.exported_impulse += self._impulse(self.nodes[leaving], self.moments(self.nodes)[leaving])
            self.nodes = self.nodes[~leaving]
            self.gamma, self.birth = self.gamma[~leaving], self.birth[~leaving]
            self.remeshed = self.remeshed[~leaving]
        # Close partially exported lines at the outlet. Projection along x
        # preserves axial impulse and avoids arbitrarily long trailing edges.
        np.minimum(self.nodes[..., 0], 8., out=self.nodes[..., 0])
        self._remesh(t)
        self._enforce_wall(self.nodes)
        np.minimum(self.nodes[..., 0], 8., out=self.nodes[..., 0])

        # One circulation per closed line. Average the local vorticity flux,
        # excluding velocity parallel to the rim. The stagnant inner-side
        # closure gives U_outer = 2 |u_sheet| and dGamma/dt = -U_outer²/2.
        bound = self.bound_solution(self.nodes, t)
        edge = self.velocity(self.rim, self.sources(self.nodes, bound, t), t, probe_core=self.core)
        radial = (edge*2*self.rim).sum(axis=1)
        self.shed_head = float(2*np.mean(edge[:, 0]**2 + radial**2))
        self.gamma = np.append(self.gamma, -dt*self.shed_head)
        self.birth = np.append(self.birth, t)
        self.remeshed = np.append(self.remeshed, False)
        self.nodes = np.concatenate((self.nodes, self.rim[None]))
        self.bound = self.bound_solution(self.nodes, t)
        self._sources = self.sources(self.nodes, self.bound, t)
        self._load()
