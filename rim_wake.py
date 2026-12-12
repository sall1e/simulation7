"""Deterministic, rotationally symmetric 3D rim-vorton model (D=U_inf=1)."""
import numpy as np


class RingKernel:
    """Azimuthal sum of the N regularized 3D point-vorton kernels on a meridian."""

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
    """Each physical step releases N tangential particles at radius D/2."""

    def __init__(self, resolution=12, nphi=32, dt=.1):
        if resolution < 4 or nphi < 8:
            raise ValueError("use at least 4 radial panels and 8 vortons around the rim")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("delta-tau must be finite and positive")
        self.dt, self.nphi, self.step = dt, nphi, 0
        self.kernel = RingKernel(nphi)
        self.bound_kernel = RingKernel(max(256, 8*resolution))
        self.theta = 2*np.pi*np.arange(nphi)/nphi
        self.dr = .5/resolution
        self.panel_r = np.arange(1, resolution+1)*self.dr
        self.collocation = self.panel_r-.5*self.dr
        self.bound_core = .5*self.dr
        # A fixed physical filter lets angular quadrature be refined without
        # also changing the modeled initial thickness of the shear layer.
        self.core = .1
        green, _ = self.bound_kernel.influence(np.zeros(resolution), self.collocation,
                                               0., self.panel_r, self.bound_core)
        self.inverse = np.linalg.inv(green)
        self.x = np.array([])
        self.r = np.array([])
        self.gamma = np.array([])
        self.birth = np.array([])
        self.bound = np.zeros(resolution)
        self.shed_head = 0.
        self.exported_impulse = 0.
        from rim_pressure import FacePressure
        self.pressure = FacePressure(resolution)
        self._load()

    @staticmethod
    def bulk(t):
        return np.sin(.5*np.pi*min(t/2, 1))**2

    def sources(self, x, r, sx, sr, gamma, core):
        ax, rad = self.kernel.influence(x, r, sx, sr, core)
        return (ax*gamma).sum(axis=1), (rad*gamma).sum(axis=1)

    def cores(self, t):
        # Age-dependent core spreading regularizes unresolved shear-layer mixing.
        return np.sqrt(self.core**2 + 4*.002*np.maximum(0., t-self.birth))

    def bound_solution(self, sx, sr, t):
        free, _ = self.sources(np.zeros_like(self.collocation), self.collocation,
                               sx, sr, self.gamma, self.cores(t))
        return self.inverse @ (-self.bulk(t)-free)

    def velocity(self, x, r, sx, sr, bound, t, probe_core=0.):
        free_core = np.hypot(self.cores(t), probe_core)
        bound_core = np.hypot(self.bound_core, probe_core)
        ux, ur = self.sources(x, r, sx, sr, self.gamma, free_core)
        ax, rad = self.bound_kernel.influence(x, r, 0., self.panel_r, bound_core)
        bx, br = (ax*bound).sum(axis=1), (rad*bound).sum(axis=1)
        return self.bulk(t)+ux+bx, ur+br

    def convection(self, x, r, bound, t):
        ux, ur = self.velocity(x, r, x, r, bound, t)
        # At a sharp rim the separating front layer initially moves tangent
        # to the face. Use the sheet-average speed in the unresolved core.
        uf, vf = self.velocity(np.array([-self.core]), np.array([.5]), x, r, bound, t)
        edge = np.exp(-(x*x+(r-.5)**2)/self.core**2)
        return (1-edge)*ux, (1-edge)*ur + edge*.5*np.hypot(uf[0], vf[0])

    def impulse(self):
        return self.exported_impulse + np.pi*(self.gamma @ self.r**2 + self.bound @ self.panel_r**2)

    def flow(self, x, r):
        x, r = np.broadcast_arrays(x, r)
        shape = x.shape
        fx, fr = x.ravel(), r.ravel()
        u, v = np.empty_like(fx, dtype=float), np.empty_like(fr, dtype=float)
        for lo in range(0, len(u), 256):
            take = slice(lo, lo+256)
            u[take], v[take] = self.velocity(fx[take], fr[take], self.x, self.r,
                                             self.bound, self.step*self.dt)
        return u.reshape(shape), v.reshape(shape)

    def flow_plane(self, x, y):
        xx, yy = np.meshgrid(x, y)
        ux, ur = self.flow(xx, abs(yy))
        return ux, ur*np.sign(yy)

    def particles(self):
        # Rotational symmetry reduces advection to x and r. Every angular
        # particle retains its identity and its tangent direction e_theta.
        y = self.r[:, None]*np.cos(self.theta)
        z = self.r[:, None]*np.sin(self.theta)
        return np.stack((np.broadcast_to(self.x[:, None], y.shape), y, z), axis=-1)

    def _load(self):
        t = self.step*self.dt
        self.radii, self.pressure_front, self.pressure_back, self.cd = self.pressure.update(
            self.flow, t, self.dt, self.bulk(t), wake_head_defect=self.shed_head)

    def advance(self):
        t, dt = self.step*self.dt, self.dt
        # Midpoint advection; enforce the disk condition at both stages.
        ux, ur = self.convection(self.x, self.r, self.bound, t)
        xm, rm = self.x+.5*dt*ux, self.r+.5*dt*ur
        bound_mid = self.bound_solution(xm, rm, t+.5*dt)
        ux, ur = self.convection(xm, rm, bound_mid, t+.5*dt)
        self.x += dt*ux
        self.r += dt*ur
        if np.any(self.r <= 0):
            raise ValueError("a ring crossed the symmetry axis; reduce --delta-tau")
        self.step += 1
        t = self.step*dt
        keep = self.x < 8
        self.exported_impulse += np.pi*(self.gamma[~keep] @ self.r[~keep]**2)
        self.x, self.r = self.x[keep], self.r[keep]
        self.gamma, self.birth = self.gamma[keep], self.birth[keep]
        self.bound = self.bound_solution(self.x, self.r, t)
        # Stagnant-inner-side free-sheet closure: U_sheet=(U_outer+0)/2.
        # Flux of azimuthal vorticity is -U_outer²/2 with our orientation.
        # Estimate the velocity seen by a finite newborn blob at the rim.
        # Combine source and probe core widths in quadrature to keep the
        # point value of a nearly singular bound filament out of the flux.
        uc, vc = self.velocity(np.array([0.]), np.array([.5]), self.x, self.r,
                               self.bound, t, probe_core=self.core)
        self.shed_head = float(2*(uc[0]**2+vc[0]**2))
        shed = -dt*self.shed_head
        self.gamma = np.append(self.gamma, shed)
        self.birth = np.append(self.birth, t)
        self.x = np.append(self.x, 0.)
        self.r = np.append(self.r, .5)
        self.bound = self.bound_solution(self.x, self.r, t)
        self._load()
