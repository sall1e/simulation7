"""Inviscid disk wake. Coordinates (x,y,z) are in disk diameters."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    dt: float = 0.15
    nphi: int = 20
    radial: int = 4
    sectors: int = 8
    core: float = 0.085
    perturbation: float = 0.002
    ramp_time: float = 2.0
    outlet: float = 8.0

    def __post_init__(self):
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        if self.radial < 2 or self.nphi < 8 or self.sectors < 3:
            raise ValueError("need at least 2 radial panels, 8 wake nodes and 3 sectors")
        if not np.isfinite(self.core) or self.core <= 0:
            raise ValueError("core must be finite and positive")
        if not 0 <= self.perturbation < 0.2 / (2*self.radial+1):
            raise ValueError("perturbation must keep the new loop outside the disk")
        release_radius = (self.radial+1)/(2*self.radial+1)
        if (release_radius-self.perturbation)*np.cos(np.pi/self.nphi) <= 0.5:
            raise ValueError("increase nphi so that every new polygon edge clears the rim")
        if not np.isfinite(self.ramp_time) or self.ramp_time < 0:
            raise ValueError("ramp time must be finite and nonnegative")
        if self.outlet <= 4.5 or not np.isfinite(self.outlet):
            raise ValueError("place the outlet downstream of the sampled wake")


def ring_nodes(radius, count):
    theta = 2*np.pi*np.arange(count)/count
    return np.column_stack((np.zeros(count), radius*np.cos(theta), radius*np.sin(theta)))


def loop_impulse(nodes, gamma):
    """Axial Kelvin impulse / (rho U D^3) of closed oriented polygons."""
    y, z = nodes[..., 1], nodes[..., 2]
    areas = 0.5 * (y*np.roll(z, -1, axis=1) - z*np.roll(y, -1, axis=1)).sum(axis=1)
    return float(gamma @ areas)


def induction(targets, positions, moments, core, edges=None):
    """Blob velocity and optional conservative oriented-area rate per edge."""
    out = np.empty_like(targets, dtype=float)
    sx, sy, sz = np.ascontiguousarray(positions.T)
    mx, my, mz = np.ascontiguousarray(moments.T)
    rates = np.empty_like(out) if edges is not None else None
    batch = max(8, min(256, 65536 // max(1, len(sx))))
    for i in range(0, len(targets), batch):
        block = targets[i:i+batch]
        dx = block[:, 0, None] - sx
        dy = block[:, 1, None] - sy
        dz = block[:, 2, None] - sz
        r2 = dx*dx + dy*dy + dz*dz + core*core
        inv = 1 / (r2 * np.sqrt(r2))
        dx *= inv
        dy *= inv
        dz *= inv
        # Independent contractions avoid a temporary (targets,sources,3) array.
        zy, yz = np.einsum("ij,j->i", dz, my), np.einsum("ij,j->i", dy, mz)
        xz, zx = np.einsum("ij,j->i", dx, mz), np.einsum("ij,j->i", dz, mx)
        yx, xy = np.einsum("ij,j->i", dy, mx), np.einsum("ij,j->i", dx, my)
        out[i:i+batch] = np.column_stack((zy-yz, xz-zx, yx-xy))
        if rates is not None:
            ex, ey, ez = edges[i:i+batch].T
            rates[i:i+batch] = np.column_stack((
                ex*np.einsum("ij,j->i", dx, mx) + ey*xy + ez*xz,
                ex*yx + ey*np.einsum("ij,j->i", dy, my) + ez*yz,
                ex*zx + ey*zy + ez*np.einsum("ij,j->i", dz, mz)))
    if rates is None:
        return out / (4*np.pi)
    return out / (4*np.pi), rates / (4*np.pi)


def velocity(targets, positions, moments, core):
    return induction(targets, positions, moments, core)


def area_vectors(nodes):
    return np.cross(nodes, np.roll(nodes, -1, axis=1)).sum(axis=1)/2


def redistribute(nodes):
    """Resample a closed polygon at equal arc-length intervals."""
    closed = np.concatenate((nodes, nodes[:, :1]), axis=1)
    lengths = np.linalg.norm(np.diff(closed, axis=1), axis=2)
    arclength = np.pad(np.cumsum(lengths, axis=1), ((0, 0), (1, 0)))
    new = np.empty_like(nodes)
    fractions = np.arange(nodes.shape[1])/nodes.shape[1]
    for j, arc in enumerate(arclength):
        sample = fractions*arc[-1]
        for axis in range(3):
            new[j, :, axis] = np.interp(sample, arc, closed[j, :, axis])
    return new


def match_area(nodes, wanted):
    """Minimum-norm displacement to enforce each loop's three impulse moments."""
    for _ in range(8):
        error = wanted - area_vectors(nodes)
        if np.max(abs(error)) < 1e-11:
            return nodes
        tangent = (np.roll(nodes, -1, axis=1) - np.roll(nodes, 1, axis=1))/2
        gram = np.swapaxes(tangent, 1, 2) @ tangent
        matrix = np.trace(gram, axis1=1, axis2=2)[:, None, None]*np.eye(3) - gram
        lagrange = np.linalg.solve(matrix, error[..., None])[..., 0]
        nodes += np.cross(tangent, lagrange[:, None, :])
    raise ArithmeticError("impulse projection failed; reduce the time step")


def disk_chords(nodes):
    """Clip each segment to the projected disk cylinder, returning axial bounds."""
    end = np.roll(nodes, -1, axis=1)
    delta = end-nodes
    yz, dyz = nodes[..., 1:], delta[..., 1:]
    aa = np.sum(dyz*dyz, axis=2)
    bb = np.sum(yz*dyz, axis=2)
    cc = np.sum(yz*yz, axis=2) - 0.25
    disc = bb*bb - aa*cc
    root = np.sqrt(np.maximum(disc, 0))
    safe = np.where(aa > 0, aa, 1)
    left, right = np.maximum(0, (-bb-root)/safe), np.minimum(1, (-bb+root)/safe)
    # A segment parallel to the axis lies entirely inside or outside the cylinder.
    right = np.where(aa == 0, 1, right)
    intersects = np.where(aa == 0, cc <= 0, (disc >= 0) & (left <= right))
    x0 = nodes[..., 0]+left*delta[..., 0]
    x1 = nodes[..., 0]+right*delta[..., 0]
    return (np.where(intersects, np.minimum(x0, x1), np.inf),
            np.where(intersects, np.maximum(x0, x1), -np.inf), .5*(left+right))


def wall_clearance(nodes, gap):
    """Keep each chord above the downstream face, preserving vector area."""
    xmin, _, _ = disk_chords(nodes)
    shift = np.maximum(0, gap-np.min(xmin, axis=1))
    nodes[..., 0] += shift[:, None]
    return shift


class Disk:
    """Closed annular-sector vortex panels plus the mean rim condition."""

    def __init__(self, cfg):
        nr, ns = cfg.radial, cfg.sectors
        self.nface = nr*ns
        self.dr = 1/(2*nr+1)
        self.core = 0.8*self.dr
        theta = 2*np.pi*(np.arange(ns)+0.5)/ns
        radii = np.r_[(np.arange(nr)+0.5)*self.dr, 0.5]
        self.targets = np.stack(np.broadcast_arrays(
            np.zeros((len(radii), ns)), radii[:, None]*np.cos(theta),
            radii[:, None]*np.sin(theta)), axis=-1).reshape(-1, 3)

        # Unique edges; neighbouring sector strengths cancel on a shared edge.
        starts, ends, jumps = [], [], []
        npanels = (nr+1)*ns
        areas = np.zeros(npanels)

        def edges(path, panel, neighbour):
            a, b = path[:-1], path[1:]
            starts.extend(a)
            ends.extend(b)
            row = np.zeros(npanels)
            row[panel] = 1
            if neighbour is not None:
                row[neighbour] = -1
            jumps.extend([row]*len(a))

        narc = max(3, int(np.ceil(2*np.pi*0.5/(ns*self.core*0.65))))
        for k in range(nr+1):
            inner, outer = k*self.dr, min(0.5, (k+1)*self.dr)
            for j in range(ns):
                panel = k*ns+j
                angles = (j + np.linspace(0, 1, narc+1))*2*np.pi/ns
                unit = np.column_stack((np.zeros_like(angles), np.cos(angles), np.sin(angles)))
                edges(outer*unit, panel, panel+ns if k < nr else None)
                edges(np.linspace(inner, outer, 3)[:, None]*unit[0],
                      panel, k*ns+(j-1) % ns)
                areas[panel] = (outer**2-inner**2)*narc*np.sin(2*np.pi/(ns*narc))/2

        a, b = np.asarray(starts), np.asarray(ends)
        self.positions, self.dl = (a+b)/2, b-a
        # The physical rim strip represents only azimuthal variations. The
        # mean edge condition determines the single new free circulation.
        basis = np.eye(npanels)[:, :-1]
        basis[-1, self.nface:] = -1
        self.areas = areas @ basis
        self.jumps = np.array(jumps) @ basis
        d = self.targets[:, None, :] - self.positions
        r2 = (d*d).sum(axis=2) + self.core**2
        ux = np.cross(self.dl, d)[..., 0] / (4*np.pi*r2*np.sqrt(r2))
        self.matrix = ux @ self.jumps
        self.face_inverse = np.linalg.inv(self.face_rows(self.matrix))

    def face_rows(self, values):
        """Interior values and independent azimuthal differences at the rim."""
        return np.concatenate((values[:self.nface], values[self.nface:-1]-values[-1]))

    def moments(self, mu):
        return self.dl * np.einsum("ij,j->i", self.jumps, mu)[:, None]


class Wake:
    """Each free loop retains its own signed circulation for the whole run."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.disk = Disk(cfg)
        self.nodes = np.empty((0, cfg.nphi, 3))
        self.gamma = np.empty(0)
        self.step = 0
        self.exported_impulse = 0.0
        self.wall_shifts = 0
        self.max_wall_shift = 0.0
        self.shed()

    @staticmethod
    def free_sources(nodes, gamma):
        end = np.roll(nodes, -1, axis=1)
        return ((nodes+end).reshape(-1, 3)/2,
                ((end-nodes)*gamma[:, None, None]).reshape(-1, 3))

    def stream(self, fraction=0):
        t = (self.step+fraction)*self.cfg.dt
        if t < self.cfg.ramp_time:
            return np.sin(0.5*np.pi*t/self.cfg.ramp_time)**2
        return 1.0

    def incident(self, targets, sources, fraction=0):
        u = velocity(targets, *sources, self.cfg.core)
        u[:, 0] += self.stream(fraction)
        return u

    def shed(self):
        d, cfg = self.disk, self.cfg
        rim = ring_nodes((cfg.radial+1)*d.dr, cfg.nphi)
        # A small reproducible seed breaks rotational symmetry only at release.
        theta = np.arange(cfg.nphi)*2*np.pi/cfg.nphi
        phase = 7.3*self.step*cfg.dt
        rim[:, 0] += cfg.perturbation*np.cos(2*theta+phase)
        ripple = cfg.perturbation*np.sin(3*theta-0.7*phase)
        rim[:, 1:] += ripple[:, None]*np.column_stack((np.cos(theta), np.sin(theta)))
        free = self.free_sources(self.nodes, self.gamma)
        incident = self.incident(d.targets, free)[:, 0]
        unit = self.free_sources(rim[None], np.ones(1))
        column = velocity(d.targets, *unit, cfg.core)[:, 0]
        n = d.nface
        # Eliminate the face equations before solving the one rim equation.
        base = -(d.face_inverse @ d.face_rows(incident))
        response = -(d.face_inverse @ d.face_rows(column))
        denom = (column[n:] + d.matrix[n:] @ response).mean()
        gamma = -(incident[n:] + d.matrix[n:] @ base).mean() / denom
        self.gamma = np.append(self.gamma, gamma)
        self.nodes = np.concatenate((self.nodes, rim[None]))
        self.mu = base + gamma*response
        self._free = self.free_sources(self.nodes, self.gamma)
        self._bound = d.moments(self.mu)

    def flow(self, targets):
        u = self.incident(targets, self._free)
        return u + velocity(targets, self.disk.positions, self._bound, self.disk.core)

    def rates(self, nodes, free, bound, fraction):
        edges = (np.roll(nodes, -1, axis=1)-nodes).reshape(-1, 3)
        midpoints = free[0]
        u, da = induction(midpoints, *free, self.cfg.core, edges)
        ub, dab = induction(midpoints, self.disk.positions, bound, self.disk.core, edges)
        u += ub
        u[:, 0] += self.stream(fraction)
        u = u.reshape(nodes.shape)
        return (u+np.roll(u, 1, axis=1))/2, (da+dab).reshape(nodes.shape).sum(axis=1)

    def advance(self):
        # Explicit midpoint. Re-solve the disk condition on the predicted wake.
        dt, d = self.cfg.dt, self.disk
        area = area_vectors(self.nodes)
        v, da = self.rates(self.nodes, self._free, self._bound, 0)
        mid = match_area(self.nodes + 0.5*dt*v, area + 0.5*dt*da)
        self.enforce_wall(mid)
        free = self.free_sources(mid, self.gamma)
        inc = self.incident(d.targets, free, 0.5)[:, 0]
        bound = d.moments(-(d.face_inverse @ d.face_rows(inc)))
        v, da = self.rates(mid, free, bound, 0.5)
        self.nodes = match_area(redistribute(self.nodes + dt*v), area + dt*da)
        self.enforce_wall(self.nodes)
        leaving = self.nodes[:, :, 0].min(axis=1) > self.cfg.outlet
        self.exported_impulse += loop_impulse(self.nodes[leaving], self.gamma[leaving])
        self.nodes, self.gamma = self.nodes[~leaving], self.gamma[~leaving]
        self.step += 1
        self.shed()

    def enforce_wall(self, nodes):
        shift = wall_clearance(nodes, 0.25*self.cfg.core)
        nonzero = self.gamma != 0
        self.wall_shifts += int(np.sum((shift > 1e-12) & nonzero))
        self.max_wall_shift = max(self.max_wall_shift, float(shift[nonzero].max(initial=0)))

    def impulse(self):
        return self.exported_impulse + float(self.disk.areas @ self.mu) + loop_impulse(self.nodes, self.gamma)
