"""Pressure from the unsteady Euler equations on radial paths around a disk.

All sampling coordinates are in D, time in D/U_ref and velocities in U_ref.
The two pressures are disturbance gauges relative to the undisturbed stream at
the same x. This removes the linear ambient pressure gradient during startup.
The upstream disturbance pressure tends to zero. The quadrature truncates its
unsteady integral at x/D=-8 and retains the full freestream kinetic-energy term.

A regularized zero-thickness vortex sheet has a continuous velocity at x=0.
These pressures are estimates on the two specified offset planes. Their
sensitivity to the offset and the ring core is part of the spatial error.
"""

from numbers import Integral

import numpy as np


def _primitive(values, coordinates):
    """Cumulative trapezoidal integral starting at zero."""
    increments = .5*(values[1:]+values[:-1])*np.diff(coordinates)[:, None]
    return np.vstack((np.zeros_like(values[:1]), np.cumsum(increments, axis=0)))


class FacePressure:
    """Integrate Euler along the upstream axis, front face, rim and back face.

    A single reference pressure connects both faces by a short axial path
    outside the rim. This permits rotational flow on either side of the disk.
    A velocity field that is not an exact Euler solution can give different
    pressures on other paths. No wake-side ambient pressure is prescribed.
    """

    def __init__(self, resolution, *, trace_offset=None, axis_start=-8., density=1.225,
                 reference_speed=1.0, nphi=None):
        if not isinstance(resolution, Integral) or resolution < 2:
            raise ValueError("resolution must be an integer of at least two")
        dr = .5/resolution
        offset = dr/2 if trace_offset is None else float(trace_offset)
        if not np.isfinite(offset) or not 0 < offset < .5:
            raise ValueError("trace_offset must lie between zero and half a diameter")
        if not np.isfinite(density) or density <= 0:
            raise ValueError("density must be positive and finite")
        if not np.isfinite(reference_speed) or reference_speed <= 0:
            raise ValueError("reference_speed must be positive and finite")
        self.density = density
        self.reference_speed = reference_speed
        self.trace_offset = offset
        edges = np.linspace(0, .5, resolution+1)
        self.areas = np.pi*np.diff(edges**2)
        self.radii = (2/3)*np.diff(edges**3)/np.diff(edges**2)
        self.spacing = min(offset, dr)/4
        rim_path = .5+max(2*offset, dr)
        count = int(np.ceil(rim_path/(dr/2)))
        self.radial = np.unique(np.r_[np.linspace(0, rim_path, count+1),
                                      self.radii, .5, rim_path])
        self.centroids = np.searchsorted(self.radial, self.radii)
        s = np.linspace(1, 0, max(48, 3*resolution)+1)
        if not np.isfinite(axis_start) or axis_start >= -offset:
            raise ValueError("axis_start must be upstream of the front pressure trace")
        self.axis = -offset+(axis_start+offset)*s*s
        self.bridge = np.linspace(-offset, offset, 9)

        # Sample all paths in one batch without additional disk solves.
        points = []
        def sample(x, r):
            x, r = np.broadcast_arrays(x, r)
            first = len(points)
            points.extend(zip(x, r))
            return slice(first, len(points))

        self.axis_points = sample(self.axis, 0)
        self.faces = []
        for x in (-offset, offset):
            self.faces.append(tuple(sample(x+shift, self.radial)
                                    for shift in (0, -self.spacing, self.spacing)))
        self.bridge_points = tuple(sample(self.bridge, rim_path+shift)
                                   for shift in (0, -self.spacing, self.spacing))
        self.x, self.r = np.array(points).T
        self.nphi = nphi
        if nphi is not None:
            if not isinstance(nphi, Integral) or nphi < 4:
                raise ValueError("use at least four pressure sectors")
            self.phi = np.arange(nphi)*2*np.pi/nphi
            self.er = np.stack((np.cos(self.phi), np.sin(self.phi)), axis=-1)
            self.et = np.stack((-np.sin(self.phi), np.cos(self.phi)), axis=-1)
            # The upstream path needs transverse derivatives of u_x at r=0.
            axis = np.zeros((len(self.axis), 5, 3))
            axis[..., 0] = self.axis[:, None]
            axis[:, 1:, 1:] = self.spacing*np.array([[1,0], [-1,0], [0,1], [0,-1]])
            rest = slice(self.axis_points.stop, None)
            traces = np.empty((len(self.x[rest]), nphi, 3))
            traces[..., 0] = self.x[rest, None]
            traces[..., 1:] = self.r[rest, None, None]*self.er
            self.points = np.concatenate((axis.reshape(-1, 3), traces.reshape(-1, 3)))
        self._time = None
        self._history = None
        self._last = None

    def _angular_derivative(self, field):
        modes = np.fft.rfft(field, axis=1)
        k = np.arange(modes.shape[1])
        return np.fft.irfft(1j*k*modes, n=self.nphi, axis=1)

    def _sample(self, flow):
        if self.nphi is None:
            # Retain the two-component, no-swirl interface for meridian flows.
            ux, ur = flow(self.x, self.r)
            ux = np.asarray(ux, float)[:, None]
            ur = np.asarray(ur, float)[:, None]
            return ux, ur, np.zeros_like(ux), np.zeros_like(ux[self.axis_points])
        v = flow(self.points)
        cut = 5*len(self.axis)
        axis = v[:cut].reshape(-1, 5, 3)
        grad = (axis[:, 1::2, 0]-axis[:, 2::2, 0])/(2*self.spacing)
        cross = (axis[:, 0, 1:]*grad).sum(axis=1, keepdims=True)
        velocity = np.empty((len(self.x), self.nphi, 3))
        velocity[self.axis_points] = axis[:, :1]
        velocity[self.axis_points.stop:] = v[cut:].reshape(-1, self.nphi, 3)
        ur = (velocity[..., 1:]*self.er).sum(axis=-1)
        ut = (velocity[..., 1:]*self.et).sum(axis=-1)
        return velocity[..., 0], ur, ut, cross

    def _azimuthal_advection(self, ur, ut):
        # Radial Euler term u_theta/r * (d_theta u_r - u_theta).
        # At the centre use the directional limit of the Cartesian gradient
        # estimated from the first circle, avoiding division by r=0.
        if self.nphi is None:
            return 0.
        angular = self._angular_derivative(ur)-ut
        angular[1:] /= self.radial[1:, None]
        angular[0] = angular[1]
        return ut*angular

    def rear_pressure(self, z):
        """Nondimensional pressure along the rear trace at y=0 for a gap path."""
        angle = np.pi/2 if z >= 0 else -np.pi/2
        profile = [np.interp(angle, self.phi, row, period=2*np.pi) for row in self._rear]
        return np.interp(abs(z), self.radial, profile)

    def update(self, flow, time, dt, bulk, *, wake_head_defect=None, transverse=(0., 0.),
               reference_pressure=None):
        """Return radii, two disturbance pressures [Pa] and integrated Cd.

        With nphi, flow(points) returns Cartesian vectors and pressures have
        shape (nr, nphi). Without nphi, flow(x, r) gives (ux, ur) in a
        swirl-free meridian and pressures are radial profiles. The history
        excludes uniform stream acceleration in all three directions.
        """
        if not np.isfinite(time) or not np.isfinite(dt) or dt <= 0 or not np.isfinite(bulk):
            raise ValueError("time and bulk must be finite and dt must be positive")
        if self._time is not None:
            if time < self._time:
                raise ValueError("pressure updates require nondecreasing time")
            if time == self._time:
                return self._last

        ux, ur, ut, axis_cross = self._sample(flow)
        bridge, inner, outer = self.bridge_points
        ambient_r = self.er @ transverse if self.nphi is not None else 0.
        axis_u = ux[self.axis_points, :1]
        history = (axis_u-bulk, ur[self.faces[0][0]]-ambient_r,
                   ur[self.faces[1][0]]-ambient_r, ux[bridge]-bulk)
        if self._history is None:
            acceleration = tuple(np.zeros_like(v) for v in history)
        else:
            acceleration = tuple((v-prev)/(time-self._time)
                                 for v, prev in zip(history, self._history))

        # A tandem path can start at the first disk's rear trace, where
        # neither the pressure nor the speed is the ambient value.
        head = .5*bulk**2 if reference_pressure is None else reference_pressure+.5*axis_u[0]**2
        front_axis = head-.5*axis_u[-1]**2-_primitive(acceleration[0]+axis_cross, self.axis)[-1]
        radial_change = []
        for (center, upstream, downstream), a_r in zip(self.faces, acceleration[1:3]):
            d_ur_dx = (ur[downstream]-ur[upstream])/(2*self.spacing)
            convective = .5*(ur[center]**2-ur[center][0]**2)
            other = a_r+ux[center]*d_ur_dx+self._azimuthal_advection(ur[center], ut[center])
            radial_change.append(-convective-_primitive(other, self.radial))
        front = front_axis+radial_change[0]
        d_ux_dr = (ux[outer]-ux[inner])/(2*self.spacing)
        u = ux[bridge]
        other = acceleration[3]+ur[bridge]*d_ux_dr
        if self.nphi is not None:
            other += ut[bridge]*self._angular_derivative(u)/self.radial[-1]
        bridge_change = .5*(u[0]**2-u[-1]**2)-_primitive(other, self.bridge)[-1]
        back = front[-1]+bridge_change+radial_change[1]-radial_change[1][-1]
        self.euler_path_cd = float(2*(front-back)[self.centroids].mean(axis=1) @ self.areas/(np.pi/4))
        if wake_head_defect is not None:
            # Use a single rear-axis pressure. The shed flux supplies the
            # total-head loss, with acceleration averaged over all rim paths.
            unsteady = (-_primitive(acceleration[0], self.axis)[-1]
                        -_primitive(acceleration[1]-acceleration[2], self.radial)[-1]
                        -_primitive(acceleration[3], self.bridge)[-1])
            rear_axis_speed = ux[self.faces[1][0]][0]
            base = head-.5*rear_axis_speed**2-wake_head_defect+unsteady.mean()
            back = base + radial_change[1]
        self._rear = back
        scale = self.density*self.reference_speed**2
        pf, pb = front[self.centroids]*scale, back[self.centroids]*scale
        cd = float((pf-pb).mean(axis=1) @ self.areas/(.5*scale*np.pi/4))
        if self.nphi is None:
            pf, pb = pf[:, 0], pb[:, 0]
        self._time, self._history = time, history
        self._last = (self.radii, pf, pb, cd)
        return self._last
