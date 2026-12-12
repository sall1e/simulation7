"""Pressure from the unsteady Euler equations in an axisymmetric, swirl-free flow.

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
    increments = .5*(values[1:]+values[:-1])*np.diff(coordinates)
    return np.concatenate(([0.], np.cumsum(increments)))


class FacePressure:
    """Integrate Euler along the upstream axis, front face, rim and back face.

    A single reference pressure connects both faces by a short axial path
    outside the rim. This permits rotational flow on either side of the disk.
    A velocity field that is not an exact Euler solution can give different
    pressures on other paths. No wake-side ambient pressure is prescribed.
    """

    def __init__(self, resolution, *, trace_offset=None, density=1.225,
                 reference_speed=1.0):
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
        self.axis = -offset-(8-offset)*s*s
        self.bridge = np.linspace(-offset, offset, 9)

        # Store sample indices once. The ring kernel can then evaluate all
        # positions in one batch without repeated setup or separate disk solves.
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
        self._time = None
        self._history = None
        self._last = None

    def update(self, flow, time, dt, bulk, *, wake_head_defect=None):
        """Return annulus centroids, front and back pressures [Pa], and Cd.

        flow(x,r) returns (u_x,u_r) for the complete incident, bound and wake
        flow. bulk is the instantaneous dimensionless freestream. A backward
        difference uses the elapsed time between calls. The first snapshot
        assumes zero disturbance acceleration. Initialize at rest when using a
        startup ramp. A repeated time returns the cached pressure.
        """
        if not np.isfinite(time) or not np.isfinite(dt) or dt <= 0 or not np.isfinite(bulk):
            raise ValueError("time and bulk must be finite and dt must be positive")
        if self._time is not None:
            if time < self._time:
                raise ValueError("pressure updates require nondecreasing time")
            if time == self._time:
                return self._last
        ux, ur = (np.asarray(v, dtype=float) for v in flow(self.x, self.r))
        bridge, inner, outer = self.bridge_points
        # Storing axial disturbance velocity removes uniform acceleration before
        # differencing. Radial freestream velocity is identically zero.
        history = (ux[self.axis_points]-bulk, ur[self.faces[0][0]],
                   ur[self.faces[1][0]], ux[bridge]-bulk)
        if self._history is None:
            acceleration = tuple(np.zeros_like(v) for v in history)
        else:
            acceleration = tuple((v-prev)/(time-self._time)
                                 for v, prev in zip(history, self._history))

        # On the axis u_r=0. The u_x * d_x u_x term integrates exactly.
        axis_u = ux[self.axis_points]
        front_axis = .5*(bulk**2-axis_u[-1]**2)-_primitive(acceleration[0], self.axis)[-1]
        radial_change = []
        for (center, upstream, downstream), a_r in zip(self.faces, acceleration[1:3]):
            d_ur_dx = (ur[downstream]-ur[upstream])/(2*self.spacing)
            convective = .5*(ur[center]**2-ur[center][0]**2)
            radial_change.append(-convective-_primitive(a_r+ux[center]*d_ur_dx, self.radial))
        front = front_axis+radial_change[0]
        # Pressure on the back face follows from the outside-rim bridge, which
        # includes the radial advection of axial velocity and local acceleration.
        d_ux_dr = (ux[outer]-ux[inner])/(2*self.spacing)
        u = ux[bridge]
        bridge_change = (.5*(u[0]**2-u[-1]**2)
                         -_primitive(acceleration[3]+ur[bridge]*d_ux_dr, self.bridge)[-1])
        back = front[-1]+bridge_change+radial_change[1]-radial_change[1][-1]
        self.euler_path_cd = float(2*(front-back)[self.centroids] @ self.areas/(np.pi/4))
        if wake_head_defect is not None:
            # Across the feeding sheet p is continuous but the steady total
            # heads differ by (U_outer²-U_inner²)/2. Carry that inner head to
            # the rear stagnation region as a separated-wake closure. Retain
            # the local unsteady acceleration on the path to the rear axis.
            unsteady = (-_primitive(acceleration[0], self.axis)[-1]
                        -_primitive(acceleration[1]-acceleration[2], self.radial)[-1]
                        -_primitive(acceleration[3], self.bridge)[-1])
            rear_axis_speed = ux[self.faces[1][0]][0]
            base = .5*(bulk**2-rear_axis_speed**2)-wake_head_defect+unsteady
            back = base + radial_change[1]
        scale = self.density*self.reference_speed**2
        pf, pb = front[self.centroids]*scale, back[self.centroids]*scale
        cd = float((pf-pb)@self.areas/(.5*scale*np.pi/4))
        self._time, self._history = time, history
        self._last = (self.radii, pf, pb, cd)
        return self._last
