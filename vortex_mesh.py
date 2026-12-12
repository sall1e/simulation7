"""Remeshed 3-D vector vortons and a slip disk in diameter/freestream units."""

import numpy as np


def face_weights(displacement):
    """Integrated right/left face transfers for a displaced cardinal particle.

    The kernel combines the cubic interpolating stencil (65%) with the
    linear hat (35%). The latter damps oscillations near the sharp rim.
    The caller checks that no displacement exceeds a cell.
    """
    b = np.abs(displacement)
    cubic = 0.65
    far = -0.5 * cubic * b**2 * (1-b)
    back = -0.5 * cubic * b * (1-b)**2
    near = cubic * (0.5*b + 2*b**2 - 1.5*b**3) + (1-cubic)*b
    positive = displacement >= 0
    return (np.where(positive, near+far, back), np.where(positive, back, near+far),
            np.where(positive, far, 0), np.where(positive, 0, far))


def face_flux(values, weights, axis):
    right, left, far_right, far_left = weights
    return (values*right + np.roll(values*far_right, 1, axis=axis)
            - np.roll(values*left, -1, axis=axis) - np.roll(values*far_left, -2, axis=axis))


def deposit(omega, displacement, axis):
    """Translate/remesh vector components without stretching (kernel check)."""
    weights = face_weights(displacement)
    flux = face_flux(omega, weights, axis+1)
    return omega + np.roll(flux, 1, axis=axis+1) - flux


class MeshWake:
    """Periodic vortex-in-cell velocity inversion with a downstream sponge."""

    default_courant = 0.33

    def __init__(self, resolution=12, width=6, dt=None):
        if not isinstance(resolution, (int, np.integer)) or resolution < 6:
            raise ValueError("resolution must be an integer of at least 6 cells per diameter")
        if not isinstance(width, (int, np.integer)) or width < 4 or (width*resolution) % 2:
            raise ValueError("width must be at least 4D with an even number of transverse cells")
        self.h = 1 / resolution
        self.dt = self.default_courant*self.h if dt is None else dt
        if not np.isfinite(self.dt) or not 0 < self.dt < self.h:
            raise ValueError("dt must be positive and less than the cell width in convective units")
        nx, ny, nz = self.shape = (10*resolution, width*resolution, width*resolution)
        self.disk_x = 2*resolution
        self.x = (np.arange(nx)-self.disk_x)*self.h
        self.y = (np.arange(ny)-ny//2+0.5)*self.h
        self.mask = self.y[:, None]**2 + self.y[None, :]**2 < 0.25
        self.rows, self.cols = np.where(self.mask)
        freq = [2*np.pi*np.fft.fftfreq(n, self.h) for n in (nx, ny)]
        freq.append(2*np.pi*np.fft.rfftfreq(nz, self.h))
        shapes = [(-1, 1, 1), (1, -1, 1), (1, 1, -1)]
        freq = [v.astype(np.float32).reshape(s) for v, s in zip(freq, shapes)]
        self.filter = np.exp(-0.2*sum((k*self.h/np.pi)**12 for k in freq)).astype(np.float32)
        # An odd derivative of the real, even-grid Nyquist mode is zero.
        for k, n in zip(freq, self.shape):
            if n % 2 == 0:
                k.flat[n//2] = 0
        self.k = kx, ky, kz = freq
        k2 = kx**2 + ky**2 + kz**2
        self.inv_k2 = 1 / np.where(k2 > 0, k2, 1)
        self.pxx = (ky**2 + kz**2)*self.inv_k2
        self.phase = np.exp(-2j*np.pi*np.fft.fftfreq(nx)*self.disk_x).astype(np.complex64)[:, None, None]
        # Schur complement of the normal velocity projector restricted to disk cells.
        kernel = np.fft.irfft2(self.pxx.mean(axis=0), s=(ny, nz), axes=(0, 1))
        dy = (self.rows[:, None]-self.rows) % ny
        dz = (self.cols[:, None]-self.cols) % nz
        self.disk_inverse = np.linalg.inv(kernel[dy, dz].astype(np.float64)).astype(np.float32)
        self.omega = np.zeros((3, nx, ny, nz), dtype=np.float32)
        self.sponge = np.exp(-3*self.dt*np.maximum(0, (self.x-5.5)/1.1)**2).astype(np.float32)[:, None, None]
        # Fixed sampling sites make the display reproducible. The sampled
        # departure positions carry actual vorticity from this step.
        region = ((self.x[:, None, None] >= -0.65) & (self.x[:, None, None] <= 4.5)
                  & (np.abs(self.y[None, :, None]) <= 1.5) & (np.abs(self.y[None, None, :]) <= 1.5))
        candidates = np.flatnonzero(region)
        display = candidates[np.linspace(0, len(candidates)-1, min(len(candidates), 6500), dtype=int)]
        self.display_indices = np.unravel_index(display, self.shape)

    def field(self, t):
        """Return corrected velocity, solenoidal vorticity, and pressure jump/(rho U²)."""
        axes = (1, 2, 3)
        kx, ky, kz = self.k
        wh = np.fft.rfftn(self.omega, axes=axes).astype(np.complex64, copy=False)
        wh *= self.filter
        uh = np.stack((ky*wh[2]-kz*wh[1], kz*wh[0]-kx*wh[2], kx*wh[1]-ky*wh[0]))
        uh *= 1j*self.inv_k2
        bulk = np.sin(0.5*np.pi*min(t/2, 1))**2
        normal = np.fft.irfft2((uh[0]*self.phase.conj()).mean(axis=0), s=self.mask.shape, axes=(0, 1))
        impulse = np.zeros(self.mask.shape, dtype=np.float32)
        impulse[self.mask] = np.einsum("ij,j->i", self.disk_inverse, -normal[self.mask]-bulk)
        sheet = np.fft.rfft2(impulse)*self.phase
        # Curl of a normal sheet force creates tangential vorticity. Its
        # solenoidal velocity response imposes the normal boundary condition.
        wh[1] += 1j*kz*sheet
        wh[2] -= 1j*ky*sheet
        uh[0] += self.pxx*sheet
        uh[1] -= kx*ky*self.inv_k2*sheet
        uh[2] -= kx*kz*self.inv_k2*sheet
        velocity = np.fft.irfftn(uh, s=self.shape, axes=axes).astype(np.float32, copy=False)
        velocity[0] += bulk
        longitudinal = (kx*wh[0] + ky*wh[1] + kz*wh[2])*self.inv_k2
        for i, k in enumerate(self.k):
            wh[i] -= k*longitudinal
        omega = np.fft.irfftn(wh, s=self.shape, axes=axes).astype(np.float32, copy=False)
        return velocity, omega, -impulse*(self.h/self.dt)

    def transport(self, velocity, omega, step):
        """Conservative particle transport in curl form, including vortex stretching."""
        for stage in range(3):
            direction = (step+stage) % 3
            move = velocity[direction]*(self.dt/self.h)
            if not np.max(np.abs(move)) < 1:
                raise ValueError("vorton displacement exceeded a cell; reduce --dt")
            weights = face_weights(move)
            for k in range(3):
                if k == direction:
                    continue
                # One vorton flux transports the transverse component and
                # supplies the transverse derivative in the axial component.
                # This discretizes d_t omega = curl(u x omega).
                flux = face_flux(omega[k], weights, direction)
                previous = np.roll(flux, 1, axis=direction)
                omega[k] += previous-flux
                central = 0.25*(previous+flux)
                omega[direction] += np.roll(central, -1, axis=k)-np.roll(central, 1, axis=k)
        self.omega = omega*self.sponge

    def sample_particles(self, velocity, omega, step):
        """Vortons after the first directional displacement, before deposition."""
        i, j, k = self.display_indices
        mag = np.linalg.norm(omega[:, i, j, k], axis=0)
        keep = mag >= 0.25
        i, j, k = i[keep], j[keep], k[keep]
        points = np.column_stack((self.x[i], self.y[j], self.y[k])).astype(np.float32)
        direction = step % 3
        points[:, direction] += self.dt*velocity[direction, i, j, k]
        return points, mag[keep]
