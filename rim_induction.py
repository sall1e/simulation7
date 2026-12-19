"""Direct 3-D Biot–Savart quadrature for the free vortons and disk panels."""

from functools import lru_cache
import warnings

import numpy as np

from disk_wake import velocity as numpy_velocity


# One warp per target. Source columns are contiguous, and there is no
# targets-by-sources allocation. Use double precision even for the reduction.
_KERNEL = r"""
extern "C" __global__ void induce(const double* p, const double* s,
                                int n, int m, double* u) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (i >= n) return;
    double x = p[3*i], y = p[3*i+1], z = p[3*i+2];
    double ux = 0, uy = 0, uz = 0;
    for (int j = lane; j < m; j += 32) {
        double dx = x-s[j], dy = y-s[m+j], dz = z-s[2*m+j];
        double a = s[3*m+j], b = s[4*m+j], c = s[5*m+j];
        double inv = rsqrt(dx*dx + dy*dy + dz*dz + s[6*m+j]);
        double k = inv*inv*inv;
        ux += (b*dz-c*dy)*k;
        uy += (c*dx-a*dz)*k;
        uz += (a*dy-b*dx)*k;
    }
    for (int d = 16; d > 0; d /= 2) {
        ux += __shfl_down_sync(0xffffffff, ux, d);
        uy += __shfl_down_sync(0xffffffff, uy, d);
        uz += __shfl_down_sync(0xffffffff, uz, d);
    }
    if (!lane) {
        u[3*i] = ux;
        u[3*i+1] = uy;
        u[3*i+2] = uz;
    }
}
"""


@lru_cache(maxsize=1)
def _cuda_velocity():
    import cupy as cp
    kernel = cp.RawKernel(_KERNEL, "induce")

    def cuda_velocity(targets, positions, moments, core):
        n, m = len(targets), len(positions)
        if not n or not m:
            return np.zeros((n, 3))
        sources = np.empty((7, m))
        sources[:3], sources[3:6], sources[6] = positions.T, moments.T, core**2
        points = cp.asarray(targets, dtype=cp.float64, order="C")
        out = cp.empty((n, 3), dtype=cp.float64)
        kernel(((n+3)//4,), (128,), (points, cp.asarray(sources), np.int32(n), np.int32(m), out))
        return cp.asnumpy(out)/(4*np.pi)

    # Compile and run once here so auto selection can recover from a missing
    # runtime/driver before starting a simulation.
    trial = np.zeros((1, 3))
    cuda_velocity(trial, trial, trial, .1)
    return cuda_velocity


def select_velocity(backend):
    if backend not in ("auto", "numpy", "cuda"):
        raise ValueError("backend must be auto, numpy or cuda")
    if backend != "numpy":
        try:
            return "cuda", _cuda_velocity()
        except Exception as exc:
            if backend == "cuda":
                raise ValueError(f"could not initialize the CUDA solver: {exc}") from exc
            if not isinstance(exc, ModuleNotFoundError):
                warnings.warn(f"Using NumPy because CUDA initialization failed: {exc}")
    return "numpy", numpy_velocity


class DiskPanels:
    """Closed annular sectors. Solve the slip condition in azimuthal Fourier modes."""

    def __init__(self, nr, phi):
        n = len(phi)
        self.dr = dr = .5/nr
        self.core = dr/2
        self.radii = np.arange(1, nr+1)*dr
        self.collocation = self.radii-dr/2
        self.targets = self.collocation[:, None, None]*self.radial(phi)
        # Integrate the outer arc and the outward ray at the sector's left
        # boundary. Adjacent panel strengths subtract on each shared edge.
        width = 2*np.pi/n
        left = phi-width/2
        na = int(np.ceil(max(256, 8*nr)/n))
        edges = self.radial(left[:, None]+np.arange(na+1)*width/na)
        arc = self.radii[:, None, None, None]*edges
        ray = (self.radii[:, None]-dr*np.linspace(1, 0, 3))[:, None, :, None]*self.radial(left)[:, None]
        self.positions = np.concatenate([.5*(s[:, :, :-1]+s[:, :, 1:]) for s in (arc, ray)], axis=2)
        self.dl = np.concatenate([np.diff(s, axis=2) for s in (arc, ray)], axis=2)
        self.na = na

        # Rotating sector zero gives all other columns of the influence
        # matrix. The FFT diagonalizes only the *disk* operator.
        d = self.targets[:, :, None, None, :]-self.positions[:, 0]
        d2 = (d*d).sum(axis=-1)+self.core**2
        ux = np.cross(self.dl[:, 0], d)[..., 0]/(4*np.pi*d2**1.5)
        outer, left_ray = ux[..., :na].sum(axis=-1), ux[..., na:].sum(axis=-1)
        column = outer.copy()
        column[:, :, 1:] -= outer[:, :, :-1]
        column += left_ray-np.roll(left_ray, 1, axis=1)
        matrix = np.fft.rfft(column, axis=1).transpose(1, 0, 2)
        # Near the axis sectors can be much narrower than the regularization
        # radius. Discard unresolved singular modes instead of amplifying noise.
        self.inverse = np.linalg.pinv(matrix, rcond=1e-10)

    @staticmethod
    def radial(phi):
        return np.stack((np.zeros_like(phi), np.cos(phi), np.sin(phi)), axis=-1)

    def solve(self, incident_x):
        rhs = -np.fft.rfft(incident_x, axis=1).T
        modes = np.einsum("kij,kj->ki", self.inverse, rhs)
        return np.fft.irfft(modes.T, n=incident_x.shape[1], axis=1)

    def sources(self, mu):
        arc = mu.copy()
        arc[:-1] -= mu[1:]
        ray = mu-np.roll(mu, 1, axis=1)
        moment = self.dl.copy()
        moment[:, :, :self.na] *= arc[:, :, None, None]
        moment[:, :, self.na:] *= ray[:, :, None, None]
        return self.positions.reshape(-1, 3), moment.reshape(-1, 3)


class TandemPanels(DiskPanels):
    """Coupled slip conditions for two equal, parallel disks in a common frame."""

    def __init__(self, nr, phi, offset):
        super().__init__(nr, phi)
        # With tilt the streamwise separation has an in-plane component, so
        # the interaction between the disks need not preserve Fourier modes.
        # Assemble the fixed operator once, including both cross influences.
        local = self._influence(self.targets)
        front = self._influence(self.targets-offset)
        rear = front if offset[2] == 0 else self._influence(self.targets+offset)
        self.inverse = np.linalg.pinv(np.block([[local, front], [rear, local]]), rcond=1e-10)
        self.offset = offset
        self.targets = np.stack((self.targets, self.targets+offset))

    def _influence(self, targets):
        # Columns are closed sectors. Their inner arc and right ray are the
        # oppositely oriented outer arc and left ray of adjacent sectors.
        points = targets.reshape(-1, 3)
        matrix = np.empty((len(points), len(points)))
        for i in range(0, len(points), 32):
            delta = points[i:i+32, None, None, None, :]-self.positions
            r2 = np.sum(delta**2, axis=-1)+self.core**2
            ux = (self.dl[..., 1]*delta[..., 2]-self.dl[..., 2]*delta[..., 1])/(4*np.pi*r2**1.5)
            arc = ux[..., :self.na].sum(axis=-1)
            ray = ux[..., self.na:].sum(axis=-1)
            arc[:, 1:] -= arc[:, :-1]
            matrix[i:i+32] = (arc+ray-np.roll(ray, -1, axis=2)).reshape(len(delta), -1)
        return matrix

    def solve(self, incident_x):
        mu = np.einsum("ij,j->i", self.inverse, -incident_x.ravel())
        return mu.reshape(incident_x.shape)

    def sources(self, mu):
        p, first = super().sources(mu[0])
        _, second = super().sources(mu[1])
        return np.concatenate((p, p+self.offset)), np.concatenate((first, second))
