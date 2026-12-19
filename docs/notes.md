These variables are **empty lists used to store simulation results over time**.

### 1. Wake and particle data

| Variable      | Meaning                                                                  |
| ------------- | ------------------------------------------------------------------------ |
| `ux`          | Airflow velocity along the X-axis on the measurement grid.               |
| `uy`          | Transverse airflow velocity along Y (or Z for a tilted disk).            |
| `points`      | XYZ coordinates of all active vortons.                                   |
| `strengths`   | Circulation (Γ) of each vortex loop.                                     |
| `births`      | Time when each vortex loop was released.                                 |
| `remeshed`    | Boolean flags indicating whether a loop's nodes have been redistributed. |
| `frame_times` | Simulation times of saved frames.                                        |

### 2. Pressure and drag

| Variable   | Meaning                                                                                 |
| ---------- | --------------------------------------------------------------------------------------- |
| `cd`       | Total pressure drag coefficient \\(C_D\\).                                              |
| `front`    | Average front-face pressure at each radius (Pa).                                        |
| `back`     | Average rear-face pressure at each radius (Pa).                                         |
| `impulses` | Axial vortex impulse, used for an independent drag estimate.                            |
| `path_cd`  | Alternative drag coefficient calculated by integrating Euler's equation around the rim. |

### 3. Forces and pressure distribution

| Variable     | Meaning                                                      |
| ------------ | ------------------------------------------------------------ |
| `forces`     | Total pressure drag force in newtons (N).                    |
| `head`       | Estimated total-head loss associated with vortex shedding.   |
| `front_maps` | Front-face pressure at every radial and angular sector (Pa). |
| `back_maps`  | Rear-face pressure at every radial and angular sector (Pa).  |

### 4. Individual disk data

| Variable      | Meaning                                          |
| ------------- | ------------------------------------------------ |
| `disk_ids`    | Identifies which disk released each vortex loop. |
| `disk_cd`     | Drag coefficient of each disk separately.        |
| `disk_forces` | Drag force of each disk separately (N).          |

### 5. Checking radii (`check_r`)

`check_r` stores distances from the disk center. Each radius defines a circle of
test points, so the program can check for flow through the disk from the center
out to the rim, between the red collocation points shown in the [diagram](../results/disk_panels_coarse.png).

With `resolution = 4`, the solver uses 4 collocation radii and 8 checking radii.
The square root in `check_r` places the checks closer together near the rim
because outer circles are longer. This gives each test point an equal share
of the disk area when averaging the error.

### 6. Geometric correction (`np.sinc`)

NumPy defines the normalized sinc function for nonzero $x$ as

$$
\operatorname{sinc}(x)=\frac{\sin(\pi x)}{\pi x}
$$

At $x = 0$, the function equals 1.

For a circular loop with $N$ equally spaced vortons, `moments()` estimates
the tangent vector at each node using half the chord between its two neighbors.
Its length is slightly shorter than the arc represented by one vorton.
Dividing by `np.sinc(2 / N)` corrects that length.

With $N = 32$, the divisor is about 0.99359, so the vector length increases
by about 0.65%. The correction is exact for the initial circle and approximate
once the loop deforms.

### 7. Vortex loop corrections in `advance()`

After moving the existing loops and removing those that have fully reached
the outlet, `advance()` makes four corrections before releasing new loops.

| Step | Call | Purpose |
| ---- | ---- | ------- |
| 1 | `self._clip_outlet()` | Project nodes beyond the outlet back onto the outlet plane, 8 disk diameters downstream of the last disk. |
| 2 | `self._remesh(t)` | Redistribute nodes along stretched, unevenly spaced loops while preserving the node count and vortex impulse. |
| 3 | `self._enforce_wall(self.nodes)` | Shift an entire loop along the disk normal when needed to prevent it from crossing a disk. |
| 4 | `self._clip_outlet()` | Project any nodes that moved beyond the outlet during steps 2 or 3 back onto the plane. |

**Why clip twice?** Both remeshing and wall corrections can change node
positions. The second pass ensures that all nodes remain within the outlet
boundary after those adjustments.
