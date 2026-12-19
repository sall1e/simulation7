These variables are **empty lists used to store simulation results over time**.

### 1. Wake and particle data

| Variable      | Meaning                                                                  |
| ------------- | ------------------------------------------------------------------------ |
| `ux`          | Airflow velocity along the X-axis on the measurement grid.               |
| `uy`          | Transverse airflow velocity along Y (or Z for a tilted disk).            |
| `points`      | XYZ coordinates of all active vortons.                                   |
| `strengths`   | Circulation (Γ) of each vorton.                                          |
| `births`      | Time when each vorton was released.                                      |
| `moments`     | World-frame vorton moments, one vector for each active particle.          |
| `indices`     | Release site on the rim for each vorton.                                 |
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
| `disk_ids`    | Identifies which disk released each vorton. |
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

### 6. Vorton moments and motion

Each vorton carries its own constant circulation Γ and a material vector ℓ.
At release, ℓ points along the rim tangent and has length 2πR/N. The moment
is α = Γℓ. Both `nodes` and `dl` have shape (number of active vortons, 3).

`advance()` uses forward Euler (RK1) for position and dℓ/dτ = (ℓ · ∇)u.
The derivative is taken with the source locations and strengths fixed at the
start of the step. The disk and free vortons contribute to the same velocity
gradient. Near the rim the derivative includes the separation correction.
With `--no-stretching`, only the positions change in the
shared velocity field. The solver corrects disk crossings individually and adds the
impulse of each exiting vorton to the exported impulse. Each rim then releases
N new vortons with local circulation computed from the flow before release.
