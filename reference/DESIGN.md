# CompactLES — Design and Mechanics

This document describes the CompactLES architecture and numerical methods. It
is intended to support modification and extension of the solver. For usage, see
[README.md](../README.md).

## Contents

1. [Overview](#overview) (including [Notation](#notation))
2. [Source map](#source-map)
3. [The frontend/backend split](#the-frontendbackend-split)
4. [State representation and decomposition](#state-representation-and-decomposition)
5. [Compact schemes](#compact-schemes)
6. [The distributed compact solve](#the-distributed-compact-solve)
7. [Halo exchange](#halo-exchange)
8. [Time integration](#time-integration)
9. [The RHS: a walkthrough](#the-rhs-a-walkthrough)
10. [Artificial fluid properties](#artificial-fluid-properties)
11. [Curvilinear metrics and freestream preservation](#curvilinear-metrics-and-freestream-preservation)
12. [Coordinate-singularity folds](#coordinate-singularity-folds)
13. [Multicomponent thermodynamics](#multicomponent-thermodynamics)
14. [Material and physics interfaces](#material-and-physics-interfaces)
15. [State validity and its policy](#state-validity-and-its-policy)
16. [Characteristic boundary conditions](#characteristic-boundary-conditions)
17. [Threading and MPI discipline](#threading-and-mpi-discipline)
18. [Extension points](#extension-points)

## Overview

CompactLES solves the compressible, multicomponent Navier–Stokes equations in
conservative form on structured, orthogonal-curvilinear grids. The conserved
vector per grid point is

    Q = (ρY₁, …, ρY_Ns, ρu, ρv, ρw, E)

— partial densities for each of `Ns` species, the three momentum components, and
total energy. Spatial derivatives use Lele-style **compact (Padé) finite
differences**: implicit schemes that couple an entire grid line through a
banded left-hand-side matrix, giving spectral-like resolution at modest stencil
width. Because the operator is line-global, the central parallel challenge is a
**distributed banded solve**, which the code handles with the spike /
reduced-interface method.

There is no Riemann solver and no flux limiter. Shocks and under-resolved
gradients are regularized instead by **Cook-style artificial fluid properties**
(localized artificial viscosity, bulk viscosity, conductivity, and species
diffusivity keyed to high-order derivative sensors) together with a compact
low-pass **filter** applied to the conserved state. Time advances with a
low-storage five-stage RK45.

The guiding architectural idea is a strict separation between the physical
problem specification and the numerical discretization, allowing the same
problem to run at any resolution, scheme order, or process count without change.

### Notation

Symbols are defined where they are introduced. A few are reused with different
meanings between sections, following the convention of the literature each
section draws on, and are listed here so the reuse is visible:

| symbol | in the numerics sections | in the physics sections |
|---|---|---|
| `J` | metric volume Jacobian `h₁h₂h₃` | species diffusive flux `J_k` |
| `h` | grid spacing along a computational direction | metric scale factor `h_d`; species enthalpy `h_k` |
| `q` | half-bandwidth of a banded LHS | conductive heat flux |
| `σ` | fold parity sign (`σf`, `σg`) | NSCBC relaxation coefficient |
| `M` | antipodal pairing map | Mach number |
| `Δ` | grid spacing, in the Cook sensor scalings | dilatation ∇·u, in the β\* sensor |
| `α` | compact LHS coefficient | filter strength (`alphaf` in code), where larger is weaker |
| `T` | a rank's local banded block | temperature, always written `T_ion` |
| `e` | standard basis vector `e₁`, `eₙ`; even part of a fold decomposition | specific internal energy |

Species count is `Ns` in equations and `n_species` in code; `P` is the number of
ranks along a decomposed dimension; `ν` is the Noh geometry index wherever the
validation cases are discussed, and never a viscosity.

## Source map

The files are grouped by directory: `core/` holds the decomposition, the line
solves and the operators, `physics/` the models and boundary conditions,
`amr/` the patches, levels and regridding, `solver/` the solver, its
construction and time integration, and `io/` the output.

| File | Responsibility |
|------|----------------|
| `src/CompactLES.jl`       | Module: include order and exports |
| `src/core/instrumentation.jl`  | the process-global test, benchmark and profiling switches and counters, and `with_knob`, which sets them for the length of a block |
| `src/core/threading.jl`        | `@threaded`: the per-region work threshold, and the task backend it was measured against |
| `src/core/decomposition.jl`    | 3-D MPI Cartesian decomposition, sub-communicators, halo buffers |
| `src/core/pointwise.jl`        | `pointwise!`: the shared launcher of every per-point body, over `@threaded` or KernelAbstractions |
| `src/core/halo.jl`             | Sequential-dimension `Sendrecv!` halo exchange; batched multi-field exchange; axis parity fill |
| `src/core/tridiag.jl`          | Thomas factorization + spike/reduced-interface distributed tridiagonal solve |
| `src/core/banded.jl`           | Generalization of the distributed solve to half-bandwidth q (pentadiagonal and up) |
| `src/core/lines_transposed.jl` | Cache-friendly (lines × n) fill/solve/scatter for the y/z sweeps |
| `src/core/kernels.jl`          | `CompactScheme`, `ClosureRow`, and tridiagonal presets (C6, C4, C8 filter) |
| `src/core/kernels_banded.jl`   | `BandedCompactScheme`, the C10 pentadiagonal preset, and the d8 ring detector |
| `src/physics/physics.jl`          | EOS abstraction, `IdealMixture`, `ConstantTransport`, `primitives!` |
| `src/physics/nasa9_data.jl`       | Reader for the fixed-column NASA CEA thermodynamic database bundled in `data/` |
| `src/physics/eos_tables.jl`       | The `EOSTables` submodule, which holds the two table readers below |
| `src/physics/ionmix.jl`           | IONMIX4 and IONMIX6 reader and writer, and the bilinear table lookup |
| `src/physics/sesame.jl`           | SESAME ASCII 2 reader and writer, and the free-energy interpolant |
| `src/physics/transport.jl`        | CEA transport reader, mixture properties, binary diffusion model, and shared pointwise transport dispatch |
| `src/physics/neutral_diffusion_data.jl` | The neutral binary-diffusion correlations and measurements, and the builder of a `BinaryDiffusionPolynomial` from them |
| `src/physics/ion_transport.jl`    | Standalone fully ionized isotope interdiffusion reference; the state/flux and cold-to-warm design is in [TRANSPORT.md](TRANSPORT.md) |
| `src/physics/equations.jl`        | `EquationSet`, conserved layout, names, and fold parity rules |
| `src/physics/boundary.jl`         | `BoundaryCondition` types, wall enforcement, `apply_bcs!` |
| `src/core/operators.jl`        | `DirPlan`: bind a scheme to a dimension; line fill, distributed solve, scatter |
| `src/core/staggered.jl`        | `StaggeredPlan`: the staggered compact derivatives between nodes and midpoints and the midpoint interpolation, with the wall mirror and the half-offset folds; `StaggeredPair`, their paired-fold form; `StaggeredDiffusion`, the implicit diffusion operator of [IMPLICIT.md](IMPLICIT.md) on the solver's metric |
| `src/solver/implicit.jl`         | `DiffusionStage`: the implicit stage `(I − γΔt L) T = r` on one patch, solved by conjugate gradients (GMRES at the axis and poles) preconditioned by a multigrid V-cycle on the second-order operator; `VariableLines`, its distributed tridiagonal lines with per-line coefficients |
| `src/solver/imex.jl`             | `ImplicitConduction`, the additive Runge–Kutta tableau and its error estimate, and the per-patch implicit integrator |
| `src/core/operators_banded.jl` | `BandPlan`: the banded counterpart |
| `src/core/lines_device.jl`     | `DevicePlan`: the device mirror of a plan, one thread per line, reduced interface stage on the host |
| `src/amr/transfer.jl`         | AMR level-transfer operators: the invertible 3:1 compact filter pair and its conditioning |
| `src/core/metric.jl`           | Cartesian/cylindrical/spherical metrics, stretch mappings, curvature corrections, momentum sources, the gradient form of the radial and polar pressure terms |
| `src/core/folds.jl`            | Coordinate-singularity (axis/origin/pole) parity and antipodal folds |
| `src/core/modes.jl`            | Azimuthal mode truncation near a cylindrical axis: the `mode_limit` table, the ring projection, the θ rate cap |
| `src/physics/artificial.jl`       | Cook artificial μ\*, β\*, κ\*, D\* from δ⁴ or compact-d8 sensors |
| `src/solver/stepcontrol.jl`      | `StepControl`: timestep floors, prediction, and rollback-and-retry recovery |
| `src/physics/sources.jl`          | Inferable tuple source interface and `ConstantBodyForce` |
| `src/physics/ablation.jl`         | `AblationDrive`: the x-ray ablation drive, a rocket closure applied at the ablator's outer surface |
| `src/physics/ablation_bins.jl`    | The transverse bins an `AblationDrive` finds its surface in |
| `src/core/precision.jl`           | The element type of the state and its conversion of the operators, models and boundary conditions |
| `src/amr/reflux_types.jl`     | `RefluxCapture`, a patch's side of a coarse–fine junction; `RefluxState`, what the coupling carries between steps |
| `src/amr/patches.jl`          | `Patch` (per-patch state), `PatchSolver`, slab layout, interface ghost exchange and shared-plane averaging |
| `src/amr/levels_types.jl`     | Nested level refinement: the design, level and tile ownership, the transfer records |
| `src/amr/levels_coupling.jl`  | The patch–parent coupling, the `Level` hierarchy, the tile lattice, levels on a boundary or a periodic seam |
| `src/amr/levels_transfer.jl`  | Prolongation, shell imposition, restriction, the Hermite box of a subcycled run |
| `src/amr/regrid_types.jl`     | `LatticeCosts` and `RegridSpec` |
| `src/solver/positivity_types.jl` | The positivity limiter's per-patch storage and its solver-wide bounds |
| `src/solver/solver.jl`           | `Solver` container, property forwarding, index maps, state readers, `allocate_state` |
| `src/solver/construction.jl`     | `Solver` construction: validation, plans, root patch, refined levels and tiles |
| `src/solver/rhs.jl`              | Flux assembly, the conservative NS RHS |
| `src/amr/level_sensors.jl`      | The artificial coefficients of a tiled level, computed over the level as one field |
| `src/solver/pointwise_callbacks.jl` | The interface of user point callbacks: `point_spacing`, their geometry argument and their wrappers |
| `src/physics/transport_domain.jl` | Collective neutral-diffusion domain preflight and parent-level failure propagation support |
| `src/physics/nscbc.jl`            | Navier–Stokes characteristic boundary conditions (NSCBC): subsonic outflow and inflow |
| `src/io/io.jl`               | Per-rank checkpoint/restart, parallel VTK output |
| `src/io/hdf5.jl`             | `BlockRegion` and the shared-file HDF5 interface; the writer itself is the `ext/` extension |
| `src/solver/callbacks.jl`        | Step-boundary callbacks: the `AtTime` / `EveryTime` / `EveryStep` / `WhenState` / `BeforeWallLimit` triggers and their effects |
| `src/solver/timestep_rk.jl`      | RK45, the per-level phases, subcycling, CFL timestep, per-step filtering |
| `src/solver/runloop.jl`          | The `run!` loop, the priming of its first step, rollback, `mpi_main` |
| `src/solver/imex_step.jl`        | The step of an `ImplicitConduction` run: stages, error control, local retries |
| `src/solver/positivity_setup.jl` | The positivity limiter: the method, its face relations and its allocation |
| `src/solver/positivity_step.jl`  | The limiter in the step: the bounds of a run, the limited stage and filter pass |
| `src/solver/positivity_kernels.jl` | The limiter's per-point bodies |
| `src/amr/reflux.jl`           | The conservative coarse–fine coupling: junction face fluxes, the conserved quadrature's correction, the gated correction |
| `src/amr/regrid_tagging.jl`   | The tag criteria and the box regrid |
| `src/amr/regrid_lattice.jl`   | The tile lattice of a regrid and its cost model |
| `src/amr/regrid_swap.jl`      | Tile carry and migration, the tiled regrid, the regrid of a deeper hierarchy |
| `src/amr/amr_frontend.jl`     | `AMR`, the refinement configuration of `Numerics` |
| `src/io/io_levels.jl`        | The hierarchy record of a refined checkpoint and its restoration |
| `src/solver/diagnostics.jl`      | Volume and plane reductions, and the variable-density mixing diagnostics built on them |
| `src/solver/incompressible.jl`   | The `Incompressible` submodule ([INCOMPRESSIBLE.md](INCOMPRESSIBLE.md)) |
| `src/solver/ledger.jl`           | The budget ledger: composite conserved integrals attributed to the mechanism that changed them |
| `src/io/viz.jl`              | Geometry-aware extraction of report fields (`line_profile`, `field_slice`) and the Makie plotting interface |
| `src/solver/problem.jl`          | Frontend: `Prim`, `Problem`, `Numerics`, `setup`, initialization |
| `src/solver/phases.jl`           | `setup(solver, Q; ...)`: a run continued under changed conditions, sources, transport or numerics |
| `src/solver/presets.jl`          | The `Presets` submodule: `Numerics` keywords per regime |
| `src/physics/thermo_states.jl`    | Shock and interface states for initial and inflow conditions, and `TurbulentInflow` |
| `src/solver/regions.jl`          | The `Regions` submodule: shapes for initial states and refinement |
| `src/core/scriptargs.jl`       | `script_args`: `ARGS` parsing for the scripts in `bench/` and at the repo root |
| `src/io/display.jl`          | Concise `show` methods for `Solver`, `Problem`, `Numerics`, and the `(solver, Q)` pair |
| `src/precompile.jl`           | The precompilation workload |

The table follows the include order in `CompactLES.jl`. A file precedes the
files that need its definitions, so the directories interleave: the line
solvers, the models, the operators, the refinement types, the solver, and then
the step, the output and the frontend.

## The frontend/backend split

The user-facing vocabulary lives in `problem.jl` and is independent of the
backend:

- **`Prim`**: a pointwise primitive state: velocity, composition, and exactly
  two of p, ρ and T_ion, the EOS deriving the third. Construction validates that
  mass fractions sum to one and that exactly one of the three is omitted.
- **`Problem`**: physics and geometry only: EOS, transport model, metric,
  explicit source tuple,
  coordinate `domain` as three `(lo, hi)` pairs, boundary conditions, and the
  initial-condition function. No grid, scheme, or rank information.
- **`Numerics`**: the discretization: resolution `n_global`, derivative and filter
  schemes, artificial-property constants, CFL, filter interval, process grid,
  halo width, and stretch mappings.

`setup(problem, numerics)` constructs the `Solver` and returns it with the
initialized conserved state `Q`. Initial conditions and Dirichlet forcing are
plain functions of physical coordinates `(x₁, x₂, x₃)` (and time `t` for
forcing) evaluated through `xcoord`, so they never see halos, offsets, or the
conserved layout. `conserved_from_prim` dispatches on the equation set and EOS,
so a new layout or equation of state does not expose indices to the IC path.

The same `Problem` can be evaluated at a different resolution or scheme order by
changing only `Numerics`; a convergence study is therefore a sequence of
`Numerics` values. A future backend, such as GPU execution or permuted storage,
can consume the same `Problem`.

## State representation and decomposition

`Decomp` (in `decomposition.jl`) owns the parallel layout. The global grid of
`n_global` points per dimension is split across a process grid `dims` (chosen
automatically via `MPI.Dims_create` or supplied explicitly). Each rank stores
its interior block padded by `n_halo` halo layers on every active side; the halo
width defaults to 4, matching the widest stencil reach of the default schemes.

Key derived quantities on `Decomp`:

- `active[d]`: whether dimension `d` is resolved (`n_global[d] > 1`). **Collapsed**
  dimensions (`n_global[d] == 1`) carry no halos, derivatives, filters, or
  exchanges; `n_halo_d[d]` (per-dimension halo pad) is zero for them. A
  one- or two-dimensional or axisymmetric run therefore costs the memory and
  work of its resolved dimensions, not that of a thin three-dimensional slab.
- `neighbors[d]`: the `(lo, hi)` neighbor ranks along `d`, with `MPI.PROC_NULL` at
  open (non-periodic) global edges.
- `sub[d]`: a sub-communicator containing exactly the ranks along dimension
  `d`, used by the distributed line solves and line-wise reductions.
- `owns_communicators`: whether the constructor built the Cartesian
  communicator and its three sub-communicators. On one rank of `COMM_WORLD`
  or `COMM_SELF` it builds none: `comm` and every `sub[d]` are that
  communicator, and `free_communicators!` has nothing to do. The general
  path's four handles are freed only from MPI.jl's finalizer, so a process
  that builds and drops decompositions faster than the collector runs (a
  serial test suite, a sweep script) exhausts MPICH's 2048 context ids; the
  borrowed case covers every serial run and every level transfer's
  refinement chains, and creates nothing.

Fields are allocated by `field(decomp)` (a scalar with halos) and `allocate_state`
(the 4-D conserved array `Q[x, y, z, 1:n_cons]`). Two index helpers recur
throughout: `padded_index(solver, i, j, k)` maps a local interior index to the halo-offset
`CartesianIndex`, and `xcoord(solver, d, i)` maps a local index to a physical
coordinate (including any stretch mapping and half-cell offset).

The `Solver` struct (in `solver.jl`, built in `construction.jl`) is the backend
container, split since the patch refactor (`reference/AMR_GPU.md`, Stage 2)
into configuration and per-patch state. The solver itself holds the concrete
equation set, EOS,
transport and source tuple, the artificial-property parameters, the metric,
the run clock, and a vector of `Patch` objects (`patches.jl`); each patch
holds its `Decomp`, fold specs, per-dimension operator plans (`deriv_plans`,
`filter_plans`), and every pre-allocated primitive/gradient/flux/geometry
array, typed `A <: AbstractArray{T,3}` against a storage backend
(`CPUBackend` is the default and allocates `Array`s). A single-patch solver,
the common case, forwards the patch-owned property names to its sole patch
through `Base.getproperty`, so `solver.rho` and `solver.decomp` read as they
always did; multi-patch drivers bind one patch at a time as a `PatchSolver`
and pass that to the same routines. All hot-loop scratch is allocated once at
setup; the RHS allocates nothing.

With more than one patch, the rank set is partitioned over the patches by one
`MPI.Comm_split` (ranks proportional to patch volume), the compact line solves
stay collective over each patch's own communicator, and the per-step
reductions (`max_rate`, `WhenState`, diagnostics) reduce over `solver.comm`,
the whole rank set, exactly once, hoisted outside the patch loop. Abutting
patches share their interface plane node; between RK stages `sync_patches!`
averages the shared planes, refills interface ghost layers from the
neighboring interiors, and re-exchanges each patch's own halos. The interface
line-solve closures and the measured interface accuracy are in
`reference/AMR_GPU.md` under Stage 2.

## Compact schemes

A `CompactScheme` (in `kernels.jl`) describes a tridiagonal-LHS compact operator

    α gᵢ₋₁ + gᵢ + α gᵢ₊₁ = a₀ fᵢ + Σₘ coeffs[m] (fᵢ₊ₘ ± fᵢ₋ₘ)

where `f` is the sampled input field, `g` the operator output at the same nodes
(the derivative, or the filtered field), `α` the tridiagonal LHS coefficient,
and `m` runs over the RHS half-stencil. The sign is `−` (antisymmetric) for
**derivatives** and `+` (symmetric, plus the center weight `a₀`) for
**filters**. Derivative right-hand sides are additionally scaled by 1/h at plan
time. Non-periodic edges are closed by explicit `ClosureRow`s —
each carries its own LHS `(sub, diag, super)` triple and an RHS stencil on the
first few points from the edge. High-edge rows are generated automatically by
mirroring (LHS sub/super swapped; RHS reversed, and negated for derivatives).

Presets:

- `lele_d1_6()`: sixth-order tridiagonal first derivative with
  third/fourth-order one-sided closures on the first two rows. Its interior
  coefficients, in Lele's notation:

  ```
  α = 1/3, a = 14/9, b = 1/9
  ```

- `lele_d1_8()`: eighth-order tridiagonal first derivative, the seven-point
  member of Lele's tridiagonal family, with interior coefficients

  ```
  α = 3/8, a = 25/16, b = 1/5, c = −1/80
  ```

  It shares the tridiagonal line solve and every path
  built on it (decomposed, multi-patch, device) with `lele_d1_6`, which the
  pentadiagonal `lele_d1_10` does not; its closed edge takes three rows.
- Both tridiagonal derivatives take one of four closure sets through
  `closures`:
  - `:neutral3`, the default: an explicit third-order row 1 on four points
    and a fourth-order compact row 2, with coefficients that make the
    Euler step between slip walls, linearized about a uniform state on a
    uniform line, neutral.
  - `:cascade3`: rows 1 to 3 are Lele's third-order one-sided row, the
    fourth-order Padé row and the C6 interior.
  - `:cascade4`: row 1 at α = 3, fourth order.
  - `:brady_livescu`: Brady & Livescu, Computers & Fluids 2019, schemes T6
    and T8, set 1 of their Data in Brief databases. These are four
    fifth-order rows for C6 and six seventh-order rows for C8, discretely
    conservative and stable on their long-time Euler tests without a
    filter.

  The maximum-norm wall orders measured in `test/convergence.jl` reach each
  set's formal order, which a polynomial of the rows' degree plus one
  recovers exactly. In a wall-bounded evolution without a filter the window
  next to the wall converges somewhat above the formal order (the
  smooth-evolution rows of the same file):

  ```
  wall order, max norm    smooth field   polynomial (formal order)   evolution, no filter
  C6 :cascade3            3.17           3                           3.9
  C6 :cascade4            4.02           4
  C6 :brady_livescu       5.88           5                           5.7
  C8 :brady_livescu       7.91           7
  ```

  The Brady–Livescu rows are far from diagonally dominant and raise a closed
  line's condition number by about two orders, and neither set is the
  default for that reason:

  ```
  closed-line condition number
  cascade                 16
  C6 :brady_livescu       about 1e3
  C8 :brady_livescu       4e3
  ```

  The T8 set needs
  13 points along a dimension closed at both ends (`plan_direction` counts
  closure rows only at closed ends, so a periodic or interior block needs
  the interior stencil's 7). Under the filter's cascade rows neither
  Brady–Livescu set survives a captured shock at a slip wall: the bulk
  viscosity term assembled from their rows grows a wall mode. Under the
  filter's one-sided rows, the default since September 2026, both sets
  complete Woodward–Colella and the warm-started planar Noh, the C6 set
  takes the singular cold start as well, while `:cascade4` loses the F2 filter row
  it depends on and fails even a smooth pulse, so it is paired with
  `compact_filter(closures = :cascade)`. In Float32 the Brady–Livescu wall
  error of one derivative floors near 1e-3, above the cascade's from N = 48
  up, while a wall evolution floors at the same level under either closure
  ([round-off floor](appendix/walls.md#the-round-off-floor)). C6
  `:brady_livescu` under the default filter rows is the supported
  high-order wall configuration, within the limits measured in September
  2026: the CFL numbers the default closure takes on a resolved start and
  a lower ceiling on the singular one, either precision, the filter's
  block extents, serial or decomposed;
  with the artificial properties on its wall is fourth order at an error
  fifteen times below the cascade's, the artificial diffusion carrying a
  closure defect of its own at a wall. C8 `:brady_livescu` is not
  supported at a wall. The cascade closures are linearly unstable at an
  inviscid slip wall: a uniform state grows a wall-normal velocity from
  round-off at 2.3 per unit time under C6 `:cascade3` (an O(c/L)
  eigenmode of the step, half of it within four nodes of the walls),
  which the cascade filter's F2 row damped exactly and the one-sided
  rows only halve; Dirichlet ends and viscous no-slip walls are neutral.
  C6 `:brady_livescu` is not neutral at an inviscid slip wall: it grows
  slowly under the default filter, and without one at resonant line
  lengths, so its supported use is a viscous wall. The `:neutral3` rows,
  the default since roadmap N6d, carry no such mode about a uniform state
  on a uniform line. With the line clustered toward a slip wall or the
  density varying beside one, neutrality depends on the filter: it
  suppresses the unfiltered operator's growing modes, and its own one-sided
  rows drive one at a sharp contact close to an inviscid slip wall. The runs are in the appendix
  under [the filter's wall rows](appendix/walls.md#the-filters-wall-rows),
  [wall closures in production](appendix/walls.md#wall-closures-in-production)
  and [constant annihilation](appendix/walls.md#constant-annihilation).
- `pade_d1_4()`: fourth-order Padé first derivative.
- `compact_filter(alphaf; closures)`: the eighth-order Gaitonde–Visbal
  filter, whose strength parameter α is spelled `alphaf` in the code.
  `alphaf ∈ (−½, ½)` sets the strength (larger → weaker). Near closed edges
  the first row is left unfiltered, and `closures` sets rows 2–4:
  - `:onesided`, the default since September 2026: the paper's one-sided
    eighth-order rows, derived at construction by `onesided_filter_row`
    from polynomial exactness through degree 7 plus a Nyquist zero (the
    interior stencil's own construction, which the derivation reproduces at
    the centered point).
  - `:cascade`: the centered compact filters F2, F4 and F6 at the same α,
    the standard reduced-order boundary cascade.

  One filter pass of a smooth field is eighth order along the whole closed
  line under the one-sided rows and second under the cascade, 8.07 and 1.88
  in `test/convergence.jl`. In evolution the cascade caps the wall window of
  a filtered run at 1.8 whatever the derivative closure, and the one-sided
  rows return it to the closure's own order. On the planar Noh case the
  one-sided rows cut the wall density deficit by 10–18 points under the
  relaxed filter and by more unrelaxed, with the shock position unchanged
  and the plateau slightly lower
  ([the battery](appendix/walls.md#the-battery-under-both-row-sets)).
  Between two walls they cut the mass and energy the passes create by two
  orders, and under them the Brady–Livescu rows run at a shocked wall. Their
  cost is a reflection resolved over fewer than about ten cells, where they
  read two to three times the cascade's error.
  `:cascade4` needs the F2 row and takes `closures = :cascade`;
  `reference/CALIBRATION_APPENDIX.md` has the measurements.

`kernels_banded.jl` generalizes this to a **banded LHS** of half-bandwidth `q`
via `BandedCompactScheme` (q = 1 is tridiagonal, q = 2 is pentadiagonal, which
admits schemes to tenth order). `lele_d1_10()` is the classical tenth-order
pentadiagonal derivative with a C6-cascade closure on the first three rows;
its RHS reaches ±3, so the default `n_halo = 4` suffices. Its left-hand side
coefficients are

```
β = 1/20, α = 1/2
```

`compact_d8()` is the second preset and the one symmetric banded scheme: an
undivided compact eighth derivative used as the sensor high-pass of the
species fields under the default `ArtificialProperties.detector = :species_d8`
and of every field under `:d8`. Being an even derivative it preserves parity, so it
is planned with the filter conventions, not the derivative ones, and its
four mirror-folded closure rows put the same nine-point minimum extent on a
rank as the C8 filter.

Users supply their own operators by constructing these types directly and
passing them as `deriv=` or `filt=`.

## The distributed compact solve

Because a compact operator couples an entire grid line, its evaluation requires
a banded linear solve for each line, including lines that cross rank boundaries.
The tridiagonal case in `tridiag.jl` illustrates the parallel method.

**Local factorization.** Each rank factorizes its local tridiagonal block `T`
once at plan time with a Thomas factorization (`TriFactor`). Solving one RHS is
then a forward/back substitution (`solve_col!`).

**Cross-rank coupling via spikes.** Write `P` for the number of ranks along the
dimension and `n` for the rank's local extent. On rank *p*, the global rows
along a line read

    T x = d − aL·x_prev_last·e₁ − cR·x_next_first·eₙ

with `T` the rank's local tridiagonal block, `x` its `n` unknowns, `d` the
local right-hand side, and `e₁`, `eₙ` the first and last standard basis vectors
of length `n`. `aL` couples local row 1 to the previous rank's last unknown and
`cR` couples local row n to the next rank's first unknown. Writing `y = T⁻¹d`,
`v = T⁻¹(aL e₁)`, `w = T⁻¹(cR eₙ)`, the local solution is

    x = y − x_prev_last·v − x_next_first·w.

The vectors `v` and `w`, the **spikes**, depend only on the scheme, so they
are computed once at plan time. Evaluating `x` at the first and last row of
every rank yields a **2P × 2P reduced system** in the interface unknowns
`(x₁⁽⁰⁾, xₙ⁽⁰⁾, x₁⁽¹⁾, xₙ⁽¹⁾, …)`. That reduced matrix also depends only on the
scheme; it is assembled from a single `Allgather` of the spike corners
`(v₁, vₙ, w₁, wₙ)` and factorized **once at plan time**. A rank's interface
unknowns couple only to its two neighbours, so the matrix is block-tridiagonal
in P, and block-cyclic-tridiagonal on a periodic line. It is factorized as a
band LU with partial pivoting (`ReducedBand`). On a periodic line the blocks
are ordered so that every pair of ring neighbours lies within two blocks and
the corner blocks fall inside the band:

```
periodic block order    0, P−1, 1, P−2, …
half-bandwidth          closed   periodic
  tridiagonal           2        4
  pentadiagonal         5        9
```

The ordering keeps one pivoted factorization for both
topologies; bordering or a Sherman–Morrison–Woodbury correction would treat
the corner blocks in a second solve path. One rank on a periodic line keeps a
dense LU of its 2q × 2q block, which leaves every serial solve bitwise
unchanged.

**Per application**, then, costs: batched local Thomas solves (threaded over
lines), one `Allgather` of the two interface values per line, one band solve
of the replicated reduced system for *all lines simultaneously*, with the back
substitution stopped at the first unknown the rank reads, and a threaded
rank-local correction `x ← x − v·xl − w·xr`. The band solve costs O(q²P)
operations per line where a dense one costs 8q²P². This
reproduces the *exact* single-domain solution regardless of rank count, so an
interface bug appears as an O(1) error, not a small one, and the MPI test
suite catches it by that signature.

Periodic single-rank directions reuse the same path through self-coupling (no
communication); non-periodic single-rank directions skip the reduced stage
entirely (`v = w = 0`).

`banded.jl` extends all of this to half-bandwidth `q`: the cross-rank coupling
runs through triangular `q×q` blocks, the spikes become `n×q` blocks, the
interface unknowns per rank become its first and last `q` values, and the
reduced system grows to order `2qP` with `2q × 2q` blocks; it is still one
`Allgather` of four `q×q` corner blocks per rank, still factorized once. The local banded LU is unpivoted, which is
standard practice for the well-conditioned (if not strictly diagonally dominant)
compact LHS matrices.

**Memory layout.** `operators.jl` binds a scheme to a dimension as a `DirPlan`,
which packs each grid line into a scratch matrix `B`, runs the distributed
solve, and scatters back. The x-sweep uses an `n × lines` layout that is
contiguous both ways. The y- and z-sweeps would otherwise stride badly, so
`lines_transposed.jl` provides a `(lines × n)` layout in which fills, scatters,
eliminations, and spike corrections all iterate in the field's memory order
(innermost index along x), letting the Thomas/banded solves run as `@simd`
row-outer sweeps over contiguous line blocks, threaded by chunking lines. No
extra field copies and no cross-rank transposes are needed.

## Halo exchange

`halo.jl` fills rank-boundary halos with `MPI.Sendrecv!`. The three dimensions
are exchanged **sequentially**, and each dimension's exchange includes in its
slabs the halo layers filled by previous dimensions, so edge and corner
halos are populated correctly without dedicated diagonal messages. At
non-periodic global edges the neighbor is `MPI.PROC_NULL`, making the Sendrecv a
no-op on that side; those physical-edge halos are left stale and **never read**,
because derivative closures are one-sided and filter closures are identities
there. This keeps the halo logic uniform.

Two batching optimizations reduce communication overhead:

- `exchange_dim_batch!` exchanges many same-sized fields along one dimension in a
  single message per neighbor per phase. Flux arrays are differentiated only
  along their own direction, so they exchange halos only in that dimension; the
  conserved state is batched the same way per dimension.
- `exchange_state!` applies that to all conserved components at once, reducing
  each state exchange from `6 × (Ns + 4) × 3` messages to six.

`fold_fill!` (`folds.jl`) handles the parity mirror fill used by the
coordinate-singularity folds (see below). It is rank-local and involves no
communication.

## Time integration

`timestep_rk.jl` implements the five-stage fourth-order low-storage
Carpenter–Kennedy RK45. `step!` runs the five stages, each of which enforces
boundary conditions, evaluates the RHS, and applies the low-storage update

    du ← A·du + dt·dQ;   Q ← Q + B·du

with the stage tables `RKA`, `RKB`, `RKC`. The stage time `s.tstage` is set so
that time-dependent boundary forcing is sampled at the correct sub-step.

`compute_dt` forms a CFL-limited step from an acoustic rate `(|u_d| + c)/h_d`
(per active dimension, with the physical spacing including metric and stretch
factors) plus a diffusive rate built from the current molecular and artificial
transport coefficients, reduced across all ranks with `MPI.Allreduce`. The
artificial coefficients lag by one step because they were computed in the
previous RHS evaluation. The stability implications are quantified in
`reference/CALIBRATION_APPENDIX.md`.

`curvature_rate` supplies the term omitted by the per-dimension loop. A
*resolved* angular dimension bounds its own geometric source, because
the advective rate |u_ang|/(r·Δang) dominates the source rate |u_ang|/r. A
*collapsed* one is skipped by the loop entirely, yet ρu_θ²/r keeps driving u_r
as a stiff source at small r; axisymmetric flow with swirl is the affected
case. `curvature_rate` is dispatched on the metric and returns zero for
Cartesian and for every resolved angular dimension. On the spherical metric
`_curvature_diffusion_rate` adds the rate of the shear stress's curvature terms,
`1.2 (μ + μ*)/(ρ r²)`, since their operator has an eigenvector on the first node
of the origin that the sum over `h_d` does not represent. `dt_report` is the
diagnostic companion: it repeats the `compute_dt` sweep while tracking *which*
node and which term set the limit, and returns `(dt, rank, index, coords, dim,
kind)` with `kind ∈ (:acoustic, :diffusive, :curvature, :nonfinite)`, the last
marking a point whose rate is NaN or infinite. See the CFL section of the README
for what the answers mean on polar grids.

`Workspace` owns the two low-storage arrays (`dQ`, `du`), one pair per patch
on a multi-patch solver, which the subcycled step uses as well. Passing a
retained workspace to `step!` or `run!` reuses them across calls. A solver
built with `ImplicitConduction` advances by an additive Runge–Kutta pair
instead (`imex_step.jl`); its stage registers are fields of the
`ImexIntegrator` at `solver.implicit`, and the workspace arrays are unused.

`run!` is the outer loop: step, advance time, and every `filter_interval` steps
call `filter_state!`, which applies the compact filter to every conserved
component along every active dimension (with batched halo exchange and the
correct axis parity per component). `filter_weighting = :volume` selects the
volume-weighted form of the reference implementation instead, F(Jq)/F(J) per
pass with the fold parity of the product; the unweighted default is the better
of the two by measurement (`reference/CALIBRATION.md`, walls, folds and
metrics). The `callback` keyword takes a bare `callback(solver, Q)` run after
every step, a `Callback` pairing a trigger (`AtTime`, `EveryTime`,
`EveryStep`, `WhenState`) with an effect, or a tuple of these
(`callbacks.jl`); a scheduled instant is landed on by shortening the steps
before it, and an effect returning `true` ends the run.

### The clock

`solver.t` carries the solver's element type. `run!` converts `tfinal`, and
every scheduled callback instant, to that type before comparing anything
against it, and the time triggers measure their landing tolerance in the same
precision. The endpoint of a run is therefore the value of the clock's type
nearest `tfinal`, reached to within half the floating-point spacing there:
exactly `tfinal` in a Float64 solver given a Float64 endpoint, and within 6e-8
relative in a Float32 one. Without the conversion the comparison is made
against a value no sequence of steps can reach, and the remainder is taken
again on every step: a Float32 run given `tfinal = 0.7` stops at the Float32
below it and then repeats a step of one Float32 spacing, which the clock
cannot add, until `nmax` ends the run.

Progress is checked on the stored result of `solver.t + dt`, once the
`StepControl` floors, the endpoint clip and the landing on a scheduled instant
have all been applied. A step that leaves the clock where it was raises
`SolverFailure(:no_progress)`: the calculation has reached a timestep its own
clock cannot resolve, which no retry improves, and the alternative is a run
that exhausts `nmax` at no advance. A *landing* step that fails the same test
is discarded in favour of the unshortened step, since the instant it aims at is
inside the trigger's tolerance already.

### Observation and the integrator's state

The artificial coefficient arrays are the per-point state that outlives the
step that filled them: `max_rate` reads them for the diffusive part of the next
CFL rate, and the sensor tag criterion reads them at a regrid check.
`compute_artificial!` rebuilds them from whatever state it is handed, so an
observational call at a step boundary would otherwise replace the coefficients
the last Runge–Kutta stage left and change the next timestep with no change to
the conserved state. On a 64-point Sod, one `field_array(solver, Q, :beta_art)`
after the first step moved the next dt in its fourth significant figure.

Every path that reaches `compute_artificial!` from outside the RHS therefore
runs inside `preserving_artificial`, which restores those arrays afterwards:
`field_array` and the profile and slice helpers built on it, `save_vtk` and
`save_hdf5` when an artificial field is requested, and `dissipation_rate`. A
diagnostic call leaves the step sequence, the state, and the regrid decisions
bit for bit as they would have been. The scratch a diagnostic also overwrites
(`grad_u`, the sensors, `tmp_a`/`tmp_b`) belongs to one RHS evaluation and is
rebuilt at the next stage.

The primitive fields are the other observable state, and the tag sweep is their
one consumer that does not refresh them first. `_tag_sweep!` therefore
refreshes the parent level's primitives from the state under test whenever the
sensor criterion is enabled, which makes that criterion a function of the state
rather than of the stage the previous step happened to end in. The artificial
coefficients it reads alongside are the previous step's, as they are in
`max_rate`.

## The RHS: a walkthrough

`compute_rhs!` (in `rhs.jl`) evaluates dQ/dt into the interior of `dQ`,
assuming boundary conditions have been enforced on `Q`. Step by step:

1. **Exchange state halos** (`exchange_state!`) and **recover primitives**
   (`primitives!`) over the full padded arrays: ρ, u, v, w, p, T_ion, sound
   speed, mixture cₚ, and the mass fractions.
2. **Velocity gradients.** For each direction `d` and velocity component `j`,
   apply the compact derivative and scale by 1/h_d (which carries the stretch
   Jacobian). `grad_u[d, j]` holds the d-derivative of the j-th component. Collapsed
   dimensions contribute zero.
3. **Curvature corrections** (`metric_correct_gradients!`) add the algebraic
   terms from the rotating unit vectors, leaving `grad_u` with *physical* tensor
   components (e.g. in cylindrical, `grad_u[2,2] += u_r/r`).
4. **Artificial properties** (`compute_artificial!`) fill μ\*, β\*, κ\*, and the
   per-species D\* from the current gradients and primitives.
5. **Scalar gradients.** Temperature and each mass fraction, same derivative +
   scaling, for the heat and species-diffusion fluxes.
6. **Flux assembly** (`assemble_fluxes!`) builds the conservative fluxes
   `flux[d, c]` pointwise: species convection plus diffusion with a correction
   velocity, momentum convection plus pressure and the full viscous stress
   (including the artificial bulk term), and the energy flux (enthalpy
   convection, viscous work, Fourier heat flux, and enthalpy diffusion
   Σ h_k J_k). This assembles the complete interior flux before physical-face
   corrections.
7. **Physical flux conditions and halo exchange.** `correct_flux!` runs on
   every active face after complete assembly, including the `:bulk` species
   channel, and before exchange. A stationary noncatalytic no-slip wall sets
   every normal species flux to zero. An adiabatic wall also zeros normal
   total-energy flux; an isothermal wall retains only
   `-(mu0 * cp_mix / Pr + kappa_art) * grad_T_ion[d]`. This removes both species
   enthalpy transport and bulk component diffusion at the wall while retaining
   momentum traction. A slip wall is a symmetry plane: the normal species and
   total-energy fluxes are zeroed on the same grounds, and the tangential
   momentum fluxes with them, since the tangential velocity's normal
   derivative vanishes there and no shear traction acts on the plane. Only the
   normal momentum flux remains, carrying the pressure, the normal viscous
   stress and the dilatational term. Each hook writes only its owned plane
   without communicating. The corrected flux is then exchanged per dimension,
   batched over conserved components, so every affected compact divergence row
   sees it.
8. **Metric divergence.** For each component `c` and direction `d`, form the
   area-weighted flux `A_d F_d`, take its compact derivative, and accumulate
   `dQ[c] −= inv_J · ∂(A_d F_d)`. `J = h₁h₂h₃` and `A_d = J/h_d`, so the compact
   derivatives act on area-weighted fluxes and the divergence is exact for the
   metric. On θ-collapsed r-z and on the spherical metric the radial momentum
   is the exception: its flux enters without the pressure, and `inv_h₁ · ∂p`
   is subtracted instead (`_radial_pressure_gradient`). The area forms of
   the radial pressure term differ from D(p) at the grid scale, and the
   difference amplifies a grid-scale acoustic mode at the axis and the
   origin:

   ```
   cylindrical    (1/r)D(r p) − p/r
   spherical      (1/r²)D(r² p) − 2p/r
   ```

   The spherical θ-momentum takes
   `inv_h₂ · ∂p` along θ for the same reason at the poles
   (`_polar_pressure_gradient`). Where the radial grid reaches the origin, φ
   is collapsed and the artificial properties are on, the artificial bulk
   stress moves with the pressure: both momenta difference the scalar
   q = p − β\*∇·u, whose halos are exchanged once more, and the hoop stresses
   omit β\*∇·u (`_isotropic_gradient`). In the area form that stress is
   several times stiffer at the first node than on a line, which the diffusive
   rate of `max_rate` does not represent
   ([the origin's stiffness](appendix/shocks.md#the-origins-diffusive-stiffness)).
   The shear stress, its dilatational part included, stays in the area form,
   and so does the bulk stress where φ is resolved, since the gradient form
   has growing modes at the first nodes there. A stretched cylindrical radial
   grid with θ resolved also takes `inv_h₁ · ∂p`, since there the area form
   does not preserve a uniform state.
9. **Momentum sources** (`add_metric_sources!`) add the algebraic ∇·Π terms that
   appear in curvilinear coordinates (e.g. +Π_θθ/r in cylindrical). A source
   carries the pressure only where the momentum it enters takes the area form
   along a resolved dimension, which leaves the cylindrical Π_θθ/r with θ
   resolved on an unstretched radial grid. A second pass,
   `add_mass_flux_sources!`, adds the sources of the momentum the artificial
   mass flux carries ([The species channel](#the-species-channel)).
10. **Boundary corrections.** For every face, `correct_rhs!` applies any
    characteristic (NSCBC) correction to the RHS.
11. **Explicit sources.** `add_sources!` walks the concrete source tuple at the
    RK stage time; tuple recursion compiles away. `solver.flux` still holds the
    fluxes of the evaluation there, and `ConstantBodyForce` takes its work on
    the total mass flux from them where the species channel moves mixture mass.

Every pointwise loop over the interior is launched through `pointwise!` and
iterates `outer_indices`, the flattened pair of its two outer indices; every
MPI call sits in a serial section between threaded regions.

## Artificial fluid properties

`artificial.jl` implements the
[Cook (2007) model](https://doi.org/10.1063/1.2728937). The sensors are built from an
**undivided** high-pass in the computational indices: the explicit fourth
difference δ⁴, or the compact eighth derivative of
`compact_d8()`, which reproduces the operator in
[Pyranda's public kernels](https://github.com/LLNL/pyranda/tree/master/pyranda/parcop)
and is normalized to the same response at two points per wavelength.

```
δ⁴ = (1, −4, 6, −4, 1)
```

`ArtificialProperties.detector` assigns them to fields. The default
`:species_d8` applies the compact eighth derivative to the mass and mole
fractions of the species channel and δ⁴ to the strain magnitude, the
dilatation, the velocity components and the internal energy; `:delta4` and
`:d8` apply one detector to every field. The species fields carry no cusp,
so the eighth derivative's selectivity below the Nyquist is available there,
and `species_detect_sum!` chooses it on the type of the ring plans, which
exist only where some field takes it (`_ring_detector`), so a single-species
run builds and runs what `:delta4` does. The other fields keep δ⁴, on which
`C_mu`, `C_beta` and `C_kappa` were calibrated. Being undivided,
the formal grid-spacing powers reduce to per-dimension weights: Δ_d² for the
shear/bulk viscosities (from Cook's |∇⁴S|·Δ⁶) and Δ_d for conductivity and
species diffusivity (from |∇⁴e|·Δ⁵ and |∇⁴Y|·Δ⁵), where Δ is the local grid
spacing in Cook's continuous form, S the strain-rate tensor, e the specific
internal energy, and Y a mass fraction.
In this paragraph only, Δ denotes the grid spacing; in the sensor
discussion below it is the dilatation ∇·u.

Δ_d is the **local physical spacing** along dimension d, `solver.h[d]` divided
by `solver.inv_h[d]` at the point: the computational spacing multiplied by the
metric scale factor and by a `Stretch`'s mapping Jacobian. It is the arclength
of one computational cell, the same quantity `max_rate` inverts for the
advective rate, and it is evaluated per point, not once per direction. On a
Cartesian grid with no `Stretch` it is the constant `solver.h[d]`, so an
unstretched Cartesian run is unaffected by the distinction. Where the two
differ the weighting follows the mesh: half the physical spacing carries half
the weight on the Δ_d channels and a quarter on the Δ_d² ones, and a resolved
angular direction is weighted by the arclength of its cell, r dθ under either
angular metric and r sinθ dφ for spherical φ, rather than by the angle
increment. Shankar, Kawai & Lele (Phys.
Fluids 23, 024102, 2011, eq. A5) weight the same way.

The Gaussian test filter of the original model is `smooth!`, by default the
explicit nine-point stencil [Pyranda](https://github.com/LLNL/pyranda) applies
and optionally a
compact-filter pass (`ArtificialProperties.smoother`).

Concretely, `compute_artificial!`:

- Builds the strain-rate magnitude |S| from the metric-corrected `grad_u`, computes
  its δ⁴ sensor summed over directions, smooths it, and sets
  μ\* = C_μ·ρ·sensor and β\* = C_β·ρ·sensor. Directions combine by Σ_d or,
  under `ArtificialProperties.reduction = :max`, by Pyranda's MAX;
  the two are the same operation in one dimension.
- Computes the internal energy directly from `Q`, less the species' energy zeros
  where the EOS declares any (`energy_gauge`), takes its δ⁴ sensor, smooths, and
  sets κ\* = C_κ·(ρc/T_ion)·sensor.
- For each species, takes the species detector's sensor of Y_k, smooths, and sets
  D\*_k = C_D·c·sensor_k under `ArtificialProperties.species_flux = :fickian`; under the
  default `:partial_density` and under `:bulk`, one diffusivity D_b for the
  whole system (the species channel, below).

`ArtificialProperties.mu_sensor` and `ArtificialProperties.beta_sensor` select which field each of
the first two channels reads. Cook (2007) takes both from |S|, as above;
[Cook (2009, appendix A)](https://doi.org/10.1063/1.3139305) changes β\* to the
dilatation Δ = ∇·u. Brill, Olson & Bokman (2025) take μ\* from the velocity
components and β\* from the dilatation, as two of Pyranda's example decks do (the
rest keep μ\* on |S|), and the difference is the absolute value in
|S| = sqrt(S_ij S_ij), which puts a cusp wherever the strain passes through
zero. `mu_sensor = :velocity` reduces Δ_d|D_d u_j| over the nine (direction,
component) pairs. The weight is Δ_d, not Δ_d², because u carries one
velocity derivative fewer, and the two coincide at the grid scale. This sensor
also requires the fold parity of each component, a velocity component being odd
across the fold that reverses its axis.

`beta_sensor` additionally offers the compression keying of the Mani, Larsson &
Moin refinement (JCP 228, 2009), in two separable halves. Write ω for the
vorticity vector, H for the Heaviside step, and δ for a hundredth of the sound
speed over the largest local spacing. `:gated_strain` multiplies the
strain-sensor β\* above by the switch H(−Δ)·Δ²/(Δ² + |ω|² + δ²), which is zero
in expansion and small where vorticity dominates; that is one pointwise pass,
since `grad_u` supplies both Δ and ω. The rate δ replaces the absolute 1e-32 of
the literature, under which a dilatation of round-off size at a point without
vorticity switched the whole β\* on or off with its last bit.
`:ungated_dilatation` instead takes the δ⁴ sensor of Δ, which is Pyranda's own
β\*, and `:dilatation` applies the switch to that as well; either costs one
more sensor smoothing pass per RHS evaluation. The settings behave very
differently at a coordinate fold; measured effects are in
[CALIBRATION_APPENDIX.md](CALIBRATION_APPENDIX.md).

Constants live in `ArtificialProperties` and should be revisited per
configuration. Their defaults:

```
C_μ    0.002
C_β    1.0
C_κ    0.01
C_D    1.0 under every detector; the :delta4 measurements used 0.1
```

`enabled=false` skips the
whole computation and leaves the coefficient arrays zero. The high-pass itself
acts in computational index space on every grid, a grid-based regularization
consistent with resolving power following the mesh; only the length weighting
Δ_d is physical.

β\* is one scalar entering every normal stress. A directional form, one
coefficient per grid direction in that direction's normal stress with a
per-direction diffusive step limit, was measured in September 2026 on an
anisotropic Noh case and not adopted: the bulk force then ceases to be the
gradient of a scalar and generates vorticity in a cold pre-shock flow
([CALIBRATION_APPENDIX.md](appendix/shocks.md#directional-bulk-viscosity)).

### The species channel

`ArtificialProperties.species_flux` selects how the artificial species diffusivity enters
the equations. The default is `:partial_density`, below. `:fickian` is Cook's
form: a per-species flux
J_k = −ρ D\*_k ∇Y_k + ρ Y_k Σ_j D\*_j ∇Y_j, whose correction velocity keeps
Σ_k J_k = 0, with the enthalpy flux Σ_k h_k J_k in the energy equation
(`_fluxes_point!`). It moves no bulk mass and no momentum. It does move
energy: at uniform u, p and T with unequal gas constants the h_k differ, so
Σ_k h_k J_k ≠ 0 while ρ and ρu are fixed, and the pressure changes. On a
Cartesian grid every other operator in the scheme preserves a uniform
(u, p, T) state to round-off, because at that state each conserved variable is a
fixed linear combination of the partial densities and the convective fluxes
reduce to u q plus a constant, so a linear derivative or filter applied
componentwise keeps the combination. The Fickian flux is the one operator
that does not, and on an advected interface of density ratio 100 it leaves a
pressure error after ten periods eight orders above that of the rest of the
scheme
([CALIBRATION_APPENDIX.md](CALIBRATION_APPENDIX.md), "The bulk species channel").
A mass flux that sums to zero carries a net volume between gases of unequal
molecular weight, and at uniform p and T that volume has to be produced
acoustically; with an artificial D the error is grid-scale and grows with
C_D, and no Fickian driving force removes it for two species.

`:bulk` replaces it by the classical parabolic regularization of the system,
one flux F_q = −D_b ∇q on every conserved variable q with one nonnegative
D_b(x, t), assembled in `_bulk_flux_point!` after the physical fluxes. Four
properties follow from the form alone.

1. It is conservative: each added term is the divergence of a flux, added
   to `flux[d, c]` before the same compact divergence that differences the
   physical fluxes, so the discrete conservation of the scheme is unchanged.
2. It holds the uniform (u, p, T) state invariant whatever the composition.
   At that state q = L ρ⃗ with L constant, and the regularized system reads
   ∂_t q + u·∇q = ∇·(D_b ∇q) componentwise, so ρu stays u ρ, ρe stays
   T Σ_k c_v,k ρ_k with the same T, and p/T = Σ_k R_k ρ_k obeys the same
   equation as the ρ_k: the partial densities interdiffuse and nothing else
   moves. The argument uses only the linearity of the operators, so it holds
   discretely provided the gradients are of the conserved components
   themselves, and on Cartesian coordinates: on a curvilinear metric u is
   uniform as a vector and its stored components are not, and ∇(ρu) carries
   curvature terms the channel omits, so `_validate_configuration` rejects
   it there. `compute_rhs!` therefore differences each Q_c through the
   scaled compact derivative into the workspace's `grad_Q`, n_cons line
   solves per direction, and not by a product rule from the stored
   gradients, which would hold only to the truncation error of the discrete
   product rule, grid scale at a two-cell interface. Measured on a resting
   air/SF6 interface with the filter and the artificial properties on, u, p
   and T stay at round-off while ρ relaxes, where the Fickian channel drifts
   u to 2e-4
   ([the bulk species channel](appendix/shocks.md#the-bulk-species-channel)).
3. The continuous model satisfies every entropy inequality. For any convex
   entropy pair (η, ψ) of the hyperbolic system, multiplying by η'(q) gives,
   pointwise for D_b ≥ 0,

   ```
   ∂_t η + ∇·(ψ − D_b ∇η) = −D_b ∇qᵀ η''(q) ∇q ≤ 0
   ```

   and the inequality survives D_b → 0. For the Euler system with η = −ρs this is
   thermodynamic consistency. A spatially varying D_b factors out of the
   quadratic form, so the argument needs no smoothness of the coefficient.
   The discrete update inherits none of this by argument: the compact
   derivative is not summation-by-parts against the trapezoid quadrature,
   and the filter and the Runge–Kutta step are separate operators. Measured
   (`bench/archive/bulkentropy.jl`), the semi-discrete channel term produces entropy
   at every sample and matches the quadratic form closely, while the filter
   pass and the Runge–Kutta step on an interface with mass fractions outside
   [0, 1] both lower ∫ρs
   ([CALIBRATION_APPENDIX.md](CALIBRATION_APPENDIX.md), "The bulk species
   channel in three dimensions").
4. It differs from the partial-density form of Brill, Olson & Bokman
   (arXiv:2503.12680, 2025), J_i = −D∇ρ_i with the consistency fluxes
   F = (Σ_i J_i) ⊗ u and H = (Σ_i J_i)(½|u|²) + Σ_i J_i e_i, by exactly a
   viscous stress and a conduction: expanding the bulk fluxes with the
   product rule at constant c_v,k, bulk − Brill = (0, −μ_b ∇u,
   −κ_b ∇T − u·(μ_b ∇u)) with μ_b = ρD_b and κ_b = ρD_b c_v. The species
   fluxes coincide, both forms move bulk mass, and both preserve the
   equilibrium state; but Brill's diffusion matrix, written on q, is the
   rank-N_s projection onto the equilibrium manifold, neither symmetric nor
   positive semidefinite, so the entropy argument above does not apply to it.

The default `:partial_density` is that form of Brill, Olson & Bokman,
assembled in `_partial_density_flux_point!` after the physical fluxes:
J_k = −D_b ∂_d(ρY_k) on each species, (Σ_k J_k) u on momentum and
(Σ_k J_k)|u|²/2 + Σ_k e_k J_k on energy, with e_k = h_k − R_k T the species
internal energy (Aslani & Regele 2018 derive the same momentum term for a
five-equation model, and Jain, Mani & Moin 2020 the analogous terms for a
volume-fraction flux). Property 1 holds as for `:bulk`. Property 2 holds
with one D_b for every species: at uniform u and T each added momentum and
energy term is a fixed multiple of a species flux, and
∂_t(p/T) = −Σ_k R_k ∇·J_k = ∇·(D_b ∇(Σ_k R_k ρ_k)) = 0 at uniform p. The state
is held to round-off on Cartesian coordinates. On a curvilinear metric the
momentum flux J ⊗ u, with J = Σ_k J_k, has curvature sources as ρu ⊗ u has:

```
cylindrical   r: +J_θ u_θ/r     θ: −J_θ u_r/r
spherical     r: +(J_θ u_θ + J_φ u_φ)/r
              θ: −J_θ u_r/r + (cotθ/r) J_φ u_φ
              φ: −J_φ u_r/r − (cotθ/r) J_φ u_θ
```

`add_mass_flux_sources!` adds them wherever an angle is resolved, with J the
assembled species fluxes summed less ρu, so that the sharpening flux and the
wall corrections are included. The components of a uniform velocity vary with
a resolved angle, and there the state is held to the truncation error of the
scheme. With every angle collapsed J has no angular component and the sources
vanish.

The gradients are those of the partial densities only, n_species line solves per
direction. The argument of property 3 does not apply (item 4), but the
thermodynamic entropy obeys an inequality of its own. With the channel's terms alone the kinetic-energy parts cancel and
∂_t(ρe) = −∇·(Σ_k e_k J_k); the Gibbs relation T d(ρs) = d(ρe) − Σ_k g_k dρ_k
then gives ∂_t(ρs) + ∇·(Σ_k (e_k − g_k) J_k / T) = σ with
σ = Σ_k J_k·[e_k ∇(1/T) − ∇(g_k/T)]. For a thermally perfect mixture
∇(g_k/T) = h_k ∇(1/T) + R_k ∇ln p_k, and with e_k − h_k = −R_k T the bracket
is −R_k ∇ln(p_k/T) = −R_k ∇ln ρ_k, so σ = Σ_k R_k D_b |∇ρ_k|²/ρ_k ≥ 0
wherever every partial density is positive. The internal energy in the
energy flux is what makes the bracket collapse; the enthalpy would leave a
term in ∇ln p_k of no sign. The inequality is for the physical entropy only,
not for every generalized entropy as under `:bulk`, and it fails where a
partial density has gone negative. `bench/archive/bulkentropy.jl` measures the
semi-discrete channel term against σ and the fully discrete update
([CALIBRATION_APPENDIX.md](CALIBRATION_APPENDIX.md), "The bulk species
channel in three dimensions"). The form adds no stress and no conduction: on
a shocked He/CO2 interface in two dimensions `:bulk`'s added viscosity
visibly weakens the vortex cores, and this form reproduces the Fickian
roll-up without the Fickian pressure error
([CALIBRATION_APPENDIX.md](CALIBRATION_APPENDIX.md), "The partial-density
species channel").

The invariance argument needs a uniform temperature, and at a contact with
uniform p and u and a temperature jump no channel is required to hold p. In
the frame of the uniform velocity, with r_k = ∂_t ρ_k and q_T = ρ c_v ∂_t T,
∂_t p = T Σ_k R_k r_k + (Σ_k ρ_k R_k) q_T/(ρ c_v). Under the partial-density
flux Σ_k R_k J_k = −D_b ∂(p/T), which at uniform p is D_b p ∂T/T², and
q_T = −Σ_k c_v,k J_k ∂T; both terms are proportional to ∂T. `:bulk` adds
∂(D_b ρ c_v ∂T) to q_T, and the Fickian ∂_t p is nonzero at uniform T as
well. Every channel's continuous model thus carries a volume source S_p
wherever a species gradient crosses a temperature gradient, and so does κ\*
through q_T = ∂(κ\* ∂T). In the low-Mach limit the pressure stays uniform and
the source sets a velocity divergence (S_p − P')/(ρc²), P' the mean that keeps
the periodic volume fixed. The drift the model calls for is that velocity, a
pressure disturbance of order ρc times it radiated while the compressible
system sets it up, and a change of the mean pressure toward the completely
mixed state, which is nonzero under unequal heat capacities since p is then
not a linear function of (ρ_k, ρe). With D_b and κ\* grid-scale, all of it
vanishes with h at a fixed interface width. The convective terms call for no
drift. At uniform u every convective flux is u times a conserved component, so
the discrete ∂_t u is zero exactly, but ∂_t p = −u Σ_c (∂p/∂q_c) D q_c, which
differs from −u D p = 0 wherever p is nonlinear in the conserved variables
along the profile. This is the pressure-equilibrium failure of conservative
schemes at multicomponent contacts (Abgrall, J. Comput. Phys. 125, 1996). It
is absent at uniform T and at equal constant γ, where p is linear in
(ρ_k, ρe), and present under unequal heat capacities and under NASA-9 heat
capacities. At uniform u every split form of a product reduces to u D q, so no
split form removes it. `bench/archive/thermalcontact.jl` evaluates the continuous
rates beside the discrete ones and measures the drift
([CALIBRATION_APPENDIX.md](appendix/transport.md#the-contact-with-a-temperature-jump)).

The consistency fluxes are formed pointwise as the exact products (Σ_k J_k) u
and (Σ_k J_k)|u|²/2 + Σ_k e_k J_k of the discrete species fluxes, so the
identities between the mass, momentum and energy fluxes hold at the flux
level, and at uniform u each added term is u times a linear combination of
the species fluxes. The equations derived from them need a discrete product
rule that the compact derivative D does not satisfy. With F = Σ_k J_k, the
channel's kinetic-energy residual is its contribution to
u·∂_t(ρu) − (|u|²/2) ∂_t ρ plus the divergence of the kinetic-energy flux
F|u|²/2. The channel's kinetic-energy and heating residuals are

```
kinetic energy    −u D(uF) + (u²/2) D F + D(F u²/2)
heating           −D(Σ_k e_k J_k) + Σ_k e_k D J_k + Σ_k c_v,k J_k D T
```

and they vanish at uniform u and at uniform T respectively. The convective
kinetic-energy and pressure-work residuals are the same construction on ρu and on p. Total energy is
conservative, so each is an exchange between kinetic and internal energy.
Where D is skew-symmetric the heating (at constant c_v,k) and pressure-work
residuals integrate to zero, and the kinetic-energy residuals of the
channel and of convection integrate to

```
∫ F (u Du − D(u²)/2)    and    ∫ ρu (u Du − D(u²)/2)
```

The split form [D(uF) + u DF + F Du]/2 of the channel's momentum term
removes the first.
Measured on a shocked contact, the channel's exchange stays below a few
thousandths of the artificial viscosity's dissipation, of either sign, and the
convective one below a hundredth of it, always dissipative. The split form is
not conservative against the boundary and interface closure rows, where D is
not skew-symmetric, so it would trade discrete momentum conservation for that
exchange; the product form is kept. No split form reaches the heating
residual, since the species and energy equations have to stay in divergence
form.

D_b is built by `bulk_diffusivity!` from the same bracket as the Fickian
D\*_k, max(C_D Δ_d|D_d f|, C_Y Δ_g excursion(f)), taken over every species
and over two fields per species, the mass fraction Y_k and the mole fraction
X_k from the EOS contract's `mole_fraction`; the maximum is smoothed once and
multiplied by c. The two fields do different work. On a two-gas interface of
density ratio R the mole fraction is the volume fraction and sits on the
density jump, and a sensor on it carries a shock through the interface.
The mass fraction on the light side amplifies a volume-fraction excursion
by up to R, at equal γ

```
Y_l = (1 − V)/(1 + (R − 1)V)
```

so a sensor on it bounds Y, and the mole-fraction sensor is blind to that
excursion at the 1e-3 level. The maximum over both is Pyranda's
combination of mass- and volume-fraction detectors. The mole fraction's
denominator Σ_j Y_j R_j passes through zero at a light-gas undershoot of
−1/R inside the heavy gas. It is therefore floored, and the result clamped
to [−1, 2], so the excursion saturates instead of diverging.

The one D_b is written into every `D_art[k]`, so the checkpoint's coefficient
block and `max_rate`'s diffusive rate see it where they saw the Fickian
coefficients; `_fluxes_point!` skips the Fickian channel under either
shared-D_b channel rather than reading `D_art` as a Fickian coefficient. The
workspace carries `grad_Q`, a 3 × n_cons matrix of arrays under the two
shared-D_b channels with more than one species. Otherwise it carries an
empty matrix of the same type, so the types do not depend on the option. `:bulk` costs
n_cons gradient line solves per direction and `:partial_density` n_species
(the partial densities). Both skip the n_species solves of `grad_Y`
(`_species_gradients_skipped`) under `ConstantTransport(mu0 = 0)`: with a shared D_b
the molecular diffusivity is then the only coefficient of `grad_Y` in the
flux, and it is zero. `NSCBCInflowBC`, whose species waves and transverse
terms read `grad_Y`, computes it in its own `correct_rhs!`, above the early
return, and `NSCBCOutflowBC` computes the row along its face normal there. The sensor
senses every species on Y and X, except with two species, where Y_2 = 1 − Y_1
and X_2 = 1 − X_1 make the second species' contributions equal to the
first's to round-off and only the first is sensed. A patched or refined run
takes the channel as a single patch does: the conserved gradients go
through the same interface plans as `grad_Y`, and on a stacked device level
the component copy, the gradients and the sensor passes run once per stack
over the spanning patch's arrays, as every other full-extent pass does. At
equal molecular weights X_k ≡ Y_k and the flux of ρY_k at uniform ρ is the
Fickian flux, so the three channels agree to round-off on
`species_advection`, and the single-species cases are untouched by the
option.

`ArtificialProperties.C_sharpen` adds the conservative diffuse-interface flux
of Brill, Olson & Bokman (eq. 68) to the partial-density channel,
S_k = −ρ_k Γ g [ε∇V_k − Σ_{j≠k} V_k V_j n̂_kj], in `_sharpening_fluxes!`,
before the consistency terms. Those terms are linear in the species fluxes,
so the momentum and energy terms of the total flux −D_b∇ρ_k + S_k are the
channel's (ΣJ)u and (ΣJ)|u|²/2 + Σ e_k J_k with no derivation of their own,
and the invariance argument of property 2 carries over once the added
species fluxes are shown to leave p/T alone. The fraction sharpened is the
volume fraction V_k, the mole fraction of an ideal-gas mixture at one p and
T, formed from the mass fractions clipped at zero so that it lies in [0, 1]
with a positive denominator (the clamped `mole_fraction` of the sensor jumps
where a light-gas undershoot zeroes Σ_j Y_j R_j, and the compressive term
would carry that jump at the speed Γ), and ρ_k is the density species k has
alone there, ρ Σ_j Y_j R_j / R_k. Then
ρ_k R_k = p/T for every k and Σ_k R_k S_k = −(p/T) Γ g [ε ∇Σ_k V_k −
Σ_k Σ_{j≠k} V_k V_j n̂_kj] = 0, since the fractions sum to one and the pair
normals are antisymmetric, so ∂_t(p/T) gains nothing and property 2 holds
with the flux on. The sum is zero pointwise in the discrete form as well:
the last species takes V_N = 1 − Σ_{k<N} V_k and ∇V_N = −Σ_{k<N} ∇V_k, and
the regularized normal n̂_kj = m_kj/√(|m_kj|² + δ²), m_kj = V_j∇V_k − V_k∇V_j
(the direction of ∇(V_k/(V_k + V_j))) and δ = (10⁻³|V_k V_j| + ϵ²)/ε, is odd
in the pair. The normal takes the gradients after the artificial
properties' smoother, as the paper's eq. 69 filters them: in a ringing tail
the raw gradient changes sign from cell to cell, and a normal that follows it
turns the compressive term into an alternating one that feeds the ringing. A flux on the mass fraction with prefactor ρ would carry a net
Σ_k R_k J_k at unequal R_k and move the pressure as the Fickian flux does;
on the volume fraction the logistic equilibrium V = 1/(1 + e^(−x/ε)) also
makes Y a logistic of the same ε, so the heavy-gas tail in Y goes with the
width in V. Γ = `C_sharpen`·c scales as D_b does, and the two fluxes settle
to a logistic of thickness ε + D_b/Γ, ε = `sharpen_width` times the largest
local spacing. The gate g localizes the flux. It reads θ, which is ε_g/ℓ on
a two-gas logistic of thickness ℓ, and rises linearly between two values of
θ, so a composition gradient spread over more than three ε_g is not
sharpened:

```
θ = ε_g Σ_pairs|m_kj| / Σ_pairs|V_k V_j|,   ε_g = ε + D_b/Γ
g = 0 at θ = 1/3, rising linearly to g = 1 at θ = 1/2
```

On a
smooth profile D_b is small and ε_g is ε; at a shocked interface a gate
measured against ε alone closes on the profile the two fluxes settle to. The flux is anti-diffusive by
design and the entropy inequality of the channel does not extend to it. Its
rate enters `max_rate` at every point, since the gate is not known there:

```
C_sharpen·c (Σ_d 1/Δ_d + 2ε Σ_d 1/Δ_d²)
```

The raw and the smoothed
gradients of N − 1 fractions, and then the flux, are held in the four
columns of `grad_Q` past the partial densities, which caps it at three
species. Measurements are in
[CALIBRATION_APPENDIX.md](appendix/transport.md#the-interface-sharpening-flux).

## Curvilinear metrics and freestream preservation

`metric.jl` supports Cartesian, cylindrical (r, θ, z), and spherical (r, θ, φ)
coordinates, uniformly spaced in the computational directions. Geometry enters
through orthogonal scale factors `h_d(x)` in three places:

1. **Divergence**: `∇·F = (1/J) Σ_d ∂(A_d F_d)/∂x_d`, applied per flux
   component with the compact derivative (step 8 above).
2. **Gradients**: `(∇f)_d = (1/h_d) ∂f/∂x_d`, plus the curvature corrections to
   the physical velocity-gradient components.
3. **Momentum sources**: the algebraic terms of ∇·Π from the rotating basis.

The geometric arrays (J⁻¹, A_d, 1/h_d, 1/r, cotθ/r) are evaluated analytically
over the full padded arrays, so they need no halo exchange; scale factors are
clamped away from zero to keep stale physical-edge halo values finite.

**Stretched meshes** are a `Stretch(x, dxdξ)` mapping per dimension from a
uniform computational coordinate ξ ∈ [0, 1]. The mapping Jacobian
multiplies that dimension's scale factor, so stretching composes with
cylindrical/spherical geometry with no new operator or parallel machinery; the
curvature corrections were refactored to be *additive* on top of a generic 1/h
scaling. `sine_cluster` provides a closed-form interior-clustering map. Stretched
dimensions must be non-periodic.

**Freestream preservation.** A uniform state at rest must give a right-hand
side at round-off, so that the geometry alone drives no flow. At rest the only
nonzero fluxes are the pressures in the momentum fluxes, and each momentum
component takes its pressure in one of two forms (`_pressure_gradient` in
`metric.jl` chooses):

- *As a gradient*, `inv_h_d·D_ξd(p)`, with the metric sources carrying Π
  without the pressure: the radial momentum wherever r is resolved under
  `SphericalMetric`, and under `CylindricalMetric` with θ collapsed or with
  the radial grid stretched, and the spherical θ-momentum with θ resolved.
  Every interior, closure and fold row annihilates a constant to round-off,
  and Π without the pressure vanishes with the velocity, so each term is zero
  on its own.
- *Through the area-weighted divergence*, `inv_J·D_ξd(A_d·p)`, less the
  pressure part of the source. In all but one case A_d does not vary along d:
  on a Cartesian grid, stretched or not, A_d is the product of the other
  directions' mapping Jacobians, and the same holds for the cylindrical θ-
  and z-momenta and the spherical φ-momentum, which carry no pressure source.
  The derivative is again that of a constant along the line. The exception is
  the cylindrical radial momentum with θ resolved on an unstretched radial
  grid, where A₁ = r and the source p/r balances `inv_J·D_ξ1(r)·p` to
  round-off, since every row differentiates a linear function exactly, the
  axis fold included (r is odd there, so its mirror continues the line). On a
  stretched radial grid the compact derivative of the mapping r(ξ) differs
  from the r′(ξ) in `inv_J` by the scheme's truncation error, and the
  balance would leave a residual of that order in the radial momentum; that
  configuration takes the gradient form instead
  (`_radial_pressure_gradient`).

A collapsed dimension takes no derivative. For fields constant along it, the
divergence along it reduces to its area term (1/J)(∂A_d/∂ξ_d)·F_d. The
term is nonzero for a collapsed r, where it is s/r times the flux with s = 1
cylindrical and 2 spherical, and for a collapsed spherical θ (cotθ/r times
the flux), and zero
for a collapsed cylindrical θ or spherical φ, whose area factors do not vary
along them. The solver omits that term for every flux. Its pressure part and
the pressure part of the source cancel analytically, so a source on a
collapsed dimension carries Π without the pressure and the two are omitted
together; on the spherical metric no source carries the pressure. A uniform
state at rest then gives a right-hand side at round-off in every metric,
whichever dimensions are collapsed.

A collapsed r or a collapsed spherical θ does not carry the rest of that
term: the mass and energy fluxes along d, and the dynamic and viscous parts
of the momentum fluxes through d, Π_dd − p on the d-momentum and Π_da on the
others. Such a run is consistent only while those fluxes vanish, which
requires an inviscid flow with no velocity along d. The sources keep the
dynamic and viscous parts of Π_θθ, Π_φφ and Π_φθ, and they drive a velocity
along d from a velocity across it: ρ(u_θ² + u_φ²)/r on the radial momentum
with r collapsed, (cotθ/r)ρu_φ² on the θ-momentum with θ collapsed, and the
viscous stresses in either. The artificial viscosities count as viscous
stresses here, so a radial shock on a θ-collapsed line off the equator would
drive u_θ through (cotθ/r)·τ_φφ. A collapsed r is exact for a state at rest
and, inviscid, to first order in a perturbation of that state with no radial
velocity, and setup warns for it (`_warn_collapsed_radius` in `construction.jl`). A
spherical θ collapsed off the equator would be consistent only for an inviscid
radial flow, which the same grid carries at θ = π/2, and setup rejects it
(`_check_singular_nodes`). The cylindrical r-z and r-θ planes, the spherical
r-θ plane and the spherical radial line at θ = π/2, where cotθ is zero to
round-off, omit nothing.

The sources weight the remaining parts of Π_φφ and Π_φθ by the analytic cotθ/r,
the array `metric_correct_gradients!` reads for the curvature terms of ∇u:
they are pointwise products and balance no discrete divergence. The freestream
testsets of `test/serial/rhs_boundaries.jl` (every metric and fold, the stretched
annulus, and r collapsed on both curvilinear metrics), `test/seam_tests.jl`
(a θ-resolved shell closed by walls, θ collapsed on the equator, and the
rejection off it),
`test/float32_validation.jl`, `test/device_tests.jl` and `test/mpi_tests.jl`
(a fold's antipodal partner on another rank, and the four collapsed and
stretched configurations decomposed) check a uniform state to round-off.

## Coordinate-singularity folds

Cylindrical and spherical grids have coordinate singularities (r = 0, the
spherical poles) where scale factors vanish. CompactLES retains these points
and **regularizes** them on a half-offset grid (`r_i = (i − ½)h`, so no
node sits on the singularity and no scale factor is zero) plus parity/antipodal
folds implemented in `folds.jl`.

**The axisymmetric axis** (`AxisBC`, cylindrical, θ collapsed) is the simplest
case: halos below the axis are mirror-filled with a per-field sign (scalars and
u_z even, u_r and u_θ odd; radial fluxes pick up the A₁ = r area weight, which
is odd and flips parity), interior stencils run to the first node, and the
implicit LHS coupling to the ghost unknown folds analytically onto the matrix
diagonal, per solution parity, since derivatives flip field parity and filters
preserve it. `operators.jl` implements the diagonal fold (`b[1] += σg·α`); the
scheme is planned in both parities and the RHS reads the mirror-filled halo.

**The symmetry plane** (`SymmetryPlaneBC`) is the same self-paired fold on
a dimension whose scale factors do not depend on the folded coordinate,
with `sigvel` −1 on the normal component and +1 elsewhere; `flux_parities`
then gives the slip wall's flux contract without a `correct_flux!` method,
`enforce!` does nothing, and `sensor_mirror` stays false so the sensor
operators take the fold branch. The spacing rule is
`h = L/(N − 1 + ½·n_folded)`, so a plane at the high end alone is
admitted. A folded dimension, of any fold, cannot be stretched, and a
same-level patched run (`patch_grid`) rejects every fold. A refined run
(unstretched, Cartesian or θ-collapsed r-z) takes the plane and the r-z axis
at every level reaching them, each refined patch holding a self-paired fold
of its own (an inactive one, `_idle_fold`, along a dimension the root folds
and the patch does not reach). The paired folds are rejected under
refinement with the metrics that carry them, spherical and resolved-θ
cylindrical. Only a paired fold allocates `pairbuf`/`pairout`.

**The resolved cases**, resolved-θ cylindrical axis, spherical origin and
spherical poles, all reduce to one structure: a fold whose partner is
the *antipodal* line, not the line itself:

    cylindrical axis:  (−r, θ)      ≡ (r, θ+π)
    spherical origin:  (−r, θ, φ)   ≡ (r, π−θ, φ+π)
    spherical poles:   (−θ, φ)      ≡ (θ, φ+π)

The even/odd decomposition `e = ½(f + σ f∘M)`, `o = ½(f − σ f∘M)`, with M the
pairing map and σ the component's antipodal basis sign, turns each into two
problems the parity-fold machinery solves exactly: e is even across the
singular point, o is odd. The folded compact plans apply unchanged and
reconstruction is the inverse butterfly. The antipodal signs of the velocity
components (`sigvel`, set in `construction.jl`):

```
cylindrical axis    (u_r, u_θ, u_z)    (−1, −1, +1)
spherical origin    (u_r, u_θ, u_φ)    (−1, +1, −1)
spherical poles     (u_r, u_θ, u_φ)    (+1, −1, −1)
```

Radial/polar flux parities fold in the area weights.

**Parallel layout.** When the shifted or reversed dimension is split across
ranks, the pairing is realized by whole-block `MPI.Sendrecv!` exchanges between
partner ranks (the e-keeper/o-keeper butterfly). Setup validates the required
layout restrictions: the shifted dimension must be on one rank or split into an
even number of uniform blocks (partner at +P/2, with P again the rank count
along that dimension), and the reversed dimension likewise (reflected
partner). On-rank pairing runs both parity plans and selects per half; off-rank
pairing costs two full-block exchanges per application.

The defects found in the antipodal sign tables and the off-rank e/o
bookkeeping, an odd-combination mirror sign and a reversed-dimension slot
flip, appeared only with the paired or reversed dimension split across ranks,
and the serial suite always pairs on-rank. The MPI suite's off-rank fold
phase splits θ under the resolved-θ axis and under the full-ball
origin-plus-poles grid and checks the derivatives, the volume-weighted filter
and the `:delta4` detector through the butterfly, so a change to `folds.jl`
is checked there as well as serially.

## Multicomponent thermodynamics

`physics.jl` defines the EOS contract the solver talks to:

- `nspecies(eos)` → number of species Ns
- a `(ρ, e, Y) → (p, T_ion, c, cₚ_mix)` state evaluation (via `primitives!`)
- `species_enthalpy(eos, k, T_ion)` → partial specific enthalpy h_k(T_ion)
- `mole_fraction(eos, k, Y, I, n_species)` → mole fraction X_k at a padded
  index, for the shared-D_b species channels' sensor
- `state_admissibility(eos, ρ, e, Yat, n_species)` → whether a point lies in the
  model's thermodynamic domain, as flags (see below)
- `has_energy_gauge(eos)`, `energy_gauge(eos, k)` → optionally, the zero of
  species k's energy, which the κ\* sensor removes: a constant added to one
  species' enthalpy acts on nothing in a non-reacting flow, and in the sensed
  energy it would appear as a jump at every composition gradient

Three implementations exercise the contract: `IdealMixture` (per-species γ_k
and R_k), `Nasa9Mixture` (piecewise temperature-dependent cp), and
`StiffenedGas`. `read_nasa9` reads species from the bundled NASA CEA table and
derives R from each record's molar mass. Its default `reference=:sensible`
shifts every interval by one enthalpy constant so h(298.15 K) = 0; use
`:formation` to retain the absolute heat-of-formation gauge.

`Solver` carries concrete EOS and transport type parameters, and `primitives!`
dispatches to a recovery loop specialized on the EOS. Setup-only abstract fields
therefore need not introduce per-point dynamic dispatch. The existing hooks
support the three models above; general non-ideal mixtures also need richer
enthalpy, derivative, and flux contracts, as designed below. NASA-9 remains an
ideal-gas mixture model despite its temperature-dependent heat capacities.

Species diffusion uses molecular coefficients from `transport_at`, including
`D_k = μ₀/(ρ Sc)` for `ConstantTransport`, plus the per-species Cook artificial
D\*_k, with a **correction velocity** in the flux assembly:

    J_k = −ρ D_k ∇Y_k + ρ Y_k Σ_j D_j ∇Y_j

which enforces Σ_k J_k = 0 exactly. Enthalpy diffusion Σ h_k J_k enters the
energy flux. Under the default `ArtificialProperties.species_flux = :partial_density`
and under `:bulk` the artificial part of this flux is replaced (the species
channel, above); the molecular part stays Fickian.

The NASA-9 caloric model uses numerical inversion of T(e): `Nasa9Mixture` inverts
Σ_k Y_k e_k(T) = e per point. `mixture_temperature_status` is a safeguarded
Newton: it maintains a bracket from the sign of the residual, which is valid
because the derivative of the residual is the mixture cv, and replaces a Newton
step that leaves the bracket with the geometric mean of the bracket rather than
its midpoint, since the search range spans twelve decades. Success is the
residual criterion |f| ≤ rtol·T·cv, which is the same statement as a Newton step
of at most rtol·T and needs no separate energy scale; in a formation-enthalpy
gauge no such scale exists, because e is dominated by a constant that says
nothing about the accuracy of T. The routine returns the temperature and a
status rather than raising, because it runs inside a per-point loop.

Outside the union of a species' fitted intervals nothing in the data constrains
the polynomial, and `Nasa9Mixture(extrapolate = ...)` names which extension is
taken. `:linear` (default) freezes cp at the interval endpoint and continues h
linearly, which stays monotone and therefore invertible at any temperature;
`:polynomial` evaluates the nearest interval's fit, which is conventional and
can turn cp negative or the energy non-monotone outside the range. Run past
the end of its fitted range, the bundled CO₂ fit inverts an energy built at
30000 K to about twice that temperature under `:polynomial` and to the
temperature itself under `:linear`:

```
CO₂, fit range ending at 20000 K    temperature returned
:polynomial                         about 62000 K
:linear                             30000 K
```

The default is
`:linear` because a non-monotone extension can give an energy a second root
inside the fitted range, which the inversion returns with no failure status
(`reference/CALIBRATION_APPENDIX.md`, `bench/archive/nasa9_inversion.jl`).

That setting also decides whether leaving the range ends a run. `:polynomial`
and `:linear` are statements that the extension is acceptable for the
calculation at hand, so a point outside the data is reported as extrapolated
and carried. `:missing` is the statement that the fit is undefined there: it
evaluates as `:linear` does, so the step completes and the state can be read
back, but the point is reported inadmissible as well as extrapolated and a run
under `validity = :strict` fails on it. The strictness therefore sits with the
model, which knows what its data covers, rather than with the state validation,
which does not. A temperature outside a fit's declared interval is frequently a
units error rather than a physical excursion, since NASA-9 intervals are in
kelvin; a nondimensional state put to a dimensional fit is outside it at every
point.

## Material and physics interfaces

This section specifies the intended interface design; the new signatures and
module boundaries below are not implemented or public API. The current EOS,
transport and source hooks remain supported during migration. Open deliverables
and acceptance gates belong to [ROADMAP.md](ROADMAP.md), principally A7/A8 and
H1–H6; transport evidence and material coverage belong to
[TRANSPORT.md](TRANSPORT.md).

### Ownership and package boundaries

Separate local material calculations from field adapters and evolution. Start
with an internal `MaterialModels` submodule containing solver-independent
evaluators, readers, and data definitions. Retain simple analytic models and
their direct solver methods; moving their public types is not a prerequisite.
Keep the following ownership boundaries explicit; field adapters depend on
material contracts, while material evaluators remain independent of the solver:

| Layer | Owns |
|---|---|
| Material models | Local EOS/population/property evaluation, data, validity, provenance |
| CompactLES adapters | Field conversion, device preparation, wall/regularization mappings |
| Equation and closure components | Flux/source algebra, energy partitions, local derivatives |
| Numerical execution | Storage, spatial operators, communication, stages, solves, rollback |

Keep H1/H2 implicit operators and integration in the numerical infrastructure.
Develop H3/H4/H4a/H6/H9 and H8 as internal equation/closure components first. H7's
local ray and absorption calculations may later be reusable independently; ray
migration and mesh deposition still require a solver-owned schedule.

Extract a material package only after a second consumer, substantial optional
dependencies/data, or an independent release cycle justifies it. The extracted
package must not depend on CompactLES, MPI, or patch types. A CompactLES package
extension can supply wrappers implementing `EOS` and transport/closure adapters
for its types. Extensions provide optional integration; their loading is not a
physics-selection policy. Preserve convenient constructors and supported imports
during migration, and version restart identities when type ownership changes.
Do not introduce a separate interfaces package without multiple consumers.

### Analytic execution contract

`IdealMixture` with constant or analytic scalar properties retains direct
conserved recovery, algebraic sound speed/enthalpy, and the existing compact
scalar transport result. `StiffenedGas` retains its direct recovery too. NASA-9
may share readers and coefficient preparation with material models while keeping
its specialized inversion loop. No analytic model is routed through a generic
nonlinear solver solely to conform to the richer interface.

Setup selects concrete model, closure, and execution types once. A default
explicit ideal 1T run allocates no phase/population, electron/radiation,
table-cache, or implicit workspace fields and performs no corresponding queries,
gradients, launches, or collectives. It need not construct a general material-state
record at each cell. An explicitly selected implicit method or additional physics
may allocate its own required fields even with an analytic EOS.
Existing validity checks remain in force; removing them is not a fast path.
Avoid runtime property dictionaries, abstract per-cell objects, and per-cell
tests for enabled physics in the analytic kernel. A locally varying physical
regime is handled inside a selected rich material model, never by silently
switching an analytic input deck into a different physical model.

Keep the analytic arithmetic independently readable: a short recovery body and
scalar property calls, with shared array traversal and numerical operators where
useful. The general path may share algebra through small methods, but must not
require the analytic implementation to manufacture empty populations or emulate
an equilibrium solver. Specialization is a means to preserve these guarantees,
not evidence that they have been met; A7/A8 require measured regressions.

### Local material evaluation

The proposed entry points describe operations; exact type names remain internal
until exercised by the existing models and a tabulated model:

```text
material_definition(model) -> definition
evaluate_material(model, input, request) -> (state, status)
evaluate_transport(transport, state, request) -> (coefficients, status)
evaluate_opacity(opacity, state, groups, request) -> (coefficients, status)
```

`definition` is setup metadata: ordered conserved composition basis, mass/number
fraction convention and normalization, isotope and chemical identities, masses
and charge conventions, units, energy references,
equilibrium assumptions, material/phase identity, and data/model fingerprints.
Dimensional data providers declare their native units; setup/adapters establish
one consistent calculation unit system without implicit per-cell conversion.
Providers use public metadata accessors rather than reaching into fields such
as `eos.Rk`. Validate compatible definitions at setup; matching names or mean
molecular weights alone do not establish compatibility.

Inputs have concrete, unambiguous forms. A 1T recovery input contains mass
density, specific material internal energy, and composition. A forward query
contains density, `T_ion`, and composition. A multi-temperature input contains
the declared independent material energies or temperatures, including `T_ele`
where supported; it must not mix redundant constraints without a documented
consistency check. The adapter removes kinetic energy and any separately evolved
field energies according to the equation set before querying the material model.
Radiation energy/groups belong to the equation set and are not automatically
part of material internal energy.

Use a small set of concrete requests determined by the selected execution path,
such as recovery or implicit linearization, rather than arbitrary symbol lists.
Each model/request pair has one inferable result type across its admitted domain,
including failure. A recovery result supplies the required pressure, temperature,
sound speed and caloric quantities. Rich results additionally provide declared
phase fractions, molecular/atomic/charge populations, electron density, and
model-specific shared intermediates. Transport and opacity consume this same
thermodynamic/population state rather than independently reconstructing it.
An equilibrium table that lacks populations needs a separately validated,
compatible population closure before it can support a model requiring them.

Derivative requests state independent variables and what is held fixed,
including frozen versus equilibrated composition/populations. Sound speed must
match the equation system's relaxation assumption. Implicit residual derivatives,
caloric inversion, and pressure must use the same interpolation/equilibrium
model; phase boundaries need an explicit branch and derivative policy. A 1T
table does not imply a valid 2T partition. Species enthalpy on a non-ideal path
is a partial-enthalpy query on the full state, not necessarily a function of
temperature alone.

Local evaluation has no file I/O, MPI, kernel launch, or mutation of conserved
state. Hot evaluators return typed status flags for convergence, domain,
extrapolation, unsupported closure, or invalid input; setup rejects structural
incompatibilities. Failed lanes use documented finite placeholders only to keep
subsequent scheduled arithmetic safe. The driver aggregates failure before
acceptance and applies the declared domain/retry policy collectively; a
placeholder is never a successful physical query. There is no universal `e > 0`
condition, and a rich model must not silently inherit a permissive extrapolation
policy from the NASA-9 defaults.

### Composition and cold material identity

The material definition distinguishes transported composition from populations
recovered under an equilibrium assumption. For an equilibrium DT model the
conserved basis can track isotope inventories while molecular and charge-state
populations change during recovery. A finite-rate model instead declares the
additional independently evolved variables and reaction sources; those variables
cannot be reconstructed as if they were equilibrium caches. Existing gas-mixture
species retain their current meaning.

The same interface must represent C, CH, CD, and other explicitly defined HED
materials. A CH or CD label identifies neither a unique phase nor a licensed,
validated EOS: record elemental/isotopic proportions, material form, reference
state, and coverage. A compound material table is not interchangeable with an
ideal mixture of isolated C and H/D species. Multi-material mixtures require an
explicit mixing rule and mechanical/thermal equilibrium assumptions; immiscible
interfaces and separate material temperatures are additional equation models.
No universal mixture rule or carbon charge model is implied by DT support.

Latent, dissociation, and ionization energy must enter the declared material
energy once. Equilibrium recovery changes temperature/populations at fixed
supplied energy; finite-rate sources and extra energy equations must not count
the same binding energy again. Physical phase plateaus are allowed. Numerical
freezing, arbitrary temperature switches, and filling data gaps by an undeclared
hot-limit extrapolation are not material closures. Qualify DT first, then each
additional material and mixture against its own evidence in TRANSPORT.md.

### Transport, fluxes, and coupled evolution

Retain `transport_coefficients(model, eos, temperature, rho, cp, Y)` and its
`(mu, kappa, D)` result for the current scalar path. Rich transport returns
concrete coefficient objects for its closure, including resistance and
thermal-force coefficients where needed. A separate proposed local operation is

```text
diffusive_fluxes(closure, state, coefficients, forces) -> (fluxes, status)
```

`forces` contains only gradients and field information requested by that closure,
in the coordinate-aligned physical basis. Returned fluxes are physical fluxes
entering `dQ/dt = -div(F) + S`: mass flux per area/time and energy flux per
area/time in the calculation's units. Thus scalar conduction returns
`q = -kappa * grad(T_ion)` and diffusive enthalpy contributes `sum(h_k * J_k)`;
metric factors and divergence remain numerical operations. The closure defines
the mass frame, mass/current constraints, enthalpy transport, heat channels,
and any cross terms. The scalar
Fickian kernel remains specialized; plasma transport cannot be implemented merely
by placing different numbers in `D`. Explicit rate estimation needs a justified
bound for the selected coupled operator; implicit use needs a residual and a
consistent linearization or Jacobian action, not just scalar diffusivities.

Equation components declare conserved layout/parities, primitive requirements,
inviscid flux and wave-speed methods, diffusive closure, local exchanges, and
boundary/regularization support. The declaration also gives each field's role
(evolved or derived, exchanged in halos, carried by the checkpoint record,
written by output), so that a new component's fields reach those paths from
the declaration and not through edits to the conserved layout; Parthenon's
field metadata, on which Riot's physics packages register their state, is the
precedent. Setup checks the combination before allocating
plans. Current `EquationSet` layout/parity hooks alone do not provide this
contract. NSCBC projections, wall energies, artificial conductivity scales,
filtering and admissibility must be qualified for each new equation/EOS pair;
unsupported combinations are rejected rather than borrowing ideal-gas formulas.

Local energy exchange is evaluated through a proposed
`exchange_rates(component, state, t) -> (rates, status)` operation, with rates
per volume/time and a declared donor/receiver convention. It is evaluated once
and mapped consistently into the equations. For example, ion-to-electron
transfer gives opposite ion/electron contributions when both are evolved,
but no source in a total material-energy
equation that already contains both. Matter–radiation exchange closes over both
subsystems. The equation set defines the partition and prevents double counting.
Components expose contributions to a joint implicit residual/linearization;
separate component ownership does not impose operator splitting. H2 owns the
explicit/implicit partition, stage times, convergence tolerances and failure
recovery, including stiff-limit and splitting-error qualification.

### Fusion, caches, and device execution

Point evaluators must be callable inside solver-owned fused kernels. Optional
bulk evaluators write caller-owned buffers and may use explicit scratch for
large tables or constrained systems; they do not own MPI or stage advancement.
The execution plan can share interval searches, interpolation weights, powers,
populations, and derivatives within an evaluation, or cache selected results
across flux/opacity/residual consumers. It need not materialize every property,
and it may recompute cheap analytic quantities. Fusion versus caching is measured
against memory traffic, register pressure, repeated evaluation, and launch cost.

Persistent material caches belong to a patch; shared RHS scratch remains valid
only within its documented phase. Cache validity includes state generation,
patch, stage/nonlinear iterate, model identity and requested properties.
Initialization, filtering, regridding, restart, rollback, and every changed
nonlinear trial invalidate affected results. Warm-start guesses are advisory;
their effect on convergence, determinism, and restart must be declared. They do
not redefine the physical state. A2 owns these lifetimes and A5 owns persistent
configuration and continuation semantics.

Prepare device coefficient/table representations at setup. Small analytic
coefficients may be immutable tuples; large tables use adapted device arrays
and device-compatible views, not giant type parameters. Rich models may use
allocated scratch only in a caller-owned, measured bulk path. Unsupported
backend/precision/model combinations fail at setup; no per-cell host fallback
or silent precision promotion is permitted. A NASA-9 mechanism's interval
table is tens of records, so its mirror is a tuple built at launch; a table
large enough to press the kernel-parameter limit would take the
adapted-array form.

The solver owns halo exchanges, compact solves, gradient scheduling, source and
boundary phases, and collective failure decisions. Physics components cannot
insert a cross-patch collective into the current sequential per-patch RHS.
Their requirements must be assembled into a consistent schedule, including AMR
stage times and nonlinear iterates, before execution.

## State validity and its policy

Three properties are asked of every interior point of a conserved state: that
its components are finite, that its partial densities are positive, and that the
EOS accepts the point as one of its own. `state_report` performs that sweep and
reduces it, so every rank holds the same `StateReport` and any verdict taken
from it is collective. `StepControl.validity` is what happens to a state the
report rejects:

| mode | effect |
|---|---|
| `:strict` (default) | raise `SolverFailure(:invalid_state)` |
| `:permissive` | accept the state and report what it contains |
| `:repair` | apply the positivity failsafe, report the substitutions, then reject what remains |

A composition counts as outside [0, 1] only beyond `StepControl.species_band`
on either side, and the failsafe clips on the same band. A
captured species interface is a few cells wide at any resolution and lies about
1% outside the unit interval under the artificial mass-fraction bound and
several times further without it, so the band separates a bounded interface
from an unbounded one
([the species validity band](appendix/transport.md#the-species-validity-band)). It
is a separate threshold from the bound's own dead band `Y_tolerance`
([below](#boundedness-of-the-composition)).

`setup` validates the initial state. `run!` validates the state entering the
call, the state it returns, and, on the cadence `StepControl.validity_interval`
sets, the state entering a step. The returned state is checked at each of the
three ways a run ends: reaching `tfinal`, reaching `nmax`, and a callback effect
returning `true`. All of these produce a `SolverFailure(:invalid_state)` that is
handed to the same rollback `check_step` uses, so `retries` recovers from an
invalid state by restoring the savepoint and lowering the CFL. The endpoint
check is inside the step loop for that reason: a check placed after the loop
would raise past the recovery rather than into it. `StateGuard` remains
available as a callback for a caller that wants the sweep on its own schedule,
and raises from inside the callback rather than through the rollback. The
states each sweep reads are tabulated [below](#where-the-sweeps-read-the-state).

### What a repair promises

The positivity failsafe and the validation are separate mechanisms, and the
failsafe is not a substitute for the check:

- `:representable` repair does not guarantee strict admissibility. It restores a
  state the solver can represent: a composition inside the species band, a mixture
  density at or above `rho_floor`, and a total energy at or above `ρ·e_floor`.
  Where it acts on the energy the internal energy lands exactly on `e_floor`
  with the momentum untouched. It does not act on a point whose total energy
  already clears that bound, so such a point can return with an internal energy
  still below the floor. Raising a density toward the floor at fixed momentum
  and total energy increases `E − |m|²/(2ρ)` monotonically, so the repair never
  deepens the deficit it leaves; a point whose density was nonpositive carried
  no recoverable internal energy, and what it receives is a substitution.
- Strict validation rejects whatever the repair leaves. `:repair` runs the
  failsafe and puts the result back through the same verdict, so a residual
  violation is a rejection rather than a silent pass.
- `:internal_energy` carries the stronger postcondition: every point it touches
  returns at or above `e_floor`, reached by damping the velocity at fixed total
  energy, or by raising the total energy where there is no kinetic energy left
  to convert. Each branch conserves one of momentum and energy exactly and
  tallies its change to the other, so the cost of the guarantee is reported.

The validation applies no universal internal-energy positivity test. Internal
energy is defined only up to the gauge its enthalpy reference fixes, so e < 0 is
a failure for a calorically perfect gas, where e = cv T, and the ordinary case
for a NASA-9 mixture in the formation gauge. The question therefore goes to the
EOS through `state_admissibility`, which is the same reason `primitives!` can
floor T_ion where e ≤ 0 without any model-independent statement about it. The
failsafe follows the same rule. `positivity_floors` returns an energy floor of
−Inf for a NASA-9 mixture (`_energy_floor_applies`), so the repair acts on its
density and composition and never raises the energy of gas that has cooled past
the zero of the gauge. The density floor there needs only a positive minimum
density.

The distinction between rejecting and reporting rests on measurement rather than
taste. Converging-shock runs carry cells of negative internal energy for their
whole duration while reaching the correct plateau, and repairing those cells
terminates the run. `reference/CALIBRATION_APPENDIX.md` records the budget; `:permissive`
is the mode that makes such a run observable without changing it.

### Boundedness of the composition

Three mechanisms act on a mass fraction outside [0, 1]. Only the failsafe,
which is off by default, writes the composition, and it does so by clipping
after the step a point that lies outside the species band:

| mechanism | kind | when | threshold | writes the state |
|---|---|---|---|---|
| `ArtificialProperties.C_Y` term | regularization | every right-hand side | excursion beyond `Y_tolerance` = 1e-4 | no; adds a diffusivity |
| `StepControl.species_band` | validity check | the sweeps [below](#where-the-sweeps-read-the-state) | Y_k < −0.05 or Y_k > 1.05 | no; `:strict` rejects, `:permissive` reports |
| positivity failsafe | repair | after a step (`floor_ratio > 0`), before a verdict (`:repair`) | the species band; ρ < `rho_floor`; E < ρ·`e_floor` | yes |

The bound adds C_Y Δ_g max(0, −f − `Y_tolerance`, f − 1 − `Y_tolerance`) to
the species sensor before it is smoothed, with f each mass fraction and,
under the shared-D_b channels, each mole fraction ([the species
channel](#the-species-channel)). The flux it drives is a divergence, so it
moves composition without creating species mass. It is a restoring
diffusivity proportional to the excursion, not a projection, and a shocked
interface still ends about 1% outside the unit interval at every resolution
([CALIBRATION_APPENDIX.md](appendix/transport.md#the-species-validity-band)).
The dead band exists because the Runge–Kutta stages overshoot a smooth profile
that touches a bound by O(h²) where the completed step does not; a bound acting
on that transient costs 1.5 orders of accuracy on such a profile.

The validity check reads both sides: a point counts when
min_k ρ_k < −`species_band`·ρ or max_k ρ_k − ρ > `species_band`·ρ. With two
species the sides coincide, Y_1 > 1 + `species_band` being the point where
Y_2 < −`species_band`. From three species on, an excess of one can be shared
among partners that each stay inside the band, and only the upper side
counts it. A sum of the negative parts would also catch that point, but it
grows with the number of trace species each carrying a round-off undershoot,
where the extremes do not.

The failsafe renormalizes on the same test (`_outside_species_band`, shared
with the sweep, so the two cannot disagree at the edge). At a point outside
the band every negative partial density is clipped to zero and the positive
ones are rescaled onto the mixture density the point carried
(`apply_positivity_floor!`), which returns that point to 0 ≤ Y_k ≤ 1. That
conserves the mixture mass and not the species masses, whose change
`FloorTally.species` records, and at fixed E and momentum the new composition
moves T and p, so a clipped point is also a pressure perturbation. A point
inside the band is left as it is, since the validation accepts it: neither its
mixture density nor its other species change, and it is not counted as a
repaired cell. The band is `species_band` itself rather than a fraction of it.
A smaller clip threshold would act on accepted states, which is what the band
exists to prevent, and a larger one would leave `:repair` rejecting points the
repair had declined to fix. The interface undershoots of about 1% therefore
pass through the failsafe untouched; `species_band = 0` restores a clip of
every negative partial density. The density and energy repairs are described
[above](#what-a-repair-promises).

### Tolerances of the thermodynamic evaluation

| where | tolerance | consequence |
|---|---|---|
| `primitives!` at ρ ≤ 0 | placeholders ρ = 1, u = 0, p = T = c = 1, all mass on species 1 | the right-hand side stays finite; `Q` is not changed |
| ideal-gas primitives at e ≤ 0 | T = `positive_floor` (1e-300 in Float64, `floatmin` in narrower types) | p and c near zero; the κ\* scale divides by max(T, eps) |
| `mole_fraction` | Σ_j Y_j R_j floored at `positive_floor`, X_k clamped to [−1, 2] | the mole-fraction excursion saturates at a light-gas undershoot of −1/R, R the density ratio |
| NASA-9 inversion | relative step max(1e-10, eps^(2/3)), 40 iterations, bracket [1e-3, 1e9] K, the range margin at the same relative tolerance | not converged or unbracketed: unrecoverable; outside the fitted range: extrapolated, and inadmissible under `extrapolate = :missing` |
| `state_admissibility` | `IdealMixture`: c_v,m > 0, R_m > 0 and e > 0; `StiffenedGas`: e − p∞/ρ > 0; NASA-9: the inversion status and R_m > 0 | the sweep's inadmissible and unrecoverable counts |

The mixture c_v and gas constant are formed from the mass fractions as they are,
negative ones included, so a point inside the band stays admissible while both
are positive. For a light gas in a heavy one the gas constant is the binding
one: R_m is negative below Y = −1/(r − 1), r the ratio of gas constants, which
lies inside the default band for helium in SF6. The pressure and the squared
sound speed carry its sign. `setup` warns when the band is the wider of the two.
A state just above that limit is admissible and its pressure is far too low.

### Where the sweeps read the state

| state | read by |
|---|---|
| the initial state, the AMR bootstrap included | `setup` |
| the state entering and returned by `run!` | `run!`, always |
| the state entering a step: after the previous step's filter, mode truncation, restriction and shell imposition, failsafe and callbacks, and after this step's regrid check and pre-step synchronization | `run!`, on `validity_interval` |
| the state after a step, with the same filter, transfers and failsafe applied | a `StateGuard`, on its trigger |
| the state a regrid check leaves, before the savepoint is rebuilt from it | `run!`, whenever `validity_interval > 0` |
| a refined level's substep of a subcycled step, after its filter and shell imposition | `run!` under `:strict`, on the `validity_interval` steps |
| a Runge–Kutta stage | nothing |

The regrid sweep runs at every check rather than on the cadence, because a new
tile's state is interpolated from its parent and no step has produced it. Its
rejection raises without a rollback, since the savepoint has the old layout.
The first two substeps of a subcycled level are superseded by the third before
any composite sweep, so they are swept inside the recursion, reduced over the
level's communicator, and a rejection returns through the recursion as a
status to the rollback, as the substep CFL check does. `:repair` leaves the
substeps to the composite, since its floors and its reduction span the whole
run. A `StateGuard` is a callback and sees neither. Under global stepping every
level advances with the root and the composite rows cover it. The failsafe
acts on the composite after the root filter and the post-step synchronization,
never on a substep or a stage.

### What is proved

Nothing in the default discretization guarantees a mass fraction in [0, 1], a
positive density or an admissible energy, and the positivity limiter, off by
default, guarantees the last two
[under a CFL condition](#the-guarantee-of-the-positivity-limiter). The failsafe restores the first to
within the species band and the second exactly, after a step and by
substitution. With a nonnegative diffusivity the continuous `:bulk` model
satisfies every entropy inequality and the continuous `:partial_density` model the
thermodynamic one, σ = Σ_k R_k D_b |∇ρ_k|²/ρ_k ≥ 0
([the species channel](#the-species-channel)). The latter holds only where
every partial density is positive: at an undershoot that species' term is
negative and the entropy, which carries ln ρ_k, is undefined, so the default
channel's argument fails at the points the bound exists to act on. The
discrete update inherits neither inequality: the compact derivative is not
summation-by-parts against the trapezoid quadrature, and the filter pass and
the Runge–Kutta step on an interface outside [0, 1] both lower ∫ρs
([CALIBRATION_APPENDIX.md](appendix/transport.md#the-bulk-species-channel-in-three-dimensions)).

The positivity-preserving results for ENO, WENO and WCNS schemes and for
finite-volume and discontinuous Galerkin schemes do not transfer. They write
the high-order update as a convex combination of first-order updates that are
each admissible under a CFL condition, with a limiter that scales the
reconstruction toward the cell average (Zhang & Shu, J. Comput. Phys. 229,
2010), or they blend the high-order flux toward a first-order
positivity-preserving flux (Hu, Adams & Shu, J. Comput. Phys. 242, 2013). The
default run has neither ingredient: its derivative is a line solve coupling
every node of the line, there is no cell average to limit about, and the
compact filter is linear and not monotone. Woodward–Colella, planar Noh and
Sedov carry points of negative internal energy ahead of every strong front,
and each floor or per-point limit on them that was measured fails at least one
validation guard
([CALIBRATION_APPENDIX.md](appendix/shocks.md#negative-internal-energy-ahead-of-a-shock)).

### The guarantee of the positivity limiter

`Numerics(positivity_limiter = true)` supplies the second kind of repair. The
compact divergence of a closed line is a difference of face fluxes under
positive node weights, so each stage increment can be blended, face by face,
toward τ times a Lax–Friedrichs flux of the stage's base state, and each filter
correction toward zero. The method is in the header of
`src/solver/positivity_setup.jl`.

A cell writes its update as a convex combination of one half state per face and
direction. The direction d has the share A_d/(W_d Λ), Λ = Σ_d A_d/W_d, with W_d
the node weight and A_d the largest |u_d| + c over the cell and its two
neighbours along d. A first-order half state is then admissible when 2τΛ ≤ 1,
and the blend keeps ρ and ρe of every half state, hence of the cell, positive.
The density stays at or above a small fraction of the cell's own value and of the
initial minimum, whichever is lower; ρe stays above the lower of that and the
value the first-order flux gives, and above the rounding step of the total
energy. The guarantee holds for

- a cell whose 2τΛ is at most one. Setup computes from the weights the CFL
  number at which the first cell fails in gas at rest, and warns above it
  (`_limiter_cfl_limit`). The closed ends set it, and it falls with the number
  of directions in which walls close the lines, since the rates of a corner
  cell's ends add;
- the update by the face fluxes of a Cartesian grid, molecular and artificial
  fluxes included. Source terms and the NSCBC corrections are added outside it,
  while on a radial line the node terms take a share of their own;
- a cell on a wall, whose boundary face is blended by the θ of the face beside
  it toward the pressure alone, since the artificial normal stress in the wall's
  momentum flux can by itself leave the wall node with more kinetic energy than
  E under a reflected shock. The conductive flux of an isothermal wall is
  reduced with it. The boundary face of an open end is not limited;
- the mixture density and ρe, not the partial densities, whose undershoots are
  inside the species band by design;
- the nodes the limiter holds, which exclude a Dirichlet plane, the nodes a
  refined patch takes from its parent and the parent nodes a child overwrites.

A side for which it does not hold is counted
(`positivity_counts(solver).unguaranteed`). Such a side takes the first-order
flux where its high-order half state fails, which is often admissible still, so
a count above zero does not imply an inadmissible point.

### Attributing the conserved budgets

The composite budget is the node quadrature of each species mass, the three
momenta and the energy: trapezoid weights, one half at a node-centered
physical edge and at each patch's interface end (so a shared plane counts
once between its two patches), one at a folded half-offset edge and on
periodic and collapsed dimensions, the physical cell volume
Πh_d / inv_J, at a physical edge node the factor removing the Jacobian's
share of the edge error (the quadrature note in `src/solver/diagnostics.jl`), and
at a coarse–fine face the quadrature the coupling conserves: a parent node
its whole cell unless a child covers all of it, a child's nodes from the
third in from a parent-fed face, and the correction Ω on the child's nodes
beside each face (`src/amr/reflux.jl`). This is `_conserved_budget`, the
instrument of `bench/interfaceconservation.jl` and `bench/archive/reflux.jl`.

`src/solver/ledger.jl` attributes the change of that budget to the mechanism that
made it. Every state write in `run!`, the global-step driver and the
subcycled recursion is bracketed by two hooks; the second recomputes the
budget of the patches written and books the change to one of `:rhs` (the
Runge–Kutta stage updates), `:wall_enforce` (`apply_bcs!` on physical
faces), `:filter`, `:same_level` (shared-plane averaging and ghost records),
`:shell` (the imposed coarse–fine shell), `:restrict`, `:reflux` (the
coarse–fine correction), `:regrid`, `:repair`, `:truncation`, `:callback` or
`:rollback`, per level. The shell and the restriction write only nodes the
budget does not count, so their pieces are zero. What the correction's
positivity guard still holds back, and what regrids have dropped of it, is not
in the state and is reported beside the pieces. The first
hook books anything since the previous one as `:unattributed`, so a write
no bracket covers is visible, and the pieces telescope to the total drift.
Beside the snapshots the ledger integrates, with the low-storage weights,
each stage's right-hand-side integral and the flux entering each patch
through its physical and same-level faces, taken from the flux
`compute_rhs!` differenced after `correct_flux!`, and through each
coarse–fine junction, taken from the correction's stage registers: the face
flux at the junction's half node on each side, the child's with the rate of
Ω. The first reproduces the `:rhs` piece to round-off; the physical faces
give the boundary-flux closure, the right-hand side less the flux delivered
through the walls, which is the defect of a compact derivative that is not
summation-by-parts against this quadrature; and the two sides of the
junctions sum to the mismatch the correction removes where it applies, each
level's right-hand side less its face fluxes telescoping to round-off. On a
solver the correction does not run on the junction columns are the face
nodes' point fluxes, which do not partition this quadrature. Every hook is rank-local and the
reduction is taken once at the end, so a hook inside a level only its owners
enter strands no rank. Off, a hook is a field load and a branch. The
measurements are in
[CALIBRATION_APPENDIX.md](appendix/amr.md#benchinterfaceconservationjl-composite-conservation-budgets).

## Characteristic boundary conditions

`nscbc.jl` implements the Poinsot–Lele Navier–Stokes characteristic boundary
conditions (NSCBC) for subsonic outflow and inflow as **LODI wave-amplitude
corrections of the RHS**, not hard state enforcement. LODI is the
locally-one-dimensional-inviscid approximation: the wave decomposition is taken
along the face normal only, with transverse and viscous terms carried
separately. The
interior scheme's one-sided closure rows produce the physically
evaluated incoming wave in `dQ`; the correction replaces only that wave's
amplitude and propagates the difference analytically to the conserved
components.

- **Outflow** (`NSCBCOutflowBC(pinf=..., sigma=...)`) imposes the incoming
  acoustic amplitude `L* = K(p − p∞)` with `K = σ(1 − M²)c/L_ref`, where σ is
  the relaxation coefficient, M the local Mach number, c the sound speed, and
  L_ref the relaxation length, defaulting to the domain extent normal to the
  face.
  It maps the
  delta onto ρ, momentum, and energy (species scale with Y_k, energy through
  φ = ∂(ρe)/∂p|_{ρ,Y}, which is cv_m/R_m for an ideal mixture, and through the
  energy ε_k = e_k − cv_k T that a density change carries at fixed p, which is
  zero for an ideal mixture and holds the enthalpy gauge of NASA-9). It optionally
  carries a β_t-weighted share of the transverse terms (Yoo & Im 2007), with
  the default using the local Mach number. Supersonic
  points get no correction (all waves leave). Where u_n points into the domain
  below Mach 1, the entropy, transverse-velocity and species waves enter too
  and are imposed at zero amplitude, since the computed ones extrapolate the
  interior's normal gradients into the entering gas. The normal density
  derivative this needs, and the normal mass-fraction gradients where
  `compute_rhs!` skips them, are taken on every rank above the early return,
  whatever the local flow direction. Inward supersonic points are unsupported
  and stay uncorrected. At the outer radial face of a
  cylindrical or spherical grid, with n_c = 1 or 2 transverse scale factors
  proportional to r, the imposed amplitude is
  `L* = max(K, n_c c/2r)(p − p∞) − ρc² n_c u_r/r − β_t 𝒯`, the first-order
  radiation condition of Bayliss and Turkel with the curvature source of the
  velocity divergence taken out of the incoming wave and out of 𝒯. The
  radiation condition is

  ```
  (∂_t + c∂_r + n_c c/2r) p′ = 0
  ```

  𝒯 otherwise takes the physical velocity
  gradient, a collapsed transverse dimension's curvature parts included, as
  at the inflow (u_r/r on the z face of an r-z grid, u_θ cot θ/r at the
  radial face of an r-θ grid). It reflects a wave of wavenumber k at second
  order in 1/(kr), where the plane form reflects at first order, and its own
  relaxation toward p∞ replaces σ's wherever it is the faster; the inner face
  of an annulus keeps the plane form.

  ```
  reflection of a wave of wavenumber k    radial form 1/(2(kr)²)    plane form 1/(2kr)
  ```

  The derivation is in the header of
  `nscbc.jl` and the measurement in
  [CALIBRATION_APPENDIX.md](appendix/walls.md#the-outflow-face-on-a-radial-grid).
- **Inflow** (`NSCBCInflowBC(u=..., T_ion=..., Y=...)`) replaces every incoming wave
  (acoustic, entropy, transverse, species) with a relaxation toward the targets
  while keeping the single outgoing acoustic wave as computed. Targets may be
  constant or a pointwise `(x, y, z, t) -> Prim` function evaluated at the stage
  time. Each imposed amplitude carries the β_t-weighted transverse contribution
  of its characteristic, `L* = relaxation − β_t 𝒯` (Yoo & Im 2007): at β_t = 1
  the incoming characteristic variables follow their targets through a
  transverse flow at the face, at 0 the relaxation acts on the LODI amplitude
  alone. The transverse pressure gradient in the transverse-velocity waves
  takes min(β_t, M) instead: −(1 − M)∇_t p/ρ is the rate an outgoing acoustic
  wave gives u_t at the face once L₃'s normal convection is replaced, and the
  full share would hold u_t against an obliquely leaving wave and inject
  vorticity. The transverse terms take the physical velocity gradient, whose
  curvature parts a collapsed transverse dimension keeps (u_r/r on the z face
  of an r-z grid, which beside the axis equals ∂u_r/∂r); the curvature
  sources of the normal equations stay in the right-hand side as computed,
  like the viscous terms. The LODI derivation of each relaxation form and of each transverse
  term is spelled out in the source so the signs can be audited, and
  `test/serial/rhs_boundaries.jl` checks at both faces that the incoming characteristic
  variables follow their targets, the transverse velocity after the
  −(1 − M)∇_t p/ρ the pressure weight leaves.
  The weights are measured in `reference/CALIBRATION_APPENDIX.md`.

The full LODI algebra (the mapping from wave-amplitude deltas to conserved
components, including the species contributions to the energy through ∂φ/∂Y_k and
ε_k)
is written out in the file's header comments.

Time-dependent full-state forcing is `DirichletBC((x,y,z,t) -> Prim)`, suitable
for pistons, oscillating drivers, and supersonic inflow. A full-state
Dirichlet over-constrains a *subsonic* boundary and will reflect; characteristic
inflow is the right tool there.

## Threading and MPI discipline

The solver runs with `MPI.Init(threadlevel=:funneled)`: **all MPI calls are made
from serial sections**, never from inside a `Threads.@threads` region. The
pattern throughout is threaded compute → serial communication → threaded
compute. Shared-memory parallelism is over grid lines in the operators and, in
the pointwise loops, over `outer_indices`, one flattened index over a nest's
two outer dimensions, so a planar run with a collapsed third dimension still
divides over the second. Each pointwise loop is launched through
`pointwise!`, which takes `@threaded` on `Array` storage and a
KernelAbstractions kernel on device storage (`threading.jl`, `pointwise.jl`).
The element type `T` is set once at setup, by `Solver`'s `precision` keyword,
by `Execution`'s `storage`, or from the components' common type
(`precision.jl`), and `Decomp{T}` types the halo send and receive buffers by
it, so Float64 and Float32 runs take the same exchange.

## Extension points

**New compact kernels.** Construct a `CompactScheme` (tridiagonal) or
`BandedCompactScheme` (banded) with the interior LHS coefficient(s), the RHS
half-stencil, the symmetric flag (filters) or not (derivatives, auto-scaled by
1/h), and closure rows for non-periodic edges. Pass it as `deriv=` or `filt=`.
High-side closures are mirrored automatically. Watch the halo width: a scheme
whose RHS reaches ±m needs `n_halo ≥ m`.

**New boundary conditions.** Subtype `BoundaryCondition` and implement
`enforce!(bc, Q, solver, dim, side)` for hard state enforcement on the wall plane
(index sets come from `wallplane`), `correct_flux!(bc, solver, Q, dim, side)`
for a physical flux condition before divergence, and/or
`correct_rhs!(bc, solver, Q, dQ, dim, side)` for a characteristic RHS correction.
Declare periodicity via `isperiodic`. All ranks visit these hooks; any custom
collectives must also be reached on ranks that do not own the face.

**New physics.** Extend flux assembly or regularization, or define
`add_source!(source, solver, dQ, Q, t)` and place concrete sources in the
`Problem.sources` tuple.

**New equation sets and equations of state.** An `EquationSet` owns component
indices, names, conserved conversion, and fold parity. Implement the EOS contract
documented in `physics.jl`, including validity, wall and characteristic hooks,
and `conserved_from_prim`. Layout/parity extensions alone do not replace the
Navier–Stokes flux and recovery implementation. The planned wider contract and
analytic fast path are in [Material and physics interfaces](#material-and-physics-interfaces).

At present `EquationSet` owns the conserved layout, the component names, the
primitive-to-conserved conversion and the fold parities, and `NavierStokes1T`
is its only implementation. Primitive recovery, flux assembly, the timestep
rates, the NSCBC projections, the wall conditions and the artificial
properties are written for the one-temperature Navier–Stokes system and are
not dispatched on the equation set. The planned items require the following
hooks beyond the current ones:

- H3 (ion and electron energies): one energy component and temperature per
  subsystem in primitive recovery, an EOS query per temperature with a mean
  ionization and an electron EOS per material, an exchange-rate term between
  them, a declared share of the artificial viscous heating for each, and wave
  speeds, NSCBC amplitudes and wall energies that read the partition.
- H6 (radiation diffusion): a radiation-energy component per group with its
  own diffusive flux and opacity query, a residual and linearization for the
  implicit integrator of H2, and a rate bound that keeps it out of the
  explicit step. The radiation temperature is derived from that energy, not
  a third material temperature.
- H9 (burn): a reaction source on the isotope partial densities and its
  energy deposited in the ion and electron components by a declared split.
- H8 (MHD): magnetic-field components with their own fold parities, an
  inviscid flux and fast-magnetosonic wave speed supplied by the equation set,
  and a divergence-cleaning source with its boundary treatment.

Each hook is to be paired with a setup check that rejects any equation, EOS
and boundary combination not yet qualified for it.

**New output formats.** `io.jl` shows the pattern: per-rank writes plus a rank-0
container, using `MPI.Allgather` only to collect piece extents. HDF5/XDMF for
very large runs would follow the same shape.
