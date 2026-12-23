# Choose numerics

The derivative operator, boundary closure rows, state filter and floating-point
precision all affect accuracy and cost. Choose them together: a higher-order
interior derivative helps on a periodic domain, but boundary errors can limit
its benefit on a bounded domain.

This page compares the supported choices and gives recipes for common problems.
For the numerical methods, see
[Discretization](@ref) and
[Filtering and artificial properties](@ref); the measured orders are in
[Verification and validation](@ref).

## Global spatial accuracy

The formal order of a compact derivative applies on a periodic domain.
In a non-periodic dimension, lower-order closure rows replace the interior
stencil near each end. The compact solve carries their truncation error inward,
so the boundaries can limit accuracy along the whole line. The order of a
single derivative and the order of an evolved solution are different
measurements:

| Configuration | Maximum-norm order | Measured |
|:--|--:|:--|
| periodic C6 / C8 / C10 | 6 / 8 / 10 | 6.01 / 8.00 / 10.04 |
| one derivative on a wall-bounded line, C6/8/10, default rows | 3 | 3.18 (C6, C8 and C10, the same errors) |
| wall-bounded evolution at the wall, default rows | 4 | 4.01 |
| wall-bounded evolution, C6 `:brady_livescu` | 6 | 5.73 |
| cylindrical axis, spherical origin (folds) | 3 | 3.76 / 2.97 |
| patch or level interface, C6, default ghost fluxes (level interpolation order 8), Float64 | 6 | 6.79 / 6.01 |
| patch or level interface, `patch_interfaces = :closure` | 3 to 4 | 3.31 / 3.62 |
| patch or level interface, `:closure` with a C6 `:brady_livescu` interface `divergence`, Float64 | 5 to 6 | 5.8 to 7.0 / 5.1 to 6.0 |

With default wall closures, the closed-line C8 and C10 studies have the same
wall and maximum-norm errors as C6, to the printed digits. Their benefit is
greater resolving power away from the ends: less error at a given number of
points per wavelength in the interior and in periodic dimensions. On a fully
periodic box, each operator delivers its formal order throughout the domain.

To raise the wall order, change the closure coefficients. Increasing the
interior derivative order alone does not help. The supported higher-order
wall configuration is C6 `:brady_livescu`, described below.

## Built-in derivative operators

| Operator | Line solve | Step cost, 8 ranks at one thread | Minimum local extent | Choose it when |
|:--|:--|:--|--:|:--|
| [`lele_d1_6`](@ref) (default) | tridiagonal | reference | 5 | walls, folds or interfaces limit accuracy; also the usual choice for Float32 or device runs |
| [`lele_d1_8`](@ref) | tridiagonal, same solve as C6 | +4% | 5 | a periodic or mostly periodic problem needs more resolving power at little additional cost |
| [`lele_d1_10`](@ref) | pentadiagonal | +16% at 64³ per rank, +20% at 32³ | 7 | a periodic problem needs more resolving power and can afford roughly 20% more per step |

All three support serial, decomposed, multi-patch, refined and device runs.
The timings below use a single-species cube with the default filter and
artificial properties on a desktop with eight performance cores. The
eight-rank runs use one thread per rank; a serial timing is included for
comparison.

| Configuration, ns per point per step | C6 | C8 | C10 |
|:--|--:|--:|--:|
| periodic, 128³ over 8 ranks (64³ per rank) | 444 | 462 | 517 |
| slip walls in x, 128³ over 8 ranks | 447 | 459 | 518 |
| periodic, 64³ over 8 ranks (32³ per rank) | 503 | 521 | 605 |
| periodic, one rank, one thread, 64³ | 1354 | 1486 | 1749 |

The step-cost increase is modest because derivative solves account for only
20–25% of a right-hand-side evaluation. Halo exchanges, artificial-property
calculations and filtering of the conserved state have the same cost for all
three operators. For the derivative calculation alone, excluding halo
exchange, C8 is 10% slower than C6 and C10 is 29% slower.

Reducing the block from 64³ to 32³ points per rank increases communication's
share of the work. Cost per point rises by about an eighth, and the C10
penalty grows. These Windows MPI timings also vary by 3–4% between runs
because ranks are not pinned to CPU cores. That variation is as large as
the measured C8 step-cost increase.

The minimum local extent is the number of points each rank needs along a
decomposed dimension. The default state filter requires nine, exceeding
the requirement of every derivative operator in the table. With filtering
enabled, the global extent must therefore be at least nine times the number
of ranks along that dimension. See [Run in parallel](@ref).

## Closure rows at a closed edge

Each derivative operator's `closures` keyword selects the rows used at
non-periodic ends, such as walls, Dirichlet inflows and outflows.

| Closure rows | Row orders | Wall stability | Accuracy and conditioning relative to `:cascade3` | Availability |
|:--|:--|:--|:--|:--|
| `:neutral3` (default) | 3, 4, then the sixth-order interior row | neutral at slip walls, no-slip walls and Dirichlet ends, about a uniform state on a uniform line | 1.35× wall error and 3.4× interior error; better-conditioned line solve | C6, C8, C10 |
| `:cascade3` | 3, 4, 6 | grows at an inviscid slip wall from round-off, visible after about thirty time units in Float64 | reference | C6, C8, C10 |
| `:cascade4` | 4, 4, 6 | the same growth; needs `compact_filter(closures = :cascade)` | raises the wall derivative order by one, but requires a second-order filter along the line | C6, C8 |
| `:brady_livescu` | one below the interior on every row | for viscous walls: between inviscid slip walls grows slowly under the default filter, and at some line lengths without one | sixth-order wall on C6, condition number near 1e3 | C6 supported; C8 unsupported at a wall |

Keep `:neutral3` as the general choice, including for long inviscid runs
between slip walls. If you use cascade derivative rows
instead, their wall oscillation needs damping from
`compact_filter(closures = :cascade)` or physical viscosity. On a line
clustered toward the wall, or with a light gas against it, that filter does not
hold them and only the viscosity is left.

The neutrality of `:neutral3` is that of a uniform state on a uniform line.
Two cases lie outside it:

- On a grid clustered toward a slip wall the operator alone can have growing
  modes, and the default filter suppresses them. It leaves the longest sound
  waves of the domain a growth with an e-folding time of about ten thousand
  acoustic transits on a coarse grid, and longer under refinement. Without a
  filter, C10 on such a grid diverges, and C6 and C8 can grow; keep the filter
  on.
- With a sharp density contrast close to an inviscid slip wall and the light
  gas filling the rest of the domain, the default filter's one-sided rows
  themselves feed slow near-grid-scale sound. It appears after many acoustic
  times and saturates at a low Mach number under the default artificial
  properties. Resolve the contact over more cells, use
  [`SymmetryPlaneBC`](@ref) for the wall beside the contact, without a normal
  body force, or use `compact_filter(closures = :cascade)`, which erodes the
  density peak at the wall. A plane at the far wall alone only slows the
  growth. A small physical viscosity also removes it.

For a higher-order viscous wall, choose C6 `:brady_livescu`. For an inviscid
wall choose [`SymmetryPlaneBC`](@ref) where it applies, since between inviscid
slip walls these rows grow a wall-normal velocity from round-off in a long run,
and faster with a light gas at the wall.

A shock that arrives at a wall under these rows has already been spread by the
artificial properties, and the measured error is then within a few tenths of a
percent. The rows also
complete the singular cold start of planar Noh at that case's CFL number,
with the default closure's plateau and a smaller wall deficit, under a
lower CFL ceiling than the default rows carry on that start; a start
resolved over the closure rows carries no such ceiling.

The Brady–Livescu rows lose about three digits of wall accuracy through
conditioning. In Float32, a single derivative's wall error reaches a floor
near 1e-3 at roughly fifty points and above, so use Float64 to benefit from
these rows. C8 `:brady_livescu` fails the smooth-wall study from CFL 1.25
and is not supported as a wall configuration.

## Patch and level interfaces

[`PatchInterfaces`](@ref), passed as `Numerics(patch_interfaces = ...)`,
holds the settings of this section: `flux`, `rhs` and `divergence`, and
`conservative`, the flux correction at the coarse-fine faces of a refined
level, which is on by default. They
apply where two patches or two refinement levels meet, not at a material
interface between two fluids.

By default (`flux = :ghost`) a patch or level interface uses no
closure rows for the inviscid and molecular parts of the flux divergence. The
inviscid flux is evaluated on the interface ghost layers and differentiated
through the interface with the interior stencil. With the artificial
properties on, as by default, the rest of the flux (viscous, conductive,
diffusive and artificial, with the wall corrections) is differentiated with it
in the same solve. On the ghost layers of a same-level interface it is the
neighbouring patch's own, exchanged once every patch has evaluated its
right-hand side, so a same-level interface has the interior's error with or
without viscosity; at a coarse-fine interface it is extrapolated from the
fine interior along the line. The inviscid ghost values at a coarse-fine
interface are interpolated from the parent, so the level interpolation order
sets the error; its default is two above the derivative operator's order,
which gives sixth order with C6. With the artificial properties off, the
molecular flux on those ghost layers is evaluated from the gradients of the
interpolated state, and the wall corrections keep the closure rows, which
`divergence` selects. A discontinuity placed
on a shared patch plane runs under the ghost fluxes and fails under the
closure rows. Without a patch or level interface the setting has no effect.

Choose `flux = :closure`, written `patch_interfaces = :closure`, for:

- shock-dominated runs, where the interface order does not show in the
  error: a shock crossing a patch or level interface reaches the same minimum
  pressure under both, and the closure rows cost less per step. On a tiled
  level without the positivity limiter keep `:ghost`: under the closure rows
  the level gains mass each time a shock crosses a face two tiles share. With
  the limiter on, setup closes every patch and level interface with the
  closure rows unless `limited_ghost = true` keeps `:ghost`, under which the
  solution on a tiled level depends on the rank count;
- Float32 runs, whose interface error reaches the precision floor under
  either choice, so the ghost fluxes add cost without lowering the error;
- configurations the ghost fluxes do not support, which setup rejects with
  an `ArgumentError` naming `interface_flux = :closure`: a patch or level
  interface on a stretched grid, a cylindrical grid with θ resolved or a
  spherical grid, `rhs = :onesided`, and a user equation of state at a
  refined level with molecular transport and the artificial properties off;
- runs where the step cost matters more than the interface error. The ghost
  fluxes add about 17% to the step of two same-level patches without
  molecular transport and 17 to 53% with it, the most on a refined level of
  small tiles.

The ghost fluxes are implemented on two grids: the unstretched Cartesian
grid and the r-z plane of an unstretched `CylindricalMetric` with θ
collapsed. On the r-z plane the ghost-differenced flux carries the area
factor and the Jacobian, the radial momentum's pressure term is the gradient
∂p/∂r taken from the pressure's own ghost layers, and the molecular flux at
a coarse-fine face includes the curvature terms of the velocity gradient.
No other metric's terms are carried.

Under `flux = :closure`, patch and level interfaces take the
cascade rows regardless of the selected wall closures. An interface imposes
no boundary condition, and the cascade rows have smaller truncation-error
constants there.

The `divergence` field replaces the flux divergence's rows at
interface ends only, leaving walls and the gradient rows unchanged; under the
ghost fluxes it affects only the wall corrections of a run with the
artificial properties off.
Pass a scheme with the same interior coefficients and element type as
`deriv`, such as
`PatchInterfaces(divergence = lele_d1_6(closures = :brady_livescu))`
beside the default `deriv`; any other scheme is rejected at setup. Under the
closure rows, on smooth Float64 flows, the Brady–Livescu rows lower the
interface error by one to three orders of magnitude and raise the measured
order to about 6, or 5 for an acoustic wave through a coarse–fine face. They
cost nothing per step. They are experimental, and are not recommended for:

- Float32 runs, whose interface error floor they do not lower;
- shocks crossing same-level patch planes, where they halve the minimum
  pressure behind the shock;
- runs that use `rhs = :onesided` to survive a discontinuity on a
  shared plane, which then fail within two steps.

The `:cascade4` rows are unstable between a wall and an interface; do not
use them here.

## Boundary conditions

Choose each face's condition from its physics, as described in
[Choose boundary conditions](@ref). The accuracy and cost implications are:

| Condition | Order at the face | Stability | Cost | Notes |
|:--|:--|:--|:--|:--|
| [`PeriodicBC`](@ref) | the interior operator's | unconditional | cheapest; cyclic solve | the only face that keeps the formal order |
| [`SlipWallBC`](@ref) | closure rows: 3, evolution 4 | neutral under `:neutral3` about a uniform state on a uniform line | none beyond the rows | an inviscid slip wall with the artificial properties on is limited by the strain sensor's cusp; `beta_sensor = :dilatation` removes that cap |
| [`SymmetryPlaneBC`](@ref) | the interior operator's | unconditional: the folded step is the periodic step restricted by parity | none; an unstretched run without `patch_grid`, refined at the plane on the host backend | the slip wall half a cell outside the end node; nothing is injected and no closure row exists |
| [`NoSlipWallBC`](@ref) | closure rows: 3, evolution 4 | neutral, viscosity damps every closure's wall mode | the wall flux contract | adiabatic by default; a wall temperature makes it isothermal |
| [`DirichletBC`](@ref) | closure rows | neutral under every closure option | none | shock tubes and supersonic inflow |
| [`NSCBCInflowBC`](@ref), [`NSCBCOutflowBC`](@ref) | closure rows | depends on the relaxation scale | two to four compact solves per face per stage, six for a 3-D inflow carrying its transverse terms, and those of the mass-fraction gradients where the right-hand side skips them | faces with a unit scale factor only; both carry the transverse coupling of Yoo and Im, weighted by `beta_t` |
| folds ([`AxisBC`](@ref), [`OriginBC`](@ref), [`PoleBC`](@ref)) | 3 | neutral | the fold exchange | a strong shock at the spherical origin needs a CFL of 0.5 or less, 0.15 from a singular start and 0.2 for a blast |

When the problem's symmetry permits a periodic or folded dimension, use it
instead of adding a wall at the symmetry plane. This avoids the wall's
closure rows and improves accuracy and cost. A symmetry plane is itself a
fold: [`SymmetryPlaneBC`](@ref) keeps the interior order at the plane where
[`SlipWallBC`](@ref) pays the closure rows' third order, at the cost of a
grid whose end node sits half a cell inside the plane.

## Filter and artificial properties

By default, the compact filter removes grid-scale content from the conserved
state after every step. Artificial properties regularize shocks and
interfaces. They do not replace the filter: turbulent runs fail without
filtering even when artificial properties are enabled. Use
`filter = nothing` for diagnostics rather than to reduce production cost.

| Setting | Default | Alternative and when to use it |
|:--|:--|:--|
| filter closure rows | `:onesided`, eighth order along the whole closed line | `:cascade` (second order along the line): only with `:cascade4`, or to damp the cascade rows' wall mode |
| `StateFilter` `cfl` | 0.35, the reference CFL at which a pass is full strength | 0 applies every pass at full strength; dissipation per unit time then depends on the timestep |
| `smoother` | `:gaussian`, explicit | `:compact`, one pass of the state filter per sensor: a quarter of the right-hand side in the multicomponent case, and one sweep per species |
| `beta_sensor` | `:strain`, which also damps resolved sound where vortices are marginally resolved (below) | `:gated_strain` where such sound matters, in compressible turbulence or a reshocked mixing layer; `:dilatation` on an inviscid wall or wherever the strain cusp costs order |
| `detector` | `:species_d8`: `:d8` on the mass and mole fractions, `:delta4` elsewhere | `:d8` on every field separates shocks from smooth flow only with a cusp-free sensor field, and lowers the spherical-origin CFL ceiling on Noh from 0.5 to 0.4; `:delta4` with `C_D = 0.1` is the earlier default and Cook's form of the Fickian channel |
| `species_flux` | `:partial_density`, one diffusivity on the partial densities with the mass flux carried into momentum and energy | `:bulk` where an added viscosity and conduction at the interface are wanted, at about a seventh more per step, on a Cartesian grid only; `:fickian`, Cook's per-species flux, costs about the same as the default and moves the pressure at an interface of unequal molecular weight (see [Filtering and artificial properties](@ref)) |

The filter's strength per step is set once per direction for the whole domain,
from the largest `(|u_d| + c) / h_d` anywhere. The finest cell of a direction
therefore sets the dissipation per unit time in every cell along it:

- On a stretched line the coarse cells are filtered at the rate of the fine
  ones, and content resolved over a few coarse cells decays faster than on a
  uniform line of the coarse spacing. Keep the ratio of largest to smallest
  spacing mild, or weaken the filter toward `compact_filter(0.49)`.
- On a cylindrical grid that reaches the axis with ``\theta`` resolved, the
  innermost ring sets the ``\theta`` rate at every radius, so refining ``r``
  also strengthens the ``\theta`` filtering of the outer rings.
  `polar_truncation` lowers that rate severalfold with the azimuthal timestep
  restriction, on a single unrefined patch on the host backend. A spherical
  grid with a resolved angle has the same property and no truncation.

The strain sensor behind the artificial bulk viscosity cannot tell shear from
compression. Where vortices are resolved over only about ten points per
wavelength it deposits a bulk viscosity of the order of the cell acoustic
diffusivity, which acts on every dilatational motion, sound the grid resolves
well included. A long-wave acoustic field crossing marginally resolved
turbulence or a reshocked mixing layer therefore loses amplitude over a few
acoustic periods. The loss falls as the vortices are resolved. Where such sound
matters, select `ArtificialProperties(beta_sensor = :gated_strain)`: it multiplies
the same sensor by a switch that is zero in expansion and small where vorticity
dominates, so the bulk viscosity stays at the shocks, for one pointwise pass per
right-hand side. The shock-tube and implosion cases read the same under it to
about a percent, except the wall heating of a reflected shock, which grows
slightly. The switch falls to one half where a compression changes the velocity by
one percent of the sound speed per cell, so a pressure wave weaker than that per
cell receives little bulk viscosity. The two dilatation settings suppress
vorticity as well, and are not recommended in converging geometry: both have
lost a cylindrical shock at CFL numbers the strain sensor completes.

Sensor smoothing is the largest single cost in the artificial-property
calculation. With the default smoother, it takes about a quarter of a
multicomponent right-hand-side evaluation and requires one sweep per
species. The species-smoothing machinery has no measured effect with two
species; its benefit appears at three or more.

## Precision and step size

Float32 uses half the memory of Float64 on either backend.
With default closures, the Float32 wall-evolution error reaches a floor
near 3e-5, and a freestream at a wall holds to roundoff of about 2e-6.
At ``\Delta x = 1/95`` on a unit line, a single derivative's wall error is
about 9e-5 in either precision. Keep the default closures in Float32: the
Brady–Livescu rows have a higher wall-derivative error floor, near 1e-3.

The default `cfl = 0.5` completes every case in the regression battery. It
is the limit of a converging strong shock at the spherical origin at every
tested resolution, and a singular start or a strong blast at the origin has
a lower one. `StepControl(retries = 4)` recovers those cases by rolling back
and retrying at a lower CFL; the same mechanism handles startup transients.

The three-dimensional CFL uses a Euclidean bound over the three directions.
For the same timestep, its value is smaller than a per-direction CFL
reported in the literature. See
[Control a run](@ref) for retries and timestep diagnostics.

## Recipes

[`Presets`](@ref CompactLES.Presets) packages the settings of four regimes as
keyword sets for [`Numerics`](@ref): [`Presets.resolved`](@ref),
[`Presets.refined_shock`](@ref), [`Presets.converging`](@ref) and
[`Presets.smooth_walls`](@ref). The table
below covers those regimes and others, with the reasoning for each choice.

| Problem | Derivative | Closures | Filter | Sensors | Precision | Reason |
|:--|:--|:--|:--|:--|:--|:--|
| periodic turbulence box | C8 or C10 | not used | default | default | Float64, or Float32 on a device | every dimension retains the formal order; choose based on resolving power per point and step cost |
| wall-bounded channel or cavity | C6 | `:brady_livescu` for a sixth-order viscous wall; `:neutral3` for inviscid walls or a shocked start at a high CFL number | default `:onesided` rows | `:dilatation` if the walls are inviscid | Float64 | wall closure coefficients determine the wall order |
| shock tube, Dirichlet ends | C6 | `:neutral3` | default | default | either | the ends are neutral and the shock sets the resolution |
| converging shock on a cylindrical axis or spherical origin | C6 | `:neutral3` | default | default; not `:d8` at the origin | Float64 | the fold is third order; at the origin keep the default `cfl = 0.5` and the retries |
| long inviscid run between slip walls | any | `:neutral3` | default | default | either | the neutral rows hold the round-off seed of a uniform state; the cascade and Brady–Livescu rows do not |
