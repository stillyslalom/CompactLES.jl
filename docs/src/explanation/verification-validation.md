# Verification and validation

These activities answer different questions.

- **Code verification:** does the implementation solve the discrete equations
  that were intended?
- **Solution verification:** how large is the discretization error in this
  calculation?
- **Validation:** does the mathematical model reproduce an independent
  physical or analytic reference for the intended use?
- **Calibration:** which model or regularization parameters best fit specified
  reference data?

A test can contribute to more than one activity, but the terms should not be
used interchangeably.

## Serial code verification

```sh
julia --project=. -O1 test/runtests.jl
```

The serial suite checks banded algebra, compact derivatives, closure
polynomials, filters, curvilinear folds, freestream preservation, conservation,
EOS round trips, boundary conditions, molecular transport, callbacks,
diagnostics, and I/O. The wall-flux regressions check the assembled flux at
faces and corners, including adiabatic and isothermal heat exchange, zero
species flux, and slip-wall symmetry. Neutral diffusion tests check pair
identity, coefficient ranges, a Loschmidt diffusion evolution, and agreement
between threaded and device-kernel paths. Exact or manufactured identities
isolate implementation errors without requiring a long hydrodynamic run.

The polynomial transport domain checks also have a standalone MPI test:

```sh
julia --project=. -t 1 test/neutral_transport_domain_tests.jl
mpiexec -n 2 julia --project=. -t 1 test/neutral_transport_domain_tests.jl
```

Here and below `mpiexec` is the launcher MPI.jl is configured against, which is
best started from Julia; see [Obtain the configured launcher](@ref).

It checks collective rejection of a single local range violation and on
partially owned refined levels. A failure is `SolverFailure(:transport_domain)`;
the solver does not extrapolate a polynomial pair fit.

## Observed-order studies

```sh
julia --project=. test/convergence.jl
```

The suite fits error over several resolutions. Current regression values are
approximately:

| Configuration | Observed maximum-norm order |
|:--|--:|
| periodic C6 | 6.01 |
| periodic C8 | 8.00 |
| periodic C10 | 10.04 |
| closed C6 wall closure, `:neutral3` (default) / `:cascade3` | 3.18 / 3.17 |
| closed C6 wall closure, `:cascade4` | 4.02 |
| closed C6 wall closure, `:brady_livescu` | 5.88 |
| closed C8 wall closure, `:neutral3` (default) | 3.18 |
| closed C8 wall closure, `:brady_livescu` | 7.91 |
| closed C10 wall closure, `:neutral3` (default) | 3.18 |
| cylindrical-axis odd/even folds | 3.76 / 2.99 |
| resolved-angle cylindrical fold | 3.76 |
| spherical origin | 2.97 |
| closure rows on a polynomial, C6 `:neutral3` / `:cascade3` / `:cascade4` / `:brady_livescu`, C8 `:neutral3` / `:brady_livescu`, C10 `:neutral3` | 3.00 / 3.00 / 4.00 / 5.00 / 3.00 / 7.00 / 3.00 |
| wall evolution, C6 unfiltered / `:cascade3` unfiltered / cascade filter / one-sided filter / `:brady_livescu` | 4.01 / 3.93 / 1.94 / 3.90 / 5.73 |
| viscous no-slip wall evolution / shear mode | 4.00 / 4.67 |
| same-level patch interface / two levels / three levels subcycled / two levels filtered | 6.79 / 6.01 / 6.00 / 6.87 |
| two levels, `patch_interfaces = :closure` / closure rows with `:brady_livescu` | 3.62 / 6.01 |

The closed-domain rows above the polynomial rows are the slope of one
derivative of a smooth field over the whole line, which sits above the
closure rows' formal order by the field's favorable phase; the polynomial
rows are that formal order. The evolution rows integrate a smooth case to a
fixed time and fit the maximum-norm error of the nodes next to the wall or
interface against a reference with no closure error of its own: the exact
solution, or the periodic image of a wall problem whose data are symmetric
about both walls, run at the same spacing and step. They are the orders a
run sees. The filter's wall rows, not the derivative closure, set the
accuracy of a filtered wall. An interface under the default ghost fluxes
reads the interior order; under `patch_interfaces = :closure` a level interface
reads the C6 closure cascade at the fine spacing. `bench/boundaryorder.jl` runs the full matrix, with
every closure and filter option, the instantaneous right-hand-side error, the
momentum and energy components, the filter cadence and the timestep floor.

For a change not intended to alter numerics, compare the error magnitudes as
well as fitted slopes. A changed magnitude with an unchanged order can still
identify a real change to the discrete operator.

## Distributed equivalence

```sh
mpiexec -n 2 julia --project=. -t 1 test/mpi_tests.jl
mpiexec -n 4 julia --project=. -t 1 test/mpi_tests.jl
mpiexec -n 8 julia --project=. -t 1 test/mpi_tests.jl
```

These tests change block ownership and interface patterns while comparing with
serial behavior. They cover distributed tridiagonal and pentadiagonal solves,
halo exchange, off-rank coordinate folds, freestream preservation, and
telescoping conservation.

## Shock validation battery

```sh
julia --project=. test/validation.jl
```

Lax, Sedov--Taylor, and Noh cases are compared with closed-form references.
Shu--Osher and Woodward--Colella are compared with stored high-resolution
profiles generated by this code; those are regression references, not
independent absolute validation. Noh is exercised in multiple geometries to
probe axis and origin treatments under a strong shock. The example
[Shock-capturing tests](@ref) shows the profiles of these cases against their
references.

Nonlinear shock cases are not bit-reproducible under every harmless arithmetic
reassociation. Compare their reported errors to roughly four significant
figures; movement in an earlier digit warrants investigation.

## Experimental validation

The example [Jacobs air/SF6 experiments](@ref) compares single-mode
Richtmyer–Meshkov growth with the shock-tube measurements of Collins and
Jacobs (2002) and Jacobs and Krivets (2005), digitized from their figures. The
measured points are external data; the comparison is limited to the time
before the first reflected wave reaches the interface, which a calculation of
the whole tube determines.

## Artificial-property calibration

The defaults were set by sweeps over Cook coefficients, CFL, and
Taylor--Green dissipation. Every reported coefficient is conditional on filter
strength, filter cadence, grid, EOS, and the reference cases used to select it.
Changing any of those invalidates a claim of unchanged calibration.

Current evidence includes two important limits:

- a sharp-edged energy deposit at a spherical origin needs a radius of at
  least nine spacings. A smaller one can lose positivity at any CFL number,
  while resolved blasts complete at 0.8. Converging shocks complete at 0.9 at a
  planar wall and a cylindrical axis, and at a spherical origin from a warm
  start; and
- the singular start of spherical Noh completes at the default CFL number with
  a plateau 18% low, so a converging spherical calculation should start from a
  resolved shock.

## Verifying a new scientific calculation

For a production configuration:

1. state the quantity of interest and required accuracy;
2. repeat at multiple grids and, when relevant, timesteps;
3. check conservation and the location of timestep limits;
4. inspect artificial-property and filter sensitivity;
5. compare boundaries with a larger domain or independent treatment; and
6. compare with an analytic, experimental, or independently implemented
   reference appropriate to the same physical model.

Agreement with a package regression test establishes software continuity. It
does not by itself validate a new physical regime.
