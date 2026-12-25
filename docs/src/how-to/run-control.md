# Control a run

```@meta
CurrentModule = CompactLES
```

## Retain stage storage

[`Workspace`](@ref) owns the two arrays used by the low-storage Runge--Kutta
scheme. Retain one when advancing in several calls:

```julia
workspace = Workspace(Q)
run!(solver, Q; workspace, tfinal = 0.1)
run!(solver, Q; workspace, tfinal = 0.2)
```

`tfinal` is an absolute simulation time, not an interval measured from the
current state.

## Report progress

[`ProgressLog`](@ref) is MPI-aware and flushes every line for batch logs:

```julia
progress = ProgressLog(
    every = 20,
    tfinal = 1.0,
    label = "TKE",
    quantity = turbulent_kinetic_energy,
)

run!(solver, Q; tfinal = 1.0, callback = progress)
```

The diagnostic runs on every rank and may perform collective reductions; only
printing is restricted to rank zero.

## Schedule an action in physical time

Use `AtTime` for selected instants and `EveryTime` for a uniform time series:

```julia
checkpoint = Callback(AtTime([0.25, 0.5]),
                      (solver, Q) -> save_checkpoint(solver, Q, "state"))

samples = Callback(EveryTime(0.01), sample!)
run!(solver, Q; tfinal = 1.0, callback = (checkpoint, samples))
```

`run!` shortens preceding steps so they land exactly on time triggers. Use
`EveryStep(n)` for a step-based cadence and `WhenState(predicate)` for an event
defined by the solution. `WhenState` reduces the Boolean decision across the
communicator.

## Checkpoint before the job's time limit

A checkpoint schedule in simulation time loses whatever wall time has passed
since the last checkpoint when the scheduler kills the job, and late in a run
whose timestep has fallen that can be hours. [`BeforeWallLimit`](@ref) fires
once when the job nears its end, and an effect that writes a checkpoint and
returns `true` ends the run there:

```julia
before_limit = Callback(BeforeWallLimit(margin = 600.0),
                        (solver, Q) -> (save_checkpoint(solver, Q, "restart/state"); true))
run!(solver, Q; tfinal = 1.0, callback = (checkpoint, before_limit))
```

The deadline is read from Slurm (`SLURM_JOB_END_TIME` or `squeue`) or Flux
(`flux job timeleft`) at the first step, or given as `deadline` or `walltime`.
The trigger also fires on `SIGUSR1` or `SIGTERM` when Julia was started with
`--handle-signals=no`. Slurm's `SIGTERM` at the limit leaves only its
`KillWait` (often 30 s) before `SIGKILL`, so ask for an earlier signal:

```bash
#SBATCH --signal=USR1@600
srun julia --project=. -t 1 --handle-signals=no run.jl
```

`margin` is the time left for the checkpoint and for whatever the script does
after `run!` returns. A script resubmitted as a chain of jobs compares
`solver.t` against `tfinal` after `run!` to tell a stop at the limit from the
end of the run. A checkpoint set is written to `.tmp` files and committed, so
a job killed during the write leaves the previous set loadable.

## Diagnose a small timestep

```julia
report = dt_report(solver, Q)
```

The result reports `dt`, the owning rank, local index, physical coordinates,
direction, and limiting mechanism. The mechanism is one of:

- `:acoustic`: advection and sound propagation;
- `:diffusive`: molecular or artificial transport;
- `:curvature`: a collapsed-coordinate geometric source; or
- `:nonfinite`: a point whose rate is NaN or infinite, in a state that has failed.

A diffusive limit localized at a shock can be physical for the configured
artificial properties. A limit near a resolved polar axis often reflects the
small physical spacing ``r\Delta\theta``.

## Bound failure and recovery

Every production and parameter-sweep call should set `nmax`. A failed state can
otherwise reduce `dt` repeatedly while making negligible progress.

```julia
control = StepControl(
    retries = 4,
    cfl_backoff = 0.5,
    floor_ratio = 1e-8,
)

numerics = Numerics(n_global = (256, 1, 1), control = control)
solver, Q = setup(problem, numerics)
run!(solver, Q; tfinal = 0.5, nmax = 100_000)
```

On a recoverable failure, `run!` restores its savepoint, reduces the CFL, and
retries. An exhausted retry budget or timestep floor raises
[`SolverFailure`](@ref) with the step, time, timestep, CFL, and reason.
The rollback restores the conserved state, the artificial coefficients, the
corrections held back at coarse–fine faces, `solver.t` and `solver.step` to the
savepoint, and re-arms the built-in triggers. Callback effects that keep their
own state are not reversed unless they implement [`rewind!`](@ref).

`tfinal` and `nmax` are values of `solver.t` and `solver.step`, counted from
construction or from the loaded checkpoint, not from the call. A second
`run!` on the same solver continues from where the first stopped and passes
`nmax = solver.step + n` for `n` more steps. An `nmax` that allows no step
returns without advancing and logs a warning; `nmax = 0` on a new solver
checks a deck without taking a step.

With AMR subcycling, a positive `StepControl(substep_cfl = ...)` checks each refined
level's rate after its stage RHS has refreshed the artificial coefficients.
If the substep size times that rate exceeds the limit, all ranks reject the
root step with `:substep_cfl` and use the same rollback policy. This is an
absolute CFL tripwire, independent of the requested `cfl`, rather than a
stability guarantee. The default is zero (disabled): accepted shock transients
can exceed the root CFL target within a stage, so the limit needs to be
qualified for the chosen case. A direct `step!` call reports the failure
without retrying. Every regrid check refreshes the artificial coefficients
before the next root timestep estimate, even when the layout stays the same
or the substep check is disabled.

For a periodic validity sweep during a long run, set
`StepControl(validity_interval = k)`. It inspects the state entering every
`k`th step; `run!` also validates the state on entry and at its return. The
default `0` avoids this full EOS sweep between endpoint checks.

## Choose what an invalid state does

`run!` validates the state on entry and at its return. Use
[`state_guard`](@ref) when every accepted state must be inspected, including
those between the endpoints; `validity_interval` is a lower-overhead periodic
alternative.

```julia
control = StepControl(validity = :permissive)
run!(solver, Q; tfinal = 0.5, nmax = 100_000,
     callback = state_guard(solver, Q; control = control))
```

`StepControl(validity = ...)` decides what a rejected state means.

| Mode | Effect |
|---|---|
| `:strict` (default) | raise [`SolverFailure`](@ref)`(:invalid_state)` |
| `:permissive` | accept the state and report what it contains |
| `:repair` | repair through the positivity failsafe, report the substitutions, reject the rest |

`:repair` also needs a positive `floor_ratio`, which is where its floors come
from. With a [`Nasa9Mixture`](@ref) it repairs the density and the composition
only, because the zero of that model's internal energy is a convention and
gives no scale for a floor. A guard raises from inside a callback, so a strict rejection is not
rolled back; the retryable checks remain the ones `run!` applies before a step.

Whether a given internal energy is admissible is asked of the equation of state,
not fixed by the integrator, because the gauge that places its zero belongs to
the model. A shock converging into a cold or near-vacuum ambient integrates
through cells an ideal gas calls inadmissible and still reaches the correct
answer, so such a run wants `:permissive`. A converged Noh run ends with six
of four hundred cells at negative internal energy, and the validation suite
bounds such runs at twelve.
[`setup`](@ref) applies the same policy to the initial state.

The validation runs on host storage only. With `Execution(storage = CuArray)` or
another device array it inspects nothing, so a state with negative internal
energy is accepted under `:strict` as well, and `run!` logs a warning once. The checks of
the density and the timestep before each step do run on a device.

A mass fraction is rejected only below `-species_band` or above
`1 + species_band`, with 0.05 as the default band. A captured species
interface is a few cells wide at any resolution and lies about 1% outside
[0, 1] under the artificial mass-fraction bound, and 5 to 7% at its worst with
the bound off; the band accepts the first, so a multicomponent run needs no
opt-out for its interfaces. The positivity failsafe clips a composition on the
same band, so a point the validation accepts is also left unchanged by the
repair. A zero band clips every negative partial density.

The equation of state rejects a light gas in a much heavier one at a smaller
undershoot, where the mixture gas constant vanishes: 0.028 for helium in SF₆.
`setup` warns when the band is wider than that limit.

## Read the completed state

Between steps, `Q` is current. Cached primitive arrays on `solver` still
correspond to the input of the final RK stage. Use state-query helpers such as
[`mixture_density`](@ref), [`velocity`](@ref), and [`mass_fraction`](@ref), or
call [`refresh_primitives!`](@ref) before reading `solver.rho`, `solver.p`, and
related arrays.
