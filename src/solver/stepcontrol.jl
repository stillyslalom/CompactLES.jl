# Timestep control policy: floors, prediction, and recovery.
#
# Separated from timestep_rk.jl only because `Solver` carries a `StepControl` field
# and therefore has to see the type first. The logic that needs a Solver,
# `predicted_dt` and `run!`, stays with the integrator.

# When the artificial properties do not stabilize a strong shock, the state
# loses positivity, the diffusive term in the CFL rate rises, and `dt`
# collapses. Without these checks, the step counter can continue increasing
# while simulated time advances negligibly.
#
# --- Observed collapse -------------------------------------------------------
#
# `compute_dt` uses the previous step's artificial coefficients, so a forming
# shock is initially measured with coefficients one step out of date. Linear
# rate extrapolation (`predict` below) was implemented to test whether this lag
# causes the collapse. It does not. For Noh at nu=1, N=400, and cfl=0.3, failure
# occurs at step 175 without lookahead and step 179 with three-step lookahead;
# thirty-step lookahead postpones failure by 25 steps. The measured trace is:
#
#     step   25  dt=2.1e-4  rate=1418   rho_min=0.951
#     step   75  dt=1.8e-4  rate=1633   rho_min=0.798
#     step  125  dt=1.8e-4  rate=1718   rho_min=0.398
#     step  175  dt=4.8e-5  rate=1.5e4  rho_min=0.252   <- and then negative
#
# The exact pre-shock density is 1. The computed density is 5% low by step 25
# and 60% low by step 125 while `dt` and the rate remain nearly constant.
# Positivity fails near step 175, after which the rate rises sharply. The
# timestep collapse therefore follows the first measurable state error by
# about 150 steps. The damage was done on the first step: the trace is a run
# whose first step was sized before any artificial coefficient existed, and
# with `run!` evaluating the right-hand side once before that step (the
# priming in runloop.jl) the same configuration completes at cfl 0.9.
#
# The four mechanisms address different parts of this sequence:
#
#   1. The floors and positivity check raise a diagnosed exception about 150
#      steps earlier than a `dt`-only test. They are enabled by default.
#   2. The predictor is retained, off by default, with the measurement above
#      recorded to prevent duplicate work. It changes the step sequence of
#      stable runs without a measured benefit.
#   3. Retry restores a savepoint, with the coefficient arrays banked beside
#      it, and lowers the CFL. Spherical Noh from cfl 2.0 rolls back once
#      from the origin's excursion near t = 0.39 and completes at 1.0 in 160
#      steps with plateau 0.9782 of exact, where the fixed cfl 0.15 run takes
#      1077 steps for 0.9781.
#   4. The state floor repairs the state, where the first three detect failure,
#      and is disabled by default. The first three mechanisms read reduced
#      scalars. `bench/archive/nohprobe.jl` measured six to eight interior cells with
#      negative internal energy moving with the front throughout Noh runs that
#      otherwise complete and pass their guards. `primitives!` floors `T_ion`
#      at 1e-300 where `e <= 0`, while the positivity check reads density, which
#      remains positive. `floor_ratio` counts and optionally repairs those
#      cells. See `apply_positivity_floor!`.
#
# --- Repair scope ------------------------------------------------------------
#
# Those negative-e cells are not a rounding artifact, and repairing them is not
# cheap. Over the complete Noh nu=1 validation case at cfl 0.15, which takes 3724
# steps and returns a plateau of 3.997 against the exact 4, the state carries
# 24991 cell-steps of e < 0, peaking at 8 cells at once and reaching -718 e0.
# Total energy density and mixture density stay positive at every cell of every
# step. The cells sit ahead of the shock front in an odd-even pattern that
# travels with it (bench/archive/shockfoot.jl), and the scheme remains stable there for
# the whole run.
#
# Raising e above zero requires 5% velocity damping on the worst cell after
# a single step (-337 e0; the next four need 0.7%, 0.08%, 0.05%, 0.02%). Applied
# every step it removes 1.5e-4 of the total momentum on step 1, produces cells
# of negative *total* energy by step 4 that the unrepaired trajectory never
# produces, and the run then fails at step 18 with :dt_collapse. Raising E
# and damping the velocity are the same order of intervention, about 11%
# of that cell's energy, so the cost belongs to the case, not to the choice of
# repair.
#
# These measurements determine `floor_scope`. The default repairs only states
# whose total energy is below `ρ * e_floor`; no such state occurs in this
# case. It still counts negative internal energy for reporting.
# `:internal_energy` additionally repairs those cells when a bounded trajectory
# is required despite the measured change to the solution.
#
# These checks do not detect a run that completes with a wrong answer. Noh
# nu=1 at cfl=0.5 reaches t_final without tripping anything and returns a
# plateau 2% of the exact value. Floors detect the specified invalid states,
# not general solution error.

"""
Planck time in seconds, the unconditional failsafe floor on `dt`. `check_step`
rejects any step not strictly greater than it whatever the rest of a
[`StepControl`](@ref) specifies, so for a calculation expressed in physical units a
step this small ends the run as numerical collapse.

The comparison is made against `dt` in whatever units the calculation carries.
In a nondimensional calculation 5.4e-44 is a numerical failsafe, not a
physical scale, and a calculation whose meaningful timestep is of comparable
magnitude cannot run at all: `dt_min` raises the floor and nothing lowers it,
so such a problem has to be rescaled.
"""
const PLANCK_TIME = 5.391247e-44

"""
    StepControl(; kwargs...)
    StepControl(base::StepControl; kwargs...)

Policy for how [`run!`](@ref) chooses, floors, and recovers a timestep. The
second form copies `base` with the given keywords replaced.

## Prediction

Both prediction controls are disabled by default because they change the step
sequence and did not prevent failure in the measurements recorded at the top of
this file.

- `predict = 0.0`: steps of linear extrapolation of the CFL rate, compensating
  for `compute_dt` seeing the artificial coefficients one step late. The
  extrapolation is one-sided and only ever raises the rate, so it can shorten a
  step but never lengthen one. Measured: no lookahead between 0 and 30 steps
  prevents the Noh failure at cfl = 0.3.
- `max_growth = 0.0`: largest multiple of the previous step that `dt` may take;
  0 disables the cap, and a nonzero value must be at least 1. A value of 1.05
  delayed the same failure from step 175 to 186 but did not prevent it.

## Landing on a scheduled instant

- `landing_steps = 2`: how many steps ahead of a scheduled callback time
  ([`AtTime`](@ref), [`EveryTime`](@ref)) `run!` may start shortening the step
  to end a step at that instant. The remaining interval is divided into
  equal steps, with no step below `dt/2`. A value of 1 applies a hard clip and
  can produce an arbitrarily small step immediately before an output time.
  Larger values distribute the adjustment over more steps while operating
  farther below the CFL limit. A value below 1 is rejected at construction.
  `tfinal` always uses a hard clip.

## Floors

- `dt_min = 0.0`: absolute floor on `dt`; 0 disables it. The unconditional
  internal `PLANCK_TIME` floor and the relative floor below apply either way.
- `dt_min_ratio = 1e-8`: floor relative to the largest `dt` taken so far in
  the current `run!` call; 0 disables it. This detects collapse without prior
  knowledge of the problem's units or scales. Physical variation in `dt` is
  generally a few orders of magnitude, whereas a collapse spans ten or more in
  the measured cases. A rollback resets the reference, so after a retry the
  floor measures the replacement trajectory alone.

## Recovery

- `retries = 0`: number of times to roll back to the last savepoint and retry
  with a reduced CFL; 0 disables recovery. Spherical Noh from `cfl = 2.0`
  recovers at 1.0 through the origin's excursion; the planar, cylindrical and
  spherical cases complete from 0.9 without a retry.
- `cfl_backoff = 0.5`: multiplier applied to the solver's current CFL on each
  retry, so successive retries compound. It must lie in (0, 1).
- `savepoint_interval = 25`: steps between savepoints, counted on the solver's
  step number. The savepoint costs one extra state array and is allocated only
  when `retries > 0`; a value of 0 or less leaves the state on entry to `run!`
  as the only rollback target.

A rollback restores, from the savepoint, the conserved state, the artificial
coefficient arrays, the coarse–fine corrections a refined run holds back,
`solver.t` and `solver.step`, and calls [`rewind!`](@ref) on the trigger and
the effect of every [`Callback`](@ref), which re-arms the built-in triggers
and drops the frames a [`FieldWriter`](@ref) wrote after the savepoint. It lowers
`solver.cfl` and zeroes `dt_prev` and `rate_prev`.
It does not restore `solver.floor_tally`, the wall-clock counters, the
counts of a [`StateGuard`](@ref), or state an effect keeps elsewhere without
a `rewind!` method; these include the abandoned steps. Callbacks run only after a step
has completed, so a step that fails does not run them, but the steps between
the savepoint and the failure have run theirs, and those are the effects the
rewind reverses. A regrid that changes the layout replaces the savepoint, so a
rollback never crosses one. With `retries > 0`, a regrid check that is due on a
state with a non-finite rate or a density that is not positive waits until the
rollback has replaced that state.

Rollback can recover an abrupt failure caused by an excessive initial CFL. It
does not recover gradual degradation when the most recent savepoint itself
contains a loss of positivity. Such cases require a lower initial CFL, a larger
`savepoint_interval` that places the savepoint earlier in the trajectory, or the
state floor below.

## The positivity failsafe

- `floor_ratio = 0.0`: inspect the conserved state after every completed step
  and repair it where it has left the physical state space; 0 disables the
  failsafe entirely. The two floors are derived from the state entering
  [`run!`](@ref), as `floor_ratio` times its global minimum mixture density and
  its global minimum internal energy, so the setting carries no units and needs
  no advance knowledge of the problem's scales, on the same reasoning as
  `dt_min_ratio` above. A [`Nasa9Mixture`](@ref) gets no internal-energy floor:
  its enthalpy reference decides where the energy is zero, and valid cold gas
  lies below that. The failsafe then repairs density and composition, and a
  point whose energy the model cannot invert is left to the state validation.
  For a [`StiffenedGas`](@ref) the energy floor is present and has no effect,
  since every physical state has an energy above `p_inf / rho`.
- `floor_scope = :representable`: how much of that state space to insist on.
  `:representable` repairs a mixture density below the floor and a total energy
  density below it, and *counts* internal energy below the floor without
  touching it. `:internal_energy` additionally repairs the internal energy, by
  the velocity damping `apply_positivity_floor!` describes.

The distinction rests on measurement; the comment at the top of
`stepcontrol.jl` carries the numbers. Negative internal energy is a persistent
feature of converging-shock runs that complete and pass their guards, where
density and total energy stay positive throughout; repairing it every step is a
percent-level intervention that terminates such a run. `:representable`
therefore makes an existing calculation observable without changing it, while
`:internal_energy` suits sweeps and development runs where the goal is a bounded
run, not a faithful trajectory.

Under either scope, every firing is counted in `solver.floor_tally`
([`FloorTally`](@ref)) and reported. Enabling the failsafe removes
`:negative_density` as a route to [`SolverFailure`](@ref), since the density
that check reads can no longer reach zero; `:dt_collapse` and `:nonfinite` still
terminate a diverging run after the corresponding threshold is crossed. The
repair changes states produced by the scheme but does not change the scheme.

## State validity

- `validity = :strict`: what a state validation does about a state it rejects.
  The validation itself is [`state_report`](@ref), a collective sweep of the
  conserved state applied by [`setup`](@ref) to the initial state and by
  [`state_guard`](@ref) to accepted states during a run. The three modes differ
  only in the response, not in what the sweep inspects.

  - `:strict` raises [`SolverFailure`](@ref)`(:invalid_state)` for any point the
    sweep rejects: a non-finite conserved value, a nonpositive mixture density,
    a mass fraction below `-species_band` or above `1 + species_band`, or a
    point the EOS places outside its thermodynamic domain.
  - `:permissive` accepts the state and reports what it contains. A shock
    converging into a cold or near-vacuum ambient integrates through cells of
    negative internal energy for the length of a run that reaches the correct
    answer; such a run selects this mode explicitly and bounds the count.
  - `:repair` applies the positivity failsafe above to the state first, reports
    the substitutions it made, and then rejects whatever the repair could not
    fix. It requires `floor_ratio > 0`, since that is where the repair and its
    floors live, and the construction fails without it.

  The verdict rests on reduced counts, so it is identical on every rank and a
  rejection is raised everywhere at once rather than on the rank that saw it.
  The sweep runs on host storage only: on a device it inspects nothing, every
  mode accepts the state, and `run!` warns unless the mode is `:permissive`
  and `validity_interval` is zero.

- `species_band = 0.05`: how far outside [0, 1] a mass fraction may fall before
  the validation counts the point and the positivity failsafe clips its
  composition; a point inside the band is accepted and left unchanged by
  both. The upper side matters from three species on, where the excess of one
  species can be shared among partners that each stay above `-species_band`.
  A captured species interface is a few cells wide at any resolution, and
  after the filter and the Runge–Kutta stages its mass fractions lie outside
  [0, 1] by an amount that does not decrease under refinement: about 1% at a
  shocked or grid-scale interface with the default artificial mass-fraction
  bound, and 5–7% at its worst with the bound disabled. The band lies above
  every bounded excursion measured, so a bounded interface passes, and below
  the unbounded peak. It is separate from the bound's own dead band
  `ArtificialProperties.Y_tolerance`, which is 500 times smaller. `0` rejects,
  and the failsafe clips, any negative mass fraction. With gas constants in a
  ratio r, the mixture gas constant is negative for a light-gas mass fraction
  below `-1/(r - 1)`, which the EOS rejects whatever the band; [`setup`](@ref)
  warns when the band is wider than that.

- `validity_interval = 0`: how often [`run!`](@ref) validates the state entering
  a step, in steps, with 0 checking none of them. The state entering `run!` and
  the state it returns are validated whatever this is set to. A rejection at any
  of the three points is a [`SolverFailure`](@ref) delivered to the same
  rollback the step checks use, so `retries` recovers from it and the endpoint
  check cannot bypass that recovery. The sweep is serial over the interior and
  calls the EOS at every point, which is why the per-step check is off by
  default rather than merely cheap. A positive interval also validates the
  state every regrid check leaves, whatever the step, since a new tile's
  state is interpolated and no step has produced it; that rejection raises
  without a rollback, the savepoint having the old layout. Under `:strict`
  it also validates, on the same steps as the state entering them, the state
  of every refined-level substep of a subcycled hierarchy, of which only the
  last survives into the state the step returns; that rejection takes the
  rollback. A [`StateGuard`](@ref) sees neither.

## Refreshed substeps

- `substep_cfl = 0.0`: maximum CFL allowed after a refined level refreshes its
  artificial coefficients at an RK stage. The check covers every substep of a
  subcycled hierarchy and routes a violation through `run!`'s rollback path;
  it is an absolute tripwire, independent of the root CFL. Set it to `0` to
  disable the check, the default because a transient refreshed rate by itself
  does not establish a stability ceiling.

The validation applies no universal internal-energy positivity test. Whether
`e < 0` is a failure depends on the enthalpy gauge and the domain of the model,
so the question is put to the EOS through `state_admissibility`.

## What a repair promises

The two mechanisms have different postconditions, and the difference is the
reason `:representable` cannot stand in for validation:

- `:representable` repair does not guarantee strict admissibility. It restores a
  state the solver can represent: partial densities nonnegative, mixture density
  at or above `rho_floor`, and total energy at or above `ρ * e_floor`. Where it
  acts on the energy it leaves the internal energy exactly at `e_floor` with the
  momentum untouched, but it does not act on a point whose total energy already
  clears that bound, so such a point can return with an internal energy still
  below the floor. Raising a density toward the floor at fixed momentum and
  total energy strictly increases the internal energy density `E − |m|²/(2ρ)`,
  so the repair never deepens the deficit it leaves; a point whose density was
  nonpositive carries no internal energy to preserve, and what it receives is a
  substitution rather than a repair.
- Strict validation must therefore reject whatever the repair leaves. `:repair`
  runs the failsafe and then puts the resulting state back through the same
  verdict, so a residual violation is a rejection and not a silent pass.
- `:internal_energy` carries the stronger postcondition: every point it touches
  returns with an internal energy at or above `e_floor`. It reaches that by
  damping the velocity at fixed total energy, or by raising the total energy
  where there is no kinetic energy left to convert. Each branch conserves one of
  momentum and energy exactly and tallies its change to the other, so the cost
  of the stronger guarantee is reported rather than absorbed.
"""
Base.@kwdef struct StepControl
    predict::Float64 = 0.0
    max_growth::Float64 = 0.0
    landing_steps::Int = 2
    dt_min::Float64 = 0.0
    dt_min_ratio::Float64 = 1e-8
    retries::Int = 0
    cfl_backoff::Float64 = 0.5
    savepoint_interval::Int = 25
    floor_ratio::Float64 = 0.0
    floor_scope::Symbol = :representable
    validity::Symbol = :strict
    species_band::Float64 = 0.05
    validity_interval::Int = 0
    substep_cfl::Float64 = 0.0
    # `landing_steps = 0` does not disable the shortening. The gap clip
    # is the same expression, so a scheduled instant would be overshot and its
    # trigger would fire late.
    function StepControl(predict, max_growth, landing_steps, dt_min, dt_min_ratio,
                         retries, cfl_backoff, savepoint_interval, floor_ratio,
                         floor_scope, validity, species_band, validity_interval,
                         substep_cfl)
        landing_steps >= 1 ||
            throw(ArgumentError("StepControl: landing_steps must be >= 1 " *
                                "(1 is a hard clip onto the scheduled time)"))
        isfinite(predict) && predict >= 0 ||
            throw(ArgumentError("StepControl: predict must be finite and >= 0 " *
                                "(0 disables the extrapolation), got $predict"))
        # A cap below one shrinks every step against the previous one, so the
        # step decays geometrically until a floor ends the run.
        isfinite(max_growth) && (max_growth == 0 || max_growth >= 1) ||
            throw(ArgumentError("StepControl: max_growth must be 0 (off) or a " *
                                "finite factor >= 1, got $max_growth"))
        isfinite(dt_min) && dt_min >= 0 ||
            throw(ArgumentError("StepControl: dt_min must be finite and >= 0 " *
                                "(0 disables the floor), got $dt_min"))
        0 <= dt_min_ratio < 1 ||
            throw(ArgumentError("StepControl: dt_min_ratio must be in [0, 1) " *
                                "(0 disables the floor), got $dt_min_ratio"))
        retries >= 0 ||
            throw(ArgumentError("StepControl: retries must be >= 0 " *
                                "(0 disables recovery), got $retries"))
        0 < cfl_backoff < 1 ||
            throw(ArgumentError("StepControl: cfl_backoff must be in (0, 1), " *
                                "got $cfl_backoff"))
        # An upper bound as well as a lower one. The floors are fractions of the
        # initial minima, so a ratio at or above 1 would floor the state at its
        # own starting minimum, clamping the physics along with the failure.
        0 <= floor_ratio < 1 ||
            throw(ArgumentError("StepControl: floor_ratio must be in [0, 1), " *
                                "got $floor_ratio"))
        floor_scope in (:representable, :internal_energy) ||
            throw(ArgumentError("StepControl: floor_scope must be :representable " *
                                "or :internal_energy, got :$floor_scope"))
        validity in (:strict, :permissive, :repair) ||
            throw(ArgumentError("StepControl: validity must be :strict, " *
                                ":permissive or :repair, got :$validity"))
        # The repair mode has nothing to repair with otherwise: the floors are
        # derived from `floor_ratio`, and a zero ratio disables them.
        validity === :repair && floor_ratio <= 0 &&
            throw(ArgumentError("StepControl: validity = :repair requires a " *
                                "positive floor_ratio"))
        0 <= species_band < 1 ||
            throw(ArgumentError("StepControl: species_band must be in [0, 1), " *
                                "got $species_band"))
        validity_interval >= 0 ||
            throw(ArgumentError("StepControl: validity_interval must be >= 0, " *
                                "got $validity_interval"))
        isfinite(substep_cfl) && substep_cfl >= 0 ||
            throw(ArgumentError("StepControl: substep_cfl must be finite and non-negative, " *
                                "got $substep_cfl"))
        new(predict, max_growth, landing_steps, dt_min, dt_min_ratio,
            retries, cfl_backoff, savepoint_interval, floor_ratio, floor_scope,
            validity, species_band, validity_interval, substep_cfl)
    end
end

StepControl(base::StepControl; kw...) = _with(base, kw)

"""
Running count of what the positivity failsafe has seen and repaired, carried on
the solver as `floor_tally` and accumulated over every [`run!`](@ref) call.

- `steps`: steps on which the failsafe detected or repaired at least one cell.
- `cells`: repaired cells, summed over steps and ranks. A cell repaired on
  twenty steps counts twenty times. On a refined run a parent node under a child
  is a cell of its own here and in `low_energy`.
- `low_energy`: cells *observed* carrying internal energy below the floor,
  counted the same way. Under `floor_scope = :representable` these are not
  repaired, so on a run whose density and total energy stay positive it and
  `steps` are the only fields that move.
- `mass`: mixture mass added by the density floor.
- `energy`: total energy added, contributed only by the branch that cannot damp
  the velocity because there is no kinetic energy left to convert.
- `momentum`: momentum magnitude removed by the velocity damping.
- `species`: the change of each species' mass, from the clip of a negative
  partial density and the rescale of the others, which conserves the mixture
  mass and not the species masses, and from the density floor, whose share
  is `mass`. Empty until the failsafe first fires.

The physical quantities are volume-weighted on the same convention as
[`volume_integral`](@ref), so each is directly comparable with the integral of
the field it perturbs. On a refined run that includes the zero weight of a
covered parent node and of a child's two nodes nearest a coarse-fine face; the
correction `volume_integral` adds beside such a face is not tallied. All seven
are global: `run!` reduces the per-step tally across the communicator before
accumulating it here. Every field stays zero under the default
`StepControl(floor_ratio = 0)`.
"""
mutable struct FloorTally
    steps::Int
    cells::Int
    low_energy::Int
    mass::Float64
    energy::Float64
    momentum::Float64
    species::Vector{Float64}
end

FloorTally() = FloorTally(0, 0, 0, 0.0, 0.0, 0.0, Float64[])

"""
What one sweep of [`state_report`](@ref) found in a conserved state. All counts
are points, summed over patches and reduced across the communicator, so every
rank holds the same report and a verdict taken from it is collective.

- `points`: interior points inspected.
- `nonfinite`, `negative_density`, `negative_species`: points carrying
  `STATE_NONFINITE`, `STATE_NEGATIVE_DENSITY`, and `STATE_NEGATIVE_SPECIES`.
  The last counts a mass fraction below `-species_band` or above
  `1 + species_band` (a [`StepControl`](@ref) field), not every excursion a
  filtered interface leaves.
- `inadmissible`, `unrecoverable`, `extrapolated`: points the EOS flagged
  through `state_admissibility`. A point with a nonpositive mixture density is
  not put to the EOS, since its internal energy cannot be formed. Extrapolated
  is informational on its own; a model that treats leaving its data as a
  failure, as `Nasa9Mixture(extrapolate = :missing)` does, marks the point
  inadmissible as well.
- `rho_min`, `e_min`: the smallest mixture density and specific internal energy
  found, the two scales the positivity failsafe floors against. `e_min` is
  `Inf` when no point had a positive density.

A report with every count at zero describes a valid state; [`state_valid`](@ref)
is that test. Counts are independent, so one point can raise several of them.
"""
struct StateReport
    points::Int
    nonfinite::Int
    negative_density::Int
    negative_species::Int
    inadmissible::Int
    unrecoverable::Int
    extrapolated::Int
    rho_min::Float64
    e_min::Float64
end

StateReport() = StateReport(0, 0, 0, 0, 0, 0, 0, Inf, Inf)

"""
    state_valid(report) -> Bool

Whether [`state_report`](@ref) found nothing to reject. Extrapolation is not by
itself a rejection: evaluating outside the range the data covers is what an
extrapolation policy is for, and whether it is acceptable is the model's to
declare. `Nasa9Mixture(extrapolate = :missing)` declares that it is not, and
reports such a point as inadmissible as well as extrapolated, which this
rejects. The extrapolated count is carried either way.
"""
state_valid(r::StateReport) =
    r.nonfinite == 0 && r.negative_density == 0 && r.negative_species == 0 &&
    r.inadmissible == 0 && r.unrecoverable == 0

function Base.show(io::IO, r::StateReport)
    print(io, "StateReport(", r.points, " points")
    for (name, count) in (("nonfinite", r.nonfinite),
                          ("negative density", r.negative_density),
                          ("negative species", r.negative_species),
                          ("inadmissible", r.inadmissible),
                          ("unrecoverable", r.unrecoverable),
                          ("extrapolated", r.extrapolated))
        count > 0 && print(io, ", ", count, " ", name)
    end
    print(io, "; rho_min = ", r.rho_min, ", e_min = ", r.e_min, ")")
end

"""
    SolverFailure

Thrown by [`run!`](@ref) when the timestep or the state fails a
[`StepControl`](@ref) check and no retries remain. `reason` is one of
`:nonfinite`, `:planck`, `:dt_min`, `:dt_collapse`, `:negative_density`,
`:invalid_state` (a state the validation rejected under `StepControl.validity`),
`:transport_domain` (neutral diffusion outside its source domain; a strict,
collective rejection independent of validity policy and without retries),
`:substep_cfl` (a refreshed refined-level coefficient field exceeded
`StepControl.substep_cfl`; recoverable through the same savepoint path),
`:implicit_solve` (an interval the implicit conduction could not cover within
its attempts, or entered in an invalid state; recoverable through the same path),
or `:no_progress` (a step the solver's clock cannot represent as an advance;
a retry cannot help, so the CFL hint below does not fire for it). The
remaining fields record the state the check rejected: `step`, `t`, `dt`, `cfl`,
and a `detail` string describing the failure, which `showerror` prints below the
summary line.
"""
struct SolverFailure <: Exception
    reason::Symbol
    step::Int
    t::Float64
    dt::Float64
    cfl::Float64
    detail::String
end

function Base.showerror(io::IO, e::SolverFailure)
    print(io, "SolverFailure(:", e.reason, ") at step ", e.step,
          ", t = ", e.t, ", dt = ", e.dt, ", cfl = ", e.cfl, "\n  ", e.detail)
    if e.reason in (:dt_collapse, :dt_min, :planck, :negative_density)
        print(io, "\n  One possible cause is loss of positivity near a strong shock. ",
                  "`StepControl(retries = 4)`\n  restores a savepoint and lowers ",
                  "the CFL after this failure, while retaining the initial CFL ",
                  "after\n  a successful startup.")
    elseif e.reason === :invalid_state
        print(io, "\n  `StepControl(validity = :permissive)` accepts and reports ",
                  "such a state instead,\n  which converging-shock cases require; ",
                  "`validity = :repair` with a positive floor_ratio\n  repairs ",
                  "what the positivity failsafe covers first. Both are documented ",
                  "under\n  StepControl.")
    end
end

"""
In-memory rollback point: the conserved state, the artificial coefficient
arrays, the held-back coarse-fine corrections and the clock that go with it.
`Q` is a private copy of the conserved array, which [`run!`](@ref) allocates
when `StepControl.retries > 0` and refreshes in place at each savepoint; `art`
holds copies of μ\\*, β\\*, κ\\* and the D\\* of every patch as the last
right-hand-side evaluation left them, the arrays `max_rate` sizes the next step
from, so that a retry's first step is sized as a restart from a checkpoint of
the same instant would be; `held` is a copy of the corrections a refined run's
positivity guard had still to apply to `Q` (reflux.jl), without which a retry
loses that mass or adds the abandoned trajectory's; `t` and `step` are the
solver clock at the moment of that copy.

The CFL is excluded because reductions to it must persist across rollbacks and
compound across retries; it remains on the solver when this state is restored.
"""
mutable struct Savepoint{A}
    Q::A
    art::Vector{Vector{Any}}
    held::Vector{HeldCorrections}
    t::Float64
    step::Int
    guard::Int   # step at or below which `run!`'s periodic re-banking is
                 # suppressed after a rollback; -1 when none
end

"""
    check_step(control, dt, rho_min, dt_seen, step, t, cfl) -> Union{Nothing,SolverFailure}

Apply the floors and the positivity check to a proposed step. `dt` is the step
about to be taken, `rho_min` the global minimum mixture density and `dt_seen`
the largest `dt` this run has taken so far; `step`, `t` and `cfl` are recorded
on the returned [`SolverFailure`](@ref) and are not tested. Returns `nothing`
when the step is acceptable.

Pure: the caller decides whether to throw or to retry. Not collective either,
but every argument is a reduced quantity or advances identically on all ranks
(`rho_min` and the rate behind `dt` come from the collective in
[`max_rate`](@ref)), so the verdict agrees across the communicator and
[`run!`](@ref) can roll back on it without deadlocking.
"""
function check_step(control::StepControl, dt, rho_min, dt_seen, step, t, cfl)
    fail(reason, detail) = SolverFailure(reason, step, t, dt, cfl, detail)
    isfinite(dt) ||
        return fail(:nonfinite, "timestep is $dt; the state has gone non-finite")
    # `primitives!` substitutes finite values where the density is NaN, so the
    # timestep above can be finite in a state that is not.
    isfinite(rho_min) ||
        return fail(:nonfinite, "minimum mixture density is $rho_min; the state " *
                                "has gone non-finite")
    rho_min > 0 ||
        return fail(:negative_density,
                    "minimum mixture density is $rho_min; the state is unphysical " *
                    "and primitives! is substituting placeholders for it")
    dt > PLANCK_TIME ||
        return fail(:planck, "timestep is below the Planck time ($PLANCK_TIME)")
    dt >= control.dt_min ||
        return fail(:dt_min, "timestep is below the configured dt_min " *
                             "($(control.dt_min))")
    if control.dt_min_ratio > 0 && dt_seen > 0
        dt >= control.dt_min_ratio * dt_seen ||
            return fail(:dt_collapse,
                        "timestep has collapsed to $(dt / dt_seen) of the largest " *
                        "seen this run ($dt_seen)")
    end
    return nothing
end

"""
    check_validity(control, report, stage, step, t, dt, cfl)
        -> Union{Nothing,SolverFailure}

Apply `control.validity` to a [`StateReport`](@ref) and return the failure it
calls for, or `nothing`. `stage` names what was inspected, for the message
only; `step`, `t`, `dt` and `cfl` are recorded on the failure and are not
tested.

`:permissive` never fails. `:strict` and `:repair` fail on any rejected point,
the difference between them being that a caller in `:repair` mode has already
applied the positivity failsafe, so what reaches here is what the repair could
not fix.

Pure, and not collective, but every count in `report` is already reduced, so the
verdict agrees across the communicator and a caller may raise on it without
deadlocking. This is the same property [`check_step`](@ref) relies on.
"""
function check_validity(control::StepControl, report::StateReport, stage,
                        step, t, dt, cfl)
    control.validity === :permissive && return nothing
    state_valid(report) && return nothing
    return SolverFailure(:invalid_state, step, t, dt, cfl,
                         "$stage rejected under validity = :$(control.validity): " *
                         "$report")
end
