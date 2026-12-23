# Calibration: the defaults and how to tune them

This file holds the calibrated defaults of the artificial-property and
compact-filter settings, and says which setting to change when a run
misbehaves. It is capped at 300 lines; the measurements are in
[CALIBRATION_APPENDIX.md](CALIBRATION_APPENDIX.md), one section per instrument.
`bench/artcal.jl` reproduces the one-dimensional results on the cases of
`test/cases.jl` that `test/validation.jl` guards, and `bench/tgv_energy.jl` the
Taylor-Green results.

## The defaults

```
ArtificialProperties(enabled = true,
          C_mu = 0.002, C_beta = 1.0, C_kappa = 0.01, C_D = 1.0, C_Y = 100,
          Y_tolerance = 1e-4, mu_sensor = :strain, beta_sensor = :strain,
          reduction = :sum, smoother = :gaussian, detector = :species_d8,
          species_flux = :partial_density)
Numerics(deriv = lele_d1_6(closures = :neutral3),
         filter = StateFilter(compact_filter(0.47, closures = :onesided);
                              interval = 1, cfl = 0.35, weighting = :none),
         cfl = 0.5, control = StepControl())
```

| Setting | Default | Status | Basis |
|---|---|---|---|
| `C_beta` | 1.0 | keep | Accuracy optimum near 0.4; 1.0 is a robustness margin and the one value viable under both detectors in the sweep ([battery](appendix/shocks.md#the-shock-battery)). |
| `C_kappa` | 0.01 | keep | The wall-heating trough under the default smoother sits at 0.01; the loss of spherical Noh at zero under `:compact` belonged to the origin's stiffness and is gone ([battery](appendix/shocks.md#the-shock-battery)). |
| `C_mu` | 0.002 | open (N4) | Inert in one dimension. Taylor-Green at Re = 1600 fits best at 0 at 64³ and 128³ and selects no positive value; the evidence for 0.002 is decaying turbulence under a different filter ([Taylor-Green](appendix/filter.md#taylor-green), [where 0.002 comes from](appendix/filter.md#c_mu-the-shear-viscosity)). |
| `C_D` | 1.0 | keep | The lowest value of a decade sweep that removes the lump of heavy gas behind a shocked interface, on the air/SF6 case and on the He/CO2 tube; the ringing changes little from 1 to 3 on both and at density ratio 100, while the width and the smooth deposit keep growing. It is the default under every detector; the `:delta4` measurements used 0.1. Under `:fickian` the interface pressure error grows with it ([C_D](appendix/shocks.md#c_d-the-species-diffusivity), [species-only split](appendix/shocks.md#the-species-only-split), [channels](appendix/shocks.md#the-partial-density-species-channel)). |
| `C_Y` | 100 | keep | At the default `C_D` the bound takes a third off a shocked 2h interface's worst excursion and more than half at Mach 3, for a fraction of a percent more steps; at Cook's `C_D = 0.01` it is what holds the interface inside the species band. Larger values hold it tighter at a few more steps ([C_Y](appendix/shocks.md#c_y-the-mass-fraction-bound)). |
| `Y_tolerance` | 1e-4 | keep | A dead band that restores the unbounded order on a smooth profile touching 0 or 1 ([battery](appendix/shocks.md#the-shock-battery)). |
| `mu_sensor`, `beta_sensor`, `reduction` | `:strain`, `:strain`, `:sum` | keep | The alternatives move no battery column past the fourth digit, or lose a converging geometry. The battery is one-dimensional and does not show that `:strain` damps resolved sound crossing marginally resolved vortices; `:gated_strain` does not, and is the setting for compressible turbulence, reshocked mixing layers and acoustics ([sensor fields](appendix/shocks.md#the-sensor-fields-and-the-compression-switch)). |
| `smoother` | `:gaussian` | keep | Runs 29% cheaper than `:compact` and keeps β\* continuous at a symmetry cell, for seven points of planar wall heating ([battery](appendix/shocks.md#the-shock-battery)). |
| `detector` | `:species_d8` | keep for the species fields, provisional elsewhere | `:d8` on the mass and mole fractions, δ⁴ on the other sensors. At `C_D = 1` it cuts the ringing at density ratio 100 from TV − 1 = 0.32 to 0.002 and the smooth-slab deposit 13 to 300-fold, with a volume-fraction width equal to δ⁴'s, for 4 to 8% of the right-hand side; single-species runs are unchanged ([species-only split](appendix/shocks.md#the-species-only-split), [interface width](appendix/shocks.md#interface-width-against-brill-olson-and-bokman)). `:d8` on every field improves six of seven battery columns, and the origin's ceiling, the reason it was not adopted, no longer separates the two ([battery](appendix/shocks.md#the-shock-battery)). |
| `species_flux` | `:partial_density` | keep | Holds a uniform (u, p, T) state to round-off on a Cartesian grid like `:bulk`, reproduces the Fickian roll-up of a shocked He/CO2 interface where `:bulk` damps it, and costs no more per right-hand side than `:fickian`, against `:bulk`'s 14% more ([channels](appendix/shocks.md#the-partial-density-species-channel)). At a contact with a temperature jump its drift of p and u is what its continuous model's volume flux calls for, as under `:bulk`, and a third of the Fickian drift ([contact](appendix/transport.md#the-contact-with-a-temperature-jump)). |
| `cfl` | 0.5 | keep | A converging shock and a resolved blast complete at 0.5 at a wall, an axis and a spherical origin; `StepControl(retries = 4)` stays the default at an `OriginBC` ([CFL](appendix/shocks.md#the-cfl-restriction-and-the-symmetry-cell)). |
| `StepControl.substep_cfl` | 0 (disabled) | opt-in | An absolute ceiling on refreshed refined-stage CFL, with collective rollback. Qualify a positive ceiling for the case; accepted startup transients can exceed the root target ([substep rates](appendix/amr.md#bencharchivesubstepratesjl-refreshed-refined-level-rates)). |
| `StepControl.validity` | `:strict` | keep | The species cases, the shock tubes and both examples pass strict; only a shock converging into a cold or near-vacuum ambient ends on cells of negative internal energy, which an ideal gas does not admit at any threshold, and those six cases opt out with bounded counts ([species band](appendix/transport.md#the-species-validity-band)). |
| `StepControl.species_band` | 0.05 | keep | A grid-scale species interface carries about 1% outside [0, 1] at every resolution under the mass-fraction bound and 5 to 7% at its worst without it; the band sits between the two, is also the threshold of the failsafe's composition clip, and is separate from the bound's dead band `Y_tolerance` ([species band](appendix/transport.md#the-species-validity-band)). |
| `interface_flux` | `:ghost` | keep | Leads the closure rows on every smooth interface row, inviscid and viscous, keeps the shock minima and conserves as they do, at 17 to 53% on the step. `:closure` remains for shock-dominated and Float32 runs, where the interface order does not show, and is required on a stretched grid, a cylindrical grid with θ resolved and a spherical grid, under `interface_rhs = :onesided` and for a user EOS at a viscous refined level ([ghost fluxes](appendix/amr.md#benchboundaryorderjl-gflux-the-divergence-through-interface-ends-from-ghost-fluxes)). |
| `level_interpolation_order` | `deriv`'s interior order + 2, at most 10; the interior order under `:closure` | keep | Under the closure rows the interface divergence binds before the shell, so C6 runs are unchanged and C8 and C10 read the same at 6, 8 and 10; the ghost path reads the shell at p − 1 and p − 2 and wants the two orders more ([interpolation order](appendix/amr.md#bencharchiveleveltransferjl-the-live-interpolation-order), [transfer order](appendix/walls.md#level-transfer-order)). |
| `deriv` closure rows | `:neutral3` | keep | Neutral at an inviscid slip wall, where the cascade rows grow a wall-normal velocity; the C6 rows carry a measured pseudospectral certificate ([certificates](appendix/walls.md#closure-certificates)). |
| `compact_filter` α | 0.47 | keep | Between 0.49, which fits Taylor-Green at 128³ and 256³, and 0.45, under which a shock through a refinement boundary carries 40 times less precursor noise; the stability edge is α = 0.49875 at full strength ([filter strength](appendix/shocks.md#the-filter-strength-on-the-battery), [Taylor-Green](appendix/filter.md#taylor-green)). |
| `compact_filter` closures | `:onesided` | keep | The cascade's F2 row caps every filtered wall at second order; the one-sided rows return the wall to the derivative closure's order and take 10 to 18 points off the planar Noh wall deficit, at two to three times the error on a reflection resolved over fewer than ten cells ([filter wall rows](appendix/walls.md#the-filters-wall-rows)). |
| `filter_interval` | 1 | keep | Redundant with α: the dissipation per unit time depends on the two only through (1 − 2α) / `filter_interval` ([filter dissipation](appendix/filter.md#the-filters-dissipation)). |
| `filter_cfl` | 0.35 | keep | Makes the filter's dissipation a rate, invariant to the CFL, to landing steps, to retries and to subcycling for steps at or below this CFL, a pass above it being at full strength, as on an acoustic-limited step at the default `cfl`; clears the battery at its production CFL numbers ([filter dissipation](appendix/filter.md#the-filters-dissipation)). |
| `filter_weighting` | `:none` | keep | The volume-weighted form conserves no better on a closed line, is 17 times less conservative at an axis or a pole, and moves the Noh wall deficit in opposite directions at the axis and the origin ([non-uniform volumes](appendix/filter.md#filtering-on-non-uniform-volumes)). |
| `NSCBCInflowBC` `beta_t` | 1 | keep | The full transverse share, with the transverse pressure gradient at min(β_t, M), admits an entering vortex with a third of the LODI error from η = 64 up, carries in a tenth of the LODI vorticity from a pulse leaving through the face, and is the only weight under which the imposed state follows its target through a transverse flow, the transverse velocity up to an outgoing acoustic wave's own rate; it reflects an oblique pulse at 0.093 of the incident amplitude against 0.047 at the outflow's Mach-number weight ([inflow transverse terms](appendix/walls.md#the-inflow-transverse-terms)). |
| `NSCBCOutflowBC` `beta_t` | −1 (local Mach) | keep | Least pulse reflection near the Mach number at Mach 0.1 and 0.3 (the LODI form reflects less at 0.5); a vortex leaves most cleanly at 1 − M at Mach 0.3 and 0.5 and at the Mach number at 0.1 ([inflow transverse terms](appendix/walls.md#the-inflow-transverse-terms)). |
| `C_sharpen` | 0 (off) | opt-in | The interface sharpening flux thins a shocked interface at density ratio 100 at a cost in ringing and steps, improves nothing at 1000, and its gate opens on the plateau extrema of a smooth slab, so it stays off until the localization is fixed ([sharpening flux](appendix/transport.md#the-interface-sharpening-flux)). |
| `ImplicitConduction` `step_rule`, `tolerance`, `rtol` | `:error`, 1e-3, 1e-8 | opt-in | The embedded estimate and Riot's fractional temperature change reach the same pulse error at the same Krylov work, so the rule without a per-field target is the default; the pair itself stays opt-in, single-patch and host-only ([additive pair](appendix/implicit.md#the-additive-pair-on-the-conduction)). |

Every constant above was fitted under `compact_filter(0.45)` applied at full
strength every step, and the four that could depend on it have been re-swept at
α = 0.49 and under `filter_cfl = 0.35` without moving, so they hold at the
default 0.47. For a strong shock the CFL
number sets stability more than any constant in the list.

## Which setting to change

Each entry gives the symptom, the setting to move and in which direction, and the
cost. The link is to the section holding the evidence.

- **A shock loses positivity at the spherical origin.** At the default CFL
  number or a smaller one a sharp-edged deposit with a radius below about nine
  spacings can do so: refine, widen the deposit or smooth its edge. A run at a
  larger CFL number is recovered by `StepControl(retries = 4)`, which `setup`
  takes for a problem with an `OriginBC` when the deck gives no `control`. Do
  not lower `C_beta` below 0.5 under `detector = :d8`
  ([CFL](appendix/shocks.md#the-cfl-restriction-and-the-symmetry-cell),
  [fold limits](appendix/walls.md#fold-order-and-geometry-limits)).
- **A resolved or smooth solution is over-dissipated.** Weaken the filter with
  `compact_filter(0.49)`, which fits at 128³ and at 256³. The filter is the
  sink, 37% of the Taylor-Green dissipation at 128³, and raising `C_mu` does not
  help ([Taylor-Green](appendix/filter.md#taylor-green)).
- **Noise runs ahead of a shock through a refinement boundary.** Strengthen the
  filter with `compact_filter(0.45)`, which carries 40 times less precursor
  noise than the default there
  ([filter strength](appendix/shocks.md#the-filter-strength-on-the-battery)).
- **Resolved content decays fast in the coarse cells of a stretched line or in
  the outer rings of a θ-resolved grid.** One filter rate serves a whole
  direction and the finest cell sets it. Cluster less, weaken the filter, or
  set `polar_truncation` on a cylindrical grid
  ([filter dissipation](appendix/filter.md#the-filters-dissipation)).
- **A smooth wave train or a contact is over-damped.** `C_beta = 0.5` keeps
  0.7% more Shu-Osher amplitude and an 18% narrower contact than the default;
  `detector = :d8` keeps 1.1% more
  amplitude ([battery](appendix/shocks.md#the-shock-battery)).
- **Lowering the CFL or writing output more often changes the solution.** Keep
  the default `filter_cfl = 0.35`, under which the filter's dissipation per unit
  time is invariant to the step. At `filter_cfl = 0` each pass dissipates a
  fixed amount, so more steps mean more dissipation
  ([filter dissipation](appendix/filter.md#the-filters-dissipation)).
- **A grid of high aspect ratio takes many small steps.** The scalar bulk
  viscosity sets the step from the finest direction. One coefficient per
  direction removes that penalty and makes vorticity in cold pre-shock gas, so
  it was measured and not adopted; the relaxed filter's weight is directional
  and carries no such penalty
  ([directional β\*](appendix/shocks.md#directional-bulk-viscosity)).
- **Mass fractions leave [0, 1] at a shocked interface.** The default `C_D`
  and `C_Y` hold a shocked interface two cells wide to half a percent outside
  the unit interval.
  Resolve the interface over 4h for about a tenth of a percent, or 8h for a
  clean profile, or raise `C_Y` at a few more steps; resolution, filter rows,
  detector, sensor field and CFL each move the excursion by a third at most,
  and a stronger filter raises it. Do not lower `C_D` toward Cook's 0.01
  without the bound
  ([C_Y](appendix/shocks.md#c_y-the-mass-fraction-bound)).
- **Mass fractions ring inside [0, 1] behind a shocked interface.** The
  bound is zero there, so `C_D` is the damping. Below the default `C_D = 1`
  a lump of the heavy gas separates from the light side of the interface;
  at the default a grid-scale trail remains, which `C_D = 3` cuts threefold
  at three more cells of shocked width. Raise `C_D` before widening the
  initial interface, under the default channel or `:bulk`, not under
  `:fickian`, whose pressure error grows with it
  ([C_D](appendix/shocks.md#c_d-the-species-diffusivity),
  [species-only split](appendix/shocks.md#the-species-only-split)).
- **A shocked species interface at a large density ratio rings, or an advected
  one drifts in pressure.** The pressure drift is the `:fickian` channel;
  the default and `:bulk` hold it to round-off. At a density ratio of 100 in
  one dimension the Fickian channel fails, and the default completes and
  rings no more than `:bulk`, whose ringing there depends on the filter
  strength
  ([channels](appendix/shocks.md#the-partial-density-species-channel),
  [battery](appendix/shocks.md#the-bulk-species-channel),
  [three dimensions](appendix/transport.md#the-bulk-species-channel-in-three-dimensions)).
- **A passive interface broadens faster than the species diffusivity explains.**
  The filter is the broadening: a passive interface more than doubles in width
  with D\* off, and the default `C_D` adds 2% to that width. Weaken the
  filter rather than `C_D` ([battery](appendix/shocks.md#the-shock-battery)).
- **Wall heating at a stagnation wall.** Keep the default filter closure rows,
  which took the planar Noh deficit down to 50% at N = 400; `detector = :d8`
  lowers it further at high CFL. Raising `C_kappa` does not reduce it under the
  default smoother, and the deficit does not converge away with resolution
  ([filter wall rows](appendix/walls.md#the-filters-wall-rows)).
- **A long inviscid run between slip walls grows a wall-normal velocity from
  nothing.** There are three causes. The `:cascade3` rows carry a slip-wall
  mode, and `:brady_livescu` grows more slowly under the default filter; use
  the default `:neutral3` rows for either, or physical viscosity. Under
  `:neutral3`, a contact a few cells wide beside the wall, with the light gas
  filling the domain, feeds the default filter's one-sided rows; resolve the
  contact, or use `SymmetryPlaneBC` for the wall beside it without a normal
  body force. `compact_filter(closures = :cascade)` damps the last, and the first
  except on a line clustered toward the wall or with a light gas against it, at
  the cost of a second-order wall and an eroded density peak there; do not pair
  it with `:brady_livescu`, which fails under it when the artificial bulk
  viscosity is active at the wall
  ([the mode](appendix/walls.md#constant-annihilation),
  [Brady–Livescu](appendix/walls.md#the-fifth-order-closure-search),
  [off the uniform state](appendix/walls.md#the-filtered-step-off-the-uniform-state)).
- **A slip wall limits the accuracy of a smooth run.** Replace `SlipWallBC()`
  with `SymmetryPlaneBC()` in a single unrefined, unstretched patch. The wall
  then carries no closure row and reads the interior order; the end node moves
  half a cell inside the plane
  ([symmetry plane](appendix/walls.md#the-face-centred-symmetry-plane)).
- **A run with same-level patches fails within its first steps.** The initial
  data has a discontinuity within one node of a shared patch plane, which the
  default ghost fluxes survive only with the artificial properties on, and
  `interface_flux = :closure` only with one-sided gradient rows; a shock from
  the interior crosses the plane without incident. Move the plane, resolve the
  discontinuity over a few cells, keep the artificial properties on, or set
  `interface_rhs = :onesided` with `interface_divergence = nothing` under the
  closure rows; a divergence source defeats the one-sided workaround ([ghost fluxes](appendix/amr.md#benchboundaryorderjl-gflux-the-divergence-through-interface-ends-from-ghost-fluxes),
  [interface divergence rows](appendix/amr.md#benchboundaryorderjl-idiv-the-interface-divergence-rows),
  [interface sensors](appendix/amr.md#bencharchiveinterfacesensorjl-the-sensors-and-the-filter-at-an-interface)).
- **A smooth patched or refined run is limited by its interfaces.** The
  closure rows hold an interface end to third or fourth order whatever the
  interior. Set `interface_flux = :ghost`: the inviscid and molecular fluxes
  then cross the interface through the interior stencil, and the level
  interpolation order rises by two with it
  ([ghost fluxes](appendix/amr.md#benchboundaryorderjl-gflux-the-divergence-through-interface-ends-from-ghost-fluxes)).
- **A deep nest develops species undershoot under global stepping.** Use
  subcycling, the demonstrated workaround. Level-aware filter trials trade
  improved layer behavior for larger smooth errors and remain benchmark-only;
  the production filter policy is unchanged
  ([level-aware filtering](appendix/amr.md#bencharchivelevelfilterjl-level-aware-filtering-under-global-stepping)).
- **A patched, refined or switching face needs a reflecting condition.**
  `SymmetryPlaneBC` is unavailable there; use `SlipWallBC()`, which carries the
  same flux contract at the cost of a closure row
  ([symmetry plane](appendix/walls.md#the-face-centred-symmetry-plane)).
- **A run on `:cascade4` derivative rows destabilizes at an inviscid wall.**
  Those rows need the F2 row the default filter closure removes, so pair them
  with `compact_filter(closures = :cascade)`. `:cascade3` and `:brady_livescu`
  take the default filter rows, the latter at viscous walls
  ([wall closures](appendix/walls.md#wall-closures-in-production)).
- **A wall that must carry more than third order, on a face that cannot be a
  symmetry plane.** Use C6 `:brady_livescu` under the default filter rows, which
  raises the smooth wall order from 3.17 to 5.88 and takes the singular planar
  Noh start at that case's CFL number, under a lower CFL ceiling than the
  default rows carry there. C8 `:brady_livescu` is not supported at a wall
  ([wall closures](appendix/walls.md#wall-closures-in-production)).
- **A wall solution loses its closure order once the artificial properties are
  on.** The detector reads a closed edge from the node-centred mirror of the
  interior, so a viscous or shear wall keeps its order. At an isothermal wall the
  internal energy is continued oddly in temperature about the wall's, and the
  artificial conductivity does not respond to the wall heat flux
  ([isothermal walls](appendix/walls.md#the-energy-sensor-at-an-isothermal-wall)).
  An inviscid slip wall is held at fourth order by the strain sensor's cusp, which
  `beta_sensor = :dilatation` removes
  ([sensor operators](appendix/walls.md#the-sensor-operators-at-walls)).
- **The wall order of a filtered smooth evolution is lower than the derivative
  closure's.** The filter's closure rows set it: the default one-sided rows read
  3.8 next to the wall where the cascade rows read 1.8, whatever the derivative
  closure
  ([evolution accuracy](appendix/walls.md#the-smooth-evolution-accuracy-matrix)).
- **A converging case fails below a CFL number rather than above one.** That is
  the filter, not a CFL restriction: under `filter_cfl = 0` a smaller step
  applies more passes per unit time. The default relaxation removes it
  ([filter dissipation](appendix/filter.md#the-filters-dissipation)).
- **The geometry ahead is unknown and a converging shock is possible.**
  `detector = :d8` improves most of the battery and both Cartesian ceilings;
  δ⁴ stays on the non-species sensors of the default because the four
  constants were fitted under it
  ([battery](appendix/shocks.md#the-shock-battery)).
- **The sensor phase is a large share of the step.** `compute_artificial!` is a
  quarter of the multicomponent right-hand side under the default `:gaussian`
  smoother, most of it the line solves that smooth one sensor per species.
  Cutting it means choosing a shared sensor over a per-species one, which is a
  numerics decision ([step cost](appendix/cost.md#operator-and-step-cost)).
- **The run ends on a state the EOS rejects.** A shock converging into a cold
  or near-vacuum ambient carries six to eight cells of negative internal energy
  for the whole run and still reaches the exact plateau; repairing those cells
  terminates the run. Use
  `validity = :permissive` with the default `floor_scope = :representable`, and
  bound the count in a guard
  ([CFL](appendix/shocks.md#the-cfl-restriction-and-the-symmetry-cell)).
- **A multicomponent run is rejected for negative species.** A mass fraction
  beyond `species_band` means the interface is no longer bounded:
  check that `C_Y` is on and that an interface meant to be resolved spans
  seven or more cells. Widening the band admits the failure rather than
  repairing it ([species band](appendix/transport.md#the-species-validity-band)).
- **A smooth run is suspected of an artificial-property error.**
  `ArtificialProperties(enabled = false)` skips the sensors and the coefficient
  calculation entirely. Taylor-Green at 128³ completes without them, which it
  does not without the filter
  ([Taylor-Green](appendix/filter.md#taylor-green)).
- **A published Cook-family parameter set is preferred to these constants.**
  `bench/artcal.jl brill2025` runs the set of Brill, Olson and Bokman, converted
  by the detector's factor of 240, through the battery; it completes every Noh
  geometry and its C_beta of 16.8 over-damps the converging plateaus
  ([battery](appendix/shocks.md#the-brill-2025-parameter-set)).
- **The ambient is cold.** κ\* is written as ρc/T_ion and is not singular in
  practice: the sound speed vanishes with the temperature at a floored cell.
  A cold ambient changes the count of cells the EOS calls inadmissible,
  since the precursor's negative internal energy is a fixed absolute amplitude
  ([battery](appendix/shocks.md#the-shock-battery)).
- **Sound decays where it crosses vortices.** Select `beta_sensor =
  :gated_strain`. The default strain sensor deposits bulk viscosity wherever
  vortices are marginally resolved, and it acts on the resolved sound too
  ([sensor fields](appendix/shocks.md#the-sensor-fields-and-the-compression-switch)).
- **A run at a curved coordinate singularity does not conserve under the
  filter.** Keep `filter_weighting = :none`. Neither form conserves on a closed
  line; the volume-weighted one is 17 times less conservative at an axis or a
  pole
  ([non-uniform volumes](appendix/filter.md#filtering-on-non-uniform-volumes)).
- **Float32 or device runs.** Keep the default closure rows. In Float32 the
  Brady-Livescu rows floor one derivative at 1e-3, an order of magnitude above
  the cascade, although a wall evolution floors at the same level under either
  closure
  ([wall closures](appendix/walls.md#wall-closures-in-production)).
- **A three-dimensional CFL number looks small next to the literature.**
  `max_rate` takes the acoustic rate as the Euclidean bound `c · sqrt(Σ 1/h_d²)`,
  the linear limit on an isotropic grid, where
  [Pyranda](https://github.com/LLNL/pyranda) counts the sound speed once and
  reads √3 times this one
  ([CFL](appendix/shocks.md#the-cfl-restriction-and-the-symmetry-cell)).

## Known limitations of the calibration

- The compact filter holds the solver together, and every constant above is
  conditional on it; its α was fitted on Taylor-Green at `C_mu = 0.002`, so
  the two fits are joint
  ([Taylor-Green](appendix/filter.md#taylor-green)).
- `C_mu` is active but not fitted: Taylor-Green selects no positive value, and
  a fit needs a case with an unresolved cascade under the default filter
  ([Taylor-Green](appendix/filter.md#taylor-green)); the decision is
  roadmap N4.
- At two species the per-species sensor machinery is a measurable no-op, and
  the species constants earn their cost only at three or more
  ([battery](appendix/shocks.md#the-shock-battery)).
- The sweeps that chose between the detectors, the smoothers and the values of
  `C_beta` read a CFL ceiling at the spherical origin that belonged to the
  discretization of the artificial bulk stress there and is gone; the defaults
  were not refitted without it
  ([the origin's stiffness](appendix/shocks.md#the-origins-diffusive-stiffness)).
- `filter_state!` is not conservative on non-Cartesian metrics under either
  weighting
  ([non-uniform volumes](appendix/filter.md#filtering-on-non-uniform-volumes)).
