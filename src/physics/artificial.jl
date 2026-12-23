# Cook-style artificial fluid properties (Cook, Phys. Fluids 2007,
# https://doi.org/10.1063/1.2728937), including artificial species diffusivity
# for multicomponent mixing and the later Cook (2009) dilatation sensor and
# enthalpy flux (https://doi.org/10.1063/1.3139305).
#
# Sensors use an undivided high-pass in the computational indices: Cook's
# explicit fourth difference δ⁴ (1, −4, 6, −4, 1) by default, or Pyranda's
# compact eighth derivative under
# `ArtificialProperties.detector = :d8`. The formal grid-spacing powers therefore reduce to
# per-dimension weights: Δ² for a field carrying one velocity derivative (|S|,
# ∇·u) and Δ for a field carrying none (the velocity components themselves, the
# internal energy, a mass fraction). The two weights coincide at the grid scale,
# so one set of constants covers both. Δ is the local physical spacing along
# the direction, `h[d] / inv_h[d][I]` (`_sensor_weight`), which is the
# computational spacing scaled by the metric scale factor and by a `Stretch`'s
# Jacobian.
#
# `ArtificialProperties.mu_sensor` and `ArtificialProperties.beta_sensor` select
# the field each of the two viscosities is built from. Cook (2007) takes both
# from the strain magnitude |S|; Cook (2009, appendix A) changes β* to a
# dilatation sensor. Pyranda's public kernels build μ* from the velocity
# components and β* from the dilatation (see `_velocity_sensor!` and
# `_dilatation_point!`). β* may also key on compression through a Ducros switch
# (`gate_beta!`). Directions combine by Σ_d or by MAX, under
# `ArtificialProperties.reduction`. `smooth!` stands in for Cook's Gaussian test
# filter, and `ArtificialProperties.smoother` selects the operator it applies.
# With more than one species, the default
# `ArtificialProperties.species_flux = :partial_density` and the
# `:bulk` channel build one diffusivity D_b shared by every species, sensed on
# the mass and the mole fraction of each (`_bulk_species_sensor!`); the fluxes are
# assembled in rhs.jl. Under `:fickian` each species carries its own sensor and
# its own D*_k, and Σ_k J_k = 0 is restored by the correction velocity in the
# flux assembly. Under `:delta4`, indices past
# a closed edge come from a mirror where the edge has one, node-centred at a
# wall (`sensor_mirror`) and half-offset across a fold, carrying the
# field's sign in either case. The internal energy at an isothermal wall is the
# exception: the temperature is odd about the wall's there and the composition
# even, so its two ghost values are formed before the detector runs
# (`_fill_energy_ghosts!`). At a patch or coarse-fine interface they come
# from the exchanged or imposed ghost layers, for the fields recovered over the
# padded extent, and everywhere else the index is clamped. `:d8` reaches the
# same continuations through closure rows: `wall_closures` at a wall, one set
# per sign of the field and chosen at setup, and the scheme's own half-offset
# rows at a fold or at a closed edge that reflects nothing; it takes the internal
# energy at an isothermal wall in an even and an odd part. The smoother
# follows the detector at a wall, `:gaussian` taking the even wall rows there
# where its own are half a cell out.
# Halos cover rank boundaries. A tiled level with faces shared between tiles
# computes its coefficients over the whole level instead (level_sensors.jl),
# filling the ghost layers of the strain magnitude, the dilatation and every
# sensor at a shared face from the neighbor before each line operator reads
# them. The high-pass itself acts in
# computational index space on every grid, a grid-based regularization in place
# of a strictly physical-space one; only the length weighting is physical.

"""
    ArtificialProperties(; enabled=true, C_mu=0.002, C_beta=1.0, C_kappa=0.01,
                         C_D=1.0, C_Y=100.0, Y_tolerance=1e-4,
                         mu_sensor=:strain, beta_sensor=:strain, reduction=:sum,
                         smoother=:gaussian, detector=:species_d8,
                         species_flux=:partial_density, C_sharpen=0.0,
                         sharpen_width=1.0)
    ArtificialProperties(base::ArtificialProperties; keywords...)

Cook-style artificial-property controls. The second form copies `base` with the
given keywords replaced, keeping its element type.

# Keywords

- `enabled`: compute the artificial properties. Set this to `false` to skip the
  sensor and coefficient calculation entirely; the four coefficient arrays then
  stay zero and contribute nothing to the assembled fluxes.
- `C_mu`: coefficient for artificial shear viscosity, multiplying whichever
  sensor `mu_sensor` selects.
- `C_beta`: coefficient for artificial bulk viscosity; this is the primary
  shock-spreading term.
- `C_kappa`: coefficient for artificial conductivity generated from the
  internal-energy sensor.
- `C_D`: coefficient of the artificial species diffusivity generated from
  the mass-fraction sensors. It damps oscillation of `Y_k` inside [0, 1],
  which the bound below leaves untouched, such as the ringing behind an
  interface a shock has compressed to a few cells. The default of 1,
  calibrated for the compact eighth-derivative detector that the default
  `detector = :species_d8` applies to the mass and mole fractions, does not
  change with the detector. The explicit fourth difference of
  `detector = :delta4` responds more strongly to a resolved profile and was
  calibrated at 0.1, ten times the value Shankar, Kawai & Lele (below) use in
  the same `cΔ` scaling; pass that value with it. Under
  `species_flux = :fickian` the pressure error at an interface grows with
  `C_D`.
- `C_Y`: coefficient of the mass-fraction bound, a second contribution to the
  species diffusivity that is zero wherever `0 ≤ Y_k ≤ 1` and grows with the
  excursion outside: `D*_k = c · G[max(C_D Δ_d |D_d Y_k|, C_Y Δ_g max(0, −Y_k,
  Y_k − 1))]`, with `G` the smoother, `D_d` the species detector along
  direction `d`, `Δ_d` the local physical spacing along
  each direction and `Δ_g` the geometric mean of the active ones at that point.
  Cook introduced this term with `C_Y = 100`
  [(2007, eq. 18)](https://doi.org/10.1063/1.2728937). His later, algebraically
  equivalent expression uses twice the excursion and `C_Y = 50`
  [(2009, appendix A, eq. A8)](https://doi.org/10.1063/1.3139305). The `cΔ`
  scaling used here follows
  [Shankar, Kawai & Lele (2011, eq. A4)](https://doi.org/10.1063/1.3553282),
  while the maximum in place of their additive combination follows
  [Brill, Olson & Bokman (2025, eq. 24)](https://arxiv.org/abs/2503.12680).
  At the default `C_D` the ringing sensor holds a species interface that a
  shock has thinned to a few cells close to [0, 1], and the bound tightens it
  further for a fraction of a percent more steps; at a smaller `C_D`, such as Cook's
  own, the bound is what keeps such an interface inside [0, 1].
  Set `C_Y = 0` to disable it.
- `Y_tolerance`: dead band of the bound; an excursion smaller than this is
  ignored. The stages of the Runge–Kutta step overshoot a smooth profile
  that touches 0 or 1 by O(h²) even where the completed step does not, and
  without the dead band the bound turns those transients into diffusivity and
  costs 1.5 orders of accuracy on such a profile. `1e-4` is 16× the
  transient at N = 64 and removes the loss entirely.
- `mu_sensor`: how the μ\\* sensor is built. `:strain` is the Cook original,
  Δ_d²|D_d S| from the strain magnitude reduced over directions, for the
  detector D and the reduction the two fields below name. `:velocity` is
  Pyranda's construction, built from the velocity components themselves. It
  costs three detector applications per direction, versus one for `:strain`
  (`_velocity_sensor!`).
  The two differ in the absolute value taken by |S|, which places a cusp
  wherever the strain passes through zero; a cusp is grid-scale structure at
  any resolution, so a sensor built from |S| responds to smooth flow.
- `beta_sensor`: how the β\\* sensor is built. `:strain` is the Cook (2007) form
  and shares its sensor with `mu_sensor = :strain` when both are selected.
  It cannot tell shear from compression, so vortices the grid barely resolves
  deposit a β\\* that damps resolved sound crossing them.
  `:gated_strain` keeps that sensor and multiplies it by a Ducros-style
  compression switch, for one pointwise pass (`gate_beta!`), which removes that
  damping: choose it for compressible turbulence, reshocked mixing layers and
  acoustics. The switch falls to zero with the dilatation, to one half where a
  compression without vorticity changes the velocity by one percent of the
  sound speed per cell.
  `:ungated_dilatation` rebuilds the sensor from ∇·u, the Cook (2009, appendix A)
  form also exposed by Pyranda, and `:dilatation` applies the compression switch
  to that as well; both cost one further smoothing pass per RHS evaluation
  (`_dilatation_point!`).
- `reduction`: how the per-direction detector outputs combine into one sensor.
  `:sum` is Σ_d, which is Cook's form and grows with the number of active
  dimensions; `:max` is Pyranda's MAX, which does not. The
  two are identical in a one-dimensional calculation.
- `smoother`: which operator stands in for Cook's Gaussian test filter in
  `smooth!`. `:gaussian` (default) is [`gaussian_filter`](@ref), the
  explicit nine-point stencil, which carries no line solve and no interface
  collective. `:compact` reuses the state filter's scheme and was the smoother before this
  option existed; it retains 99% of the amplitude at four points per wavelength
  where the Gaussian retains 19%, which leaves the β\\* field rough enough to
  drop out intermittently at a symmetry cell. The default was changed on that
  measurement: it raises the spherical-origin CFL ceiling from 0.15 to 0.4 and
  the cylindrical from 0.15 to 0.2, and makes the sensor phase 29% cheaper, at
  the cost of about seven points of planar wall heating. The four constants
  above are calibrated per setting.
- `species_flux`: how the artificial species diffusivity enters the
  equations. `:partial_density` (default) diffuses each partial density with
  one diffusivity shared by every species, J_k = −D_b ∇(ρY_k), and carries
  the resulting mass flux into momentum as (Σ_k J_k) u and into energy as
  (Σ_k J_k)|u|²/2 + Σ_k e_k J_k, with e_k the species internal energy
  [(Brill, Olson & Bokman 2025, eqs. 38–40)](https://arxiv.org/abs/2503.12680).
  D_b = c · G[max over species and over f ∈ {Y_k, X_k} of max(C_D Δ_d|D_d f|,
  C_Y Δ_g · excursion(f))] is the bracket above sensed on the mass and the
  mole fraction. A uniform (u, p, T) state stays uniform to round-off
  whatever the composition on a Cartesian grid. On a cylindrical or spherical
  grid with a resolved angle the components of a uniform velocity vary with
  the angle, and a stream crossing a composition gradient stays uniform to the
  truncation error of the scheme. No stress or conduction is added, and the
  channel produces thermodynamic entropy wherever the partial densities are
  positive. Under `ConstantTransport(mu0 = 0)` it takes as many line solves as the
  Fickian channel and about the same time per step.
  `:fickian` is Cook's per-species flux J_k = −ρ D\\*_k ∇Y_k, with the
  correction velocity that keeps Σ_k J_k = 0 and the enthalpy flux
  Σ_k h_k J_k in the energy equation. Between gases of unequal molecular
  weight this flux carries a net volume, so it moves the pressure at an
  interface and radiates grid-scale sound; that error vanishes between gases
  of equal molecular weight. Choose it to reproduce Cook's form; it costs
  about what the default does.
  `:bulk` applies −D_b ∇q to every conserved variable q, the parabolic
  regularization of [Guermond & Popov (2014)](https://arxiv.org/abs/1212.5566).
  It requires `CartesianMetric`: it diffuses the stored momentum components
  without the curvature terms they need in cylindrical or spherical
  coordinates, and setup rejects it there with two or more species.
  It holds a uniform (u, p, T) state as the default does, and also adds an
  artificial viscosity ρD_b ∇u and conduction, which damp the roll-up of a
  shocked interface. Choose it where that added dissipation is wanted. At a
  large density ratio it holds the mass fractions of a shocked interface no
  closer to [0, 1] than the default, and how much it rings there depends on
  the state filter's strength. It costs n_cons gradient line solves per
  direction, about a seventh more per step than the default.
  D_b is stored in every `D_art[k]` and enters the diffusive timestep. Patched
  and refined runs take the channel as the root does.
- `C_sharpen`: strength of the interface sharpening flux, 0 (default) for
  none. A positive value adds to each species flux of the `:partial_density`
  channel, before its momentum and energy terms, the conservative
  diffuse-interface flux of
  [Brill, Olson & Bokman (2025, eq. 68)](https://arxiv.org/abs/2503.12680),
  S_k = −ρ_k Γ g [ε ∇V_k − Σ_{j≠k} V_k V_j n̂_kj], whose equilibrium across a
  planar interface is the logistic V = 1/(1 + e^(−x/ε)). V_k is the volume
  fraction, the mole fraction of the ideal-gas mixtures taken from the mass
  fractions clipped at zero, and ρ_k the density
  species k has alone at the local pressure and temperature, so that ρ_k R_k
  is the same for every species and the flux leaves a uniform (u, p, T) state
  uniform; a mass-fraction form would move the pressure as the Fickian flux
  does. n̂_kj is the unit normal of the pair fraction V_k/(V_k + V_j), and
  Γ = `C_sharpen` · c with the local sound speed c, the speed that scales D_b,
  so the thickness the two fluxes settle to, ε + D_b/Γ, is a number of cells
  independent of the Mach number. n̂_kj is built from gradients passed
  through the smoother, as Brill, Olson & Bokman build theirs. The gate g is 1
  where the local logistic thickness of the pair fractions,
  V_k V_j / |∇V_k/V_k − ∇V_j/V_j|, is below 2(ε + D_b/Γ) and 0 above three
  times it, so a composition gradient resolved over more cells than an
  interface is left to the channel. Use it to hold a shocked interface to a
  few cells where the channel alone leaves a tail of the heavy gas on the
  light side; it requires `species_flux = :partial_density`, at most three
  species and a gas-mixture EOS. It costs n_species − 1 line solves and
  smoothing passes per direction and one pass per right-hand side, and adds
  C_sharpen · c (Σ_d 1/Δ_d + 2ε Σ_d 1/Δ_d²) to the step's rate at every
  point.
- `sharpen_width`: ε of the sharpening flux in units of the largest local
  physical spacing among the active directions; 1 is the value of Brill,
  Olson & Bokman. The 10–90% width of the equilibrium profile is 4.4ε.
- `detector`: the high-pass that builds the sensors, in
  `detect_sum!`. `:delta4` is Cook's undivided fourth difference, computed
  explicitly. `:d8` is Pyranda's compact eighth derivative
  ([`compact_d8`](@ref)), which is two to three orders of magnitude more
  selective below the Nyquist and costs a pentadiagonal line solve per
  direction per sensor, where `:delta4` costs none. Both carry the same
  per-direction physical-spacing weights and are normalized to the same
  grid-oscillation response. `:species_d8` (default) applies `:d8` to the
  mass and mole fractions that build the species diffusivity and `:delta4`
  to every other sensor. On a smooth composition profile the species
  diffusivity it deposits is one to two orders of magnitude below
  `:delta4`'s, and at `C_D = 1` it holds a shocked interface of density
  ratio 100 without the ringing `:delta4` leaves there, for 4 to 8% more
  right-hand-side time. With one species there is no species sensor and it
  is `:delta4` exactly, building no `:d8` plans. `:delta4` with
  `C_D = 0.1` is the earlier default, and the Cook form of the Fickian
  channel. A patched run takes `:delta4` or `:species_d8`, not `:d8`.

The coefficients are dimensionless numerical regularization parameters, not
material properties. Their useful values depend on resolution, flow regime,
the state filter's scheme and cadence ([`StateFilter`](@ref)). The displayed
defaults are documented starting points, not universal values; larger
values can reduce the explicit diffusive timestep. Each of `C_mu`, `C_beta`,
`C_kappa`, `C_D`, `C_Y`, `Y_tolerance` and `C_sharpen` must be finite and
nonnegative and `sharpen_width` finite and positive; [`Solver`](@ref)
construction raises an `ArgumentError` otherwise.
"""
Base.@kwdef struct ArtificialProperties{T}
    enabled::Bool = true
    C_mu::T    = 0.002
    C_beta::T  = 1.0
    C_kappa::T = 0.01
    C_D::T     = 1.0
    C_Y::T     = 100.0
    Y_tolerance::T = 1e-4
    mu_sensor::Symbol = :strain
    beta_sensor::Symbol = :strain
    reduction::Symbol = :sum
    smoother::Symbol = :gaussian
    detector::Symbol = :species_d8
    species_flux::Symbol = :partial_density
    C_sharpen::T = 0.0
    sharpen_width::T = 1.0
end

ArtificialProperties(base::ArtificialProperties; kw...) = _with(base, kw)

# The numeric fields of an `ArtificialProperties`, checked at `Solver` construction. A
# negative coefficient makes an artificial diffusivity negative, which is
# anti-diffusion, and a non-finite one reaches the state as NaN. The
# sharpening flux is checked against the EOS as well: its pressure argument
# takes each species' own density at the mixture's pressure and temperature,
# which the gas mixtures define, and its per-point pass holds the fractions
# of at most `SHARPEN_MAX_SPECIES` species in the `grad_Q` columns the
# partial-density channel leaves free.
function validate_art(art::ArtificialProperties, eos=nothing)
    for name in (:C_mu, :C_beta, :C_kappa, :C_D, :C_Y, :Y_tolerance, :C_sharpen)
        value = getfield(art, name)
        isfinite(value) && value >= 0 ||
            throw(ArgumentError("ArtificialProperties: $name must be finite and >= 0, " *
                                "got $value"))
    end
    isfinite(art.sharpen_width) && art.sharpen_width > 0 ||
        throw(ArgumentError("ArtificialProperties: sharpen_width must be finite and " *
                            "> 0, got $(art.sharpen_width)"))
    (eos === nothing || art.C_sharpen == 0 || nspecies(eos) == 1) && return nothing
    art.enabled && art.species_flux === :partial_density ||
        throw(ArgumentError("ArtificialProperties: C_sharpen > 0 requires " *
                            "enabled = true and species_flux = :partial_density, " *
                            "the channel whose flux it is added to"))
    nspecies(eos) <= SHARPEN_MAX_SPECIES ||
        throw(ArgumentError("ArtificialProperties: C_sharpen > 0 supports at most " *
                            "$SHARPEN_MAX_SPECIES species, got $(nspecies(eos))"))
    eos isa Union{IdealMixture,Nasa9Mixture} ||
        throw(ArgumentError("ArtificialProperties: C_sharpen > 0 requires a gas " *
                            "mixture EOS (IdealMixture or Nasa9Mixture), got " *
                            "$(nameof(typeof(eos)))"))
    return nothing
end

# The interface sharpening flux (`_sharpening_fluxes!` in rhs.jl): on with the
# partial-density channel, more than one species and a positive strength. A
# single-species run never builds or reads any of it, and its step rate adds
# an exact zero, so it is the unsharpened run bit for bit.
const SHARPEN_MAX_SPECIES = 3
_sharpening(art::ArtificialProperties, n_species::Integer) =
    _shared_species_diffusivity(art, n_species) &&
    art.species_flux === :partial_density && art.C_sharpen > 0
_sharpening(solver) = _sharpening(solver.art, solver.equations.n_species)

# The columns of `grad_Q` a solver's species channel writes and reads, which
# the workspace allocates (`_rhs_workspace`): every conserved component under
# `:bulk` or with the sharpening flux, whose gradients follow the partial
# densities (`_sharpening_fluxes!`); the partial densities alone under
# `:partial_density` otherwise (`_bulk_gradients!`); none without a shared
# diffusivity.
function _grad_Q_columns(art::ArtificialProperties, n_species::Integer,
                         n_cons::Integer)
    _shared_species_diffusivity(art, n_species) || return 0
    (art.species_flux === :bulk || _sharpening(art, n_species)) && return n_cons
    return n_species
end
_grad_Q_columns(solver) =
    _grad_Q_columns(solver.art, solver.equations.n_species, solver.equations.n_cons)

# The two constants the step rate reads, a zero strength where the flux is off.
_sharpening_constants(solver) =
    (_sharpening(solver) ? solver.art.C_sharpen : zero(solver.art.C_sharpen),
     solver.art.sharpen_width)

# The sharpening flux's contribution to the step rate at a point. Its
# compressive part carries the volume fraction at speeds up to Γ =
# `C_sharpen` · c and its diffusive part at the diffusivity Γε, with ε
# `sharpen_width` times the largest local spacing; the two enter as the
# advective and diffusive rates of `max_rate` do. The gate that localizes the
# flux is computed from the volume-fraction gradients, which are not
# available to the rate sweep, so the bound is taken at every point.
@inline function _sharpening_rate(sharp, c, ih, hh, act, I)
    C, width = sharp
    C > 0 || return zero(c)
    isum = zero(c)
    dsum = zero(c)
    idx_min = oftype(c, Inf)
    @inbounds for d in 1:3
        act[d] || continue
        idx = ih[d][I] / hh[d]
        isum += idx
        dsum += idx * idx
        idx_min = min(idx_min, idx)
    end
    Γ = C * c
    return Γ * isum + 2 * Γ * (width / idx_min) * dsum
end

# Whether the species channel builds one diffusivity D_b shared by every species
# (`_bulk_species_sensor!`) and differences conserved components (`_bulk_gradients!`):
# `:bulk` and `:partial_density` do, `:fickian` builds one D*_k per species. With
# the artificial properties off or a single species there is nothing for either
# to act on, and none of the channel's passes or storage is set up for it.
_shared_species_diffusivity(art::ArtificialProperties, n_species::Integer) =
    art.enabled && n_species > 1 && art.species_flux !== :fickian
_shared_species_diffusivity(solver) =
    _shared_species_diffusivity(solver.art, solver.equations.n_species)

# Whether the run builds the `:d8` detector's plans and ringing buffer: under
# `detector = :d8`, and under `:species_d8` wherever a species sensor exists,
# which takes the artificial properties on and more than one species. A
# single-species run under `:species_d8` therefore builds exactly what
# `:delta4` builds and runs the same arithmetic.
_ring_detector(art::ArtificialProperties, n_species::Integer) =
    art.detector === :d8 ||
    (art.detector === :species_d8 && art.enabled && n_species > 1)
_ring_detector(solver) = _ring_detector(solver.art, solver.equations.n_species)

# Integer coefficients keep the exact stencil while adopting the field's
# arithmetic type under multiplication, without forcing Float64 on FP32.
const D4 = (1, -4, 6, -4, 1)   # offsets −2:2

# The length that scales a detector output at one point: the local physical
# spacing along direction `d`, `h[d] / inv_h[d][I]`, raised to the power the
# sensor's field carries. `inv_h[d]` is one over the metric scale factor times
# the mapping Jacobian (metric.jl), so the quotient is the arclength of one
# computational cell, the same quantity `max_rate` inverts for the advective
# rate. On a Cartesian grid with no `Stretch` the quotient is `h[d]` exactly.
#
# `wpow` is 1 or 2 at every call site. The repeated multiplication keeps the
# kernel free of a runtime `^`, which not every device backend supports at an
# integer exponent.
@inline function _sensor_weight(h_d, ih, wpow::Int)
    hp = h_d / ih
    w = one(hp)
    for _ in 1:wpow
        w *= hp
    end
    return w
end

# The sensors' call into a face condition. Face conditions are stored abstractly
# on the `Patch` (patches.jl), so the hook is a dynamic dispatch, as the state
# and flux hooks are. `@nospecialize` with `@nospecializeinfer` and `@noinline`
# infers and compiles one instance, which holds the dispatch of every hook to the
# single site inside it, and the comparison, rather than a `::Bool` annotation,
# keeps a non-concrete flag out of the launch's argument types without a
# `convert` of its own; a hook answering anything but `true` leaves the face on
# the clamp. `work` is what a hook that writes takes, `nothing` for a query.
Base.@nospecializeinfer @noinline function _face_hook(@nospecialize(hook),
                                                      @nospecialize(bc),
                                                      @nospecialize(work))
    return hook(bc, work) === true
end
_face_mirror(@nospecialize(bc)) = _face_hook(_mirrors, bc, nothing)
_mirrors(bc, ::Nothing) = sensor_mirror(bc)

# The default of `delta4_sum!`'s `wall_ghosts`: every wall face reads its mirror.
const NO_WALL_GHOSTS = ((false, false), (false, false), (false, false))

# A field's sign across the walls of one dimension: one for both ends, or the low
# and the high end's.
const WallParity = Union{Int,NTuple{2,Int}}
_wall_signs(σ::Int) = (σ, σ)
_wall_signs(σ::NTuple{2,Int}) = σ

"""
    delta4_sum!(out, f, solver, wpow; accumulate=false, parity=(1, 1, 1),
                wall_parity=(1, 1, 1), ghosts=false,
                wall_ghosts=((false, false), (false, false), (false, false)))

Interior reduction of Δ_d^wpow |δ⁴_d f| over the active directions into `out`,
combined by Σ_d or by MAX according to `ArtificialProperties.reduction` and combined with
the existing contents when `accumulate`. Δ_d is the local physical spacing
along `d`, `solver.h[d] / solver.inv_h[d][I]`, so the weight follows a
`Stretch`'s Jacobian and an angular direction's scale factor rather than the
computational spacing. Requires current rank-boundary halos
of `f` to depth 2. The kernel itself communicates nothing except across a
paired fold, described below, so every rank must call it whenever one may take
that path; whether a dimension carries a paired fold is a property of the
setup, identical everywhere, so no rank can disagree.

`parity[d]` is the field's sign across a coordinate fold on dimension `d`, and
`wall_parity[d]` its sign across a reflecting wall on that dimension, given once or
as a (low, high) pair: +1 for every scalar sensed and for a velocity component
tangential to a slip wall, −1 for the wall-normal component and for every
component at a no-slip wall, which only `_velocity_sensor!` passes. The two signs are
carried separately because one line may end at a fold and at a wall and they
need not agree there; each is applied at its own kind of edge and nowhere else.

Indices past a closed edge are read from a mirror where the edge has one, from
the ghost layers where valid ones exist, and clamped otherwise. A wall face,
which `sensor_mirror` names, mirrors about the boundary node, a node of the
grid, with the sign `wall_parity[d]`
gives. A folded edge mirrors about the half-offset singular point (ghost j ↔
interior j) with the sign `parity[d]` gives; on a half-offset grid that differs
from the clamp on one tap only, the outermost of the first interior cell's
stencil, since every other out-of-range tap has the same source under both.

`ghosts` states that `f` carries valid data in the ghost layers of a patch
interface, which holds for a field recovered over the padded extent from a
conserved state the interface exchange and the coarse-to-fine imposition keep
current there: the primitives, the internal energy, a mass fraction, a mole
fraction. With it set, an [`InterfaceBC`](@ref) face, same-level or
coarse-fine, is read like a rank boundary inside a patch. A field computed on
the interior and then halo-exchanged has no such ghosts and must leave `ghosts`
at its default: the strain magnitude and the dilatation are the two, and both
keep the clamp at an interface, except on a tiled level whose artificial
properties are computed over the whole level, which fills their ghost layers
first (`_level_artificial!`).

`wall_ghosts[d][side]` states that the two layers of `f` past a wall face hold
its continuation there, which the taps then read in place of the mirror. It is
set for the internal energy at an isothermal wall, whose continuation is neither
even nor odd (`_fill_energy_ghosts!`), and only on the rank owning the face does
it have an effect.

A closed edge that is none of the three keeps the clamp, a
zeroth-order extension whose error differs in order with the field: for an even
field it misplaces one δ⁴ tap by a term
that the vanishing edge derivative makes O(h²), and for an odd field the edge
derivative is the largest quantity there, the same tap is wrong at O(h), and
the result is a nonzero sensor on a field as regular as u_r = r that the mirror
annihilates exactly. At a wall the clamp is an O(1) error in an O(h⁴)
quantity, which the β\\* coefficient carries into the solution: it caps the wall
of a run with the artificial properties on at fourth order under every
derivative closure, an inviscid Brady–Livescu wall reading 8.5e-11 at N = 193
against the 8.0e-13 of the same run with the properties off.

At a self-paired fold the mirror is the line itself, signed. At a paired fold
the line continues into its antipodal partner, `f(−r, θ) = σ f(r, θ+π)`, and a
self-mirror there is wrong by the full θ-variation of the field: on a uniform
Cartesian velocity through a resolved cylindrical axis it produced a sensor
2.8×10⁴ times the interior floor on the two cells beside the axis. That case
takes the even/odd butterfly of `folds.jl`, also used by `fold_apply!`: the even
combination mirrors as even and the odd one as odd, the
signed δ⁴ of each is taken through `solver.pairout`, and `pair_backward!`
reassembles the line before the absolute value is accumulated. Both scratch
arrays of the pairing are overwritten. Every field crosses a paired fold this
way, so the communication the butterfly carries is not confined to the velocity
sensor.
"""
function delta4_sum!(out, f, solver, wpow::Int; accumulate::Bool=false,
                     parity::NTuple{3,Int}=(1, 1, 1),
                     wall_parity::NTuple{3,WallParity}=(1, 1, 1),
                     ghosts::Bool=false,
                     wall_ghosts::NTuple{3,NTuple{2,Bool}}=NO_WALL_GHOSTS)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    maxred = solver.art.reduction === :max
    accumulate || fill!(out, 0)
    invh = solver.inv_h
    bcs = solver.bcs
    # An interface face differs from a rank boundary in the two clamp bounds
    # alone, so no per-point body sees `ghosts` at all.
    iface = ghosts
    for d in 1:3
        decomp.active[d] || continue
        h_d = solver.h[d]
        ih_d = invh[d]
        n_d = decomp.n_local[d]
        lo_edge = at_lo_edge(decomp, d)
        hi_edge = at_hi_edge(decomp, d)
        # `isa` on the abstractly stored face condition is a type test, not a
        # hook: `_face_hook` stays the one dispatch site of this routine.
        lomin = lo_edge && !(iface && bcs[d][1] isa InterfaceBC) ? 1 : -1
        himax = hi_edge && !(iface && bcs[d][2] isa InterfaceBC) ? n_d : n_d + 2
        fold = _fold_at(solver, d)
        mirror = fold !== nothing
        mirror_lo = mirror && lo_edge && fold.lo
        mirror_hi = mirror && hi_edge && fold.hi
        fsgn = parity[d]
        wall_lo = lo_edge && _face_mirror(bcs[d][1])
        wall_hi = hi_edge && _face_mirror(bcs[d][2])
        wsgn = _wall_signs(wall_parity[d])
        ghost_lo = wall_lo && wall_ghosts[d][1]
        ghost_hi = wall_hi && wall_ghosts[d][2]
        if mirror && fold.pair !== nothing
            pair = fold.pair
            σ = parity[d]
            w = solver.pairbuf
            pair_forward!(w, f, solver, fold, σ)
            exchange_dim!(w, decomp, d)
            # Per-half mirror signs, matching `fold_apply!`: the even combo
            # is even and the odd combo odd across the mirror whatever σ is.
            if pair.local_pair
                sd = pair.pdim != 0 ? pair.pdim : pair.revdim
                half = decomp.n_local[sd] ÷ 2
                sgn_a, sgn_b = 1, -1
            else
                sd, half = 0, 0
                sgn_a = pair.keep_e ? 1 : -1
                sgn_b = sgn_a
            end
            signed = solver.pairout
            pointwise!(_delta4_signed_point!, signed, nx, ny, nz,
                       signed, w, d, n_d, lomin, himax, mirror_lo, mirror_hi,
                       sd, half, sgn_a, sgn_b, wall_lo, wall_hi, wsgn,
                       o1, o2, o3)
            pair_backward!(signed, solver, fold, σ)
            # The butterfly combines the interior alone, so the far wall was
            # read from the mirror; the ghost values of `f` enter afterwards.
            ghost_lo && _delta4_wall_ghosts!(signed, f, decomp, d, 1)
            ghost_hi && _delta4_wall_ghosts!(signed, f, decomp, d, 2)
            pointwise!(_ring_accum_point!, out, nx, ny, nz,
                       out, signed, h_d, ih_d, wpow, maxred, o1, o2, o3)
        else
            # A wall whose ghost layers are filled is read like a rank boundary.
            wall_lo, lomin = wall_lo && !ghost_lo, ghost_lo ? -1 : lomin
            wall_hi, himax = wall_hi && !ghost_hi, ghost_hi ? n_d + 2 : himax
            # The nodes whose taps may meet a clamp or a mirror, at most two at
            # each end, take the general body; the rest of the line takes the
            # stencil with no edge logic, which vectorizes along x. Both sum
            # the same terms in the same order there, so the split leaves the
            # sensor bitwise as one launch of the general body would.
            lo = (lomin > -1) | mirror_lo | wall_lo ? 2 : 0
            hi = (himax < n_d + 2) | mirror_hi | wall_hi ? 2 : 0
            n3p = nz + 2 * o3
            general = (out, f, h_d, ih_d, wpow, d, n_d, lomin, himax,
                       mirror_lo, mirror_hi, fsgn, wall_lo, wall_hi, wsgn,
                       maxred, n3p, o1, o2, o3)
            if n_d < lo + hi + 1
                pointwise!(_delta4_point!, out, nx, ny, nz, general..., (0, 0, 0))
                continue
            end
            if lo > 0
                pointwise!(_delta4_point!, out, _along(nx, ny, nz, d, lo)...,
                           general..., (0, 0, 0))
            end
            pointwise!(_delta4_interior_point!, out,
                       _along(nx, ny, nz, d, n_d - lo - hi)...,
                       out, f, h_d, ih_d, wpow, d, maxred, _shift(d, lo),
                       o1, o2, o3)
            if hi > 0
                pointwise!(_delta4_point!, out, _along(nx, ny, nz, d, hi)...,
                           general..., _shift(d, n_d - hi))
            end
        end
    end
    return out
end

# Replace the even mirror by the ghost layers of `f` in the signed δ⁴ along `d` at
# the two nodes next to the wall on `side`, on the rank that owns it.
function _delta4_wall_ghosts!(signed, f, decomp, d::Int, side::Int)
    plane = wallplane(decomp, d, side)
    plane === nothing && return nothing
    s = _shift(d, side == 1 ? 1 : -1)
    plane_pointwise!(_delta4_wall_ghost_point!, signed, plane, signed, f, s)
    return nothing
end

@inline function _delta4_wall_ghost_point!(signed, f, s, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        e = CartesianIndex(s)
        near = f[I - e] - f[I + e]
        far = f[I - 2e] - f[I + 2e]
        signed[I] += D4[2] * near + D4[1] * far
        signed[I + e] += D4[1] * near
    end
    return nothing
end

# The launch box with its extent along `d` replaced by `n`, and the index
# shift along `d` that starts it at node `s + 1`.
@inline _along(nx, ny, nz, d::Int, n::Int) =
    (d == 1 ? n : nx, d == 2 ? n : ny, d == 3 ? n : nz)
@inline _shift(d::Int, s::Int) = (d == 1 ? s : 0, d == 2 ? s : 0, d == 3 ? s : 0)

# The signed δ⁴ along `d` of the line through `il`. A ghost tap past a folded
# end is read from the half-offset mirror scaled by `sgn`, one past a wall from
# the node-centred mirror scaled by that end's entry of `wsgn`, and every other
# out-of-range tap is clamped.
@inline function _delta4_line(f, I, e, il, n_d, lomin, himax,
                              mirror_lo, mirror_hi, sgn,
                              wall_lo, wall_hi, wsgn)
    acc = zero(eltype(f))
    @inbounds for m in -2:2
        q = il + m
        if mirror_lo && q < 1              # ghost 1−q
            acc += sgn * D4[m + 3] * f[I + (1 - q - il) * e]
        elseif mirror_hi && q > n_d        # ghost 2n+1−q
            acc += sgn * D4[m + 3] * f[I + (2n_d + 1 - q - il) * e]
        elseif wall_lo && q < 1            # wall on node 1: ghost 2−q
            acc += wsgn[1] * D4[m + 3] * f[I + (2 - q - il) * e]
        elseif wall_hi && q > n_d          # wall on node n: ghost 2n−q
            acc += wsgn[2] * D4[m + 3] * f[I + (2n_d - q - il) * e]
        else
            ilm = clamp(q, lomin, himax)
            acc += D4[m + 3] * f[I + (ilm - il) * e]
        end
    end
    return acc
end

@inline function _delta4_point!(out, f, h_d, ih_d, wpow, d, n_d, lomin, himax,
                                mirror_lo, mirror_hi, fsgn, wall_lo, wall_hi,
                                wsgn, maxred, n3p, o1, o2, o3, s,
                                i, j, k)
    @inbounds begin
        # `s` shifts the launch box along the line (`delta4_sum!`).
        i += s[1]; j += s[2]; k += s[3]
        I = CartesianIndex(i + o1, j + o2, k + o3)
        e = CartesianIndex(ntuple(q -> q == d ? 1 : 0, 3))
        # The line coordinate along d, which the clamp below compares with
        # the block's edges. On a stacked level (pointwise.jl) `k` arrives
        # shifted by whole tile strides `n3p`, the padded extent along the
        # third dimension, so it is reduced modulo the stride; on an ordinary
        # patch k < n3p and the reduction is the identity. The taps are read
        # relative to `I`, which carries the shift. `_delta4_signed_point!`
        # keeps the bare `k`: it serves the folds, which no refined run has.
        il = (d == 1 ? i : d == 2 ? j : _unchecked_rem(k - 1, n3p) + 1)
        # The edge tests sit outside the stencil loop, not on each tap: every
        # flag is invariant over the whole sweep, and the clamped branch is the
        # one a line with neither a wall nor a folded end takes. A node whose
        # five taps all lie on the block, 3 ≤ il ≤ n_d − 2, takes it too: no
        # tap there reaches a mirror, and the clamp leaves each in place, so
        # the per-tap tests of `_delta4_line` would sum the same terms.
        if !(mirror_lo | mirror_hi | wall_lo | wall_hi) | ((il > 2) & (il < n_d - 1))
            acc = zero(eltype(out))
            for m in -2:2
                ilm = clamp(il + m, lomin, himax)
                acc += D4[m + 3] * f[I + (ilm - il) * e]
            end
        else
            acc = _delta4_line(f, I, e, il, n_d, lomin, himax,
                               mirror_lo, mirror_hi, fsgn,
                               wall_lo, wall_hi, wsgn)
        end
        # `ih_d` is read at `I`, the same index the field is, so a stacked
        # level picks up the tile's own geometry through the shift in `k`.
        v = _sensor_weight(h_d, ih_d[I], wpow) * abs(acc)
        out[I] = maxred ? max(out[I], v) : out[I] + v
    end
    return nothing
end

# `_delta4_point!` at a node whose five taps all lie on the block, read in
# place: the clamped branch there without the clamp, which leaves each tap
# where it is.
@inline function _delta4_interior_point!(out, f, h_d, ih_d, wpow, d, maxred, s,
                                         o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1 + s[1], j + o2 + s[2], k + o3 + s[3])
        e = CartesianIndex(ntuple(q -> q == d ? 1 : 0, 3))
        acc = zero(eltype(out))
        for m in -2:2
            acc += D4[m + 3] * f[I + m * e]
        end
        v = _sensor_weight(h_d, ih_d[I], wpow) * abs(acc)
        out[I] = maxred ? max(out[I], v) : out[I] + v
    end
    return nothing
end

# The paired-fold form: the signed δ⁴ of the even/odd combination `w`, with
# the mirror sign chosen per half of the pairing dimension `sd` (`sgn_a` below
# `half`, `sgn_b` above; `sd == 0` selects `sgn_a` everywhere). A wall at the
# far end of a paired line keeps its own mirror: the pairing map acts on the
# angular coordinates alone, so it commutes with the reflection about the wall
# node and the combination carries the field's wall sign unchanged.
@inline function _delta4_signed_point!(signed, w, d, n_d, lomin, himax,
                                       mirror_lo, mirror_hi, sd, half,
                                       sgn_a, sgn_b, wall_lo, wall_hi, wsgn,
                                       o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        e = CartesianIndex(ntuple(q -> q == d ? 1 : 0, 3))
        il = (d == 1 ? i : d == 2 ? j : k)
        v = sd == 1 ? i : sd == 2 ? j : k
        # A select, not `(sd == 0 || v <= half) ? sgn_a : sgn_b`: on an RX 6800
        # XT (gfx1030, Julia 1.11, AMDGPU.jl 2.7) the short-circuit form joins two
        # kernel arguments in a phi under a per-thread condition, the backend
        # keeps that phi in a scalar register, and every thread of the launch
        # received `sgn_b`. The resolved-θ axis then sensed the lower half of θ
        # with the wrong mirror sign, and the run took a different step count.
        sgn = ifelse((sd == 0) | (v <= half), sgn_a, sgn_b)
        signed[I] = _delta4_line(w, I, e, il, n_d, lomin, himax,
                                 mirror_lo, mirror_hi, sgn,
                                 wall_lo, wall_hi, wsgn)
    end
    return nothing
end

"""
    ring_sum!(out, f, solver, wpow; accumulate=false, parity=(1, 1, 1),
              wall_parity=(1, 1, 1), ghosts=false, energy_state=nothing)

The [`compact_d8`](@ref) counterpart of [`delta4_sum!`](@ref): reduces
Δ_d^wpow |d⁸_d f| over the active directions into `out`, one distributed
pentadiagonal line solve per direction, with the same local physical spacing
Δ_d as the weight. When `accumulate`, it combines with the
existing contents of `out` using the same rule as `delta4_sum!`. Requires current
rank-boundary halos of `f` to depth 4. Its distributed line solves require
every rank in the directional sub-communicators to call it in the same order.

`parity[d]` is the field's antipodal sign across a fold on dimension `d`, and
is `+1` for every even scalar the sensors are built from: the strain magnitude,
the internal energy, a mass fraction, the dilatation. Only
`_velocity_sensor!` passes anything else.

`wall_parity[d]` is the field's sign across a reflecting wall on that
dimension, as it is for [`delta4_sum!`](@ref). A wall face, which
`sensor_mirror` names, is closed by the node-centred rows of
[`wall_closures`](@ref) carrying that sign, so the two detectors read the same
continuation there; `ring_along!` selects between the two planned sign
variants. A line whose two walls carry different signs takes the even rows, and
two further line solves then move the part of the field next to the odd wall to
the odd ones (`_ring_mixed_walls!`). Every other closed physical edge keeps the
scheme's own rows, which fold onto the half-offset mirror. The rows are fixed
when the solver is built.

`solver.ring_buf` receives the directional result and is scratch belonging to
this function alone. It cannot be `tmp_a` or `tmp_b`: `tmp_a` holds the
detected field at two of the call sites (the internal energy for κ\\*, and
on one patch the dilatation of `_dilatation_point!`), and `tmp_b` holds the
detector output of one field of `_bulk_species_sensor!` while its maximum
accumulates.

`ghosts` states that `f` has valid interface ghosts, as it does for
[`delta4_sum!`](@ref). On a refined patch it selects the interface rows that
read them; without it an interface
end keeps the scheme's own closure rows. A single-patch solver has no
interface end and ignores it; `:d8` is rejected in a same-level patched run.

`energy_state` is the conserved state when `f` is the internal energy, and
`nothing` for every other field. A dimension closed by an isothermal
[`NoSlipWallBC`](@ref) then takes two further line solves, which move the part of
the energy that is odd about the wall from the even rows to the odd ones
(`_ring_isothermal!`). A [`CompositeBC`](@ref) face keeps the even rows whatever
its members are, since only the ranks at the face hold its mask. Those solves
write `solver.tmp_b` and `solver.sensor_sp`, which hold nothing at that stage.
"""
function ring_sum!(out, f, solver, wpow::Int; accumulate::Bool=false,
                   parity::NTuple{3,Int}=(1, 1, 1),
                   wall_parity::NTuple{3,WallParity}=(1, 1, 1),
                   ghosts::Bool=false, energy_state=nothing)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    maxred = solver.art.reduction === :max
    accumulate || fill!(out, 0)
    # Read out of the solver before the loop, not inside the threaded closure:
    # a closure capturing `solver` allocates once per region in proportion to
    # its size, as recorded on `compute_artificial!`.
    ring_buf = solver.ring_buf
    hh, invh = solver.h, solver.inv_h
    for d in 1:3
        decomp.active[d] || continue
        σ_lo, σ_hi = _wall_signs(wall_parity[d])
        ring_along!(ring_buf, f, solver, d, parity[d], σ_lo == σ_hi ? σ_lo : 1, ghosts)
        σ_lo == σ_hi ||
            _ring_mixed_walls!(ring_buf, f, solver, d, parity[d], σ_lo == -1 ? 1 : 2)
        energy_state === nothing ||
            _ring_isothermal!(ring_buf, solver, energy_state, d)
        pointwise!(_ring_accum_point!, out, nx, ny, nz,
                   out, ring_buf, hh[d], invh[d], wpow, maxred, o1, o2, o3)
    end
    return out
end

@inline function _ring_accum_point!(out, ring_buf, h_d, ih_d, wpow, maxred,
                                    o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        v = _sensor_weight(h_d, ih_d[I], wpow) * abs(ring_buf[I])
        out[I] = maxred ? max(out[I], v) : out[I] + v
    end
    return nothing
end

# The `:d8` detector along `d` of the internal energy between isothermal walls,
# from that under the even wall rows, which `ring_buf` holds. The detector is
# linear and e = [e(Y, T) − e(Y, Twall)] + e(Y, Twall), the first part odd about
# the wall and the second even, so with θ the first part the even rows' result
# for θ is exchanged for the odd rows'. The two solves agree away from the walls,
# so θ is weighted to zero at the far end of the line, where another wall may
# hold another temperature or none (`_wall_weight`). `tmp_b` holds θ and
# `sensor_sp` each result. The conditions are the same on every rank, so all of
# them enter the solves or none does.
function _ring_isothermal!(ring_buf, solver, Q, d::Int)
    θ = solver.tmp_b
    found = false
    for side in 1:2
        bc = solver.bcs[d][side]
        bc isa NoSlipWallBC || continue
        found || fill!(θ, 0)
        found |= _face_hook(_add_odd_energy!, bc, (θ, solver, Q, d, side))
    end
    found && _ring_odd_part!(ring_buf, θ, solver, d, 1)
    return nothing
end

# The `:d8` detector along `d` of a field odd about the wall on `side` and even
# about the one at the other end, from that under the even rows of both, which
# `ring_buf` holds: `_ring_isothermal!` with the whole field as the odd part.
function _ring_mixed_walls!(ring_buf, f, solver, d::Int, σf::Int, side::Int)
    decomp = solver.decomp
    n1, n2, n3 = padded_extent(decomp)
    θ = solver.tmp_b
    pointwise!(_weighted_field_point!, θ, n1, n2, n3, θ, f, d, side,
               decomp.offset[d] - decomp.n_halo_d[d], decomp.n_global[d], n3)
    return _ring_odd_part!(ring_buf, θ, solver, d, σf)
end

@inline function _weighted_field_point!(θ, f, d, side, offset, n_d, n3p, i, j, k)
    w = _wall_weight(eltype(θ), d, side, offset, n_d, n3p, i, j, k)
    @inbounds θ[i, j, k] = w * f[i, j, k]
    return nothing
end

# Add to `ring_buf`, the `:d8` detector along `d` under the even wall rows, the
# difference the odd rows make to the part `θ` of the detected field.
function _ring_odd_part!(ring_buf, θ, solver, d::Int, σf::Int)
    o1, o2, o3 = solver.decomp.n_halo_d
    nx, ny, nz = solver.decomp.n_local
    part = solver.sensor_sp
    for σw in (-1, 1)
        ring_along!(part, θ, solver, d, σf, σw, true)
        pointwise!(_ring_part_point!, ring_buf, nx, ny, nz, ring_buf, part, -σw,
                   o1, o2, o3)
    end
    return ring_buf
end

@inline function _ring_part_point!(ring_buf, part, s, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        ring_buf[I] += s * part[I]
    end
    return nothing
end

# θ += w [e(Y, T) − e(Y, Twall)] over the padded extent for the wall on `side`,
# and whether the wall is isothermal.
function _add_odd_energy!(bc::NoSlipWallBC, (θ, solver, Q, d, side))
    isnan(bc.Twall) && return false
    decomp = solver.decomp
    n1, n2, n3 = padded_extent(decomp)
    m1, m2, m3 = solver.equations.i_mom
    pointwise!(_odd_energy_point!, θ, n1, n2, n3, θ, solver.eos, Q, solver.rho,
               convert(eltype(Q), bc.Twall), m1, m2, m3, solver.equations.i_energy,
               solver.equations.n_species, d, side,
               decomp.offset[d] - decomp.n_halo_d[d], decomp.n_global[d], n3)
    return true
end

@inline function _odd_energy_point!(θ, eos, Q, rho, Twall, m1, m2, m3, i_energy,
                                    n_species, d, side, offset, n_d, n3p, i, j, k)
    @inbounds begin
        I = CartesianIndex(i, j, k)
        w = _wall_weight(eltype(θ), d, side, offset, n_d, n3p, i, j, k)
        θ[I] += w * _energy_above_wall(eos, Q, rho, I, Twall, m1, m2, m3, i_energy,
                                       n_species)
    end
    return nothing
end

# A weight along `d` that is one at the wall on `side` and zero at the other end
# of the line, ξ⁸/(ξ⁸ + (1 − ξ)⁸) in the distance ξ from that end. Its first seven
# derivatives vanish at both ends, so the eighth difference across the wall does
# not see it. `k` is reduced modulo the tile stride, as in `_delta4_point!`.
@inline function _wall_weight(::Type{T}, d, side, offset, n_d, n3p, i, j, k) where {T}
    il = offset + (d == 1 ? i : d == 2 ? j : _unchecked_rem(k - 1, n3p) + 1)
    ξ = clamp(T(ifelse(side == 1, n_d - il, il - 1)) / T(n_d - 1), zero(T), one(T))
    a, b = _eighth_power(ξ), _eighth_power(one(T) - ξ)
    return a / (a + b)
end
@inline _eighth_power(x) = (y = x * x; z = y * y; z * z)

"""
    detect_sum!(out, f, solver, wpow; accumulate=false, parity=(1, 1, 1),
                wall_parity=(1, 1, 1), ghosts=false)

Apply the detector named by `ArtificialProperties.detector`, [`delta4_sum!`](@ref) or
[`ring_sum!`](@ref), to build one sensor field. `ghosts` says whether `f`
carries valid patch-interface ghost data; see [`delta4_sum!`](@ref).

The choice is made once per sensor, not inside either kernel: both are
full array passes, and a per-point test would cost more than the difference
between the detectors themselves.

It is also made on a type, not on the `Symbol`. `solver.plans.ring_plans` is
`nothing` exactly when no sensor takes `:d8` (under `:delta4`, and under
`:species_d8` without a species sensor), and this case never reaches
`ring_sum!`; reaching it in dead code would leave `bench/jetcheck.jl`
reporting the runtime dispatch of an `apply_along!` on an absent plan, charged
to every run whether or not it uses the detector. Where the plans exist, the
`Symbol` then separates `:d8` from `:species_d8`, under which this function
applies `delta4_sum!`: the species fields take their detector through
`species_detect_sum!` instead. Both settings are setup-time constants
identical on every rank, so either form of the branch is safe to sit above
`ring_sum!`'s collectives.
"""
detect_sum!(out, f, solver, wpow::Int; accumulate::Bool=false,
            parity::NTuple{3,Int}=(1, 1, 1),
            wall_parity::NTuple{3,WallParity}=(1, 1, 1), ghosts::Bool=false) =
    _detect_sum!(out, f, solver, wpow, accumulate, parity, wall_parity, ghosts,
                 solver.plans.ring_plans)

_detect_sum!(out, f, solver, wpow::Int, acc::Bool, par, wpar, gh::Bool,
             ::Nothing) =
    delta4_sum!(out, f, solver, wpow; accumulate=acc, parity=par,
                wall_parity=wpar, ghosts=gh)
function _detect_sum!(out, f, solver, wpow::Int, acc::Bool, par, wpar, gh::Bool,
                      ::Tuple)
    solver.art.detector === :d8 ||
        return delta4_sum!(out, f, solver, wpow; accumulate=acc, parity=par,
                           wall_parity=wpar, ghosts=gh)
    return ring_sum!(out, f, solver, wpow; accumulate=acc, parity=par,
                     wall_parity=wpar, ghosts=gh)
end

# The detector of the species channel on one mass or mole fraction `f`, which
# carries valid interface ghosts and is even at a wall: `ring_sum!` wherever
# the run holds the `:d8` plans, which is under `detector = :d8` and under
# `:species_d8` with a species sensor, and `delta4_sum!` under `:delta4`. The
# same dispatch on the plans' type as `detect_sum!`, without its `Symbol` test.
species_detect_sum!(out, f, solver) =
    _species_detect_sum!(out, f, solver, solver.plans.ring_plans)
_species_detect_sum!(out, f, solver, ::Nothing) =
    delta4_sum!(out, f, solver, 1; ghosts=true)
_species_detect_sum!(out, f, solver, ::Tuple) =
    ring_sum!(out, f, solver, 1; ghosts=true)

"""
    smooth!(f, solver)

One directional smoother pass per active dimension, standing in for Cook's
Gaussian test filter, applied to `f` in place and returned. A fold is crossed
with even parity, which is correct for every field smoothed here: each is a
detector output, and each detector ends in an absolute value. The same holds
at a reflecting wall, where the `:gaussian` smoother closes on the
node-centred mirror with the even rows of [`wall_closures`](@ref). Which
operator runs is `ArtificialProperties.smoother`; see [`smooth_along!`](@ref).

`solver.tmp_a` is scratch and may be overwritten. The halo exchanges along each
active dimension require all ranks to participate. Under
`smoother = :compact`, every rank in each directional sub-communicator must also
enter the distributed line solve.
"""
function smooth!(f, solver)
    for d in 1:3
        solver.decomp.active[d] && _smooth_along_field!(f, solver, PatchSensors(), d)
    end
    return f
end

# Whether the pass along `d` may write its result straight into the field it
# reads. A host solve fills a line's buffer from that line of the field alone,
# before it scatters the line back, and the self-paired mirror fill writes
# only halos, so the in-place pass gives the interior the copy would, without
# the copy's pass over the array. A paired fold's butterfly and a device plan
# keep the copy.
_smooth_in_place(solver, d::Int) = _smooth_in_place(_fold_at(solver, d), solver, d)
_smooth_in_place(::Nothing, solver, d::Int) =
    !(_smooth_plan(_operator_plan(solver.plans.smooth_plans, d), false) isa DevicePlan)
_smooth_in_place(fold::FoldSpec, solver, d::Int) =
    fold.pair === nothing && !(_fold_plan(fold, 1, Val(:smooth), 1, false) isa DevicePlan)

# `C · ρ · max(sensor, 0)` over the interior, the form μ* and β* take. κ* and
# D* carry their own scale in place of ρ, an EOS query and the sound speed
# respectively. The clamp is against a smoother that undershoots, not against
# a negative detector output: |δ⁴f| and |d⁸f| are non-negative by construction.
@inline function _rho_sensor_point!(dest, rho, sensor, C, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        dest[I] = C * rho[I] * max(sensor[I], zero(sensor[I]))
    end
    return nothing
end

"""
    _velocity_sensor!(out, solver)

The μ\\* sensor from the velocity components, unsmoothed, into `out`,
replacing the strain form. Selected by `ArtificialProperties(mu_sensor = :velocity)`.

The sensor is the reduction of Δ_d |D_d u_j| over the (direction, component)
pairs, three velocity components by each active direction and so nine pairs in
a three-dimensional run, smoothed as the strain sensor is; this is Pyranda's
[public `ringV` construction](https://github.com/LLNL/pyranda), and
`ArtificialProperties.reduction` chooses between its MAX and Cook's Σ. The
weight is Δ, against the strain form's Δ², because u carries one derivative
fewer than |S|, and the two agree at the grid scale: a grid-to-grid oscillation
of amplitude A gives 16AΔ either way, so `C_mu` transfers between the settings
as a starting point. Δ_d is the local physical spacing along `d`; see
[`delta4_sum!`](@ref).

The absolute value in |S| = sqrt(S_ij S_ij) places a cusp wherever the strain
passes through zero. Such a cusp is grid-scale structure at any resolution.
Applied to |S|, the two detectors stay within a
factor of 1.8 of each other at every wavelength; applied to the velocity, they
reproduce their designed separation of 569× at eight points per wavelength.

Cost is one detector application per component per active direction, three
times the strain form's, which under `detector = :d8` is three pentadiagonal
line solves per direction versus one. The strain magnitude itself is still
computed, since `scalar_field(solver, :strain_mag)` exposes it as a diagnostic.

Each call carries two parities, which distinguish this from three further
`detect_sum!` calls on scalars. A velocity component is odd across the fold
that reverses its axis, and `vel_parity` supplies that sign. A component is
also odd across a wall normal to its own axis, and at a no-slip wall every
component is, the tangential ones vanishing there with a wall-normal gradient
that an even mirror would read as a cusp; a component tangential to a slip wall is
even. These are the `wall_parity` passed here. Both detectors read it: `:delta4`
mirrors its taps with that sign, and `:d8` selects the closure rows planned for
it, one set per sign at every wall face; see [`ring_sum!`](@ref). A
[`CompositeBC`](@ref) face takes the odd sign for the tangential components only
where every member is a no-slip wall, and a custom reflecting wall takes the even
one.
"""
function _velocity_sensor!(out, solver)
    vel = (solver.u, solver.v, solver.w)
    tangential = (_tangential_wall_signs(solver, 1), _tangential_wall_signs(solver, 2),
                  _tangential_wall_signs(solver, 3))
    fill!(out, 0)
    for j in 1:3
        detect_sum!(out, vel[j], solver, 1; accumulate=true,
                    parity=ntuple(d -> vel_parity(solver, d, j), 3),
                    wall_parity=ntuple(d -> d == j ? (-1, -1) : tangential[d], 3),
                    ghosts=true)
    end
    return out
end

# The (low, high) signs of a velocity component tangential to the walls of
# dimension `d`. An end that reflects nothing reads neither sign and takes the
# other end's, so that `:d8` needs one set of rows for the line.
function _tangential_wall_signs(solver, d::Int)
    solver.decomp.active[d] || return (1, 1)
    lo, hi = solver.bcs[d]
    σ_lo = _face_hook(_adheres, lo, nothing) ? -1 : 1
    σ_hi = _face_hook(_adheres, hi, nothing) ? -1 : 1
    _face_mirror(lo) || return (σ_hi, σ_hi)
    _face_mirror(hi) || return (σ_lo, σ_lo)
    return (σ_lo, σ_hi)
end

# The dilatation rate the compression switch treats as unresolved, as a
# fraction of the grid's own acoustic rate c/Δ. Where the vorticity vanishes, as
# at a cusp of |S| in a solenoidal flow, the switch compares the dilatation with
# this rate alone, so it has to stand far above the round-off of a cancelling
# Δ = ∇·u and far below the dilatation of a captured shock, which is of order
# c/Δ times the jump in Mach number over the few cells the shock covers. The
# literature's absolute 1e-32 meets the second condition and not the first. A
# floor scaled to the local |S| does not either: |S| passes through zero at the
# cusps.
const COMPRESSION_RATE_FLOOR = 0.01

"""
    compression_switch(grad_u, I, rate_floor)

The shock switch H(−Δ)·Δ²/(Δ² + |ω|² + δ²) at one point, from the dilatation
Δ = ∇·u and the vorticity ω (Ducros et al., JCP 152, 1999; in this form Mani,
Larsson & Moin, JCP 228, 2009). It is zero in expansion and small wherever
vorticity dominates dilatation, so multiplying a sensor by it restricts that
sensor to compression. δ is `rate_floor`, a rate of strain below which a
compression counts as unresolved. With δ > 0 the switch goes to zero with Δ
and is continuous there, so the round-off of a dilatation that cancels cannot
turn β\\* on.

`grad_u[d, j]` is ∂u_j/∂x_d, so the trace is the dilatation and the
off-diagonal pairs are the curl. Both are available wherever the
sensors are built, so the switch evaluates no further derivatives. `I` is a
`CartesianIndex` into the padded arrays.
"""
@inline function compression_switch(grad_u, I, rate_floor)
    @inbounds begin
        div = grad_u[1, 1][I] + grad_u[2, 2][I] + grad_u[3, 3][I]
        w1 = grad_u[2, 3][I] - grad_u[3, 2][I]
        w2 = grad_u[3, 1][I] - grad_u[1, 3][I]
        w3 = grad_u[1, 2][I] - grad_u[2, 1][I]
        # The smallest normal number keeps a quiescent point whose sound speed
        # is zero (an inadmissible state) from reading 0/0.
        ratio = div^2 / (div^2 + w1^2 + w2^2 + w3^2 + rate_floor^2 +
                         floatmin(typeof(div)))
        return ifelse(div < 0, ratio, zero(div))
    end
end

"""
    gate_beta!(solver)

Multiply `solver.beta_art` in place by `compression_switch`, leaving the
Cook strain sensor that produced it untouched. Selected by
`ArtificialProperties(beta_sensor = :gated_strain)`.

This is the shock-switch half of the Mani, Larsson & Moin refinement without
the sensor-field half. The two are separable and they do different things: the
switch confines β\\* to compression, while changing the sensor from |S| to Δ
also changes *how much* β\\* a given compression produces. The second half
loses the coordinate folds (see `_dilatation_point!`), so this variant takes the
first half alone.

Cost is one pointwise pass over the interior of `solver.beta_art`, reading
`solver.grad_u` and the sound speed of the current primitives. It builds no
sensor, smooths nothing, runs no line solve and communicates nothing, unlike
`:dilatation`.

The rate floor of the switch is `COMPRESSION_RATE_FLOOR` · c/Δ, with c the
local sound speed and Δ the largest local physical spacing among the active
directions, so without vorticity the switch falls to one half where a
compression changes the velocity by one percent of c per cell. The largest
spacing is the choice that leaves a shock along the coarse direction of a
stretched grid captured: its dilatation scales with the inverse of that
spacing, and the smallest spacing would raise the floor above it by the aspect
ratio.

The floor is what suppresses β\\* at a cusp of |S|. The strain sensor is a
high-pass, so it peaks where |S| passes through zero with a kink, and the
vorticity generally vanishes there too, which leaves the switch no other term
to compare the dilatation with.
"""
function gate_beta!(solver)
    _launch_gate!(solver.beta_art, solver.c, solver.field_tuples.grad_u, solver.inv_h,
                  solver.h, solver.decomp)
    return solver
end

function _launch_gate!(beta_art, c, grad_u, inv_h, h, decomp)
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    return pointwise!(_gate_beta_point!, beta_art, nx, ny, nz, beta_art, c, grad_u,
                      inv_h[1], inv_h[2], inv_h[3], h, decomp.active, o1, o2, o3)
end

# Whether β* carries the compression switch: `:gated_strain` and `:dilatation`.
_gated(art::ArtificialProperties) =
    art.beta_sensor === :gated_strain || art.beta_sensor === :dilatation

@inline function _gate_beta_point!(beta_art, c, grad_u, ih1, ih2, ih3, h, active,
                                   o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        z = zero(c[I])
        Δ = max(ifelse(active[1], h[1] / ih1[I], z),
                ifelse(active[2], h[2] / ih2[I], z),
                ifelse(active[3], h[3] / ih3[I], z))
        rate_floor = oftype(z, COMPRESSION_RATE_FLOOR) * c[I] / Δ
        beta_art[I] *= compression_switch(grad_u, I, rate_floor)
    end
    return nothing
end

"""
    _dilatation_point!(tmp_a, grad_u, o1, o2, o3, i, j, k)

The dilatation Δ = ∇·u at one point, the field the β\\* sensor is built
from in place of the strain magnitude under
`ArtificialProperties(beta_sensor = :ungated_dilatation)`, and under
`= :dilatation`, which multiplies the coefficient by `compression_switch`.

The sensor is the reduction of |D_d Δ| over the active directions, weighted by
the squared local physical spacing along `d` as the strain sensor is
([`delta4_sum!`](@ref)), for the detector D named by `ArtificialProperties.detector`,
built from the dilatation Δ = ∇·u and
smoothed as the strain sensor is. The ungated form is the one the reference
implementation uses. The gated form multiplies it by `compression_switch`
(Mani, Larsson & Moin, JCP 228, 2009; Kawai, Shankar &
Lele, JCP 229, 2010), which restricts β\\* to compression, where bulk viscosity
has a physical interpretation; `gate_beta!` applies that same switch to the
unchanged strain sensor, which is the other half of the same refinement and
avoids the additional detector and smoothing passes described below.

Either form applies the same detector, weights and smoothing as the strain
sensor and differs only in the field underneath: Δ, the signed sum of the three
diagonal strain components, in place of |S|, the root-sum-square of all nine.
The two therefore respond differently in two ways. Δ carries no off-diagonal
component and is signed, so pure shear leaves it at zero while reaching |S|, and
compression on one axis against expansion on another cancels in Δ while adding
in |S|. That is the sense in which the strain form places β\\* where nothing is
being compressed, and the switch above corrects it. Δ also grows with
the number of axes compressing at once where |S| grows as its square root:
isotropic compression at rate a along n axes gives |Δ| = na against |S| = a√n.
The converging geometries compress along two or three axes at once, so the
second difference is largest there.

Cost is one extra `detect_sum!` and one extra `smooth!` per RHS evaluation
whenever μ\\* still needs the strain sensor. The smoothing is one pass per
active dimension, and a line solve only under `smoother = :compact`. `grad_u`
supplies both Δ and ω, so the switch itself adds no derivatives.

The dilatation halo exchange and the distributed solves in `detect_sum!` and
`smooth!` require every rank to call this function in the same order.

Every setting reproduces to round-off under a changed decomposition, the
switched forms included, because the switch is continuous at Δ = 0
(`compression_switch`).
"""
@inline function _dilatation_point!(tmp_a, grad_u, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        tmp_a[I] = grad_u[1, 1][I] + grad_u[2, 2][I] + grad_u[3, 3][I]
    end
    return nothing
end

"""
    compute_artificial!(solver, Q)

Fill `solver.mu_art`, `solver.beta_art` and `solver.kappa_art`, and
`solver.D_art` when the equation set carries more than one species, from the
current primitives and (metric-corrected) velocity gradients. A single-species
run never enters the per-species sweep, so its `D_art` keeps the zeros it was
allocated with. Under the default `ArtificialProperties.species_flux = :partial_density`
and under `:bulk` the species sweep builds one diffusivity
(`_bulk_species_sensor!`) and writes it into every `D_art[k]`.
`solver.strain_mag` is written whichever sensors are selected, since
`scalar_field(solver, :strain_mag)` exposes it. `Q` is the padded conserved
array, read only for the internal energy behind the κ\\* sensor.
No-op if disabled.

Every sensor weight is the local physical spacing, `solver.h[d]` divided by
`solver.inv_h[d]` at the point ([`delta4_sum!`](@ref)), and the mass-fraction
bound takes the geometric mean of the active ones at the same point. On a
Cartesian grid with no `Stretch` those are the constant `solver.h`.

On a patch with a refined level inside it, each sensor is set to zero before
smoothing at the nodes the level's restriction overwrites: the level resolves
what those nodes hold, and the coefficients sensed there at the patch's
spacing would otherwise bound the patch's step.

The caller supplies the primitives and the velocity gradients: `compute_rhs!`
runs `compute_primitives_and_gradients!` on the same `Q` immediately before
this. Every rank must call this function because `smooth!` exchanges halos
along every active dimension, and both it and `detect_sum!` may run distributed
line solves. The `enabled` early return precedes those operations and is safe
because `ArtificialProperties` is a setup-time constant identical on every rank.

`solver.sensor`, `solver.sensor_sp`, `solver.tmp_a`, and `solver.tmp_b` are
scratch for the RHS computation, as is `solver.ring_buf` under
`detector = :d8`. After the coefficient arrays have been assembled, later RHS
phases may overwrite `sensor_sp`, `tmp_a`, `tmp_b`, and `ring_buf`.
`NSCBCOutflowBC` uses `tmp_b` and `sensor_sp` for transverse pressure
derivatives under this contract. At a spherical origin `sensor_sp` holds
q = p − β\\* ∇·u from the end of the coefficients to the end of the flux
divergence (`_isotropic_scalar!`), so of the later phases only `correct_rhs!`
and those after it may borrow it.

`solver.strain_mag` and `solver.sensor` are retained after the RHS so that
`scalar_field(solver, :strain_mag)` and `:sensor` can return the most recently
computed values. Later RHS phases, boundary conditions, and source terms must
not overwrite them. The workspace records the patch whose pass wrote them (see
[`RHSWorkspace`](@ref)), and `scalar_field` refuses them for any other patch.
Any additional post-artificial reader of the other scratch fields must provide
its own storage.
"""
function compute_artificial!(solver, Q, mask_child::Bool=true)
    solver.art.enabled || return solver   # arrays stay zero from allocation
    _compute_artificial!(patch_fields(solver), solver.eos, solver.art,
                         equation_layout(solver.equations), Q, solver, mask_child)
    _mark_sensors!(solver)
    return solver
end

# Positional form of the detector for the stages below, which reach it
# through an unspecialized handle. A keyword call through a dynamic dispatch
# builds its NamedTuple on the heap, and a floating-point argument is boxed,
# so the calls through the handle take only arrays, the handle, and small
# integers or Bools (which Julia keeps preallocated), and the callee reads
# constants off the handle itself, as `_shared_species_sensor!` does.
_detect!(out, f, solver, wpow::Int, ghosts::Bool) =
    detect_sum!(out, f, solver, wpow; ghosts=ghosts)

# The κ* detector on the internal energy `e`, which holds its halos: the mirror
# of `_detect!` at every wall but an isothermal one, where the temperature is odd
# about the wall's and the composition even. `:delta4` reads that continuation
# from two ghost layers written here into the unused halo of `e` past the wall;
# `:d8` builds it from its two sets of wall rows (`_ring_isothermal!`). `e` is
# scratch whose layers past a wall held no data, and each later pass on the array
# writes its own field over the padded extent before a detector reads it.
_detect_energy!(out, e, solver, Q) =
    _detect_energy!(out, e, solver, Q, solver.plans.ring_plans)
_detect_energy!(out, e, solver, Q, ::Nothing) = _delta4_energy!(out, e, solver, Q)
_detect_energy!(out, e, solver, Q, ::Tuple) =
    solver.art.detector === :d8 ?
    ring_sum!(out, e, solver, 1; ghosts=true, energy_state=Q) :
    _delta4_energy!(out, e, solver, Q)

function _delta4_energy!(out, e, solver, Q)
    filled = ((_energy_ghosts!(e, solver, Q, 1, 1), _energy_ghosts!(e, solver, Q, 1, 2)),
              (_energy_ghosts!(e, solver, Q, 2, 1), _energy_ghosts!(e, solver, Q, 2, 2)),
              (_energy_ghosts!(e, solver, Q, 3, 1), _energy_ghosts!(e, solver, Q, 3, 2)))
    return delta4_sum!(out, e, solver, 1; ghosts=true, wall_ghosts=filled)
end

# Fill the ghost layers of `e` past one face where it is isothermal, and say
# whether they were. The type test keeps every other condition clear of the
# hook's dispatch and of the boxed argument.
function _energy_ghosts!(e, solver, Q, d::Int, side::Int)
    solver.decomp.active[d] || return false
    bc = solver.bcs[d][side]
    (bc isa NoSlipWallBC || bc isa CompositeBC) || return false
    return _face_hook(_fill_energy_ghosts!, bc, (e, solver, Q, d, side))
end

# The bracket of the shared species diffusivity into `acc`, with the
# constants of `_bulk_species_sensor!` read off the solver.
function _shared_species_sensor!(acc, solver)
    art = solver.art
    h_bound, inv_n = _species_bound_length(solver.decomp, solver.h, art.C_D)
    a1, a2, a3 = solver.decomp.active
    ih1, ih2, ih3 = solver.inv_h
    return _bulk_species_sensor!(acc, solver, art.C_D, art.C_Y, h_bound, inv_n,
                                 ih1, ih2, ih3, a1, a2, a3, art.Y_tolerance)
end

# The mass-fraction bound's length is the geometric mean of the local physical
# spacings over the active directions. The product of the computational ones
# and the exponent are the same at every point; the point supplies the
# product of the `inv_h` that divide them.
function _species_bound_length(decomp, h, C_D)
    h_bound = one(C_D)
    n_active = 0
    for d in 1:3
        decomp.active[d] || continue
        h_bound *= h[d]
        n_active += 1
    end
    return h_bound, one(C_D) / n_active
end

# --- The stages -----------------------------------------------------------------
#
# The coefficients are built in five stages, the same for one patch and for a
# tiled level (`_level_artificial!`, level_sensors.jl), which differ only in
# what runs between them:
#
#   sense         the strain magnitude, and the dilatation where β* is built
#                 from it, over the interior (`_sense_stage!`)
#   detect        every sensor, unsmoothed, into the array that holds it until
#                 its coefficient is written (`_detect_stage!`), then the
#                 child-level mask (`_mask_sensors!`)
#   smooth        one direction at a time, every sensor (`_smooth_sensors!`)
#   coefficients  in place over the smoothed sensors (`_coefficient_stage!`)
#
# One patch (`PatchSensors`) fills the rank halos of the sensed fields before
# the detectors and of each sensor before each smoothing direction, and reads
# no interface ghosts. A tiled level (`LevelSensors`) fills them over the
# level's same-level records between the stages, so its detectors on the
# sensed fields and its smoother read the ghost layers at every interface.
# The two also hold the sensed fields and the internal-energy sensor in
# different arrays (`_sensor_slots`): one patch in its workspace, whose
# `strain_mag` and `sensor` `scalar_field` reads afterwards, and a level in
# each tile's `sensed_fields` and `kappa_art`, since the tiles share one
# workspace and the stages run every tile before the next stage starts. Every
# other sensor waits in the coefficient array it becomes (`_foreach_sensor_array`),
# whose ghost layers keep the sensor's exchanged values afterwards: every reader
# of a coefficient (the fluxes, `max_rate`, the metric sources, the outputs)
# takes the interior, and clearing the layers would cost a pass per array.
#
# The stages that launch per-point bodies take the field storage `f` (a
# `PatchFields`, typed by T and the array types only), the EOS, the
# parameters, the equation layout as integers and the conserved array, so
# that every `pointwise!` launch is a static call with concrete arguments.
# The solver arrives as `ops`, unspecialized: it is consulted only by the
# operators that depend on plan, fold and wall types (the detectors and the
# smoother), each one dynamic dispatch in front of a whole-array sweep whose
# callee specializes on the concrete solver. Those calls pass only arrays
# loaded from `f`, the already-boxed handle, a singleton and small integers,
# so none of them allocates.

struct PatchSensors end
struct LevelSensors end

# The strain magnitude, the dilatation and the internal-energy sensor of one
# patch, held in its workspace. The dilatation is read by its detector before
# `tmp_a` takes the internal energy.
_sensor_slots(f, ::PatchSensors) = (f.strain_mag, f.tmp_a, f.sensor)

_strain_sensed(art::ArtificialProperties) =
    art.mu_sensor === :strain || art.beta_sensor === :strain ||
    art.beta_sensor === :gated_strain
_dilatation_sensed(art::ArtificialProperties) =
    art.beta_sensor === :dilatation || art.beta_sensor === :ungated_dilatation
_strain_beta(art::ArtificialProperties) =
    art.beta_sensor === :strain || art.beta_sensor === :gated_strain

# `g(f)` for each array that holds a sensor between detection and the
# coefficients, in this order: the μ* sensor in `mu_art` unless β* shares
# the strain sensor, the β* sensor in `beta_art`, the internal-energy sensor
# in `slots[3]`, and the species sensor in `D_art[1]` where one diffusivity
# serves every species or in each `D_art[k]` under `:fickian`.
@inline function _foreach_sensor_array(g::G, p, slots, art::ArtificialProperties,
                                       n_species::Int) where {G}
    shared_strain = art.mu_sensor === :strain && _strain_beta(art)
    shared_strain || g(p.mu_art)
    g(p.beta_art)
    g(slots[3])
    if n_species > 1
        if _shared_species_diffusivity(art, n_species)
            g(p.D_art[1])
        else
            foreach(g, p.D_art)
        end
    end
    return nothing
end

# The body of `compute_artificial!` on one patch: the five stages with the
# rank-halo exchanges between them, then the compression switch of a gated
# β*, which a tiled level leaves to each tile's right-hand side
# (`_artificial_step!`, rhs.jl), the shared workspace holding one tile's
# velocity gradients at a time.
function _compute_artificial!(f, eos, art, eqi, Q, @nospecialize(ops),
                              mask_child::Bool=true)
    sync = PatchSensors()
    slots = _sensor_slots(f, sync)
    decomp = f.decomp
    _sense_stage!(f, art, slots)
    _strain_sensed(art) && exchange_halos!(slots[1], decomp)
    _dilatation_sensed(art) && exchange_halos!(slots[2], decomp)
    _detect_stage!(f, eos, art, eqi, Q, ops, slots, false)
    _mask_sensors!(ops, sync, mask_child)
    for d in 1:3
        decomp.active[d] && _smooth_sensors!(ops, sync, d)
    end
    _coefficient_stage!(f, eos, art, eqi, slots)
    _gated(art) && _launch_gate!(f.beta_art, f.c, f.ft.grad_u, f.inv_h, f.h, decomp)
    return nothing
end

# The sensed fields over the interior, from the velocity gradients the
# workspace holds: the strain magnitude, which is computed whichever sensors
# are selected, since `scalar_field(solver, :strain_mag)` exposes it, and the
# dilatation where β* is built from it.
function _sense_stage!(f, art, slots)
    decomp = f.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    grad_u = f.ft.grad_u
    pointwise!(_strain_mag_point!, slots[1], nx, ny, nz,
               slots[1], _dims_tuple(grad_u, Val(3)), o1, o2, o3)
    _dilatation_sensed(art) &&
        pointwise!(_dilatation_point!, slots[2], nx, ny, nz, slots[2], grad_u,
                   o1, o2, o3)
    return nothing
end

# Every sensor before smoothing, each into the array `_foreach_sensor_array`
# names for it. `ghosts` says the sensed fields carry interface ghosts, which
# only a tiled level's exchange fills; the internal energy, the velocity and
# the mass fractions carry them on every patch.
#
# The strain sensor is Δ_d² |D_d S| reduced over directions for the selected
# detector D. One sensor serves μ* and β* where both are built from it, which
# is the default configuration. μ* may instead come from the velocity
# components (`_velocity_sensor!`), and β* from the dilatation
# (`_dilatation_point!`). The κ* sensor is Σ_d Δ_d |D_d e|; κ* = C_κ ·
# scale(EOS) · sensor, with the scale ρc/T_ion for the gas models. Internal
# energy comes straight from Q, less the species' energy zeros where the EOS
# declares any (`energy_gauge`), so that the sensor does not read the enthalpy
# reference as structure at a composition gradient; the scale is an EOS query
# (see the note in physics.jl on why it is the weaker of the two abstractions
# and what it is still singular in).
#
# Per-species D*_k = c · G[max(C_D Σ_d Δ_d |D_d Y_k|, C_Y Δ_g (Y_k's excursion
# outside [0, 1] beyond Y_tolerance))]. The bound is folded into the ringing
# sensor before the one smoothing pass, Cook's single filter of the whole
# bracket, so it costs one pointwise pass and no line solve; smoothing the
# two separately measures the same to three digits. Costs n_species filter
# sweeps per RHS; the flux assembly's correction velocity keeps Σ_k J_k = 0
# despite unequal D_k. Only meaningful with more than one species. Under
# `species_flux = :partial_density` or `:bulk` one sensor serves every species
# (`_bulk_species_sensor!`).
function _detect_stage!(f, eos, art, eqi, Q, @nospecialize(ops), slots, ghosts::Bool)
    n_species, _, i_energy, (m1, m2, m3) = eqi
    decomp = f.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    _strain_sensed(art) &&
        _detect!(_strain_beta(art) ? f.beta_art : f.mu_art, slots[1], ops, 2, ghosts)
    art.mu_sensor === :velocity && _velocity_sensor!(f.mu_art, ops)
    _dilatation_sensed(art) && _detect!(f.beta_art, slots[2], ops, 2, ghosts)
    nxf, nyf, nzf = padded_extent(decomp)
    pointwise!(_internal_energy_point!, f.tmp_a, nxf, nyf, nzf,
               f.tmp_a, Q, f.rho, m1, m2, m3, i_energy)
    # A pass of its own, so that without energy zeros to remove the sensed
    # energy keeps every bit of the stored one.
    has_energy_gauge(eos) &&
        pointwise!(_energy_gauge_point!, f.tmp_a, nxf, nyf, nzf,
                   f.tmp_a, eos, Q, f.rho, n_species)
    exchange_halos!(f.tmp_a, decomp)
    # The array inside the `ConservedState` wrapper: the wrapper would be boxed
    # by the dispatch on `ops`, once per call on every run.
    _detect_energy!(slots[3], f.tmp_a, ops, parent(Q))
    n_species > 1 || return nothing
    if _shared_species_diffusivity(art, n_species)
        _shared_species_sensor!(f.D_art[1], ops)
        return nothing
    end
    C_D, C_Y, Y_tolerance = art.C_D, art.C_Y, art.Y_tolerance
    h_bound, inv_n = _species_bound_length(decomp, f.h, C_D)
    a1, a2, a3 = decomp.active
    ih1, ih2, ih3 = f.inv_h
    for sp in 1:n_species
        D = f.D_art[sp]
        species_detect_sum!(D, f.Y[sp], ops)
        pointwise!(_species_bound_point!, D, nx, ny, nz, D, f.Y[sp], C_D, C_Y,
                   h_bound, inv_n, ih1, ih2, ih3, a1, a2, a3, Y_tolerance,
                   o1, o2, o3)
    end
    return nothing
end

# Every sensor set to zero at the nodes a child level's restriction
# overwrites, ahead of the first smoothing pass (`_mask_child_sensor!`, rhs.jl).
function _mask_sensors!(solver, sync, mask_child::Bool)
    _sensor_mask_patch(solver, mask_child) || return nothing
    _foreach_sensor_array(solver, _sensor_slots(solver, sync), solver.art,
                          solver.equations.n_species) do g
        _mask_child_sensor!(g, solver)
    end
    return nothing
end

# Every sensor smoothed along `d` (`_smooth_along_field!`).
function _smooth_sensors!(solver, sync, d::Int)
    _foreach_sensor_array(solver, _sensor_slots(solver, sync), solver.art,
                          solver.equations.n_species) do g
        _smooth_along_field!(g, solver, sync, d)
    end
    return nothing
end

# One field smoothed along `d`. On one patch the field's rank halos along `d`
# are exchanged first and the smoother writes in place where its plan allows;
# a level's exchange has filled the ghost layers, which the smoother's
# interface rows read.
function _smooth_along_field!(g, solver, ::PatchSensors, d::Int)
    # Only dimension d: the filter about to run is a 1-D stencil along d, so
    # the other two dimensions' halos are dead. `exchange_halos!` would
    # refresh all three every time round the loop, three times the traffic
    # needed in a 3-D run, on a routine that runs once per sensor per species
    # per RHS.
    exchange_dim!(g, solver.decomp, d)
    if _smooth_in_place(solver, d)
        smooth_along!(g, g, solver, d, 1)
    else
        smooth_along!(solver.tmp_a, g, solver, d, 1)
        copy_interior!(g, solver.tmp_a, solver.decomp)
    end
    return g
end
function _smooth_along_field!(g, solver, ::LevelSensors, d::Int)
    smooth_along!(solver.tmp_a, g, solver, d, 1, true)
    copy_interior!(g, solver.tmp_a, solver.decomp)
    return g
end

# The coefficients from the smoothed sensors, in place, together with the
# strain magnitude and the smoothed internal-energy sensor in the workspace's
# `strain_mag` and `sensor` where the slots held them elsewhere. Each body
# reads its sensor at a point before it writes that point, so a coefficient
# array may hold its own sensor; the shared species sensor in `D_art[1]` is
# read into the other species first.
#
# The coefficients are read into locals, not off `art` inside the loops. A
# threaded closure that captures the struct allocates once per region in
# proportion to the closure's size: 768 B per RHS call when this was written
# the obvious way. The driver is that size, not `beta_sensor` making
# ArtificialProperties non-isbits, since an isbits struct of the same shape
# measures the same +128 B per region when captured. Unpacking is therefore
# the fix, and a further ArtificialProperties field costs nothing so long as
# no loop closes over the struct. A field consulted *inside* a loop is the
# case to avoid: keep the test at a function barrier, as `beta_sensor` is here.
function _coefficient_stage!(f, eos, art, eqi, slots)
    n_species = eqi[1]
    decomp = f.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    C_mu, C_beta, C_kappa = art.C_mu, art.C_beta, art.C_kappa
    slots[1] === f.strain_mag || copy_interior!(f.strain_mag, slots[1], decomp)
    slots[3] === f.sensor || copy_interior!(f.sensor, slots[3], decomp)
    mu, beta, rho = f.mu_art, f.beta_art, f.rho
    if art.mu_sensor === :strain && _strain_beta(art)
        pointwise!(_mu_beta_point!, mu, nx, ny, nz, mu, beta, rho, beta,
                   C_mu, C_beta, o1, o2, o3)
    else
        pointwise!(_rho_sensor_point!, mu, nx, ny, nz, mu, rho, mu, C_mu,
                   o1, o2, o3)
        pointwise!(_rho_sensor_point!, beta, nx, ny, nz, beta, rho, beta,
                   C_beta, o1, o2, o3)
    end
    kappa = f.kappa_art
    pointwise!(_kappa_point!, kappa, nx, ny, nz, kappa, eos, rho, f.c,
               f.T_ion, f.cp_mix, slots[3], C_kappa, o1, o2, o3)
    n_species > 1 || return nothing
    D = f.D_art
    shared = _shared_species_diffusivity(art, n_species)
    for sp in n_species:-1:1
        src = shared ? D[1] : D[sp]
        pointwise!(_species_diffusivity_point!, src, nx, ny, nz, D[sp], f.c, src,
                   o1, o2, o3)
    end
    return nothing
end

"""
    _bulk_species_sensor!(acc, solver, C_D, C_Y, h_bound, inv_n, ih1, ih2, ih3,
                          a1, a2, a3, Y_tolerance)

The species sensor of [`compute_artificial!`](@ref) under
`ArtificialProperties.species_flux = :partial_density` or `:bulk`, before
smoothing, into the interior of `acc`: the bracket of one diffusivity
D_b = c · G[max_k max_{f ∈ {Y_k, X_k}} max(C_D Δ_d|D_d f|, C_Y Δ_g excursion(f))],
which the coefficient stage writes into every `solver.D_art[k]`, so that the
checkpoint's coefficient block and `max_rate`'s diffusive rate see it where
they saw the Fickian D\\*_k. The arguments after `solver` are the unpacked
constants and geometry of the caller (`_shared_species_sensor!`).

Each species contributes two fields to the maximum, its mass fraction and its
mole fraction from [`mole_fraction`](@ref), and the two do different work. On
a two-gas interface of density ratio R the mole fraction is the volume
fraction and sits where the density jumps; a sensor on it carries a shock
through the interface at R = 100, which the mass-fraction sensor loses. The
mass fraction on the light side amplifies a volume-fraction ringing by up to
R (Y_l = (1 − V)/(1 + (R − 1)V) at equal γ), so a sensor on it is what bounds
Y, and the mole-fraction sensor is blind to that ringing at the 1e-3 level.
The maximum over both is Pyranda's combination of mass- and volume-fraction
detectors, as reported by
[Brill, Olson & Bokman (2025, eqs. 33–37)](https://arxiv.org/abs/2503.12680).

Scratch: `solver.tmp_b` holds one field's detector output and `solver.tmp_a`
the mole fraction over the padded extent, computed from the padded `Y` that
`primitives!` fills, so no exchange is needed before the detector reads it.
Every rank must call this: the detector carries the collectives recorded on
`compute_artificial!`.
"""
function _bulk_species_sensor!(acc, solver, C_D, C_Y, h_bound, inv_n, ih1, ih2, ih3,
                               a1, a2, a3, Y_tolerance)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    nxf, nyf, nzf = padded_extent(decomp)
    n_species = solver.equations.n_species
    fill!(acc, 0)
    # With two species Y_2 = 1 − Y_1 and X_2 = 1 − X_1, so the second species'
    # detector outputs and excursions equal the first's to round-off and add
    # nothing to the maximum; one species is sensed. The mole fraction's floor
    # and clamp break the symmetry only at a state whose mixture gas constant
    # has reached zero.
    for sp in 1:(n_species == 2 ? 1 : n_species)
        species_detect_sum!(solver.tmp_b, solver.Y[sp], solver)
        pointwise!(_species_bound_point!, solver.tmp_b, nx, ny, nz,
                   solver.tmp_b, solver.Y[sp], C_D, C_Y, h_bound, inv_n,
                   ih1, ih2, ih3, a1, a2, a3, Y_tolerance, o1, o2, o3)
        pointwise!(_max_into_point!, acc, nx, ny, nz, acc, solver.tmp_b,
                   o1, o2, o3)
        pointwise!(_mole_fraction_point!, solver.tmp_a, nxf, nyf, nzf,
                   solver.tmp_a, solver.eos, solver.field_tuples.Y, sp,
                   n_species)
        species_detect_sum!(solver.tmp_b, solver.tmp_a, solver)
        pointwise!(_species_bound_point!, solver.tmp_b, nx, ny, nz,
                   solver.tmp_b, solver.tmp_a, C_D, C_Y, h_bound, inv_n,
                   ih1, ih2, ih3, a1, a2, a3, Y_tolerance, o1, o2, o3)
        pointwise!(_max_into_point!, acc, nx, ny, nz, acc, solver.tmp_b,
                   o1, o2, o3)
    end
    return acc
end

@inline function _mole_fraction_point!(X, eos, Y, sp, n_species, i, j, k)
    @inbounds X[i, j, k] = mole_fraction(eos, sp, Y, CartesianIndex(i, j, k),
                                         n_species)
    return nothing
end

@inline function _max_into_point!(acc, src, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        acc[I] = max(acc[I], src[I])
    end
    return nothing
end

# Per-point bodies of the sensor-to-coefficient loops above, in order of use.
# `gu[a][b]` is `grad_u[a, b]`, the rows as a tuple (`_dims_tuple`): read
# through the matrix, each of the 18 terms reloaded its array from the matrix
# and that array's size at every point, which cost 10 ns per point, more than
# the stage update. The sum runs over b, then a, in the order of the loop it
# unrolls.
@inline function _strain_mag_point!(strain_mag, gu, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        ss = zero(gu[1][1][I])
        Base.Cartesian.@nexprs 3 b -> Base.Cartesian.@nexprs 3 a -> begin
            Sab = (gu[a][b][I] + gu[b][a][I]) / oftype(ss, 2)
            ss += Sab * Sab
        end
        strain_mag[I] = sqrt(ss)
    end
    return nothing
end

@inline function _mu_beta_point!(mu_art, beta_art, rho, sensor, C_mu, C_beta,
                                 o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        ρsensor = rho[I] * max(sensor[I], zero(sensor[I]))
        mu_art[I]   = C_mu   * ρsensor
        beta_art[I] = C_beta * ρsensor
    end
    return nothing
end

@inline function _internal_energy_point!(tmp_a, Q, rho, m1, m2, m3, i_energy,
                                         i, j, k)
    @inbounds begin
        ρ = positive_floor(rho[i, j, k])
        ke = (Q[i,j,k,m1]^2 + Q[i,j,k,m2]^2 + Q[i,j,k,m3]^2) /
             (oftype(ρ, 2) * ρ)
        tmp_a[i, j, k] = (Q[i, j, k, i_energy] - ke) / ρ
    end
    return nothing
end

@inline function _energy_gauge_point!(tmp_a, eos, Q, rho, n_species, i, j, k)
    @inbounds begin
        ρ = positive_floor(rho[i, j, k])
        zero_point = zero(ρ)
        for sp in 1:n_species
            zero_point += Q[i, j, k, sp] * energy_gauge(eos, sp)
        end
        tmp_a[i, j, k] -= zero_point / ρ
    end
    return nothing
end

@inline function _kappa_point!(kappa_art, eos, rho, c, T_ion, cp_mix, sensor,
                               C_kappa, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        scale = artificial_conductivity_scale(eos, rho[I], c[I], T_ion[I], cp_mix[I])
        kappa_art[I] = C_kappa * scale * max(sensor[I], zero(sensor[I]))
    end
    return nothing
end

# The dead band is not a tuning: the five RK stages overshoot a smooth
# profile that touches a bound by O(h²) where the completed step does not
# (6e-6 at N = 64, falling 4× per doubling), and a bound that acts on those
# transients costs 1.5 orders of accuracy on such a profile. Evaluating the
# excursion at stage 1 only measures the same as the dead band on every case
# tried, at the price of a stored field per species; the dead band stores
# nothing.
@inline function _species_bound_point!(sensor_sp, Y_sp, C_D, C_Y, h_bound, inv_n,
                                       ih1, ih2, ih3, a1, a2, a3, Y_tolerance,
                                       o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        y = Y_sp[I]
        excursion = max(zero(y), -y - Y_tolerance, y - one(y) - Y_tolerance)
        s = C_D * sensor_sp[I]
        # The geometric mean costs a `pow` and is wanted only where the bound
        # is active, which is nowhere on a profile that stays inside [0, 1].
        # The ringing sensor is a sum of absolute values, so `s` is
        # nonnegative and the skipped `max` would return it unchanged.
        if excursion > zero(excursion)
            ihp = one(h_bound)
            a1 && (ihp *= ih1[I])
            a2 && (ihp *= ih2[I])
            a3 && (ihp *= ih3[I])
            s = max(s, C_Y * (h_bound / ihp)^inv_n * excursion)
        end
        sensor_sp[I] = s
    end
    return nothing
end

@inline function _species_diffusivity_point!(D_sp, c, sensor_sp,
                                             o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        D_sp[I] = c[I] * max(sensor_sp[I], zero(sensor_sp[I]))
    end
    return nothing
end
