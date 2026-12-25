# Explicit source-term interface. Source collections are tuples so every
# source type remains visible to inference and the recursion compiles away.

"""
    ConstantBodyForce(acceleration)
    ConstantBodyForce(; acceleration=(0.0, -9.81, 0.0))

Uniform body acceleration with three physical components in the
coordinate-aligned orthonormal basis. At each interior point it adds
`rho * acceleration` to momentum and `dot(M, acceleration)` to total energy,
with `rho` the mixture density summed over the species entries of `Q` and `M`
the mass flux. `M` is `rho * u` for one species and under
`species_flux = :fickian`. The `:partial_density` and `:bulk` species channels
move mixture mass, and `M` is then the sum of the assembled species fluxes, so
that the work done on that mass balances its change of potential energy.

The positional form accepts a three-tuple of real values and promotes them to
a common numeric type. The keyword form defaults to a gravity-like acceleration
in the negative second direction. Values must use the length/time-squared unit
consistent with the rest of the problem.

A component normal to a [`SymmetryPlaneBC`](@ref), or along the folded
coordinate of an [`AxisBC`](@ref), [`OriginBC`](@ref) or [`PoleBC`](@ref), is
rejected at setup, since a mirrored pressure cannot balance it. A custom source
is not checked for this.
"""
struct ConstantBodyForce{T}
    acceleration::NTuple{3,T}
end

function ConstantBodyForce(acceleration::NTuple{3,<:Real})
    values = promote(acceleration...)
    return ConstantBodyForce{typeof(values[1])}(values)
end

ConstantBodyForce(; acceleration=(0.0, -9.81, 0.0)) =
    ConstantBodyForce(acceleration)

# The work a body force does on the mass flux beyond ρu of a shared-D_b species
# channel (`_excess_mass_flux`, metric.jl). The continuity equation moves mass
# with the sum of the species fluxes, so the potential energy ρΦ changes by the
# work on that sum; the work on ρu alone leaves the difference out of the
# total energy.
@inline function _mass_flux_work_point!(dQ, Q, flux, g1, g2, g3, active, n_species,
                                        m1, m2, m3, i_energy, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        J1 = _excess_mass_flux(flux, 1, active[1], n_species, Q[I, m1], I)
        J2 = _excess_mass_flux(flux, 2, active[2], n_species, Q[I, m2], I)
        J3 = _excess_mass_flux(flux, 3, active[3], n_species, Q[I, m3], I)
        dQ[I, i_energy] += J1 * g1 + J2 * g2 + J3 * g3
    end
    return nothing
end

@inline function _body_force_point!(dQ, Q, g1, g2, g3, n_species,
                                    m1, m2, m3, i_energy, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        rho = zero(eltype(Q))
        for sp in 1:n_species
            rho += Q[I, sp]
        end
        dQ[I, m1] += rho * g1
        dQ[I, m2] += rho * g2
        dQ[I, m3] += rho * g3
        dQ[I, i_energy] += Q[I, m1] * g1 + Q[I, m2] * g2 + Q[I, m3] * g3
    end
    return nothing
end

"""
    add_source!(source, solver, dQ, Q, t)

Add one explicit source to the assembled conserved RHS at Runge-Kutta
stage time `t`. `Q` and `dQ` are halo-padded conserved arrays indexed
`[I, component]`, with the component layout defined by `solver.equations`.
Extend this function for a custom concrete source type and place instances in
`Problem.sources`. The method runs on every rank and must preserve that
component layout.

A custom method mutates only the rank-local interior of `dQ`, adds to the
contributions present without overwriting them, and returns `dQ`. It may inspect `Q`
and `solver`; any collective operation must be entered by every rank.

`compute_rhs!` calls the method after the flux assembly and the boundary
corrections, with the primitives, the artificial coefficients and `solver.flux`
those of `Q`. A source that reads the flux is valid only there: called on its
own, it reads the flux of whatever state was assembled last. The method for
[`ConstantBodyForce`](@ref) reads it under a species channel that moves mixture
mass. A custom force per unit mass `f` needs the same term: its work is the sum
over the resolved directions `d` of `f[d]` times the total mass flux, the sum of
`solver.flux[d, k]` over the species `k`, in place of `rho * u[d]`.

No source enters the time-step estimate of [`run!`](@ref). The caller bounds the
step of a stiff source through `Numerics(cfl = ...)`: for a linear decay rate λ
the explicit integrator is stable up to λ dt of about 4.7, and accurate well below
it.
"""
function add_source!(source::ConstantBodyForce, solver, dQ, Q, t)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    n_species = solver.equations.n_species
    m1, m2, m3 = solver.equations.i_mom
    i_energy = solver.equations.i_energy
    # The source carries its own element type, promoted from the acceleration
    # components at construction, and the keyword form's default is Float64.
    # Converting to the state's type keeps the point body's arithmetic there;
    # an unconverted Float64 component promotes every `rho * g` below.
    T = eltype(Q)
    g1, g2, g3 = map(T, source.acceleration)
    pointwise!(_body_force_point!, dQ, nx, ny, nz,
               dQ, Q, g1, g2, g3, n_species, m1, m2, m3, i_energy, o1, o2, o3)
    # A pass of its own, so that a run without such a channel keeps the sum
    # above bit for bit and reads no flux.
    if _shared_species_diffusivity(solver)
        pointwise!(_mass_flux_work_point!, dQ, nx, ny, nz,
                   dQ, Q, solver.field_tuples.flux, g1, g2, g3, decomp.active,
                   n_species, m1, m2, m3, i_energy, o1, o2, o3)
    end
    return dQ
end

"""
    prepare_source!(source, solver, lev, states, comm)

Hook run before the right-hand side of every patch of refined level `lev` (and of a
multi-patch root) at each stage, entered by every rank of `comm`, the level's
communicator, with the level's `states` at the stage time `solver.tstage`. A source
whose evaluation needs sums over the whole level (the binned
[`AblationDrive`](@ref)) computes them here, where collectives are allowed; inside
`add_source!` a patch sees only itself. [`release_source!`](@ref) follows the
level's right-hand side. Both default to doing nothing.
"""
prepare_source!(source, solver, lev, states, comm) = nothing

"""
    release_source!(source, solver, lev)

Drop what [`prepare_source!`](@ref) kept for level `lev`, after its right-hand side.
"""
release_source!(source, solver, lev) = nothing

# What `source` keeps from one step to the next, as a flat list alike on every
# rank, and its return from a checkpoint or the previous phase, empty where the
# writing source kept nothing. The coefficients of a source are configuration and
# are not in it.
_source_state(source) = Float64[]
_restore_source_state!(source, values::Vector{Float64}) = source

@inline _prepare_sources!(::Tuple{}, solver, lev, states, comm) = nothing
@inline function _prepare_sources!(sources::Tuple, solver, lev, states, comm)
    prepare_source!(first(sources), solver, lev, states, comm)
    return _prepare_sources!(Base.tail(sources), solver, lev, states, comm)
end
@inline _release_sources!(::Tuple{}, solver, lev) = nothing
@inline function _release_sources!(sources::Tuple, solver, lev)
    release_source!(first(sources), solver, lev)
    return _release_sources!(Base.tail(sources), solver, lev)
end

@inline _add_sources!(::Tuple{}, solver, dQ, Q, t) = dQ

@inline function _add_sources!(sources::Tuple, solver, dQ, Q, t)
    add_source!(first(sources), solver, dQ, Q, t)
    return _add_sources!(Base.tail(sources), solver, dQ, Q, t)
end

"""
    add_sources!(solver, dQ, Q, t)

Apply every source in `solver.sources`, in tuple order, to the assembled RHS
`dQ` at stage time `t`. An empty tuple is a no-op. The function mutates and
returns `dQ`; users normally call it indirectly through [`compute_rhs!`](@ref).
"""
add_sources!(solver, dQ, Q, t) =
    _add_sources!(solver.sources, solver, dQ, Q, t)
