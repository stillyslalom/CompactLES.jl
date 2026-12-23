# Orthogonal curvilinear metrics: Cartesian (x, y, z), cylindrical (r, θ, z),
# and spherical (r, θ, φ) with θ the polar angle. Coordinates are uniformly
# spaced in the computational directions; geometry enters through scale
# factors h_d(x), which for these metrics gives three ingredients:
#
#   1. Divergence:  ∇·F = (1/J) Σ_d ∂(A_d F_d)/∂x_d with J = h₁h₂h₃ and
#      A_d = J / h_d, applied per flux component with the compact derivative.
#   2. Gradients:   (∇f)_d = (1/h_d) ∂f/∂x_d, and physical velocity-gradient
#      components pick up curvature corrections from the rotating unit vectors.
#   3. Momentum sources: the divergence of the momentum flux tensor Π
#      (Π_ab = ρ u_a u_b + p δ_ab − τ_ab) acquires per-metric algebraic terms,
#      and so does the momentum an artificial mass flux carries.
#
# Geometry arrays (J⁻¹, A_d, 1/h_d, 1/r, cotθ/r) are filled analytically over
# the full padded arrays, so they need no halo exchange. Scale factors are
# clamped away from zero, which keeps the halo layers beyond a physical edge
# finite: A_d there is multiplied into the flux over the whole array (rhs.jl),
# and the product is discarded, either because the closure rows at a closed
# edge read interior points only or because `fold_fill!` overwrites it at a
# fold.
#
# Nothing in this file treats a coordinate singularity. A cylindrical or
# spherical domain either excludes the axis/origin (r > 0) and the poles
# (0 < θ < π), with the `origin` keyword of `Solver` set accordingly, or
# declares them through `AxisBC`, `OriginBC` and `PoleBC`, which place the grid
# half-offset from the singular set and fold the operators across it (folds.jl).

"""Abstract supertype for orthogonal coordinate metrics."""
abstract type Metric end

"""
    CartesianMetric()

Cartesian `(x, y, z)` coordinates with unit scale factors.
"""
struct CartesianMetric   <: Metric end

"""
    CylindricalMetric()

Cylindrical `(r, theta, z)` coordinates. Velocity components are physical
components `(u_r, u_theta, u_z)` in the local orthonormal basis.

θ may be collapsed (an axisymmetric r-z grid) and z may be collapsed (an r-θ
grid); neither omits a term. Along a collapsed r no derivative is taken, so
the term F_r/r that the radial flux F_r of every conserved quantity
contributes to its divergence is omitted, and setup warns. Such a run is
exact for a state at rest and, for an inviscid flow, to first order in a
perturbation of that state with no radial velocity; swirl and the viscous
stresses drive a radial velocity that no radial pressure gradient opposes.
"""
struct CylindricalMetric <: Metric end   # (r, θ, z)

"""
    SphericalMetric()

Spherical `(r, theta, phi)` coordinates with `theta` the polar angle. Velocity
components are physical components in the local orthonormal basis.

φ may be collapsed (a grid symmetric about the polar axis) without omitting a
term. A collapsed θ, whose node is the low end of its domain, must lie at
π/2, and setup rejects it elsewhere: along a collapsed dimension no
derivative is taken, so the curvature term (cot θ/r) F_θ of every θ flux is
omitted, and it vanishes only on the equator. A radial line, θ and φ both
collapsed, is therefore placed at θ = π/2. A collapsed r omits the term
2F_r/r of every radial flux F_r, and setup warns. Such a run is exact for a
state at rest and, for an inviscid flow, to first order in a perturbation of
that state with no radial velocity; the tangential velocities and the
viscous stresses drive a radial velocity that no radial pressure gradient
opposes.
"""
struct SphericalMetric   <: Metric end   # (r, θ_polar, φ)

"""
    Stretch(x, dxdξ)

Per-dimension monotone grid mapping for stretched meshes: the computational
coordinate ξ is uniform on [0, 1] and `x(ξ)` gives the physical coordinate,
with `dxdξ(ξ)` its derivative. Composes with any base metric (the mapping
Jacobian multiplies that dimension's scale factor), so clustered radial grids
in cylindrical coordinates work the same way as clustered Cartesian ones.

`x` and `dxdξ` are called at setup only, over the full padded index range. The
argument is clamped to [0, 1] first, so both need only be defined on the unit
interval, including in the halo layers. A stretched dimension must be
non-periodic and must carry no coordinate fold, and its mapping must reproduce
the endpoints of the corresponding `Problem.domain` interval. [`setup`](@ref)
checks all three.
"""
struct Stretch{F,G}
    x::F
    dxdξ::G
end

"""
    sine_cluster(lo, hi, ξc, a)

Closed-form interior clustering, returned as a [`Stretch`](@ref) over the
interval `[lo, hi]` of length L = hi − lo: x(ξ) = lo + L(ξ − (a/2π)[sin 2π(ξ−ξc)
+ sin 2πξc]), dx/dξ = L(1 − a cos 2π(ξ−ξc)). The map reproduces `lo` at ξ = 0
and `hi` at ξ = 1 for any `ξc`, so it satisfies the domain check in
[`setup`](@ref).

Spacing is smallest at ξ = ξc (fractional position of the cluster point),
largest opposite it, with ratio (1+a)/(1−a); any 0 ≤ a < 1 keeps the map
monotone and a larger value is an error. One-sided clustering requires a custom
monotone map.
"""
function sine_cluster(lo::Real, hi::Real, ξc::Real, a::Real)
    0 <= a < 1 || error("sine_cluster: need 0 ≤ a < 1")
    L = hi - lo
    Stretch(ξ -> lo + L * (ξ - (a / (2π)) * (sin(2π * (ξ - ξc)) + sin(2π * ξc))),
            ξ -> L * (1 - a * cos(2π * (ξ - ξc))))
end

scalefactors(::CartesianMetric,   x1, x2, x3) = (one(x1), one(x2), one(x3))
scalefactors(::CylindricalMetric, r,  θ,  z ) = (one(r), r, one(z))
scalefactors(::SphericalMetric,   r,  θ,  φ ) = (one(r), r, r * sin(θ))

"""
    unit_scalefactor(metric, d) -> Bool

Whether direction `d` has scale factor one everywhere under `metric`, i.e. its
computational coordinate is a length and not an angle. A `Stretch` on `d` is not
considered: the mapping Jacobian scales the coordinate derivative, which every
consumer divides out through `inv_h`, whereas an angular direction also
contributes curvature terms to the physical velocity gradients. Characteristic
boundary conditions use this to reject faces their wave analysis does not cover.
"""
unit_scalefactor(::CartesianMetric,   d::Int) = true
unit_scalefactor(::CylindricalMetric, d::Int) = d != 2          # θ carries r
unit_scalefactor(::SphericalMetric,   d::Int) = d == 1          # θ, φ carry r


"""
    volume_parity(metric, d) -> ±1

Sign of the cell volume J = h₁h₂h₃ under the analytic continuation of
coordinate `d` through the coordinate singularity a fold on `d` regularizes,
with the fold's pairing map applied to the other coordinates: `−1` where J is
odd and `+1` where it is even. The cylindrical J = r is odd in r; the
spherical J = r² sinθ is even in r and odd in θ. A `Stretch` never sits on a
folded dimension, and a mapping Jacobian on another dimension carries no
dependence on the folded coordinate, so stretching does not enter.

[`filter_state!`](@ref) reads this: the volume-weighted filter folds the
product J·q with the product of the two parities, the same algebra `sigflux`
encodes for the area-weighted flux products.
"""
volume_parity(::CartesianMetric,   d::Int) = 1
volume_parity(::CylindricalMetric, d::Int) = d == 1 ? -1 : 1
volume_parity(::SphericalMetric,   d::Int) = d == 2 ? -1 : 1

# Computational coordinate of full-array index `if_` along d, and the
# corresponding physical coordinate plus mapping Jacobian. ξ is clamped into
# the map's domain for halo layers beyond a closed physical edge, whose geometry
# values do not reach the answer (see the header). `mid` moves the coordinate
# half a spacing up, to the midpoint the staggered operators store at `if_`.
@inline function _phys_and_jac(solver, d::Int, if_::Int, mid::Bool=false)
    ξ = solver.origin[d] + solver.coord_shift[d] +
        (solver.region.offset[d] + solver.decomp.offset[d] +
         (if_ - solver.decomp.n_halo_d[d]) - 1) * solver.h[d]
    mid && (ξ += solver.h[d] / 2)
    st = solver.stretch[d]
    st === nothing && return ξ, one(ξ)
    ξc = clamp(ξ, zero(ξ), one(ξ))
    return st.x(ξc), st.dxdξ(ξc)
end

"""
Fill the geometric arrays of `solver` over the full padded extent, in place, and
return `solver`. No halo exchange is needed, since every value is evaluated from
the global index.
"""
function init_geometry!(solver)
    _share_uniform_geometry!(solver)
    if _cpu_storage(solver.inv_J)
        _fill_geometry!(solver, solver.inv_J, solver.area_d, solver.inv_h,
                        solver.inv_r, solver.cot_over_r)
    else
        # The analytic evaluation runs per global index through the host-side
        # stretch closures, so a device-resident patch fills host mirrors once
        # at setup and uploads them; nothing here repeats during a run.
        T = eltype(solver.inv_J)
        sz = size(solver.inv_J)
        inv_J = zeros(T, sz)
        area_d = (zeros(T, sz), zeros(T, sz), zeros(T, sz))
        inv_h = (zeros(T, sz), zeros(T, sz), zeros(T, sz))
        inv_r = zeros(T, sz)
        cot_over_r = zeros(T, sz)
        _fill_geometry!(solver, inv_J, area_d, inv_h, inv_r, cot_over_r)
        _upload!(solver.inv_J, inv_J)
        for d in 1:3
            _upload!(solver.area_d[d], area_d[d])
            _upload!(solver.inv_h[d], inv_h[d])
        end
        _upload!(solver.inv_r, inv_r)
        _upload!(solver.cot_over_r, cot_over_r)
    end
    return solver
end

# Geometry that takes one value over the whole grid is held in one array. On an
# unstretched Cartesian grid every scale factor is exactly 1, so the inverse
# Jacobian, the three face areas and the three inverse scale factors are all
# ones, and the fill below writes the same value through each alias. On a
# Cartesian grid cotθ/r is zero, as 1/r is. Nothing but this function writes
# these arrays, so pointing the patch's fields at one of each before the fill
# changes no value; the arrays they replace, allocated with the patch, are
# dropped. A stacked tile's views and a stack's arrays keep their own storage.
function _share_uniform_geometry!(solver)
    p = _patch_of(solver)
    ones_ = p.inv_J
    ones_ isa Array || return solver
    metric = solver.metric
    if metric isa CartesianMetric && all(isnothing, solver.stretch)
        p.area_d = (ones_, ones_, ones_)
        p.inv_h = (ones_, ones_, ones_)
    end
    metric isa CartesianMetric && (p.cot_over_r = p.inv_r)
    return solver
end

# The analytic fill of `init_geometry!`, into the supplied host arrays: the
# solver's own fields on a CPU patch, staging mirrors on a device one.
function _fill_geometry!(solver, inv_J, area_d, inv_h, inv_r, cot_over_r)
    tiny = positive_floor(eltype(inv_J))
    nxf, nyf, nzf = size(inv_J)
    for k in 1:nzf, j in 1:nyf, i in 1:nxf
        x1, m1 = _phys_and_jac(solver, 1, i)
        x2, m2 = _phys_and_jac(solver, 2, j)
        x3, m3 = _phys_and_jac(solver, 3, k)
        h1, h2, h3 = scalefactors(solver.metric, x1, x2, x3)
        h1 *= m1; h2 *= m2; h3 *= m3
        h1 = max(h1, tiny); h2 = max(h2, tiny); h3 = max(h3, tiny)
        J = h1 * h2 * h3
        inv_J[i, j, k] = 1 / J
        area_d[1][i, j, k] = J / h1
        area_d[2][i, j, k] = J / h2
        area_d[3][i, j, k] = J / h3
        inv_h[1][i, j, k] = 1 / h1
        inv_h[2][i, j, k] = 1 / h2
        inv_h[3][i, j, k] = 1 / h3
        if solver.metric isa CylindricalMetric
            inv_r[i, j, k] = 1 / max(x1, tiny)
        elseif solver.metric isa SphericalMetric
            inv_r[i, j, k] = 1 / max(x1, tiny)
            cot_over_r[i, j, k] = cos(x2) / max(x1 * sin(x2), tiny)   # cotθ / r
        end
    end
    return solver
end

# ---------------------------------------------------------------------------
# Physical-component velocity gradients. compute_rhs! first scales the raw
# coordinate derivatives by 1/h_d (which now also carries any stretching
# Jacobian); these functions then add only the curvature corrections, so the
# same corrections serve stretched and unstretched grids. Convention matches rhs.jl:
# grad_u[d, j] is the d-direction derivative of the j-th velocity component.

function metric_correct_gradients!(solver, ::CartesianMetric)
    return solver   # scale factors are unity; nothing to do
end

@inline function _grad_corr_cyl_point!(grad_u, u, v, inv_r, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        ir = inv_r[I]
        grad_u[2, 1][I] -= v[I] * ir
        grad_u[2, 2][I] += u[I] * ir
    end
    return nothing
end

function metric_correct_gradients!(solver, ::CylindricalMetric)
    decomp = solver.decomp; o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    pointwise!(_grad_corr_cyl_point!, solver.inv_r, nx, ny, nz,
               solver.field_tuples.grad_u, solver.u, solver.v, solver.inv_r,
               o1, o2, o3)
    return solver
end

@inline function _grad_corr_sph_point!(grad_u, u, v, w, inv_r, cot_over_r,
                                       o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        ir  = inv_r[I]                      # 1/r
        ctr = cot_over_r[I]                 # cotθ / r
        ur, uθ, uφ = u[I], v[I], w[I]
        grad_u[2, 1][I] -= uθ * ir
        grad_u[2, 2][I] += ur * ir
        grad_u[3, 1][I] -= uφ * ir
        grad_u[3, 2][I] -= uφ * ctr
        grad_u[3, 3][I] += ur * ir + uθ * ctr
    end
    return nothing
end

function metric_correct_gradients!(solver, ::SphericalMetric)
    decomp = solver.decomp; o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    pointwise!(_grad_corr_sph_point!, solver.inv_r, nx, ny, nz,
               solver.field_tuples.grad_u, solver.u, solver.v, solver.w,
               solver.inv_r, solver.cot_over_r, o1, o2, o3)
    return solver
end

# ---------------------------------------------------------------------------
# Momentum sources from ∇·Π in curvilinear coordinates, added to dQ after the
# metric divergence of the fluxes. Π_ab = ρ u_a u_b + p δ_ab − τ_ab is
# reconstructed pointwise from the stored primitives and gradients.
#
# A source carries the pressure only where the area-weighted divergence of the
# same momentum along the same dimension carries it as well, since for a
# uniform state the two pressure terms cancel each other and neither vanishes
# alone. The one such source is the cylindrical Π_θθ/r on the radial momentum
# where that momentum takes the area form (`_cylindrical_source_pressure`);
# every other source carries Π without the pressure. Where a momentum takes
# its pressure as a gradient (the rules below), the compact derivative of a
# constant pressure is zero to round-off with no source to balance it. Along a
# collapsed dimension no derivative is taken, so the divergence's area term,
# (1/J)(∂A_d/∂ξ_d) F_d for a flux constant along the dimension, is absent for
# every flux. For a collapsed r that term is s F_r/r (s = 1 cylindrical,
# 2 spherical); its pressure part, s p/r, equals the pressure part of the
# source, and the two are left out together, while the rest of it is omitted
# and setup warns (`_warn_collapsed_radius`). A collapsed spherical θ lies at
# π/2 (`_check_singular_nodes`), where the term (cotθ/r) F_θ vanishes to
# round-off; the source (cotθ/r) Π_φφ carries no pressure. A uniform state at
# rest therefore leaves each momentum component at zero in every metric,
# whichever dimensions are collapsed.
#
# On the spherical metric r and θ each take the gradient form or are
# collapsed, so no spherical source carries the pressure; the φ-momentum's
# flux A_φ p does not vary along φ. What the sources weight by cotθ/r, the
# dynamic and viscous parts of Π_φφ and Π_φθ, are pointwise products that
# balance no discrete divergence, so they take the analytic `cot_over_r`, the
# array the curvature terms of ∇u read. A weight built from the discrete θ
# derivative of A_θ differs from it at the order of the θ closure rows and
# gives a steady rotating state no smaller truncation error.

add_metric_sources!(solver, dQ, Q, ::CartesianMetric) = solver

# The stress-tensor sample takes the field arrays, not the solver, so
# the momentum-source bodies below stay launchable as device kernels. The
# pressure enters a diagonal component only under `with_p`, and the artificial
# bulk stress only under `with_beta`.
@inline function _Pi(grad_u, mu0, mu_art, beta_art, rho, u, v, w, p, I, a, b,
                     with_p::Bool=true, with_beta::Bool=true)
    μ = mu0 + mu_art[I]
    β = ifelse(with_beta, beta_art[I], zero(eltype(beta_art)))
    divu = grad_u[1, 1][I] + grad_u[2, 2][I] + grad_u[3, 3][I]
    τ = μ * (grad_u[a, b][I] + grad_u[b, a][I]) +
        (a == b ? (β - 2μ/3) * divu : zero(divu))
    uv = (u[I], v[I], w[I])
    rho[I] * uv[a] * uv[b] + (a == b && with_p ? p[I] : zero(p[I])) - τ
end

# Whether the radial momentum carries its pressure term as the radial
# derivative ∂p/∂r rather than as the area-weighted divergence
# (1/r^s)∂(r^s p)/∂r less the source s p/r: on `SphericalMetric` with r
# resolved (s = 2), and on `CylindricalMetric` with r resolved and either θ
# collapsed or the radial grid stretched (s = 1). The two agree analytically.
# Discretely, on a mode of wavenumber ω they differ by
# (1 − k'(ω)) s p/r, k' the derivative of the scheme's modified wavenumber,
# which vanishes on resolved modes and is 16/3 at ω = π for the sixth-order
# rows. The divergence of the mass and energy fluxes is then not the negative
# adjoint of the pressure gradient, and under the default filter strength the
# one-step map near the axis or the origin amplifies a grid-scale acoustic
# mode at a rate per step independent of the spacing, so a run's growth per
# unit time rises with the radial node count. The radial momentum has no
# conservation law in either metric, so the gradient form gives up no
# conservation; mass and energy keep the divergence form. The measurements are
# in reference/CALIBRATION_APPENDIX.md under "Grid-scale growth at the r-z
# axis". A setup constant, identical on every rank.
#
# A stretched radial grid with θ resolved takes the gradient form because the
# area form does not hold a uniform state at rest there: inv_J ∂(r p)/∂ξ is
# p D_ξ(r)/(r r′(ξ)), with the analytic mapping Jacobian r′(ξ) in inv_J, and
# the compact derivative of a nonlinear mapping r(ξ) differs from r′(ξ) by the
# scheme's truncation error, so the divergence does not cancel the source p/r.
# An unstretched r is linear in ξ, which every row differentiates exactly, the
# axis fold included (r is odd there), and the θ-resolved cylindrical grid
# keeps the area form in that case.
_radial_pressure_gradient(solver) =
    solver.decomp.active[1] &&
    (solver.metric isa SphericalMetric ||
     solver.metric isa CylindricalMetric &&
     (!solver.decomp.active[2] || solver.stretch[1] !== nothing))

# Whether the cylindrical source Π_θθ/r on the radial momentum carries the
# pressure: where r is resolved and the radial momentum takes the area form,
# whose pressure term inv_J ∂(r p)/∂ξ₁ the source's p/r balances. With r
# collapsed neither term is present (the note above the momentum sources).
_cylindrical_source_pressure(solver) =
    solver.decomp.active[1] && !_radial_pressure_gradient(solver)

# Whether the spherical θ-momentum carries its pressure term as (1/r)∂p/∂θ
# rather than as (1/(r sinθ))∂(sinθ p)/∂θ less the source (cotθ/r) p: on
# `SphericalMetric` with θ resolved. Near a pole sinθ ≈ θ, and the area form
# differs from the gradient at the grid scale as the r-z axis's does, with the
# same growth of the filtered one-step map at the poles, measured in the same
# appendix section. The other angular pressure terms are gradients already:
# A_θ = 1 on the cylindrical metric and A_φ = r on the spherical one carry no
# dependence on their own coordinate.
_polar_pressure_gradient(solver) =
    solver.metric isa SphericalMetric && solver.decomp.active[2]

# Whether component `c`'s flux along `d` enters without the pressure, whose
# term is then inv_h_d ∂p/∂ξ_d: the radial momentum along r and the spherical
# θ-momentum along θ where the two rules above hold.
@inline _pressure_gradient(solver, d::Int, c::Int) =
    (d == 1 && c == solver.equations.i_mom[1] && _radial_pressure_gradient(solver)) ||
    (d == 2 && c == solver.equations.i_mom[2] && _polar_pressure_gradient(solver))

# Whether the artificial bulk stress β* ∇·u enters the radial and the polar
# momentum with the pressure, as the gradient of the one scalar q = p − β* ∇·u,
# rather than in the area-weighted divergence less its hoop part
# 2 β* ∇·u / r: on `SphericalMetric` with a fold at the origin, φ collapsed and
# the artificial properties on. The bulk stress is isotropic, as the pressure
# is, and the two forms agree analytically. Discretely the area form with its
# hoop part has an eigenvector concentrated on the first node, r = h/2, whose
# eigenvalue on a radial line is −44 β*/(ρh²) under the sixth-order scheme and
# −66 β*/(ρh²) under the tenth-order one, against −4 and −6 in the gradient
# form and on a Cartesian line. The step is sized for the Cartesian value
# (`max_rate`), so a run whose β* set the step was unstable at the first node
# above a CFL number of 0.2 and 0.14 respectively.
#
# Only the β* part moves. The −(2/3) μ ∇·u part of the stress stays in the
# area form with the rest of the shear stress, since moving it alone doubles
# the shear operator's largest eigenvalue under the sixth-order scheme. At the
# cylindrical axis the area form's largest eigenvalue is −6 to −7, inside what
# the step allows, and on a spherical shell it is large only where the inner
# radius lies within about a spacing of zero, so both keep the area form.
#
# So does an origin with φ resolved, with θ resolved or not. There the operator
# of the gradient form has growing modes at the first nodes: of rate up to
# 0.19 β*/(ρh²) with θ collapsed, where ∇·u of a stream through the origin is
# u·r̂/r and unbounded, against 0.001 β*/(ρh²) in the area form, which
# differences r² times it; and of 0.6 against 0.02 with θ resolved and an odd
# number of φ pairs. An off-centre blast on an r-φ grid that the area form
# completes developed noise at the first nodes under the gradient form and
# failed under the tenth-order scheme. The angular spacing at the first node
# sets the step there, and the area form's CFL ceiling is 1.41 at the least.
# A setup constant, identical on every rank.
_isotropic_gradient(solver) =
    solver.metric isa SphericalMetric && _fold_at(solver, 1) !== nothing &&
    solver.art.enabled && !solver.decomp.active[3]

# The scalar whose gradient `_pressure_gradient` components carry, and which
# their area-weighted flux omits: q where the rule above holds, held in
# `sensor_sp` by `_isotropic_scalar!`, and the pressure otherwise.
@inline _gradient_pressure(solver) =
    _isotropic_gradient(solver) ? solver.sensor_sp : solver.p

@inline function _metric_src_cyl_point!(dQ, grad_u, transport, eos, T_ion, cp_mix, Y, mu_art, beta_art,
                                        rho, u, v, w, p, inv_r, m1, m2, with_p,
                                        o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        mu0 = transport_at(transport, eos, T_ion, rho, cp_mix, Y, I).mu
        ir = inv_r[I]
        # +Π_θθ / r on radial momentum, −Π_θr / r on the azimuthal one; Π_θθ
        # without the pressure where the radial momentum takes ∂p/∂r or r is
        # collapsed.
        dQ[I, m1] += ir * _Pi(grad_u, mu0, mu_art, beta_art, rho, u, v, w, p, I, 2, 2,
                              with_p)
        dQ[I, m2] -= ir * _Pi(grad_u, mu0, mu_art, beta_art, rho, u, v, w, p, I, 2, 1)
    end
    return nothing
end

function add_metric_sources!(solver, dQ, Q, ::CylindricalMetric)
    decomp = solver.decomp; o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    m = solver.equations.i_mom
    pointwise!(_metric_src_cyl_point!, solver.inv_r, nx, ny, nz,
               dQ, solver.field_tuples.grad_u, solver.transport, solver.eos,
               solver.T_ion, solver.cp_mix, solver.field_tuples.Y, solver.mu_art,
               solver.beta_art, solver.rho, solver.u, solver.v, solver.w,
               solver.p, solver.inv_r, m[1], m[2], _cylindrical_source_pressure(solver),
               o1, o2, o3)
    return solver
end

@inline function _metric_src_sph_point!(dQ, grad_u, transport, eos, T_ion, cp_mix, Y, mu_art, beta_art,
                                        rho, u, v, w, p, inv_r, cot_over_r,
                                        m1, m2, m3, with_beta,
                                        o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        mu0 = transport_at(transport, eos, T_ion, rho, cp_mix, Y, I).mu
        ir  = inv_r[I]
        ctr = cot_over_r[I]
        # Π_θθ and Π_φφ without the pressure, on the radial momentum and on
        # the θ-momentum alike (the note above the momentum sources), and
        # without β* ∇·u where it is differenced with the pressure
        # (`_isotropic_gradient`).
        Pθθ = _Pi(grad_u, mu0, mu_art, beta_art, rho, u, v, w, p, I, 2, 2, false,
                  with_beta)
        Pφφ = _Pi(grad_u, mu0, mu_art, beta_art, rho, u, v, w, p, I, 3, 3, false,
                  with_beta)
        dQ[I, m1] += ir * (Pθθ + Pφφ)
        dQ[I, m2] += -ir * _Pi(grad_u, mu0, mu_art, beta_art, rho, u, v, w, p, I, 2, 1) +
                     ctr * Pφφ
        dQ[I, m3] += -ir * _Pi(grad_u, mu0, mu_art, beta_art, rho, u, v, w, p, I, 3, 1) -
                     ctr * _Pi(grad_u, mu0, mu_art, beta_art, rho, u, v, w, p, I, 3, 2)
    end
    return nothing
end

function add_metric_sources!(solver, dQ, Q, ::SphericalMetric)
    decomp = solver.decomp; o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    m = solver.equations.i_mom
    pointwise!(_metric_src_sph_point!, solver.inv_r, nx, ny, nz,
               dQ, solver.field_tuples.grad_u, solver.transport, solver.eos,
               solver.T_ion, solver.cp_mix, solver.field_tuples.Y, solver.mu_art,
               solver.beta_art, solver.rho, solver.u, solver.v, solver.w,
               solver.p, solver.inv_r, solver.cot_over_r, m[1], m[2], m[3],
               !_isotropic_gradient(solver), o1, o2, o3)
    return solver
end

# ---------------------------------------------------------------------------
# Momentum sources of the artificial mass flux. The shared-D_b species channels
# move mixture mass, so the assembled momentum flux is
# Π_ab = M_a u_b + p δ_ab − τ_ab with M_a = Σ_k F_{a,k}, the sum of the species
# fluxes, and M_a = ρ u_a + J_a. The sources above are built from ρ u_a u_b; the
# pass below adds the J_a u_b they leave out. Without it a uniform velocity is
# accelerated wherever J has a component along a resolved angle, at a rate the
# grid spacing does not reduce.
#
# J_a is read from the assembled flux and not rebuilt from D_b ∇ρ_k. It then
# includes the sharpening flux, and at a wall it is the flux after
# `correct_flux!`, which is what the divergence differenced. The pass
# therefore runs after the flux assembly and before the flux arrays are
# reused, and is separate from `add_metric_sources!`, which needs no assembled
# flux. The per-species channel, `:fickian`, has J = 0, and `:bulk` is rejected
# at setup on a curvilinear metric, so the channel here is `:partial_density`.

# The mass flux along `d` beyond the momentum density `momentum` of the same
# direction: J_d. No flux is assembled along a collapsed dimension, whose
# arrays share one placeholder, and none crosses it. `ifelse`, not a branch,
# as device bodies require.
@inline function _excess_mass_flux(flux, d::Int, active::Bool, n_species, momentum, I)
    @inbounds begin
        total = flux[d, 1][I]
        for sp in 2:n_species
            total += flux[d, sp][I]
        end
        return ifelse(active, total - momentum, zero(momentum))
    end
end

@inline function _mass_flux_src_cyl_point!(dQ, flux, rho, u, v, inv_r, n_species,
                                           m1, m2, o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        Jθ = _excess_mass_flux(flux, 2, true, n_species, rho[I] * v[I], I)
        ir = inv_r[I]
        dQ[I, m1] += ir * (Jθ * v[I])
        dQ[I, m2] -= ir * (Jθ * u[I])
    end
    return nothing
end

@inline function _mass_flux_src_sph_point!(dQ, flux, rho, u, v, w, inv_r, cot_over_r,
                                           active, n_species, m1, m2, m3,
                                           o1, o2, o3, i, j, k)
    @inbounds begin
        I = CartesianIndex(i + o1, j + o2, k + o3)
        Jθ = _excess_mass_flux(flux, 2, active[2], n_species, rho[I] * v[I], I)
        Jφ = _excess_mass_flux(flux, 3, active[3], n_species, rho[I] * w[I], I)
        ir  = inv_r[I]
        ctr = cot_over_r[I]
        dQ[I, m1] += ir * (Jθ * v[I] + Jφ * w[I])
        dQ[I, m2] += ctr * (Jφ * w[I]) - ir * (Jθ * u[I])
        dQ[I, m3] -= ir * (Jφ * u[I]) + ctr * (Jφ * v[I])
    end
    return nothing
end

"""
    add_mass_flux_sources!(solver, dQ, metric)

Add to the momentum of `dQ` the curvature sources of the net mass flux of the
artificial species channel, which `add_metric_sources!` does not include. A
no-op on `CartesianMetric`, with one species or without a shared artificial
species diffusivity, and where every angle is collapsed.

`solver.flux` must hold the flux of the state in the primitives, as
`compute_rhs!` leaves it after `correct_flux!`. Rank-local.
"""
add_mass_flux_sources!(solver, dQ, ::CartesianMetric) = nothing

function add_mass_flux_sources!(solver, dQ, ::CylindricalMetric)
    decomp = solver.decomp
    _shared_species_diffusivity(solver) && decomp.active[2] || return nothing
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    m = solver.equations.i_mom
    pointwise!(_mass_flux_src_cyl_point!, solver.inv_r, nx, ny, nz,
               dQ, solver.field_tuples.flux, solver.rho, solver.u, solver.v,
               solver.inv_r, solver.equations.n_species, m[1], m[2], o1, o2, o3)
    return nothing
end

function add_mass_flux_sources!(solver, dQ, ::SphericalMetric)
    decomp = solver.decomp
    _shared_species_diffusivity(solver) && (decomp.active[2] || decomp.active[3]) ||
        return nothing
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    m = solver.equations.i_mom
    pointwise!(_mass_flux_src_sph_point!, solver.inv_r, nx, ny, nz,
               dQ, solver.field_tuples.flux, solver.rho, solver.u, solver.v, solver.w,
               solver.inv_r, solver.cot_over_r, decomp.active,
               solver.equations.n_species, m[1], m[2], m[3], o1, o2, o3)
    return nothing
end
