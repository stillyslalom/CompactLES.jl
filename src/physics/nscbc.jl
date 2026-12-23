# Navier–Stokes characteristic boundary conditions (Poinsot & Lele 1992):
# subsonic non-reflecting outflow with pressure relaxation, extended to the
# multicomponent conserved layout.
#
# Implementation: LODI wave-amplitude correction of the RHS, not a hard
# state enforcement. The interior scheme produces one-sided normal
# derivatives at boundary planes (compact closure rows), so the conventionally
# computed dQ contains the physically evaluated incoming acoustic wave. The
# correction replaces only that wave: with L computed from one-sided ∂p and
# ∂u_n, the imposed value is L* = K (p − p∞), K = σ (1 − M²) c / L_ref, and
# the difference ΔL = L* − L propagates analytically to the primitive
# time-derivative deltas
#
#   Δ(∂ρ/∂t) = −ΔL / (2c²),   Δ(∂p/∂t) = −ΔL / 2,
#   Δ(∂u_n/∂t) = ±ΔL / (2ρc)   (+ at the high face where L₁ is incoming,
#                                − at the low face where L₅ is incoming),
#
# with mass fractions and transverse velocities untouched. The three are −Δd₁,
# −Δd₂ and −Δd₃ for the LODI deltas listed with the inflow below, and it is Δd₃
# that the code forms, as sgn·ΔL/(2ρc) with sgn = −1 at the high face. These
# map onto the conserved components: species scale with Y_k, and the internal
# energy follows φ dp + Σ_k ε_k dρ_k, with φ = ∂(ρe)/∂p |_{ρ,Y} and ε_k the
# energy that a change of ρ_k carries at fixed p (`eos_phi`, `eos_denergy_drho`;
# physics.jl derives both). ε_k vanishes for the ideal mixture and the stiffened
# gas. For NASA-9 it holds the heat capacity's variation and the enthalpy gauge,
# and without it Δ(∂ρ/∂t) enters the pressure rate. Supersonic-outflow
# points (M ≥ 1) receive no correction: all waves leave the domain. Viscous
# terms are left as computed: the viscous conditions Poinsot & Lele (1992) add
# at a subsonic outflow, zero normal derivatives of the tangential stresses and
# of the normal heat flux, are not imposed. Both
# corrections carry the Yoo & Im transverse terms under a damping weight
# `beta_t`: the outflow on its one incoming wave (the derivation is at its
# point loop), the inflow on every incoming wave (the derivation is at the
# head of its section).
#
# Restricted to faces whose normal has unit scale factor (Cartesian faces,
# cylindrical r/z faces, spherical r faces); on angular faces the stored
# grad_u[d,d] carries curvature contributions and the wave analysis would need
# the metric terms. `validate_bc` at the foot of this file enforces that at
# setup.
#
# Curvature of the outflow face. At the outer radial face of a cylindrical or
# spherical grid the face is curved, with n_c = 1 or 2 transverse scale
# factors proportional to r. The pressure equation then carries the
# curvature source ρc² n_c u_r / r of the velocity divergence, so the
# computed incoming characteristic reads, for gas at rest and inviscid,
#
#   ∂(p − ρc u_r)/∂t = −L₁ − ρc² n_c u_r / r − 𝒯,
#
# and the plane form L₁* = 0 leaves the curvature source in the incoming
# wave. An outgoing wave whose front is parallel to the face spreads its
# energy over an area growing as r^n_c, so its amplitude falls as
# r^(−n_c/2): (∂_t + c ∂_r + n_c c / 2r) p′ = 0 with p′ = p − p∞, the
# first-order radiation condition of Bayliss and Turkel (exact for the
# spherical monopole). With ∂u_r/∂t = −∂p/∂r/ρ it is
# ∂(p − ρc u_r)/∂t = −(n_c c / 2r) p′, which the imposed amplitude
#
#   L₁* = (n_c c / 2r)(p − p∞) − ρc² n_c u_r / r − β_t 𝒯
#
# realizes. The plane form reflects a wave of wavenumber k by 1/(2kr) on a
# sphere; this one by 1/(2(kr)²). It also preserves a steady radial outflow
# whose face pressure is p∞, where the plane form holds the face off p∞ by
# the curvature source over the relaxation rate. The term is itself a
# relaxation toward p∞ at the rate κ = n_c c / 2r, and the face relaxes at
# max(K, κ): σ adds the part of its rate K that κ does not supply, since
# each addition is a reflection K/(2ω) of a wave of frequency ω, and σ's
# purpose, holding the mean pressure, is already served by κ. On a curved
# transverse direction grad_u[t,t] carries u_r/r (metric.jl), which is part
# of the curvature source above and not of the transverse flow, so the
# transverse term 𝒯 drops it there.
#
# The velocity gradients in 𝒯 are otherwise the physical components, curvature
# parts included, and a collapsed transverse dimension contributes its row as
# a resolved one does, as at the inflow (the derivation is with the inflow
# below). On the z face of an r-z grid that row adds the transverse divergence
# u_r/r of the collapsed θ, which beside the axis equals the ∂u_r/∂r of the
# resolved direction, and on the radial face of a spherical grid with φ
# collapsed it adds the u_θ cot θ / r that remains of the φφ component once
# u_r/r is dropped. At the radial face of a cylindrical grid with θ collapsed
# it adds only the centrifugal part −u_θ²/r of u_t·∇_t u_n, which vanishes
# without swirl.
#
# Backflow. Where u_n points into the domain (a vortex crossing the face, or
# suction from within) the entropy, transverse-velocity and species waves are
# incoming too, and their computed amplitudes extrapolate the interior's
# normal gradients outward. Gas then enters along the continuation of those
# gradients, and the face temperature drifts without bound. The point body
# imposes zero amplitude on the three there,
#
#   L₂* = 0,  L₃,₄* = 0,  L_{s,k}* = 0   (definitions with the inflow below),
#
# so that the entropy, transverse velocity and composition on the face change
# only by their transverse convection, by the viscous terms and by whatever the
# acoustic wave carries: the gas that re-enters has the state the face held.
# The replaced amplitudes are proportional to u_n, so the switch at u_n = 0 is
# continuous, and a face with outward flow keeps its arithmetic. No ambient
# state is imposed: sustained suction draws in the state on the face
# indefinitely, which is bounded but is not a far-field gas.
#
# At M ≥ 1 with u_n inward every wave enters and none is corrected. That case
# is outside this condition; a supersonic inflow takes `DirichletBC`.
#
# The inner radial face of an annulus, where the outgoing wave converges and
# the same condition would relax at a negative rate, keeps the plane form, as
# does every Cartesian face.

"""
    NSCBCOutflowBC(; pinf, sigma=0.25, Lref=0.0, beta_t=-1.0)

Subsonic characteristic outflow. The single incoming acoustic amplitude is
relaxed toward far-field pressure `pinf`; pressure is not imposed pointwise.
`sigma` sets relaxation strength, `Lref <= 0` selects the domain length normal
to the face, and negative `beta_t` selects local-Mach transverse coupling.

At the outer radial face of a cylindrical or spherical grid the incoming
amplitude also carries the curvature term of a cylindrical or spherical wave
(the first-order radiation condition of Bayliss and Turkel). A wave of
wavenumber k radiated from near the origin then leaves with a reflection of
order 1/(kr)² instead of 1/(kr), and a steady radial outflow keeps the
pressure `pinf` at the face. The term relaxes the pressure toward `pinf` at
the rate c/(2r) on a cylinder and c/r on a sphere, and the face relaxes at
the larger of that rate and `sigma`'s, σ(1 − M²)c/`Lref`. At a radius
below `Lref`/σ on a sphere, or `Lref`/(2σ) on a cylinder, `sigma` therefore
has no effect; a larger `sigma` reflects a wave of frequency ω by about the
excess of its rate over the curvature rate, divided by 2ω. The inner face of
an annulus and every Cartesian face take the plane form.

Where the flow at the face reverses, below a normal Mach number of one, the
incoming entropy, transverse-velocity and species waves are given zero
amplitude. The gas that enters then has the temperature, transverse velocity
and composition the face held, apart from transverse convection along the face.
This covers a transient reversal, such as a vortex leaving the domain. Under
sustained suction the face does not relax to an ambient state; use
[`NSCBCInflowBC`](@ref) where gas is meant to enter.

Supersonic outflow points receive no correction. Neither do points where the
flow enters at a supersonic normal velocity, which this condition does not
support: every wave is then incoming and needs a full state, as
[`DirichletBC`](@ref) gives. The LODI formulation covers
Cartesian faces and radial or axial curvilinear faces, whose normal metric scale
factor is one; [`setup`](@ref) rejects this condition on an angular face.
"""
struct NSCBCOutflowBC{T<:AbstractFloat} <: BoundaryCondition
    pinf::T                  # far-field pressure target
    sigma::T                 # relaxation strength (0.2–0.6 typical)
    Lref::T                  # relaxation length; ≤ 0 → domain length in d
    beta_t::T                # transverse-term coupling (Yoo & Im): fraction
                             # of the transverse contribution carried by the
                             # imposed wave; 0 → plain LODI, 1 → full
                             # accounting, negative → local Mach number
                             # (the Yoo–Im recommendation)
end

function NSCBCOutflowBC(; pinf::Real, sigma::Real=0.25, Lref::Real=0.0,
                        beta_t::Real=-1.0)
    T = typeof(float(pinf))
    return NSCBCOutflowBC{T}(T(pinf), T(sigma), T(Lref), T(beta_t))
end

# No hard state enforcement; the physics enters through the RHS correction.
enforce!(::NSCBCOutflowBC, Q, solver, d, side) = nothing

# The hook forwards to a body keyed on the field storage (`PatchFields`), the
# EOS, the metric and the condition, not on the solver type, so that its point
# launch and plane logic are compiled once per precision and array type and not
# again for every solver configuration that carries the condition. The line
# solves, which depend on the plans, go through the solver's parts (see
# `_ops_parts`) as dynamic calls, one per whole-array derivative.
function correct_rhs!(bc::NSCBCOutflowBC, solver, Q, dQ, d::Int, side::Int)
    s, patch = _ops_parts(solver)
    eq = solver.equations
    _nscbc_outflow!(bc, patch_fields(solver), solver.eos, solver.metric,
                    solver.inv_r, solver.L_domain[d], eq.i_mom, eq.i_energy,
                    eq.n_species, _species_gradients_skipped(solver), Q, dQ, d,
                    side, s, patch)
    return nothing
end

# The solver as two heap objects, the `Solver` and the `Patch` or `nothing`,
# which cross a dynamic call without allocating where the immutable
# `PatchSolver` wrapper would be boxed; `_ops_solver` rejoins them.
@inline _ops_parts(s::Solver) = (s, nothing)
@inline _ops_parts(ps::PatchSolver) = (getfield(ps, :solver), getfield(ps, :patch))
@inline _ops_solver(s, ::Nothing) = s
@inline _ops_solver(s, patch) = PatchSolver(s, patch)

# The coordinate derivative of `f` along `d` through the solver's plans, and the
# mass-fraction gradients `compute_rhs!` skipped: the dynamic calls of the
# bodies below, taking only arrays, the solver's parts and a small integer.
_ops_deriv!(out, f, s, patch, d::Int) =
    (deriv_along!(out, f, _ops_solver(s, patch), d, 1); nothing)
_ops_species_gradients!(s, patch) =
    (_species_gradients!(_ops_solver(s, patch)); nothing)
_ops_species_gradients!(s, patch, d::Int) =
    (_species_gradients!(_ops_solver(s, patch), d); nothing)

function _nscbc_outflow!(bc::NSCBCOutflowBC, f::PatchFields, eos, metric, inv_r,
                         L_d, m, i_energy, n_species, skipped::Bool, Q, dQ,
                         d::Int, side::Int, @nospecialize(s),
                         @nospecialize(patch))
    # Run distributed solves before the boundary-plane ownership check.
    # `deriv_along!` is collective over the dimension's sub-communicator, so
    # every rank must reach it, including ranks that own none of this plane.
    # Testing `wallplane === nothing` before these calls deadlocks as soon as
    # the boundary-normal dimension is decomposed, i.e. the normal way to run
    # an NSCBC problem, splitting along the flow direction.

    # One-sided coordinate derivative of p along d (full-field call; the
    # closure rows make the boundary values one-sided), scaled to physical.
    _ops_deriv!(f.tmp_a, f.p, s, patch, d)

    # Transverse pressure gradients for the Yoo & Im correction, only along
    # active transverse dimensions (they vanish in 1-D and collapsed dims).
    # `active` is a global property, so every rank agrees on these branches.
    #
    # `tmp_b` and `sensor_sp` are borrowed here. This is safe because
    # `compute_rhs!` calls the boundary corrections
    # after add_metric_sources!, by which point compute_artificial! has
    # consumed both sensors into mu_art/beta_art/kappa_art/D_art and the flux
    # divergence has finished with tmp_a/tmp_b, and with the scalar it holds in
    # sensor_sp at a spherical origin. See the invariant recorded in
    # the `compute_artificial!` docstring. `sensor` itself is not
    # reused: io.jl exposes it as the `:sensor` output field, so clobbering it
    # would make a post-step dump of the sensor show a pressure derivative.
    t1, t2 = d == 1 ? (2, 3) : d == 2 ? (1, 3) : (1, 2)
    act1 = f.decomp.active[t1]
    act2 = f.decomp.active[t2]
    act1 && _ops_deriv!(f.tmp_b, f.p, s, patch, t1)
    act2 && _ops_deriv!(f.sensor_sp, f.p, s, patch, t2)

    # The normal derivatives of the convected waves, read where the flow
    # re-enters. Whether it does is known only to the ranks that hold those
    # points, so every rank takes the solves on every evaluation. The density's
    # borrows `grad_T_ion[1]`, dead by now for the reason the inflow records
    # below; `compute_rhs!` may have skipped the mass fractions', and those of a
    # single species are zero.
    dr_n = f.grad_T_ion[1]
    _ops_deriv!(dr_n, f.rho, s, patch, d)
    skipped && n_species > 1 && _ops_species_gradients!(s, patch, d)

    # Only now may ranks that own no piece of this face drop out.
    plane = wallplane(f.decomp, d, side)
    plane === nothing && return nothing

    T = eltype(Q)
    Lref = bc.Lref > 0 ? T(bc.Lref) : L_d
    ft = f.ft
    # The curved transverse directions of a high radial face (header).
    curv = side == 2 ? _curved_transverse(metric, d) : (false, false)
    # Scalars ride in tuples: a splatted kernel-argument tuple longer than 32
    # elements lowers through the dynamic apply and is an InvalidIRError on
    # device (measured on the first NSCBC device run). The bc carries its own
    # element type, fixed by the type of `pinf` at construction, so it is
    # converted to the state's here: an unconverted Float64 field promotes the
    # whole LODI algebra below to Float64 in a Float32 solver.
    plane_pointwise!(_nscbc_outflow_point!, Q, plane,
                     dQ, eos, f.rho, f.u, f.v, f.w,
                     f.p, f.c, f.T_ion, f.cp_mix, ft.Y,
                     ft.grad_u, ft.grad_Y, f.tmp_a, dr_n, f.tmp_b, f.sensor_sp,
                     f.inv_h[d], f.inv_h[t1], f.inv_h[t2],
                     inv_r, (T(bc.pinf), T(bc.sigma), T(bc.beta_t), Lref),
                     side == 2, (act1, act2, curv...), (d, t1, t2), m,
                     i_energy, n_species)
    return nothing
end

# Whether each transverse direction (t1, t2) of a face normal to `d`, in the
# order `correct_rhs!` takes them, has a scale factor proportional to the
# face's coordinate: the cylindrical θ and the spherical θ and φ at a radial
# face. Their count is the n_c of the curvature term (header).
_curved_transverse(::CartesianMetric, d::Int) = (false, false)
_curved_transverse(::CylindricalMetric, d::Int) = (d == 1, false)
_curved_transverse(::SphericalMetric, d::Int) = (d == 1, d == 1)

@inline function _nscbc_outflow_point!(dQ, eos, rho, u, v, w, p_a, c_a, T_a,
                                       cp_a, Y, grad_u, grad_Y, dp_n, dr_n,
                                       dp_t1, dp_t2, ih_d, ih_t1, ih_t2, inv_r,
                                       bcp, hiface, acts, dts, m, i_energy,
                                       n_species, o1, o2, o3, i, j, k)
    @inbounds begin
        pinf, sigma, beta_t, Lref = bcp
        act1, act2, curv1, curv2 = acts
        d, t1, t2 = dts
        I = CartesianIndex(i + o1, j + o2, k + o3)
        T = eltype(rho)
        ρ = rho[I]
        c = c_a[I]
        p = p_a[I]
        uv = (u[I], v[I], w[I])
        un = uv[d]
        Ma = abs(un) / c
        # Supersonic: all waves outgoing, or, with un inward, unsupported.
        Ma < 1 || return nothing
        sgn = hiface ? -one(T) : one(T) # sign of Δd3 (see header)
        dpn = ih_d[I] * dp_n[I]
        dun = grad_u[d, d][I]
        Lcomp = hiface ? (un - c) * (dpn - ρ * c * dun) :
                         (un + c) * (dpn + ρ * c * dun)
        # Transverse contribution to the incoming characteristic (Yoo & Im
        # 2007). Exact transparency to obliquely incident waves requires the
        # incoming amplitude to carry −𝒯_in (`transverse_in` below, which is a
        # wave amplitude and not a temperature), where (derived from the p and
        # u_n equations projected on the incoming characteristic; ρc² = γp)
        #   𝒯_in = u_t·∇_t p + ρc² ∇_t·u_t ∓ ρc u_t·∇_t u_n
        # with − at a high face (incoming L₁) and + at a low face (L₅),
        # i.e. a coefficient of sgn·ρc in the code's sign convention.
        # β_t blends between plain LODI (0) and full accounting (1); the
        # local Mach number is the recommended damping.
        # On a curved face, 1/r and the divergences of the transverse
        # velocities less the curvature part u_r/r, which the curvature term
        # below carries in full.
        # A collapsed transverse dimension has no pressure derivative but keeps
        # the curvature parts of its velocity-gradient row, zero on a Cartesian
        # grid, and they enter as a resolved row's do (header).
        ir = zero(T)
        (curv1 | curv2) && (ir = inv_r[I])
        transverse_in = zero(T)
        if act1
            ut = uv[t1]
            div1 = grad_u[t1, t1][I]
            curv1 && (div1 -= un * ir)
            transverse_in += ut * ih_t1[I] * dp_t1[I] +
                  ρ * c * c * div1 + sgn * ρ * c * ut * grad_u[t1, d][I]
        else
            div1 = grad_u[t1, t1][I]
            curv1 && (div1 -= un * ir)
            transverse_in += ρ * c * c * div1 + sgn * ρ * c * uv[t1] * grad_u[t1, d][I]
        end
        if act2
            ut = uv[t2]
            div2 = grad_u[t2, t2][I]
            curv2 && (div2 -= un * ir)
            transverse_in += ut * ih_t2[I] * dp_t2[I] +
                  ρ * c * c * div2 + sgn * ρ * c * ut * grad_u[t2, d][I]
        else
            div2 = grad_u[t2, t2][I]
            curv2 && (div2 -= un * ir)
            transverse_in += ρ * c * c * div2 + sgn * ρ * c * uv[t2] * grad_u[t2, d][I]
        end
        βt = beta_t < 0 ? Ma : beta_t
        K = sigma * (1 - Ma * Ma) * c / Lref
        if curv1 | curv2
            # The radiation condition of a curved face (header): relaxation
            # at the larger of K and κ = n_c c / 2r, less the curvature
            # source ρc² n_c u_r / r.
            nc = T(curv1 + curv2)
            K = max(K, nc * c * ir / 2)
            ΔL = K * (p - pinf) - nc * ρ * c * c * un * ir - βt * transverse_in -
                 Lcomp
        else
            ΔL = K * (p - pinf) - βt * transverse_in - Lcomp
        end
        Δd1 = ΔL / (2 * c * c)
        Δd2 = ΔL / 2
        Δd3 = sgn * ΔL / (2 * ρ * c)
        # φ = ∂(ρe)/∂p |_{ρ,Y}, from the EOS, not from ideal-gas algebra
        # (physics.jl). For an ideal mixture this is cv_m/R_m as before.
        φ = eos_phi(eos, ρ, p, T_a[I], cp_a[I])
        ke = (uv[1]*uv[1] + uv[2]*uv[2] + uv[3]*uv[3]) / T(2)
        # The energy the mass change carries at fixed p, summed last: it is zero
        # under e = cv T, whose results it leaves bit-identical.
        Σε = zero(T)
        for kk in 1:n_species
            Δρk = Y[kk][I] * Δd1
            dQ[I, kk] -= Δρk
            Σε += eos_denergy_drho(eos, kk, ρ, p, T_a[I], cp_a[I]) * Δρk
        end
        for a in 1:3
            dQ[I, m[a]] -= uv[a] * Δd1 + (a == d ? ρ * Δd3 : zero(T))
        end
        dQ[I, i_energy] -= ke * Δd1 + φ * Δd2 + ρ * un * Δd3 + Σε
        # A pass of its own, so that outward flow keeps the arithmetic above.
        ifelse(hiface, un < 0, un > 0) &&
            _nscbc_backflow_apply!(dQ, eos, uv, ρ, p, T_a[I], c, cp_a[I], ke, Y,
                                   grad_u, grad_Y, dpn, ih_d[I] * dr_n[I], dts, m,
                                   i_energy, n_species, I)
    end
    return nothing
end

# Zero amplitude for the convected waves at a point where gas re-enters
# (header): ΔL = −L for each, mapped to the conserved components as at the
# inflow. None of the three changes the pressure, so φ does not appear.
@inline function _nscbc_backflow_apply!(dQ, eos, uv, ρ, p, Tp, c, cpm, ke, Y, grad_u,
                                        grad_Y, dpn, drn, dts, m, i_energy,
                                        n_species, I)
    @inbounds begin
        T = typeof(ρ)
        d, t1, t2 = dts
        un = uv[d]
        Δd1 = -un * (drn - dpn / (c * c))
        Δd4 = -un * grad_u[d, t1][I]
        Δd5 = -un * grad_u[d, t2][I]
        ΣφY = zero(T)
        Σε = zero(T)
        for kk in 1:n_species
            ΔLs = -un * grad_Y[d, kk][I]
            Δρk = Y[kk][I] * Δd1 + ρ * ΔLs
            dQ[I, kk] -= Δρk
            ΣφY += eos_dphi_dY(eos, kk, ρ, p, Tp, cpm) * ΔLs
            Σε += eos_denergy_drho(eos, kk, ρ, p, Tp, cpm) * Δρk
        end
        dQ[I, m[d]] -= un * Δd1
        dQ[I, m[t1]] -= uv[t1] * Δd1 + ρ * Δd4
        dQ[I, m[t2]] -= uv[t2] * Δd1 + ρ * Δd5
        dQ[I, i_energy] -= ke * Δd1 + p * ΣφY + Σε +
                           ρ * (uv[t1] * Δd4 + uv[t2] * Δd5)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Subsonic characteristic inflow: relax normal velocity, transverse velocity,
# temperature, and composition toward targets by replacing every incoming
# wave amplitude, leaving the single outgoing acoustic wave as computed.
#
# LODI relations used (derived from the primitive time derivatives
# ∂ρ/∂t = −d₁, ∂p/∂t = −d₂, ∂u_n/∂t = −d₃, ∂u_t/∂t = −(d₄, d₅),
# ∂Y_k/∂t = −L_{s,k}, with d₁ = [L₂ + ½(L₅+L₁)]/c², d₂ = ½(L₅+L₁),
# d₃ = (L₅−L₁)/2ρc):
#
#   normal velocity:  ∂u_n/∂t gains −ΔL₅/2ρc (low face) or +ΔL₁/2ρc (high),
#     so L₅* =  η_u ρc²(1−M²)/L (u_n − u∞)   drives u_n → u∞ at a low face,
#        L₁* = −η_u ρc²(1−M²)/L (u_n − u∞)   at a high face;
#   temperature: ∂T_ion/∂t|_{L₂} = +T_ion L₂ / ρc² (entropy changes ρ, not p),
#     so L₂* = η_T ρc³ (T_ion,∞ − T_ion) / (L T_ion);
#   transverse:  ∂u_t/∂t = −L₃,₄, so L₃,₄* = η_t (c/L)(u_t − u_t∞);
#   species:     ∂Y_k/∂t = −L_{s,k}, so L_{s,k}* = η_Y (c/L)(Y_k − Y∞_k).
#
# Transverse terms (Yoo & Im 2007). With the transverse convective terms
# kept, each primitive equation reads ∂φ/∂t = −(d_i + 𝒯_φ), and the
# combination that isolates one incoming amplitude carries the matching
# combination of 𝒯 terms, the transverse contribution of that characteristic:
#
#   acoustic:   ∂(p ± ρc u_n)/∂t = −(L₅,₁ + 𝒯_ac),
#               𝒯_ac = u_t·∇_t p + ρc² ∇_t·u_t ± ρc u_t·∇_t u_n
#               (+ for L₅ at a low face, − for L₁ at a high face);
#   entropy:    ∂(c²ρ − p)/∂t = −(L₂ + 𝒯_en),  𝒯_en = u_t·(c² ∇_t ρ − ∇_t p)
#               (the velocity divergence cancels);
#   transverse: ∂u_t/∂t = −(L₃,₄ + 𝒯_t),  𝒯_t = u_t·∇_t u_t + ∇_t p / ρ;
#   species:    ∂Y_k/∂t = −(L_{s,k} + 𝒯_Y),  𝒯_Y = u_t·∇_t Y_k.
#
# A relaxation imposed on the LODI amplitude alone leaves the rate of the
# relaxed quantity at −(relaxation + 𝒯), so a steady transverse flow at the
# face (a diverging stream, a vortex crossing the plane) holds it off its
# target by 𝒯 over the relaxation rate. Each imposed amplitude therefore
# carries −β_t·𝒯, as the outflow's does: L* = relaxation − β_t 𝒯, with
# β_t = 1 the full accounting, under which the incoming characteristic
# variables follow their targets through the transverse flow, and 0 the plain
# LODI form.
#
# The pressure part ∇_t p/ρ of 𝒯_t is the exception, weighted by min(β_t, M)
# with M = |u_n|/c. It is the transverse acceleration of an acoustic wave, not
# of the incoming vorticity waves the transverse amplitudes describe. An
# outgoing acoustic wave crossing the face obliquely carries a transverse
# velocity; with u_t = f(x_n + (c − |u_n|) t) at an inflow face, the normal
# convection −u_n ∂_n u_t, which L₃,₄ replaces, is −M/(1 − M) of ∂u_t/∂t, so
# the wave's own rate at the face is ∂u_t/∂t = −(1 − M) ∇_t p/ρ, and the
# weight M leaves exactly that. Under the full weight the face holds u_t
# against the wave and sends a vorticity wave into the domain to cancel its
# transverse velocity: a pulse crossing an inflow at Mach 0.3 leaves vorticity
# 58 times that under the weight M, and a pressure pulse converging on the
# r-z axis as it crossed the face left a peak azimuthal vorticity there nine
# times that under the weight M. A vortex admitted through the target enters
# as well under either weight, to within 13%.
#
# The velocity gradients in 𝒯 are the physical components `grad_u`, which
# carry the curvature parts of the transverse directions (metric.jl: u_r/r in
# the cylindrical θθ component), so ∇_t·u_t is the transverse divergence of
# the curved face and u_t·∇_t u its convective acceleration. A collapsed
# transverse dimension has no derivative but keeps these parts, and they enter
# 𝒯 as they do when the dimension is resolved. On the z face of an r-z grid
# the θθ part is u_r/r, which beside the axis equals the ∂u_r/∂r of the
# resolved direction. Without it the incoming acoustic wave is driven by
# −ρc² u_r/r, and a radial velocity at the face beside the axis grows under
# that drive while the inflow carries azimuthal vorticity from the face into
# the domain. The scalar derivatives in 𝒯 have no curvature part. The
# curvature sources of the normal equations, such as the metric source of the
# radial momentum at a radial face, stay in dQ as computed, like the viscous
# terms.
#
# The deltas relative to the physically computed amplitudes then use the
# outflow mapping to conserved components, with the species terms
# entering the energy through p Σ_k ∂φ/∂Y_k dY_k, ∂φ/∂Y_k = (cv_k R_m − R_k cv_m)/R_m²,
# and Σ_k ε_k dρ_k with dρ_k = Y_k dρ + ρ dY_k, which vanishes where ρe = p·φ(Y).
# Supersonic points are skipped (full-state DirichletBC is the right tool
# there). Targets are constant or a pointwise stage-time function (`target`).

# Parametric on the target-callback type: a `Union{Nothing,Function}` field is
# abstract, so `bc.target(...)` was a runtime dispatch whose `Prim` result
# inferred as `Any`; since uT/TT/YT are read from it, every downstream
# expression in the point loop went dynamic too. `F` is `Nothing` when no
# target is supplied, which the `bc.target !== nothing` test then resolves at
# compile time.
"""
    NSCBCInflowBC(; u, T_ion, Y=[1.0], eta_u=0.28, eta_T=0.28,
                  eta_t=0.28, eta_Y=0.28, Lref=0.0, beta_t=1.0, target=nothing)

Subsonic characteristic inflow. Incoming acoustic, entropy, transverse, and
species waves relax toward target velocity `u`, temperature `T_ion`, and mass
fractions `Y`; the outgoing acoustic wave remains determined by the interior.

`beta_t` weights the transverse terms (Yoo & Im 2007) that every imposed wave
carries: 1 is the full accounting, under which the relaxed quantities follow
their targets through a transverse flow at the face, 0 the plain LODI
relaxation, and a negative value the local Mach number, the outflow's
damping. The transverse pressure gradient in the transverse velocities is
weighted by at most the Mach number under any `beta_t`, so that an acoustic
wave leaving obliquely through the face keeps its transverse velocity and
sends no vorticity into the domain.

`target` may be a stage-time function `(x, y, z, t) -> Prim`, or its
spacing-aware form `(x, y, z, t, h) -> Prim`, overriding the constant targets
pointwise. `h` is the smallest physical mesh spacing at the face point. Its
state must contain temperature and the full composition. `Lref <= 0` selects
the domain length normal to the face. A
structure the inflow is to admit, a vortex or a turbulent inflow, enters
only when the relaxation time `Lref / (eta c)` is short against its passage
time, which the default rates do not give; the error of its imposition then
falls as `1 / eta`. The rate is `eta_u` for the face-normal velocity and `eta_t`
for the two transverse components, so a fluctuation in all three needs both
raised. With the default `Lref` a longer domain needs proportionally larger
rates.

The formulation assumes that gas enters through the whole face. A target with
zero velocity over part of the face, such as a jet through an orifice with the
rest of the face at rest, lets the flow the jet entrains leave through that
part, which the inflow characteristics do not describe; under fast relaxation
the outflow grows until the state fails. Hold such a face with a
[`DirichletBC`](@ref) instead.

Use `DirichletBC`, not NSCBC inflow, for a supersonic boundary or one whose
full state is to be forced. As for the outflow, the formulation covers only faces
whose normal metric scale factor is one, and [`setup`](@ref) rejects an angular
face. `Y` is checked against the EOS species count there as well.
"""
struct NSCBCInflowBC{T<:AbstractFloat,F} <: BoundaryCondition
    u::NTuple{3,T}                  # target velocity (coordinate-aligned)
    T_ion::T                        # target temperature
    Y::Vector{T}                    # target composition
    eta_u::T
    eta_T::T
    eta_t::T
    eta_Y::T
    Lref::T                         # ≤ 0 → domain length in d
    beta_t::T                       # transverse-term weight, as the outflow's
    target::F
    # Optional (x₁, x₂, x₃, t) -> Prim or (x₁, x₂, x₃, t, h) -> Prim overriding
    # the constant targets per point at the RK stage time (the Prim must carry
    # T_ion and the full Y).
end


function NSCBCInflowBC(; u, T_ion::Real, Y=[1.0], eta_u::Real=0.28,
                       eta_T::Real=0.28, eta_t::Real=0.28,
                       eta_Y::Real=0.28, Lref::Real=0.0, beta_t::Real=1.0,
                       target=nothing)
    T = typeof(float(T_ion))
    uT = ntuple(i -> T(u[i]), 3)
    YT = T.(collect(Y))
    return NSCBCInflowBC{T,typeof(target)}(uT, T(T_ion), YT, T(eta_u),
                                           T(eta_T), T(eta_t), T(eta_Y),
                                           T(Lref), T(beta_t), target)
end

enforce!(::NSCBCInflowBC, Q, solver, d, side) = nothing

# As for the outflow, the hook forwards to bodies keyed on the field storage.
# The body of a pointwise `target` takes the face coordinates from a
# `CallbackGeometry` and is keyed on the target function, not on the solver,
# so a refined tile placed on the face by a later regrid compiles none of it
# again.
function correct_rhs!(bc::NSCBCInflowBC, solver, Q, dQ, d::Int, side::Int)
    s, patch = _ops_parts(solver)
    f = patch_fields(solver)
    eq = (solver.equations.i_mom, solver.equations.i_energy,
          solver.equations.n_species)
    skipped = _species_gradients_skipped(solver)
    if bc.target === nothing
        _nscbc_inflow!(bc, f, solver.eos, solver.L_domain[d], eq, skipped, Q, dQ,
                       d, side, s, patch)
    else
        _nscbc_inflow_target!(bc, callback_geometry(solver), f, solver.eos,
                              solver.tstage, solver.L_domain[d], eq, skipped, Q, dQ,
                              d, side, s, patch)
    end
    return nothing
end

# The derivatives both inflow paths read, before either returns on a rank
# holding none of the face: collective, so every rank runs them.
function _nscbc_inflow_derivatives!(bc::NSCBCInflowBC, f::PatchFields, d::Int,
                                    skipped::Bool, @nospecialize(s),
                                    @nospecialize(patch))
    # Run these distributed solves before the boundary-plane ownership check.
    # Every rank must call them before any rank returns early; see the
    # outflow method above.
    # One-sided coordinate derivatives of p and ρ along d.
    _ops_deriv!(f.tmp_a, f.p, s, patch, d)
    _ops_deriv!(f.tmp_b, f.rho, s, patch, d)
    # Coordinate derivatives of p and ρ along the active transverse
    # dimensions, for the transverse terms, and only when those are weighted
    # at all. `beta_t` and `active` are setup constants, identical on every
    # rank, so no collective sits below a rank-dependent branch; a cleared
    # flag also tells the point body not to read the array, which is
    # unwritten scratch then.
    #
    # `sensor_sp` and the three `grad_T_ion` arrays are borrowed. The outflow
    # method records why the sensor scratch is dead by this point of
    # `compute_rhs!`; the temperature gradients were consumed by
    # `assemble_fluxes!` and the wall flux hooks, both ahead of the
    # divergence, and nothing reads them again before the next evaluation
    # rebuilds them (`max_rate` writes its own directional rates into them
    # first). `sensor` is not touched, for the reason given there.
    t1, t2 = d == 1 ? (2, 3) : d == 2 ? (1, 3) : (1, 2)   # transverse dims
    transverse = bc.beta_t != 0
    act1 = transverse && f.decomp.active[t1]
    act2 = transverse && f.decomp.active[t2]
    dp_t1, dr_t1 = f.sensor_sp, f.grad_T_ion[1]
    dp_t2, dr_t2 = f.grad_T_ion[2], f.grad_T_ion[3]
    # `compute_rhs!` skips the mass-fraction gradients where nothing else reads
    # them; these transverse terms do, so the skip is made up here, collectively.
    skipped && _ops_species_gradients!(s, patch)
    act1 && _ops_deriv!(dp_t1, f.p, s, patch, t1)
    act1 && _ops_deriv!(dr_t1, f.rho, s, patch, t1)
    act2 && _ops_deriv!(dp_t2, f.p, s, patch, t2)
    act2 && _ops_deriv!(dr_t2, f.rho, s, patch, t2)
    # A collapsed transverse dimension contributes the curvature parts of its
    # velocity gradient (zero on a Cartesian grid), read from `grad_u` alone.
    crv1 = transverse && !f.decomp.active[t1]
    crv2 = transverse && !f.decomp.active[t2]
    return (t1, t2), (act1, act2, crv1, crv2)
end

# The relaxation constants and flags. The bc carries its own element type, fixed
# by the type of `T_ion` at construction, and `Prim` targets are Float64 by
# definition. Both are converted to the state's type before any arithmetic: an
# unconverted Float64 target or relaxation rate promotes the whole LODI algebra
# to Float64 in a Float32 solver. The scalars ride in tuples: with the six
# derivative arrays of the transverse terms, a flat argument list would pass the
# 32-element splat limit recorded at the outflow launch.
function _nscbc_inflow_setup(bc::NSCBCInflowBC, ::Type{T}, L_d, side::Int,
                             acts) where {T}
    act1, act2, crv1, crv2 = acts
    Lref = bc.Lref > 0 ? T(bc.Lref) : L_d
    coef = (T(bc.eta_u), T(bc.eta_T), T(bc.eta_t), T(bc.eta_Y), T(bc.beta_t),
            Lref)
    return coef, (side == 1, act1, act2, crv1, crv2)
end

function _nscbc_inflow!(bc::NSCBCInflowBC, f::PatchFields, eos, L_d, eq,
                        skipped::Bool, Q, dQ, d::Int, side::Int,
                        @nospecialize(s), @nospecialize(patch))
    (t1, t2), acts = _nscbc_inflow_derivatives!(bc, f, d, skipped, s, patch)
    plane = wallplane(f.decomp, d, side)
    plane === nothing && return nothing
    T = eltype(Q)
    coef, flags = _nscbc_inflow_setup(bc, T, L_d, side, acts)
    dts = (d, t1, t2)
    dp_t1, dr_t1 = f.sensor_sp, f.grad_T_ion[1]
    dp_t2, dr_t2 = f.grad_T_ion[2], f.grad_T_ion[3]
    # Constant targets: one launchable plane body, with the composition
    # tuple and field collections materialized at launch.
    ft = f.ft
    YT = map(T, (bc.Y...,))   # splat first: `T.(bc.Y)` would allocate
    plane_pointwise!(_nscbc_inflow_point!, Q, plane,
                     dQ, eos, f.rho, f.u, f.v, f.w, f.p, f.c, f.T_ion,
                     f.cp_mix, ft.Y, ft.grad_u, ft.grad_Y,
                     f.tmp_a, f.tmp_b, dp_t1, dr_t1, dp_t2, dr_t2,
                     f.inv_h[d], f.inv_h[t1], f.inv_h[t2],
                     (map(T, bc.u), T(bc.T_ion)), YT, coef, flags, dts, eq)
    return nothing
end

function _nscbc_inflow_target!(bc::NSCBCInflowBC, geom::CallbackGeometry,
                               f::PatchFields, eos, tnow, L_d, eq, skipped::Bool,
                               Q, dQ, d::Int, side::Int, @nospecialize(s),
                               @nospecialize(patch))
    (t1, t2), acts = _nscbc_inflow_derivatives!(bc, f, d, skipped, s, patch)
    plane = wallplane(f.decomp, d, side)
    plane === nothing && return nothing
    T = eltype(Q)
    coef, flags = _nscbc_inflow_setup(bc, T, L_d, side, acts)
    dts = (d, t1, t2)
    dp_t1, dr_t1 = f.sensor_sp, f.grad_T_ion[1]
    dp_t2, dr_t2 = f.grad_T_ion[2], f.grad_T_ion[3]
    # A pointwise `target` is an arbitrary host closure; the loop stays on the
    # host, which a device-resident patch cannot serve yet. The per-point
    # algebra is the launched body's, `_nscbc_inflow_apply!`, with the
    # targets evaluated per point ahead of it.
    _cpu_storage(Q) ||
        error("NSCBCInflowBC with a pointwise target is host-only; use " *
              "constant targets on a DeviceBackend")
    pad = f.decomp.n_halo_d
    I0 = first(plane)
    # A tile across a periodic seam evaluates the target a period back past
    # the domain's face, where it is given (`_domain_coordinate`).
    cb = boundary_callback(bc.target, _domain_coordinate(geom, 1, I0[1] - pad[1]),
                           _domain_coordinate(geom, 2, I0[2] - pad[2]),
                           _domain_coordinate(geom, 3, I0[3] - pad[3]), tnow,
                           _point_spacing(geom, I0))
    ft = f.ft
    @inbounds for I in plane
        x1, x2, x3 = _domain_coordinate(geom, 1, I[1] - pad[1]),
                     _domain_coordinate(geom, 2, I[2] - pad[2]),
                     _domain_coordinate(geom, 3, I[3] - pad[3])
        pr = pointwise_boundary(cb, x1, x2, x3, tnow, _point_spacing(geom, I))
        isnan(pr.T_ion) && error("NSCBCInflowBC target must specify T_ion")
        targets = (map(T, pr.u), T(pr.T_ion))
        YT = map(T, pr.Y)
        _nscbc_inflow_apply_host!(dQ, eos, f.rho, f.u, f.v, f.w, f.p, f.c,
                                  f.T_ion, f.cp_mix, ft.Y, ft.grad_u, ft.grad_Y,
                                  f.tmp_a, f.tmp_b, dp_t1, dr_t1, dp_t2, dr_t2,
                                  f.inv_h[d], f.inv_h[t1], f.inv_h[t2], targets,
                                  YT, coef, flags, dts, eq, I)
    end
    return nothing
end

# The point algebra of the pointwise-target loop as a call of its own, so that
# the code compiled for each target function holds the coordinates, the call
# of the function and this call, and the algebra is compiled once per
# precision and EOS. It costs a call per face point.
@noinline function _nscbc_inflow_apply_host!(dQ, eos, rho, u, v, w, p_a, c_a, T_a,
                                             cp_a, Y, grad_u, grad_Y, dp_n, dr_n,
                                             dp_t1, dr_t1, dp_t2, dr_t2, ih_d,
                                             ih_t1, ih_t2, targets, YT, coef, flags,
                                             dts, eq, I)
    _nscbc_inflow_apply!(dQ, eos, rho, u, v, w, p_a, c_a, T_a, cp_a, Y, grad_u,
                         grad_Y, dp_n, dr_n, dp_t1, dr_t1, dp_t2, dr_t2, ih_d,
                         ih_t1, ih_t2, targets, YT, coef, flags, dts, eq, I)
    return nothing
end

@inline function _nscbc_inflow_point!(dQ, eos, rho, u, v, w, p_a, c_a, T_a,
                                      cp_a, Y, grad_u, grad_Y, dp_n, dr_n,
                                      dp_t1, dr_t1, dp_t2, dr_t2, ih_d, ih_t1,
                                      ih_t2, targets, YT, coef, flags, dts, eq,
                                      o1, o2, o3, i, j, k)
    I = CartesianIndex(i + o1, j + o2, k + o3)
    _nscbc_inflow_apply!(dQ, eos, rho, u, v, w, p_a, c_a, T_a, cp_a, Y, grad_u,
                         grad_Y, dp_n, dr_n, dp_t1, dr_t1, dp_t2, dr_t2, ih_d,
                         ih_t1, ih_t2, targets, YT, coef, flags, dts, eq, I)
    return nothing
end

# The inflow correction at one padded index `I`: the launched body and the
# host loop of a pointwise target share it. `targets` is `(u∞, T∞)` and `YT`
# the target composition tuple; `coef` is `(η_u, η_T, η_t, η_Y, β_t, L_ref)`,
# `flags` is `(lowface, act1, act2, crv1, crv2)`, `dts` is `(d, t1, t2)`, and
# `eq` is `(i_mom, i_energy, n_species)`. `dp_*`/`dr_*` are coordinate
# derivatives of p and ρ along the face normal and the two transverse
# dimensions, read only where the matching `act` flag is set; a `crv` flag
# marks a collapsed transverse dimension whose `grad_u` row is read alone.
@inline function _nscbc_inflow_apply!(dQ, eos, rho, u, v, w, p_a, c_a, T_a,
                                      cp_a, Y, grad_u, grad_Y, dp_n, dr_n,
                                      dp_t1, dr_t1, dp_t2, dr_t2, ih_d, ih_t1,
                                      ih_t2, targets, YT, coef, flags, dts, eq,
                                      I)
    @inbounds begin
        uT, TT = targets
        eta_u, eta_T, eta_t, eta_Y, beta_t, Lref = coef
        lowface, act1, act2, crv1, crv2 = flags
        d, t1, t2 = dts
        m, i_energy, n_species = eq
        T = eltype(rho)
        ρ = rho[I]
        c = c_a[I]
        p = p_a[I]
        Tp = T_a[I]
        uv = (u[I], v[I], w[I])
        un = uv[d]
        Ma = abs(un) / c
        Ma < 1 || return nothing
        ih = ih_d[I]
        dpn = ih * dp_n[I]
        drn = ih * dr_n[I]
        dun = grad_u[d, d][I]
        K = c / Lref
        # Physically computed amplitudes.
        L1c = (un - c) * (dpn - ρ * c * dun)
        L5c = (un + c) * (dpn + ρ * c * dun)
        L2c = un * (c * c * drn - dpn)
        # Transverse contributions of the incoming characteristics, derived
        # at the head of this section. `sgn` is the sign of the ρc u_t·∇_t u_n
        # term of the acoustic one: + for L₅ at a low face, − for L₁ at a
        # high face, the outflow's convention.
        sgn = lowface ? one(T) : -one(T)
        tr_ac = zero(T)
        tr_en = zero(T)
        tr_t1 = zero(T)
        tr_t2 = zero(T)
        # The pressure parts ∇_t p/ρ of 𝒯_t, weighted apart (header).
        gp_t1 = zero(T)
        gp_t2 = zero(T)
        if act1
            ut = uv[t1]
            dpt = ih_t1[I] * dp_t1[I]
            drt = ih_t1[I] * dr_t1[I]
            tr_ac += ut * dpt + ρ * c * c * grad_u[t1, t1][I] +
                     sgn * ρ * c * ut * grad_u[t1, d][I]
            tr_en += ut * (c * c * drt - dpt)
            tr_t1 += ut * grad_u[t1, t1][I]
            tr_t2 += ut * grad_u[t1, t2][I]
            gp_t1 = dpt / ρ
        end
        if act2
            ut = uv[t2]
            dpt = ih_t2[I] * dp_t2[I]
            drt = ih_t2[I] * dr_t2[I]
            tr_ac += ut * dpt + ρ * c * c * grad_u[t2, t2][I] +
                     sgn * ρ * c * ut * grad_u[t2, d][I]
            tr_en += ut * (c * c * drt - dpt)
            tr_t1 += ut * grad_u[t2, t1][I]
            tr_t2 += ut * grad_u[t2, t2][I]
            gp_t2 = dpt / ρ
        end
        # The curvature parts of a collapsed transverse dimension (header).
        if crv1
            ut = uv[t1]
            tr_ac += ρ * c * c * grad_u[t1, t1][I] + sgn * ρ * c * ut * grad_u[t1, d][I]
            tr_t1 += ut * grad_u[t1, t1][I]
            tr_t2 += ut * grad_u[t1, t2][I]
        end
        if crv2
            ut = uv[t2]
            tr_ac += ρ * c * c * grad_u[t2, t2][I] + sgn * ρ * c * ut * grad_u[t2, d][I]
            tr_t1 += ut * grad_u[t2, t1][I]
            tr_t2 += ut * grad_u[t2, t2][I]
        end
        βt = beta_t < 0 ? Ma : beta_t
        βp = min(βt, Ma)
        # Imposed incoming amplitudes (outgoing one kept as computed), each
        # the relaxation less the weighted transverse contribution.
        rel_ac = eta_u * ρ * c * c * (1 - Ma * Ma) / Lref * (un - uT[d])
        ΔL1 = lowface ? zero(T) : (-rel_ac - βt * tr_ac - L1c)
        ΔL5 = lowface ? (rel_ac - βt * tr_ac - L5c) : zero(T)
        ΔL2 = eta_T * ρ * c^3 * (TT - Tp) / (Lref * Tp) - βt * tr_en - L2c
        Δd1 = ΔL2 / (c * c) + (ΔL5 + ΔL1) / (2 * c * c)
        Δd2 = (ΔL5 + ΔL1) / 2
        Δd3 = (ΔL5 - ΔL1) / (2 * ρ * c)
        Δd4 = eta_t * K * (uv[t1] - uT[t1]) - βt * tr_t1 - βp * gp_t1 -
              un * grad_u[d, t1][I]
        Δd5 = eta_t * K * (uv[t2] - uT[t2]) - βt * tr_t2 - βp * gp_t2 -
              un * grad_u[d, t2][I]
        # Mixture quantities for the energy mapping, through the EOS contract.
        cpm = cp_a[I]
        φ = eos_phi(eos, ρ, p, Tp, cpm)
        ke = (uv[1]*uv[1] + uv[2]*uv[2] + uv[3]*uv[3]) / T(2)
        ΣφY = zero(T)
        Σε = zero(T)      # as at the outflow, summed last
        for kk in 1:n_species
            tr_Y = zero(T)
            act1 && (tr_Y += uv[t1] * grad_Y[t1, kk][I])
            act2 && (tr_Y += uv[t2] * grad_Y[t2, kk][I])
            ΔLs = eta_Y * K * (Y[kk][I] - YT[kk]) - βt * tr_Y -
                  un * grad_Y[d, kk][I]
            Δρk = Y[kk][I] * Δd1 + ρ * ΔLs
            dQ[I, kk] -= Δρk
            ΣφY += eos_dphi_dY(eos, kk, ρ, p, Tp, cpm) * ΔLs
            Σε += eos_denergy_drho(eos, kk, ρ, p, Tp, cpm) * Δρk
        end
        for a in 1:3
            extra = a == d ? ρ * Δd3 : a == t1 ? ρ * Δd4 : ρ * Δd5
            dQ[I, m[a]] -= uv[a] * Δd1 + extra
        end
        dQ[I, i_energy] -= ke * Δd1 + φ * Δd2 + p * ΣφY +
                     ρ * (un * Δd3 + uv[t1] * Δd4 + uv[t2] * Δd5) + Σε
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Setup-time validation of both conditions.
#
# The angular-face restriction is enforced here rather than left to the header
# above and the two docstrings: without the check an NSCBC on a cylindrical θ
# face or a spherical θ/φ face would run to completion on a wave analysis
# missing the metric terms that the stored grad_u[d,d] carries there. Nothing
# would fail and the answer would be wrong, so it is a setup error rather than
# a documented caveat.

function _validate_nscbc_face(metric, d::Int, what::String)
    unit_scalefactor(metric, d) && return nothing
    error("$what on dimension $d: the LODI formulation requires a face whose " *
          "normal metric scale factor is one (a Cartesian face, or a " *
          "cylindrical r/z or spherical r face). Dimension $d is angular under " *
          "$(nameof(typeof(metric))), where the wave analysis would need the " *
          "curvature terms carried by grad_u[$d,$d].")
end

# The EOS hooks of the energy projection have no defaults, since an assumed value
# gives a wrong pressure rate without an error. A model that lacks one is
# rejected here by name rather than at its first right-hand side. The test is on
# the EOS argument alone, whatever types the method takes for the state.
function _validate_nscbc_eos(eos, what::String, hooks::Function...)
    for hook in hooks
        isempty(methods(hook, Tuple{typeof(eos),Vararg{Any}})) || continue
        error("$what: $(nameof(typeof(eos))) defines no method of " *
              "CompactLES.$(nameof(hook)), which the characteristic boundary " *
              "conditions need to map wave amplitudes to total energy (see " *
              "\"Extending CompactLES\" in the documentation)")
    end
    return nothing
end

function validate_bc(::NSCBCOutflowBC, metric, eos, d::Int, side::Int)
    _validate_nscbc_face(metric, d, "NSCBCOutflowBC")
    _validate_nscbc_eos(eos, "NSCBCOutflowBC", eos_phi, eos_dphi_dY, eos_denergy_drho)
    return nothing
end

function validate_bc(bc::NSCBCInflowBC, metric, eos, d::Int, side::Int)
    _validate_nscbc_face(metric, d, "NSCBCInflowBC")
    _validate_nscbc_eos(eos, "NSCBCInflowBC", eos_phi, eos_dphi_dY, eos_denergy_drho)
    # Checked here, not in correct_rhs!, where it ran once per RHS call
    # per rank for the life of the run to catch a setup mistake.
    length(bc.Y) == nspecies(eos) ||
        error("NSCBCInflowBC: target composition has $(length(bc.Y)) entries; " *
              "the EOS has $(nspecies(eos)) species")
    return nothing
end
