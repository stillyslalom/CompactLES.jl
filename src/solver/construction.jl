# Solver construction. Nothing here runs on the step path except through a
# regrid or a restart, which rebuild refined patches with the builders below.
#
# `_build_solver` (problem.jl) resolves the element type T from
# `Execution.precision` or the components of the `Problem` and `Numerics`
# (`_resolve_precision`, precision.jl) and calls `_Solver`, which runs these
# phases in this order, each handing the next what it derived in a
# `SolverBuild`:
#
# 1. Inputs (`_read_inputs!`). The records are read into the names the
#    phases work with, the components that carry a scalar type converted to T.
# 2. Validation (`_validate_geometry_and_folds!`). `_validate_configuration`
#    checks the keyword ranges, the transport and artificial-property
#    settings and each boundary condition against the metric and EOS. The
#    rest (coordinate folds, symmetry planes, patch layout, refinement
#    nesting, interface rows, device residency) is interleaved with the
#    quantities it derives: the periodicity, the spacing `h`, the half-cell
#    `coord_shift`, the patch slabs and their faces, and the refined regions.
# 3. Same-level patches (`_build_patch_grid`). A `patch_grid` of more than
#    one patch leaves `_Solver` here for `_build_patched_solver`, which
#    builds one decomposition, plan set and array set per patch and the
#    interface exchange records.
# 4. Root patch (`_build_root_plans_and_patch!`). The `Decomp`, the
#    replicated extent check (`check_block_extents`), the fold specs, the
#    operator plans, the RHS workspace pool and the root `Patch`. Without
#    refinement `_single_patch_solver` assembles the solver from it.
# 5. Hierarchy (`_build_refined_hierarchy!`, `_build_regrid_spec!`). For
#    each refined level: the tile owners and the level and tile
#    communicators (levels_types.jl), the patches this rank holds
#    (`_build_level_patches`, through `_build_fine_patch` on the host and
#    `_build_tile_stack` for a stacked device level), the level transfers
#    (`build_level_transfer`), the level exchange records, and the
#    `RegridSpec` when regridding is on.
# 6. Assembly (`_refined_solver`). The concretely typed `Solver`, the
#    geometry of every patch (`init_geometry!`) and each parent patch's
#    covered mask. `_attach_positivity_and_implicit!` adds the limiter and
#    the implicit stage to a solver of any of the three layouts.
#
# Device residency is not a phase of its own: every array and plan is
# allocated through the backend (`field`, `backend_plan`) as it is built.

# Which physical faces the sensor operators close on the node-centred mirror,
# per dimension and side: those whose condition answers the detector's
# `sensor_mirror` hook (boundary.jl) with `true`. Not specialized on the
# conditions, as the `Patch` constructor is not; a closure over them would be.
Base.@nospecializeinfer _sensor_wall_faces(@nospecialize(bcs)) =
    (_sensor_wall_pair(getfield(bcs, 1)), _sensor_wall_pair(getfield(bcs, 2)),
     _sensor_wall_pair(getfield(bcs, 3)))
Base.@nospecializeinfer _sensor_wall_pair(@nospecialize(pair)) =
    (sensor_mirror(getfield(pair, 1)) === true, sensor_mirror(getfield(pair, 2)) === true)

# The wall rows one sensor operator takes at one face, or `nothing` where it
# keeps the scheme's own. `use` gates the hook to the two operators whose rows
# fold onto the half-offset mirror: the `:gaussian` smoother and the `:d8`
# detector. The `:compact` smoother keeps the state filter's plans and its own
# one-sided rows, which reference the boundary node itself and carry no
# half-cell shift.
_sensor_wall_rows(scheme, wall::Bool, σ::Int, use::Bool) =
    (use && wall) ? wall_closures(scheme, σ) : nothing

# The checks of phase 2 that derive nothing: keyword ranges, the transport
# and artificial-property settings, and each boundary condition against the
# metric and EOS.
function _validate_configuration(transport, eos, art, bcs, metric, n_global,
                                 L_domain, origin, cfl, filter_interval,
                                 filter_cfl)
    validate_transport(transport, eos)
    validate_art(art, eos)
    all(>=(1), n_global) ||
        throw(ArgumentError("n_global must be at least 1 in every direction " *
                            "(1 collapses one), got $n_global"))
    all(L -> isfinite(L) && L > 0, L_domain) ||
        throw(ArgumentError("L_domain must hold three finite positive extents, " *
                            "got $L_domain"))
    all(isfinite, origin) ||
        throw(ArgumentError("origin must be finite, got $origin"))
    isfinite(cfl) && cfl > 0 ||
        throw(ArgumentError("cfl must be finite and positive, got $cfl"))
    filter_interval >= 0 ||
        throw(ArgumentError("filter_interval must be >= 0 (0 disables the state " *
                            "filter), got $filter_interval"))
    isfinite(filter_cfl) && filter_cfl >= 0 ||
        throw(ArgumentError("filter_cfl must be finite and >= 0 (0 disables the " *
                            "relaxation), got $filter_cfl"))
    for d in 1:3
        isperiodic(bcs[d][1]) == isperiodic(bcs[d][2]) ||
            error("dimension $d mixes periodic and non-periodic conditions")
        n_global[d] > 1 || (isperiodic(bcs[d][1]) ||
            error("collapsed dimension $d must use (PeriodicBC(), PeriodicBC())"))
    end
    art.mu_sensor in (:strain, :velocity) ||
        error("art.mu_sensor must be :strain or :velocity, got :$(art.mu_sensor)")
    art.beta_sensor in (:strain, :gated_strain, :dilatation, :ungated_dilatation) ||
        error("art.beta_sensor must be :strain, :gated_strain, :dilatation or " *
              ":ungated_dilatation, got :$(art.beta_sensor)")
    art.reduction in (:sum, :max) ||
        error("art.reduction must be :sum or :max, got :$(art.reduction)")
    art.smoother in (:compact, :gaussian) ||
        error("art.smoother must be :compact or :gaussian, got :$(art.smoother)")
    art.detector in (:delta4, :d8, :species_d8) ||
        error("art.detector must be :delta4, :d8 or :species_d8, " *
              "got :$(art.detector)")
    art.species_flux in (:fickian, :bulk, :partial_density) ||
        error("art.species_flux must be :fickian, :bulk or :partial_density, " *
              "got :$(art.species_flux)")
    # The channel differences each stored momentum component as a scalar. On a
    # curvilinear grid those are components on a rotating basis: the gradient of
    # the vector ρu then has terms such as (ρu_r)/r in its θθ entry, and its
    # divergence matching sources, even with every angle collapsed. The channel
    # carries neither, so it would exert a force on a uniform or homologous flow.
    art.enabled && art.species_flux === :bulk && nspecies(eos) > 1 &&
        !(metric isa CartesianMetric) &&
        throw(ArgumentError("species_flux = :bulk requires CartesianMetric: it " *
                            "diffuses the momentum components without the curvature " *
                            "terms of $(nameof(typeof(metric))); use :partial_density " *
                            "(the default) or :fickian"))
    # Per-condition restrictions on geometry and EOS agreement (boundary.jl).
    for d in 1:3, side in 1:2
        validate_bc(bcs[d][side], metric, eos, d, side)
    end
    return nothing
end

# Derivatives and filters are values of the same scheme types, told apart by
# `symmetric` alone. Exchanged, neither fails at once: a filter taken as the
# derivative runs to completion on a wrong solution, and a derivative taken as
# the filter destroys the state within a step.
function _validate_scheme_roles(deriv, filt)
    deriv.symmetric &&
        throw(ArgumentError("deriv must be a first-derivative scheme, such as " *
                            "lele_d1_6(); '$(deriv.name)' is a filter"))
    filt.symmetric ||
        throw(ArgumentError("filter must be a compact filter, such as " *
                            "compact_filter(); '$(filt.name)' is a first-derivative " *
                            "scheme"))
    return nothing
end

# A constant acceleration against the faces that reflect the solution. Rest
# under g needs ∂p/∂n = ρ g_n at the face, while a fold continues p and ρ as
# even functions, whose normal derivative is zero there: no state of rest
# exists and the column accelerates from the plane. At an axis, origin or pole
# the coordinate direction itself reverses across the singular point, so a
# constant component along it is discontinuous there. Other source types may
# vary in space and are not checked.
function _validate_body_forces(sources, bcs)
    for source in sources
        source isa ConstantBodyForce || continue
        for d in 1:3, bc in bcs[d]
            _is_fold_bc(bc) || continue
            iszero(source.acceleration[d]) && continue
            name = nameof(typeof(bc))
            throw(ArgumentError(
                "ConstantBodyForce has a component along dimension $d, normal to its " *
                "$name, which imposes a zero normal pressure gradient that the force " *
                "contradicts; " *
                (bc isa SymmetryPlaneBC ? "use SlipWallBC at that face" :
                 "that direction reverses across the singular point, so take the force " *
                 "along another dimension or as a source that vanishes there")))
        end
    end
    return nothing
end

# The configurations the implicit conduction covers: one patch on host
# storage, and ends whose temperature is even through a mirror plane or a
# fold, or periodic, which is what the staggered stage imposes. An isothermal
# wall, an inflow or outflow, and an extrapolated end carry other conditions
# on the temperature.
function _validate_implicit(bcs, patch_grid, refine, max_levels, backend)
    backend isa CPUBackend ||
        throw(ArgumentError("implicit conduction runs on the host backend only"))
    prod(patch_grid) == 1 && refine === nothing && something(max_levels, 1) == 1 ||
        throw(ArgumentError("implicit conduction runs on a single patch without " *
                            "refinement"))
    for d in 1:3, side in 1:2
        bc = bcs[d][side]
        ok = bc isa Union{PeriodicBC,SlipWallBC,SymmetryPlaneBC,AxisBC,OriginBC,PoleBC} ||
             (bc isa NoSlipWallBC && isnan(bc.Twall))
        ok || throw(ArgumentError(
            "implicit conduction supports periodic ends, adiabatic walls, symmetry " *
            "planes and coordinate folds; face $d/$side carries $(typeof(bc).name.name)"))
    end
    return nothing
end

# Reject a grid node on a coordinate singularity or past it: r = 0 under either curvilinear
# metric, and sin θ = 0 under SphericalMetric. The volume Jacobian (r, or
# r² sin θ) vanishes there, so the first step divides by zero. The folds place
# the nodes half a cell off the singularity, so a folded end never trips this;
# an unfolded end or a collapsed r placed on it does. A collapsed spherical θ
# must lie at π/2: no derivative is taken along a collapsed dimension, so the
# θ divergence's area term (cot θ/r)·F_θ is absent for every flux, and it
# vanishes only where cot θ does. The node coordinates follow `global_xcoord`,
# in the solver's element type, and the tolerances absorb that type's
# representation of π and of the spacing.
#
# The nodes must also lie in the coordinates' range, r > 0 and 0 < θ < π. Past
# it the Jacobian is negative; `_fill_geometry!` floors it at a positive value,
# so a run would continue on a wrong volume element. Neither coordinate closes
# on itself, so a resolved r or polar θ is never periodic.
function _check_singular_nodes(::Type{T}, metric, n_global, L_domain, origin,
                               stretch, coord_shift, h, periodic, angle_tol) where {T}
    metric isa Union{CylindricalMetric,SphericalMetric} || return nothing
    spherical = metric isa SphericalMetric
    name = spherical ? "SphericalMetric" : "CylindricalMetric"
    for (d, symbol) in (spherical ? ((1, "r"), (2, "θ")) : ((1, "r"),))
        n_global[d] > 1 && periodic[d] && throw(ArgumentError(
            "$name: $symbol (dimension $d) cannot be periodic, since the metric " *
            "differs at its two ends; close them with walls, an open boundary or a " *
            "coordinate fold, or collapse the dimension"))
    end
    function node(d, g)
        ξ0 = stretch[d] === nothing ? T(origin[d]) : zero(T)
        ξ = ξ0 + coord_shift[d] + (g - 1) * h[d]
        return Float64(stretch[d] === nothing ? ξ : stretch[d].x(ξ))
    end
    function first_node(on_singularity, d)
        for g in 1:n_global[d]
            on_singularity(node(d, g)) && return g
        end
        return nothing
    end
    r_tol = angle_tol * max(abs(Float64(origin[1])), Float64(L_domain[1]))
    g = first_node(r -> abs(r) <= r_tol, 1)
    if g !== nothing
        throw(ArgumentError(
            "$name: radial node $g lies on the " *
            "$(spherical ? "origin" : "axis") r = 0, where the " *
            "volume Jacobian vanishes; close that end with " *
            "$(spherical ? "OriginBC" : "AxisBC"), which offsets the nodes half " *
            "a cell, or start the radial domain above r = 0"))
    end
    g = first_node(<(0), 1)
    g === nothing || throw(ArgumentError(
        "$name: radial node $g lies at r = $(round(node(1, g); sigdigits=6)) < 0; " *
        "start the radial domain at r = 0 with $(spherical ? "OriginBC" : "AxisBC"), " *
        "or above it"))
    spherical || return nothing
    if n_global[2] == 1
        θ = node(2, 1)
        abs(θ - π / 2) <= angle_tol && return nothing
        throw(ArgumentError(
            "SphericalMetric: a collapsed θ must lie at π/2 (its node is at " *
            "θ = $(round(θ; sigdigits=6))); place it there through origin[2], the " *
            "low end of the θ domain, since a collapsed θ omits the area term " *
            "(cot θ/r)·F_θ of the θ divergence, which vanishes only at π/2"))
    end
    g = first_node(θ -> abs(θ - π * round(θ / π)) <= angle_tol, 2)
    g === nothing || throw(ArgumentError(
        "SphericalMetric: θ node $g lies on a pole (sin θ = 0), where the " *
        "volume Jacobian vanishes; fold both θ ends with PoleBC over (0, π), " *
        "which offsets the nodes half a cell, or keep every θ node strictly " *
        "between 0 and π"))
    g = first_node(θ -> !(0 < θ < π), 2)
    g === nothing || throw(ArgumentError(
        "SphericalMetric: θ node $g lies at θ = $(round(node(2, g); sigdigits=6)), " *
        "outside (0, π); θ is the polar angle, and the azimuth over 2π is φ, " *
        "dimension 3"))
    return nothing
end

# A coordinate fold continues each line through the singular point into the
# line half the azimuthal points away, which is its antipode only when those
# points cover the whole circle once. On a sector the pairing joins unrelated
# meridians and the derivatives beside the singularity are wrong at O(1).
function _check_fold_azimuth(condition, angle, d, n_global, L_domain, periodic, angle_tol)
    n_global[d] == 1 && return nothing
    periodic[d] && isapprox(Float64(L_domain[d]), 2π; atol=angle_tol) && return nothing
    throw(ArgumentError(
        "$condition with $angle resolved requires $angle periodic over 2π (dimension " *
        "$d): the fold pairs each point with the one half the circle away. For a " *
        "sector, resolve the full circle, or start the domain clear of the " *
        "singularity and close it with a wall"))
end

# Warn, from rank 0, for a collapsed r under either curvilinear metric. With
# ∂/∂r = 0 the radial divergence (1/r^s)∂(r^s F_r)/∂r of every flux reduces to
# its area term s F_r/r (s = 1 cylindrical, 2 spherical), which the solver does
# not carry; its pressure part is left out together with the pressure part of
# the momentum sources, so a state at rest holds. The run is consistent while
# the radial fluxes vanish, as they do in an inviscid flow without radial
# velocity. The sources keep the centrifugal terms and the viscous stresses,
# which drive a radial velocity with no radial pressure gradient to oppose it;
# for an inviscid flow they are quadratic in the velocity, so the run is
# exact to first order in a perturbation of a state at rest with no radial
# velocity.
function _warn_collapsed_radius(metric, n_global, comm)
    metric isa Union{CylindricalMetric,SphericalMetric} && n_global[1] == 1 || return nothing
    spherical = metric isa SphericalMetric
    MPI.Comm_rank(comm) == 0 &&
        @warn "$(spherical ? "SphericalMetric" : "CylindricalMetric"): r is collapsed, " *
              "so the area term $(spherical ? "2" : "")F_r/r of the radial divergence " *
              "is omitted for every flux. The run is exact for a state at rest and, " *
              "for an inviscid flow, to first order in a perturbation of that state " *
              "with no radial velocity; the " *
              "source $(spherical ? "ρ(u_θ² + u_φ²)/r" : "ρu_θ²/r") and the viscous " *
              "stresses drive a radial velocity that no radial pressure gradient opposes."
    return nothing
end

# What the constructor's phases read: the `Problem`, the `Numerics` and the
# `LevelSetup` as given, beside the inputs that are converted to the solver's
# precision or brought to a standard form. The fields carry no type parameter
# but `T`, so a phase taking this record compiles once for a precision whatever
# the configuration, the user's tuple of boundary conditions included.
struct BuildInputs{T}
    prob
    num
    lv
    n_global::NTuple{3,Int}
    origin
    L_domain
    eos::EOS
    transport::AbstractTransport{T}
    art::ArtificialProperties{T}
    deriv::AbstractCompactScheme
    filt::AbstractCompactScheme
    interface_divergence
    bcs
    tile::NTuple{3,Int}
    tiled::Bool
    equations
end

# The folds, the periodicity and the spacing the boundary conditions give the
# grid.
struct GeometrySetup{T}
    axis::Bool
    orig1::Bool
    poles::Bool
    symplane::NTuple{3,NTuple{2,Bool}}
    periodic::NTuple{3,Bool}
    active_g::NTuple{3,Bool}
    fold_lo_dim::NTuple{3,Bool}
    fold_hi_dim::NTuple{3,Bool}
    Lt::NTuple{3,T}
    h::NTuple{3,T}
    coord_shift::NTuple{3,T}
end

# The patch slabs, the refined regions and the schemes of a checked
# configuration. `transport` is the explicit half's and `interface_flux` the
# treatment the run takes, which the request does not fix alone.
struct LayoutSetup{T}
    npatch::Int
    regions::Vector{BlockRegion}
    refines::Vector{BlockRegion}
    nlev::Int
    transport::AbstractTransport{T}
    interface_flux::Symbol
    level_interpolation_order::Int
    schemes
    faces_all::Vector{NTuple{3,NTuple{2,Int}}}
    smoo
    ring
    ring_det::Bool
    wall_face::NTuple{3,NTuple{2,Bool}}
    n_species::Int
    n_cons::Int
end

# The root patch with its decomposition, folds and workspace pool.
struct RootSetup{T}
    decomp::Decomp{T}
    truncation
    folds
    orig::NTuple{3,T}
    ws_pool
    patch
end

# `prob` is a `Problem`, `num` a `Numerics` with its step control filled in and
# `lv` a `LevelSetup` (amr_frontend.jl). `equations` is the `EquationSet`
# owning the conserved layout, built from the EOS when not given.
function _Solver(::Type{T}, prob, num, lv; equations=nothing) where {T}
    # One compiled body for every configuration of a precision. Specialized,
    # the constructor was compiled again for each combination of the types of
    # its arguments, the user's tuple of boundary conditions among them, at
    # 12k LLVM instructions a time. It runs once per solver, assembles
    # objects and calls the routines that build the grid-sized arrays, which
    # are compiled for the concrete types they are called with. The phases
    # below take records whose only type parameter is the precision.
    @nospecialize
    inp = _build_inputs(T, prob, num, lv, equations)
    _validate_config(inp)
    geom = _derive_geometry_and_folds(inp)
    lay = _plan_layout_and_schemes(inp, geom)
    lay.npatch > 1 && return _build_patch_grid(inp, geom, lay)
    root = _build_root_plans_and_patch(inp, geom, lay)
    lay.nlev == 1 && return _single_patch_solver(inp, geom, lay, root)
    levels, level_tiles, patches = _build_refined_hierarchy(inp, geom, lay, root)
    regrid = _build_regrid_spec(inp, lay, root, level_tiles)
    return _refined_solver(inp, geom, lay, root, levels, patches, regrid)
end

# The inputs in the form the phases read, the components that carry a scalar
# type converted to `T`.
function _build_inputs(::Type{T}, prob, num, lv, equations) where {T}
    @nospecialize
    origin = ntuple(d -> prob.domain[d][1], 3)
    L_domain = ntuple(d -> prob.domain[d][2] - prob.domain[d][1], 3)
    eos = _to_precision(T, prob.eos)::EOS
    divergence = num.patch_interfaces.divergence
    tile = _tile_edges(lv.tile)
    return BuildInputs{T}(prob, num, lv, num.n_global, origin, L_domain, eos,
                          _to_precision(T, prob.transport),
                          _to_precision(T, num.art),
                          _to_precision(T, num.deriv),
                          _to_precision(T, num.filter.scheme),
                          divergence === nothing ? nothing :
                          _to_precision(T, divergence),
                          _face_conditions(prob.bcs), tile, _tiled(tile),
                          equations === nothing ? NavierStokes1T(eos) : equations)
end

# The hierarchy's depth as `refine` and `max_levels` ask for it, the root
# included.
_requested_levels(lv) =
    something(lv.max_levels, lv.refine === nothing ? 1 :
              lv.refine isa BlockRegion ? 2 : length(lv.refine) + 1)

# The interface flux a run takes with the positivity limiter. The limiter's
# face form holds on a line whose divergence closes at an interface with the
# closure rows, or with the gradient plans' rows where those take the whole
# flux (`_limiter_ghost`), which the limiter takes only under
# `interface_limited_ghost`; otherwise the interfaces take the closure rows
# before any plan is built.
function _limited_interface_flux(inp::BuildInputs)
    (; num, lv, art) = inp
    flux = num.patch_interfaces.flux
    num.positivity_limiter && flux === :ghost || return flux
    prod(num.execution.patch_grid) > 1 || _requested_levels(lv) > 1 || return flux
    num.patch_interfaces.limited_ghost && _limiter_ghost(art) && return flux
    return :closure
end

# Phase 1: the checks that derive nothing, with those of the limiter and of
# the implicit conduction.
function _validate_config(inp::BuildInputs{T}) where {T}
    (; prob, num, lv, n_global, origin, L_domain, eos, art, deriv, filt, bcs) = inp
    interfaces, execution = num.patch_interfaces, num.execution
    _validate_configuration(inp.transport, eos, art, bcs, prob.metric, n_global,
                            L_domain, origin, num.cfl, num.filter.interval,
                            num.filter.cfl)
    _validate_body_forces(prob.sources, bcs)
    _validate_scheme_roles(deriv, filt)
    if num.positivity_limiter
        interface_flux = _limited_interface_flux(inp)
        if interface_flux !== interfaces.flux
            # The warning prints on one rank, and this is the constructor's
            # first MPI call.
            MPI.Initialized() || MPI.Init(threadlevel=:funneled)
            MPI.Comm_rank(execution.comm) == 0 &&
                @warn "positivity_limiter: " *
                      (interfaces.limited_ghost ?
                       "with the artificial properties off " : "") *
                      "the limiter takes interface lines closed by the closure rows, " *
                      "so the patch and level interfaces close with them " *
                      "(PatchInterfaces(flux = :closure)) in place of :ghost; this can " *
                      "lower the order of accuracy at an interface."
        end
        _validate_positivity(bcs, prob.metric, num.stretch, execution.patch_grid,
                             _requested_levels(lv), execution.backend, eos,
                             num.implicit, inp.equations, deriv, filt,
                             num.filter.weighting, n_global, num.n_halo, L_domain, T;
                             interface_flux, interface_rhs=interfaces.rhs,
                             interface_divergence=inp.interface_divergence,
                             tile=inp.tile, level_restriction=lv.level_restriction)
        _warn_limiter_cfl(inp, interface_flux)
    end
    num.implicit === nothing ||
        _validate_implicit(bcs, execution.patch_grid, lv.refine, lv.max_levels,
                           execution.backend)
    return nothing
end

# The warning of a limited run whose CFL number is above that at which the
# limiter's first-order bound fails somewhere, on one rank; every rank computes
# the same limit from the global lines.
function _warn_limiter_cfl(inp::BuildInputs{T}, interface_flux::Symbol) where {T}
    (; prob, num, lv, n_global, L_domain, deriv, bcs) = inp
    rows = _limiter_end_rows(deriv, interface_flux, num.patch_interfaces.rhs,
                             inp.interface_divergence)
    limit = _limiter_cfl_limit(bcs, prob.metric, deriv, n_global, num.n_halo, L_domain,
                               num.execution.patch_grid, rows, inp.tile,
                               _requested_levels(lv) > 1, T)
    num.cfl > limit || return nothing
    MPI.Initialized() || MPI.Init(threadlevel=:funneled)
    MPI.Comm_rank(num.execution.comm) == 0 &&
        @warn "positivity_limiter: at cfl = $(num.cfl) the first-order update that " *
              "guarantees a positive density and internal energy exceeds its own bound " *
              "at the closed ends of the grid's lines, where it holds up to cfl = " *
              "$(round(limit; digits=3)) in gas at rest. The limiter acts there without " *
              "the guarantee, and `positivity_counts(solver).unguaranteed` counts the " *
              "cell sides it limited so."
    return nothing
end

# A domain endpoint supplied in the solver's storage type can only represent
# π to that type's precision. Configuration checks should reject a different
# angular range, not the Float32 representation of the requested one.
_angle_tolerance(::Type{T}) where {T} = max(1e-10, 8 * Float64(eps(T)) * π)

# Phase 2: the folds and symmetry planes, the periodicity, the spacing `h` and
# the half-cell `coord_shift`, each with the checks on what it is derived from.
function _derive_geometry_and_folds(inp::BuildInputs{T}) where {T}
    (; prob, num, n_global, origin, L_domain, bcs) = inp
    metric, stretch = prob.metric, num.stretch
    # ---- Coordinate-singularity folds -----------------------------------
    axis   = bcs[1][1] isa AxisBC
    orig1  = bcs[1][1] isa OriginBC
    pole_l = bcs[2][1] isa PoleBC
    pole_h = bcs[2][2] isa PoleBC
    pole_l == pole_h || error("PoleBC must be applied at both ends of θ")
    poles = pole_l
    angle_tol = _angle_tolerance(T)
    if axis
        metric isa CylindricalMetric || error("AxisBC requires CylindricalMetric")
        stretch[1] === nothing ||
            error("folded dimensions cannot be stretched")
        abs(Float64(origin[1])) < 1e-14 || error("AxisBC requires origin[1] = 0")
        n_global[2] == 1 || iseven(n_global[2]) ||
            error("resolved-θ AxisBC requires an even θ point count over 2π")
    end
    if orig1
        metric isa SphericalMetric || error("OriginBC requires SphericalMetric")
        stretch[1] === nothing || error("folded dimensions cannot be stretched")
        abs(Float64(origin[1])) < 1e-14 || error("OriginBC requires origin[1] = 0")
        n_global[3] == 1 || iseven(n_global[3]) ||
            error("resolved-φ OriginBC requires an even φ point count over 2π")
        θsum = 2 * Float64(origin[2]) + Float64(L_domain[2])
        n_global[2] == 1 || isapprox(θsum, π; atol=angle_tol) ||
            error("OriginBC requires a θ range symmetric about π/2")
    end
    if poles
        metric isa SphericalMetric || error("PoleBC requires SphericalMetric")
        stretch[2] === nothing || error("folded dimensions cannot be stretched")
        abs(Float64(origin[2])) < 1e-14 &&
            isapprox(Float64(L_domain[2]), π; atol=angle_tol) ||
            error("PoleBC requires the θ domain (0, π)")
        n_global[3] == 1 || iseven(n_global[3]) ||
            error("resolved-φ PoleBC requires an even φ point count over 2π")
    end
    # ---- Face-centred symmetry planes -----------------------------------
    # A reflecting plane half a cell outside an end, folded by the same
    # machinery on any dimension and either end. The geometry restriction is
    # `validate_bc`'s; what is left here is the interaction with the
    # coordinate folds, the stretch and the grid spacing.
    symplane = ntuple(d -> (bcs[d][1] isa SymmetryPlaneBC,
                            bcs[d][2] isa SymmetryPlaneBC), 3)
    for d in 1:3
        (symplane[d][1] || symplane[d][2]) || continue
        stretch[d] === nothing ||
            error("folded dimensions cannot be stretched")
        # One FoldSpec per dimension carries one sigvel, and a coordinate
        # fold's is not the plane's.
        ((d == 1 && (axis || orig1)) || (d == 2 && poles)) &&
            error("dimension $d cannot carry both SymmetryPlaneBC and a " *
                  "coordinate fold (AxisBC, OriginBC, PoleBC)")
    end
    periodic = ntuple(d -> n_global[d] > 1 ? isperiodic(bcs[d][1]) : true, 3)
    (axis || orig1) && (periodic = (false, periodic[2], periodic[3]))
    poles && (periodic = (periodic[1], false, periodic[3]))
    periodic = ntuple(d -> periodic[d] && !(symplane[d][1] || symplane[d][2]), 3)
    for d in 1:3
        stretch[d] === nothing || !periodic[d] ||
            error("dimension $d: stretched dimensions must be non-periodic")
    end
    axis && _check_fold_azimuth("AxisBC", "θ", 2, n_global, L_domain, periodic, angle_tol)
    orig1 && _check_fold_azimuth("OriginBC", "φ", 3, n_global, L_domain, periodic, angle_tol)
    poles && _check_fold_azimuth("PoleBC", "φ", 3, n_global, L_domain, periodic, angle_tol)
    Lt = ntuple(d -> T(L_domain[d]), 3)
    active_g = ntuple(d -> n_global[d] > 1, 3)
    # Grid spacing: computational ξ ∈ [0,1] for stretched dims; half-offset
    # r ∈ (0, R] for axis grids (h = R/(N − ½), r₁ = h/2); standard otherwise.
    # Half-offset grids on folded dimensions: each folded end moves the
    # physical edge half a cell past the last node, so the line carries half
    # a cell less per folded end. Folding the low end alone (r: axis/origin,
    # a symmetry plane there) gives h = L/(N − ½) with node 1 at h/2; both
    # ends (θ poles, a plane at each end) give h = L/N; the high end alone
    # gives h = L/(N − ½) with node 1 on the physical edge.
    fold_lo_dim = ntuple(d -> (d == 1 && (axis || orig1)) || (d == 2 && poles) ||
                              symplane[d][1], 3)
    fold_hi_dim = ntuple(d -> (d == 2 && poles) || symplane[d][2], 3)
    h = ntuple(3) do d
        active_g[d] || return one(T)
        stretch[d] === nothing || return one(T) / (n_global[d] - 1)
        fold_lo_dim[d] && fold_hi_dim[d] && return Lt[d] / n_global[d]
        (fold_lo_dim[d] || fold_hi_dim[d]) && return Lt[d] / (n_global[d] - T(0.5))
        periodic[d] ? Lt[d] / n_global[d] : Lt[d] / (n_global[d] - 1)
    end
    coord_shift = ntuple(d -> fold_lo_dim[d] ? h[d] / 2 : zero(T), 3)
    _check_singular_nodes(T, metric, n_global, L_domain, origin, stretch,
                          coord_shift, h, periodic, angle_tol)
    _warn_collapsed_radius(metric, n_global, num.execution.comm)
    return GeometrySetup{T}(axis, orig1, poles, symplane, periodic, active_g,
                            fold_lo_dim, fold_hi_dim, Lt, h, coord_shift)
end

# The same-level patch slabs against the folds, the schemes and the process
# grid.
function _validate_patch_layout(inp::BuildInputs, geom::GeometrySetup, regions)
    (; num, art, filt) = inp
    (; axis, orig1, poles, symplane) = geom
    (; dims, patch_grid) = num.execution
    stretch, n_halo, interface_rhs = num.stretch, num.n_halo, num.patch_interfaces.rhs
    (axis || orig1 || poles) &&
        error("patch decomposition across a coordinate fold is not " *
              "supported; a folded run takes a single patch")
    any(any, symplane) &&
        error("patch decomposition across a SymmetryPlaneBC is not " *
              "supported; a patched run takes SlipWallBC at that face")
    filt isa CompactScheme ||
        error("patch interfaces carry closure variants for a tridiagonal " *
              "filter only")
    art.detector !== :d8 ||
        error("patch interfaces support the :delta4 and :species_d8 " *
              "detectors only; the :d8 detector on every sensor takes a " *
              "single patch")
    dims === nothing ||
        error("an explicit process grid cannot combine with patch_grid; " *
              "each patch derives its own")
    interface_rhs in (:extended, :onesided) ||
        error("interface_rhs must be :extended or :onesided, " *
              "got :$interface_rhs")
    ds = findfirst(>(1), patch_grid)
    stretch[ds] === nothing ||
        error("the patched dimension cannot be stretched")
    for r in regions
        r.extent[ds] >= max(9, n_halo + 2) ||
            error("patch extent $(r.extent[ds]) along dim $ds is below " *
                  "the scheme minimum; use fewer patches or more points")
    end
    return nothing
end

# The azimuthal mode truncation (modes.jl). The ring projection is a Fourier
# series in θ over the whole circle on host storage, and the limit table
# assumes a uniform Δr.
function _validate_polar_truncation(inp::BuildInputs{T}, geom::GeometrySetup,
                                    npatch, nlev) where {T}
    (; prob, num, n_global, L_domain) = inp
    (; periodic) = geom
    metric, stretch, polar_truncation = prob.metric, num.stretch, num.polar_truncation
    backend = num.execution.backend
    angle_tol = _angle_tolerance(T)
    if polar_truncation > 0
        metric isa CylindricalMetric ||
            error("polar_truncation applies to CylindricalMetric; the " *
                  "spherical form is not implemented")
        n_global[2] > 1 && periodic[2] &&
            isapprox(Float64(L_domain[2]), 2π; atol=angle_tol) ||
            error("polar_truncation requires θ resolved and periodic over 2π")
        stretch[1] === nothing ||
            error("polar_truncation requires an unstretched radial dimension")
        npatch == 1 && nlev == 1 ||
            error("polar_truncation takes a single patch without refinement")
        backend isa CPUBackend ||
            error("polar_truncation runs on the host backend only")
    end
    return nothing
end

# The regrid cadence, the tag criteria, the tile edge and the rebalancing
# against one another and against the hierarchy's depth.
function _validate_regrid_settings(inp::BuildInputs, nlev)
    (; num, lv, tile, tiled) = inp
    (; regrid_interval, tag_threshold, tag_buffer, tag_sensor_threshold,
     tag_gradient_threshold, tag_vorticity_threshold, tag_predicate, untag_ratio,
     tile_lifetime, rebalance, rebalance_persist) = lv
    backend = num.execution.backend
    regrid_interval >= 0 || error("regrid_interval must be non-negative")
    tag_buffer >= 0 || error("tag_buffer must be non-negative")
    tag_threshold > 0 || error("tag_threshold must be positive")
    for (name, value) in ((:tag_sensor_threshold, tag_sensor_threshold),
                          (:tag_gradient_threshold, tag_gradient_threshold),
                          (:tag_vorticity_threshold, tag_vorticity_threshold))
        value >= 0 || error("$name must be non-negative (0 leaves it off)")
        value == 0 || regrid_interval > 0 ||
            error("$name is a regrid tag criterion; it requires regrid_interval > 0")
    end
    tag_predicate === nothing || regrid_interval > 0 ||
        error("tag_predicate is a regrid tag criterion; it requires " *
              "regrid_interval > 0")
    tag_predicate === nothing || tag_predicate isa Function ||
        error("tag_predicate must be a function (patch, I) -> Bool or nothing")
    # A ratio of one holds nothing below the tag threshold, which is the
    # hysteresis-free rule; below one the hold band would sit above the tag.
    untag_ratio >= 1 || error("untag_ratio must be at least 1 (1 disables the hold band)")
    tile_lifetime >= 1 || error("tile_lifetime must be at least 1 regrid check")
    # A lattice cell of `tile` parent nodes is a patch of tile + 1 nodes,
    # 3·tile + 1 fine nodes; the four-node minimum gives tile ≥ 3.
    all(==(0), tile) || all(>=(3), tile) ||
        error("tile must be 0 (one patch per level) or at least 3 parent nodes " *
              "along every dimension; got $tile")
    # max/mean is at least one, so a threshold below one is not a setting.
    rebalance == 0 || rebalance >= 1 ||
        error("rebalance must be 0 (off) or a max/mean threshold of at least 1")
    rebalance == 0 || (tiled && regrid_interval > 0) ||
        error("rebalance repartitions a tiled level at the regrid cadence; " *
              "it requires tile > 0 and regrid_interval > 0")
    rebalance_persist >= 1 || error("rebalance_persist must be at least 1")
    if regrid_interval > 0 && nlev > 2
        tiled ||
            error("regridding more than one refined level requires tile > 0; " *
                  "$(nlev - 1) refined levels were asked for")
        rebalance == 0 ||
            error("rebalance repartitions the refined level of a two-level " *
                  "hierarchy; it cannot combine with $(nlev - 1) regridded levels")
        backend isa DeviceBackend &&
            error("regridding more than one refined level runs on the host " *
                  "backend only")
    end
    return nothing
end

# A refined hierarchy against the metric, the restriction and interpolation
# settings, and each region's nesting in the level above it.
function _validate_refined_regions(inp::BuildInputs, geom::GeometrySetup, npatch,
                                   refines, level_interpolation_order)
    (; prob, num, lv, n_global, bcs, tiled) = inp
    (; orig1, poles, periodic, active_g) = geom
    metric, stretch, n_halo = prob.metric, num.stretch, num.n_halo
    comm, level_restriction = num.execution.comm, lv.level_restriction
    MPI.Initialized() || MPI.Init(threadlevel=:funneled)
    MPI.Comm_size(comm) == 1 || level_restriction === :inject ||
        error("level_restriction = :filter restricts through a " *
              "whole-patch line solve and is serial-only; use :inject " *
              "under MPI")
    npatch == 1 ||
        error("refine cannot combine with a same-level patch_grid yet")
    # Each tile evaluates its geometry at its own nodes, which serves the
    # axisymmetric cylindrical metric as it does the Cartesian one. A
    # resolved θ or the spherical metric would carry angular scale factors
    # into the level transfers and the ghost fluxes, which are not built.
    metric isa CartesianMetric || (metric isa CylindricalMetric && !active_g[2]) ||
        error("refinement requires CartesianMetric or CylindricalMetric with " *
              "θ collapsed (n_global[2] = 1)")
    all(isnothing, stretch) ||
        error("refinement requires an unstretched grid")
    # The axis of an r-z run is a self-paired parity fold, which the first
    # refined level may reach as it does a symmetry plane (below). The
    # spherical origin and poles are rejected with their metric above.
    (orig1 || poles) &&
        error("refinement across a coordinate fold is forbidden")
    level_restriction in (:inject, :filter) ||
        error("level_restriction must be :inject or :filter, " *
              "got :$level_restriction")
    # The Lagrange tables are built for even orders 2 to 10. Every stencil
    # fits the gathered box, whose extent along a refined dimension is at
    # least 4 + 2·LEVEL_BUFFER = 12 nodes; up to order 6 it is centered at
    # every shell node, at order 8 the outermost ghost layer's stencil
    # sits one node inward of centered, and at order 10 two nodes inward
    # for the outermost layer and one for the next.
    level_interpolation_order in (2, 4, 6, 8, 10) ||
        error("level_interpolation_order must be 2, 4, 6, 8 or 10, " *
              "got $level_interpolation_order")
    # The level shell is read from the fine box at an offset of
    # 3·LEVEL_BUFFER nodes; a halo wider than that would index the box's
    # own zero halo silently (`_write_fine_shell!`, `_impose_shell!`).
    n_halo <= 3 * LEVEL_BUFFER ||
        error("refinement supports n_halo ≤ $(3 * LEVEL_BUFFER), got $n_halo")
    # Each region is nested by the margin inside the patches of the level
    # above it, in that level's node space (the root's is the grid), at
    # every face but one on the domain boundary, which a region may reach
    # where the root's condition there qualifies
    # (`_level_boundary_condition`). Below the first refined level a
    # region reaching a symmetry plane or the r-z axis starts, or ends, at
    # its parent's node half a parent spacing from the fold, outside the
    # lattice coincident with the root's (`_level_span`).
    margin = max(n_halo, LEVEL_BUFFER)
    parent_regions = [BlockRegion((0, 0, 0), n_global)]
    for (ℓ, rg) in enumerate(refines)
        span = _level_span(n_global, active_g, ℓ - 1, bcs)
        period = _level_period(n_global, periodic, ℓ - 1)
        eligible = _level_boundary_eligible(bcs, active_g, periodic)
        # Along a periodic dimension a region may run across the seam but
        # not around it: one patch keeps the margin clear of its own other
        # end, so its box and its covered window each meet a parent node
        # once, and a tiled region spans the lattice's ring at most.
        for d in 1:3
            period[d] > 0 || continue
            most = !tiled ? period[d] - 2 * margin : period[d] + 1
            rg.extent[d] <= most ||
                error("level $ℓ region $rg spans $(rg.extent[d]) level-$(ℓ - 1) " *
                      "nodes along periodic dimension $d, whose period is " *
                      "$(period[d]) nodes; " *
                      (!tiled ? "one refined patch spans at most $most, " *
                                   "keeping $margin nodes clear at either end, " *
                                   "and a tiled level (tile > 0) may close the ring" :
                                   "a tiled region spans at most the ring, $most"))
        end
        for d in 1:3
            if active_g[d]
                rg.extent[d] >= 4 ||
                    error("level $ℓ region needs at least 4 parent nodes " *
                          "along dimension $d (9 fine points for the C8 " *
                          "filter)")
                for side in 1:2
                    at_face = side == 1 ? rg.offset[d] + 1 == first(span[d]) :
                              rg.offset[d] + rg.extent[d] == last(span[d])
                    at_face && !periodic[d] && !eligible[d][side] &&
                        error("level $ℓ region $rg reaches the " *
                              "$(side == 1 ? "low" : "high") domain face of " *
                              "dimension $d, whose $(nameof(typeof(bcs[d][side]))) " *
                              "a refined level cannot carry; a level reaches " *
                              "SlipWallBC, NoSlipWallBC, NSCBCOutflowBC, " *
                              "NSCBCInflowBC, SymmetryPlaneBC and AxisBC " *
                              "faces only")
                end
            else
                rg.offset[d] == 0 && rg.extent[d] == 1 ||
                    error("level $ℓ region must span collapsed dimension " *
                          "$d with offset 0 and extent 1")
            end
        end
        bnd = _boundary_faces(rg, span, eligible)
        folded = _level_fold_faces(bnd, bcs)
        # The box stops at a wall face, where the interpolation takes
        # one-sided stencils of the order's width over the box.
        for d in 1:3
            active_g[d] || continue
            n = _box_extent(rg, _box_buffer(active_g, bnd, folded))[d]
            n >= level_interpolation_order ||
                error("level $ℓ region $rg spans $n level-$(ℓ - 1) nodes " *
                      "along dimension $d with its buffer, fewer than the " *
                      "level interpolation order $level_interpolation_order; " *
                      "widen the region")
        end
        if !_covered_by(_buffered(rg, active_g, margin, bnd), parent_regions, period)
            p = only(parent_regions)
            ranges = join(("offset $(p.offset[d] + margin):" *
                           "$(p.offset[d] + p.extent[d] - margin - rg.extent[d]) " *
                           "along dimension $d" for d in 1:3 if active_g[d]), ", ")
            # A region meant to reach a fold below the first level starts
            # outside the coincident lattice; name the offset that does.
            folds = join(("offset $(first(span[d]) - 1) reaches the " *
                          "$(nameof(typeof(bcs[d][1]))) of dimension $d"
                          for d in 1:3
                          if active_g[d] && ℓ > 1 && _level_fold_condition(bcs[d][1])),
                         ", ")
            error("level $ℓ region $rg must be nested at least $margin " *
                  "level-$(ℓ - 1) nodes inside the level-$(ℓ - 1) patches' " *
                  "own (not imposed) nodes: with its extent that is $ranges, " *
                  "counted on the level-$(ℓ - 1) lattice over the whole domain" *
                  (isempty(folds) ? "" : "; $folds") * ". " *
                  "AMR(initial = [shape, ...]) takes the levels as shapes in " *
                  "physical coordinates instead")
        end
        # The next level reads this one's own nodes: a one-patch level's
        # parent-fed boundary planes are imposed data and are eroded (the
        # tiled cover is checked face by face at construction).
        parent_regions = [_erode(_fine_region(rg, active_g, folded),
                                 ntuple(d -> (!bnd[d][1], !bnd[d][2]), 3), active_g)]
    end
    return nothing
end

# The interface divergence rows, the ghost-flux divergence and the device
# residency against the layout.
function _validate_interfaces(inp::BuildInputs, geom::GeometrySetup, npatch, nlev,
                              interface_flux, transport)
    (; prob, num, lv, eos, art, deriv, interface_divergence, tile, tiled) = inp
    (; active_g) = geom
    metric, stretch, backend = prob.metric, num.stretch, num.execution.backend
    interface_rhs = num.patch_interfaces.rhs
    (; refine, level_restriction, regrid_interval) = lv
    # --- Interface divergence rows ------------------------------------------
    # The source scheme only supplies the divergence's closure rows at patch
    # and level interface ends, so a run without an interface would ignore it.
    if interface_divergence !== nothing
        npatch > 1 || nlev > 1 ||
            error("interface_divergence selects the flux divergence rows at a " *
                  "patch or level interface; this run has neither (patch_grid, " *
                  "refine)")
        idiv_rows = interface_divergence_rows(deriv, interface_divergence)
        # A regrid builds refined patches mid-run, down to 10 fine nodes along
        # a dimension (4 parent nodes; a tile of t parent nodes gives 3t + 1),
        # and a patch closed at both ends by these rows needs 2 rows + 1.
        min_fine = tiled ? 3 * minimum(tile[d] for d in 1:3 if active_g[d]) + 1 : 10
        regrid_interval == 0 || 2 * length(idiv_rows) + 1 <= min_fine ||
            error("interface_divergence '$(interface_divergence.name)' closes a " *
                  "line with $(length(idiv_rows)) rows per end, more than a " *
                  "regridded patch of $min_fine fine nodes admits; raise tile")
    end
    # --- Ghost-flux divergence -----------------------------------------------
    # `:ghost` differences the inviscid flux through an interface end with
    # the gradient plans, whose interface rows exist only under `:extended`;
    # the ghost fluxes carry the area factors and the Jacobian of an
    # unstretched Cartesian or axisymmetric cylindrical grid, and the
    # curvature terms of the latter's velocity gradient, and no other
    # metric's. A configuration they do not support raises rather than
    # falling back, since `:ghost` is the default.
    if interface_flux === :ghost
        interface_rhs === :extended ||
            throw(ArgumentError(
                "interface_flux = :ghost (the default) reads the gradient plans' " *
                "interface rows, which exist under interface_rhs = :extended only; " *
                "pass interface_flux = :closure with interface_rhs = :$interface_rhs"))
        (metric isa CartesianMetric || (metric isa CylindricalMetric && !active_g[2])) &&
            all(isnothing, stretch) ||
            throw(ArgumentError(
                "interface_flux = :ghost (the default) requires an unstretched " *
                "CartesianMetric, or CylindricalMetric with θ collapsed, at a patch " *
                "or level interface; pass interface_flux = :closure on this grid"))
        # A coarse-fine face whose molecular ghost flux is read from the shell's
        # gradient ring recovers the temperature gradient from the conserved
        # ones through the internal energy, which `_temperature_gradient`
        # inverts for the built-in models only. With the artificial properties
        # on, no face reads the ring (`_gradient_ring_built`): the gradient
        # plans difference the whole flux, its ghost layers at a coarse-fine
        # face extrapolated from the interior, and any EOS runs.
        nlev == 1 || !_gradient_ring_built(interface_flux, transport, art) ||
            _ghost_gradient_eos(eos) ||
            throw(ArgumentError(
                "interface_flux = :ghost (the default) with molecular transport at " *
                "a refined level supports IdealMixture, Nasa9Mixture and " *
                "StiffenedGas when the artificial properties are off; got " *
                "$(typeof(eos)); use interface_flux = :closure for this EOS"))
    end
    # --- Device residency -------------------------------------------------
    # A DeviceBackend supports a decomposed patch, patched, refined or
    # tiled: halos, fold pairs, the interface records and the level
    # transfer's gathers and writes stage through the backend, and the
    # transfer chain runs on it. The `:filter` restriction (a whole-patch
    # host line solve) stays barred.
    if backend isa DeviceBackend
        refine === nothing || level_restriction === :inject ||
            error("level_restriction = :filter is host-only; use :inject " *
                  "on a DeviceBackend")
    end
    return nothing
end

# Phase 3: the patch slabs and their faces, the refined regions, the interface
# treatment, the sensor schemes and the equation set, with the checks of each.
function _plan_layout_and_schemes(inp::BuildInputs{T}, geom::GeometrySetup{T}) where {T}
    (; num, lv, n_global, eos, art, deriv, filt, interface_divergence, bcs, tiled,
       equations) = inp
    (; periodic) = geom
    (; refine, max_levels, level_restriction, subcycle, regrid_interval) = lv
    patch_grid, filter_weighting = num.execution.patch_grid, num.filter.weighting
    interface_rhs = num.patch_interfaces.rhs
    interface_conservative = num.patch_interfaces.conservative
    filter_weighting in (:none, :volume) ||
        error("filter_weighting must be :none or :volume, got :$filter_weighting")
    # --- Patch layout ----------------------------------------------------
    npatch = prod(patch_grid)
    regions = patch_slabs(n_global, periodic, patch_grid)
    npatch > 1 && _validate_patch_layout(inp, geom, regions)
    # --- Static refinement (levels_*.jl) ---------------------------------
    # `refines[ℓ]` is level ℓ's region in level ℓ−1's node space.
    refines = refine === nothing ? BlockRegion[] :
              refine isa BlockRegion ? [refine] : refine
    # Along a periodic dimension a region may start anywhere and run past the
    # seam; it is stored with its offset in [0, P), P the period of its
    # parent's node space (`_level_period`), which leaves any other region as
    # it was given.
    refines = [_canonical(rg, _level_period(n_global, periodic, ℓ - 1))
               for (ℓ, rg) in enumerate(refines)]
    # The hierarchy's depth, the root included. Levels beyond those `refine`
    # gives start with no tiles and are created by the regrid.
    nlev = something(max_levels, length(refines) + 1)
    nlev >= length(refines) + 1 ||
        error("max_levels = $nlev holds fewer levels than the $(length(refines)) " *
              "refined region(s) of refine and the root")
    if nlev > length(refines) + 1
        regrid_interval > 0 && tiled ||
            error("max_levels = $nlev asks for levels that refine does not give; " *
                  "they start with no tiles, which requires tile > 0 and " *
                  "regrid_interval > 0")
    end
    if nlev == 1
        subcycle &&
            error("subcycle requires a refined region (the refine keyword)")
        regrid_interval == 0 ||
            error("regrid_interval requires a refined region (the refine " *
                  "keyword supplies the initial one)")
    end
    # The explicit half carries the molecular transport without its
    # conductivity; the implicit half reads the conductivity from the
    # wrapped model (imex.jl).
    transport = num.implicit === nothing ? inp.transport :
                WithoutConduction(inp.transport)
    interface_flux = _limited_interface_flux(inp)
    # --- Interface flux ---------------------------------------------------
    # Without a patch or level interface `interface_flux` selects nothing, and
    # the solver records `:closure`, so a single-patch run is the same whichever
    # is passed. The configurations the ghost fluxes do not support are
    # checked below, once the refinement checks have run.
    interface_flux in (:closure, :ghost) ||
        throw(ArgumentError("interface_flux must be :closure or :ghost, got " *
                            ":$interface_flux"))
    npatch > 1 || nlev > 1 || (interface_flux = :closure)
    # The level interpolation order follows the interface flux actually taken.
    level_interpolation_order =
        something(lv.level_interpolation_order,
                  default_interpolation_order(deriv, interface_flux))
    schemes = SchemeSettings(deriv, filt, interface_divergence, interface_rhs,
                             interface_conservative, level_interpolation_order,
                             level_restriction, bcs)
    isfinite(num.polar_truncation) &&
        (num.polar_truncation == 0 || num.polar_truncation >= 1) ||
        throw(ArgumentError("polar_truncation must be 0 (off) or a margin of at " *
                            "least 1, got $(num.polar_truncation)"))
    num.polar_truncation > 0 && _validate_polar_truncation(inp, geom, npatch, nlev)
    _validate_regrid_settings(inp, nlev)
    nlev > 1 && _validate_refined_regions(inp, geom, npatch, refines,
                                          level_interpolation_order)
    _validate_interfaces(inp, geom, npatch, nlev, interface_flux, transport)
    ds_split = npatch > 1 ? findfirst(>(1), patch_grid) : 0
    faces_all = [ntuple(3) do d
        d != ds_split && return (0, 0)
        P = patch_grid[d]
        lo = pid > 1 ? pid - 1 : (periodic[d] ? P : 0)
        hi = pid < P ? pid + 1 : (periodic[d] ? 1 : 0)
        (lo, hi)
    end for pid in 1:npatch]
    # The sensor smoother stands in for Cook's Gaussian test filter. `:compact`
    # reuses `filt`, which was the smoother before the option existed and keeps
    # every plan identical; `:gaussian` is the explicit nine-point stencil the
    # public Pyranda implementation uses, and carries no line solve.
    smoo = art.smoother === :gaussian ? gaussian_filter(T) : filt
    # The sensor detector. `:delta4` is the explicit undivided fourth
    # difference applied inside `delta4_sum!`, which needs no plan at all;
    # `:d8` is the pentadiagonal compact eighth derivative and needs one per
    # dimension and one pair per fold, matching the smoother. `:species_d8`
    # builds the same plans wherever a species sensor exists, and none
    # otherwise (`_ring_detector`).
    ring = compact_d8(T)
    ring_det = _ring_detector(art, nspecies(eos))
    # Reflecting-wall closure rows for the two sensor operators. Both schemes
    # fold their overhanging weights onto the half-offset mirror, which is half
    # a cell out at a wall node; at such a face they take the node-centred rows
    # the `:delta4` detector's mirror already reads (`wall_closures`). The
    # smoother's input is even at a wall, every detector output passing through
    # an absolute value, so it needs one sign; the detector also runs on the
    # velocity components and takes both.
    wall_face = _sensor_wall_faces(bcs)
    equations isa EquationSet || error("equations must be an EquationSet")
    equations.n_species == nspecies(eos) ||
        error("equation set carries $(equations.n_species) species; " *
              "EOS has $(nspecies(eos))")
    return LayoutSetup{T}(npatch, regions, refines, nlev, transport, interface_flux,
                          level_interpolation_order, schemes, faces_all, smoo, ring,
                          ring_det, wall_face, equations.n_species, equations.n_cons)
end

# The reflecting-wall closure rows of the smoother and of the detector at a
# face (`_sensor_wall_rows`), the detector's by the sign `σw` of the field.
_smoother_wall_rows(lay::LayoutSetup, art, d, side) =
    _sensor_wall_rows(lay.smoo, lay.wall_face[d][side], 1, art.smoother === :gaussian)
_detector_wall_rows(lay::LayoutSetup, d, side, σw) =
    _sensor_wall_rows(lay.ring, lay.wall_face[d][side], σw, lay.ring_det)

# Phase 4 with a same-level `patch_grid`: its solver, with the limiters.
function _build_patch_grid(inp::BuildInputs{T}, geom::GeometrySetup{T},
                           lay::LayoutSetup{T}) where {T}
    (; prob, num, n_global, origin, eos, art, deriv, filt, interface_divergence, bcs,
       equations) = inp
    (; periodic, Lt, h, coord_shift) = geom
    (; regions, transport, interface_flux, schemes, faces_all, smoo, n_species,
       n_cons) = lay
    (; comm, patch_grid, backend) = num.execution
    solver = _build_patched_solver(T, n_global, periodic, regions, faces_all,
                                   patch_grid, bcs, eos, equations, transport,
                                   art, prob.metric, num.stretch, prob.sources, origin,
                                   Lt, coord_shift, h, deriv, filt, smoo, num.cfl,
                                   num.filter.interval, num.filter.cfl,
                                   num.filter.weighting, num.control, num.n_halo, comm,
                                   backend, num.patch_interfaces.rhs,
                                   n_cons, n_species; interface_divergence,
                                   interface_flux, schemes)
    return _attach_positivity_and_implicit!(solver, inp, lay)
end

# Phase 4: the root's decomposition, the replicated extent check, the fold
# specs, the operator plans, the RHS workspace pool and the root `Patch`.
function _build_root_plans_and_patch(inp::BuildInputs{T}, geom::GeometrySetup{T},
                                     lay::LayoutSetup{T}) where {T}
    (; num, n_global, origin, art, deriv, filt, bcs, equations) = inp
    (; axis, orig1, poles, symplane, periodic, fold_lo_dim, fold_hi_dim, h,
       coord_shift) = geom
    (; regions, nlev, smoo, ring, ring_det, wall_face, n_species, n_cons) = lay
    (; dims, comm, backend) = num.execution
    stretch, n_halo = num.stretch, num.n_halo
    swrow(d, side) = _smoother_wall_rows(lay, art, d, side)
    rwrow(d, side, σw) = _detector_wall_rows(lay, d, side, σw)
    decomp = Decomp{T}(n_global, periodic; dims=dims, n_halo=n_halo, comm=comm)
    truncation = mode_truncation(T, num.polar_truncation, decomp,
                                 T(origin[1]) + coord_shift[1], h[1], n_global[2],
                                 n_cons, equations.i_mom[1]:equations.i_mom[2])
    # The per-rank extent check in `plan_direction` would raise on some ranks
    # only when the blocks differ in size; this one is replicated.
    check_block_extents(n_global, decomp.dims,
                        ntuple(d -> !periodic[d] && !fold_lo_dim[d], 3),
                        ntuple(d -> !periodic[d] && !fold_hi_dim[d], 3),
                        d -> (
        (deriv, nothing, nothing), (filt, nothing, nothing),
        (art.smoother === :gaussian ? ((smoo, swrow(d, 1), swrow(d, 2)),) : ())...,
        (ring_det ? ((ring, rwrow(d, 1, 1), rwrow(d, 2, 1)),) : ())...))
    mkd(sch, d; kw...) =
        backend_plan(backend, plan_direction(decomp, sch, d, h[d]; kw...))
    f() = field(backend, decomp)

    # Fold specs. sigvel/sigflux derivations live in folds.jl and the README.
    function pairspec(pdim, revdim)
        # Degenerate mappings on collapsed dims are identities.
        shift_needed = pdim != 0 && decomp.active[pdim]
        rev_needed = revdim != 0 && decomp.active[revdim]
        (!shift_needed && !rev_needed) && return nothing   # self-paired
        shift_local = !shift_needed || decomp.dims[pdim] == 1
        rev_local = !rev_needed || decomp.dims[revdim] == 1
        if shift_needed
            shift_local || (iseven(decomp.dims[pdim]) &&
                            n_global[pdim] % decomp.dims[pdim] == 0) ||
                error("pairing dim $pdim must be on one rank or split into an " *
                      "even number of uniform blocks")
            shift_local && (iseven(decomp.n_local[pdim]) ||
                error("pairing dim $pdim local extent must be even"))
        end
        if rev_needed && !rev_local
            n_global[revdim] % decomp.dims[revdim] == 0 ||
                error("reversed dim $revdim must split into uniform blocks")
            iseven(decomp.dims[revdim]) ||
                error("reversed dim $revdim needs an even rank count")
        end
        crd = collect(Int, decomp.coords)
        shift_needed && !shift_local &&
            (crd[pdim] = mod(crd[pdim] + decomp.dims[pdim] ÷ 2, decomp.dims[pdim]))
        rev_needed && !rev_local &&
            (crd[revdim] = decomp.dims[revdim] - 1 - crd[revdim])
        partner = cart_rank(decomp, crd)
        loc = shift_local && rev_local
        keep_e = if shift_needed && !shift_local
            decomp.coords[pdim] < decomp.dims[pdim] ÷ 2
        elseif rev_needed && !rev_local
            decomp.coords[revdim] < decomp.dims[revdim] ÷ 2
        else
            true
        end
        PairSpec(shift_needed ? pdim : 0, rev_needed ? revdim : 0,
                 shift_local, rev_local, loc, partner, keep_e,
                 loc ? empty_field(backend, T) : field(backend, decomp))
    end
    function foldspec(d, lo, hi, pdim, revdim, sigvel, sigflux)
        dp = (mkd(deriv, d; lo_fold=(lo ? 1 : nothing), hi_fold=(hi ? 1 : nothing)),
              mkd(deriv, d; lo_fold=(lo ? -1 : nothing), hi_fold=(hi ? -1 : nothing)))
        fp = (mkd(filt, d; lo_fold=(lo ? 1 : nothing), hi_fold=(hi ? 1 : nothing)),
              mkd(filt, d; lo_fold=(lo ? -1 : nothing), hi_fold=(hi ? -1 : nothing)))
        # A fold's far end may be a physical wall, as the outer end of a radial
        # line is, and takes the same wall rows an unfolded end does. The
        # folded end itself is open and takes none.
        sw(side, folded) = folded ? nothing : swrow(d, side)
        rw(side, folded, σw) = folded ? nothing : rwrow(d, side, σw)
        # `:compact` aliases the filter plans to avoid duplicating them.
        # This matches `smooth!` before it had an operator of its
        # own, so the default path keeps both its answer and its footprint.
        sp = art.smoother === :compact ? fp :
             (mkd(smoo, d; lo_fold=(lo ? 1 : nothing), hi_fold=(hi ? 1 : nothing),
                  lo_closures=sw(1, lo), hi_closures=sw(2, hi)),
              mkd(smoo, d; lo_fold=(lo ? -1 : nothing), hi_fold=(hi ? -1 : nothing),
                  lo_closures=sw(1, lo), hi_closures=sw(2, hi)))
        ringfold(σg, σw) =
            mkd(ring, d; lo_fold=(lo ? σg : nothing), hi_fold=(hi ? σg : nothing),
                lo_closures=rw(1, lo, σw), hi_closures=rw(2, hi, σw))
        # One plan per wall sign, the pair aliased to a single plan where the
        # far end is no wall, so a fold without one carries one plan per ghost
        # parity rather than two.
        farwall = (!lo && wall_face[d][1]) || (!hi && wall_face[d][2])
        function rpair(σg)
            even = ringfold(σg, 1)
            farwall ? (even, ringfold(σg, -1)) : (even, even)
        end
        rp = ring_det ? (rpair(1), rpair(-1)) :
             ((nothing, nothing), (nothing, nothing))
        FoldSpec(d, lo, hi, pairspec(pdim, revdim), sigvel, sigflux, dp, fp, sp, rp)
    end
    folds = (nothing, nothing, nothing)
    if axis
        sv = (-1, -1, 1)
        folds = (foldspec(1, true, false, 2, 0, sv,
                          flux_parities(equations, sv, 1, -1)),
                 folds[2], folds[3])           # A₁ = r is odd
    elseif orig1
        sv = (-1, 1, -1)
        folds = (foldspec(1, true, false, 3, 2, sv,
                          flux_parities(equations, sv, 1, 1)),
                 folds[2], folds[3])           # A₁ = r² sinθ is even
    end
    if poles
        sv = (1, -1, -1)
        # Fold along θ: flux parities use σ(u_θ); A₂ = r sinθ is odd in θ.
        sf2 = flux_parities(equations, sv, 2, -1)
        folds = (folds[1], foldspec(2, true, true, 3, 0, sv, sf2), folds[3])
    end
    # A symmetry plane is self-paired (each line continues into itself, so no
    # pairing dimension), the normal velocity is the only odd component, and
    # the area factor is independent of the folded coordinate, hence even.
    for d in 1:3
        (symplane[d][1] || symplane[d][2]) || continue
        sv = ntuple(j -> j == d ? -1 : 1, 3)
        fs = foldspec(d, symplane[d][1], symplane[d][2], 0, 0, sv,
                      flux_parities(equations, sv, d, 1))
        folds = (d == 1 ? fs : folds[1], d == 2 ? fs : folds[2],
                 d == 3 ? fs : folds[3])
    end
    deriv_plans = ntuple(d -> decomp.active[d] && folds[d] === nothing ?
                         mkd(deriv, d) : nothing, 3)
    filter_plans = ntuple(d -> decomp.active[d] && folds[d] === nothing ?
                         mkd(filt, d) : nothing, 3)
    # The smoother and detector plans take the refined patches' wrapper form
    # with one plan set in both slots (`_same_smooth`, `_same_ring_pair`), so
    # that the root and a refined tile reaching the root's folds share one
    # `Patch` type and one compiled step.
    smooth_plans = map(_same_smooth, art.smoother === :compact ? filter_plans :
                   ntuple(d -> decomp.active[d] && folds[d] === nothing ?
                          mkd(smoo, d; lo_closures=swrow(d, 1),
                              hi_closures=swrow(d, 2)) : nothing, 3))
    # `nothing`, not a tuple of nothings: `detect_sum!` dispatches on this
    # field's type to decide which detector runs, so where no sensor takes
    # `:d8` (`_ring_detector`) the whole d8 path (`ring_sum!`, `ring_along!`,
    # and the `apply_along!` call taking a possibly-absent plan) is not
    # reachable from inference and costs such a configuration nothing.
    # A tuple would not serve: a fully folded run carries no plans here even
    # under `:d8`, since those live on the FoldSpec.
    #
    # Each dimension's entry is a pair indexed by the sign of the field across
    # a reflecting wall, aliased to one plan where neither face of the
    # dimension is a wall, so a dimension without one carries a single plan.
    function ringpair(d)
        (decomp.active[d] && folds[d] === nothing) || return nothing
        even = mkd(ring, d; lo_closures=rwrow(d, 1, 1), hi_closures=rwrow(d, 2, 1))
        (wall_face[d][1] || wall_face[d][2]) || return (even, even)
        (even, mkd(ring, d; lo_closures=rwrow(d, 1, -1),
                   hi_closures=rwrow(d, 2, -1)))
    end
    ring_plans = ring_det ? map(_same_ring_pair, ntuple(ringpair, 3)) : nothing
    paired_fold = any(fold -> fold !== nothing && fold.pair !== nothing, folds)
    orig = ntuple(d -> stretch[d] === nothing ? T(origin[d]) : zero(T), 3)
    bcs_t = ntuple(d -> (bcs[d][1], bcs[d][2]), 3)
    # One RHS scratch pool per rank, seeded with the root patch's set and
    # handed to every refined patch below (patches.jl).
    ws_pool = rhs_workspace_pool(backend, T)
    ws_root = rhs_workspace!(ws_pool, backend, decomp, n_species, n_cons,
                             ring_det,
                             _grad_Q_columns(art, n_species, n_cons), nlev > 1)
    empty3 = empty_field(backend, T)
    arrays = _patch_arrays(f, n_species)
    amr = PatchAMR(arrays, ws_root, _covered_mask(decomp), nlev > 1 ? f() : empty3,
                   _empty_level_scratch(empty3),
                   ntuple(_ -> similar(empty3, T, 0, 0, 0, 0), 3))
    patch = Patch(1, 0, regions[1], comm, decomp, h,
                  ntuple(d -> (0, 0), 3), bcs_t, folds,
                  PatchPlans(deriv_plans, deriv_plans, filter_plans, smooth_plans,
                             ring_plans),
                  # Only a paired fold's butterfly reads these; a self-paired
                  # fold (the axisymmetric axis, a symmetry plane) needs
                  # neither, so it carries no padded field of its own.
                  paired_fold ? f() : empty3, paired_fold ? f() : empty3,
                  arrays, ws_root, amr)
    return RootSetup{T}(decomp, truncation, folds, orig, ws_pool, patch)
end

# The implicit stage and the positivity limiter of an assembled solver, by
# its layout: same-level patches, the root alone, or a refined hierarchy.
function _attach_positivity_and_implicit!(solver, inp::BuildInputs{T},
                                          lay::LayoutSetup{T}) where {T}
    (; prob, num, n_global, deriv, filt, interface_divergence, bcs, tiled) = inp
    (; npatch, nlev, interface_flux) = lay
    metric, n_halo, implicit = prob.metric, num.n_halo, num.implicit
    positivity_limiter, interface_rhs = num.positivity_limiter, num.patch_interfaces.rhs
    if npatch > 1
        # One limiter per patch this rank holds, in the order of its patches.
        if positivity_limiter
            held = getfield(solver, :patches)
            solver.positivity = PatchLimiters(
                PositivityLimiter[PositivityLimiter(PatchSolver(solver, p)) for p in held],
                Patch[p for p in held])
        end
    elseif nlev == 1
        # The conduction stage reads the metric, so it is built last.
        implicit === nothing || (solver.implicit = ImexIntegrator(solver, implicit))
        positivity_limiter &&
            (solver.positivity =
                 PatchLimiters(PositivityLimiter[PositivityLimiter(sole_patch(solver))],
                               Patch[_patch_of(solver)]))
    else
        # The patches' limiters are built as `run!` starts, and again for the
        # patches a regrid replaces (`_follow_patches!`).
        positivity_limiter &&
            (solver.positivity =
                 PatchLimiters(PositivityLimiter[], Patch[],
                               _limiter_least_box(deriv, filt, interface_flux,
                                                  interface_rhs, interface_divergence,
                                                  n_halo, T),
                               tiled && _limiter_radial_line(bcs, metric, n_global)))
        # A static hierarchy is checked here; a regridded one where setup builds
        # it from the caller's regions (`_setup_amr`), since the bootstrap of a
        # tagged start passes through here with a seed that its first regrid
        # replaces.
        positivity_limiter && getfield(solver, :regrid) === nothing &&
            _check_limiter_tiles(solver)
    end
    return _check_layout_type(solver)
end

# Phase 5 without refinement: the solver of the root patch alone, with its
# implicit stage and limiter.
function _single_patch_solver(inp::BuildInputs{T}, geom::GeometrySetup{T},
                              lay::LayoutSetup{T}, root::RootSetup{T}) where {T}
    (; prob, num, n_global, eos, art, equations) = inp
    (; Lt, h, coord_shift) = geom
    (; regions, transport, interface_flux, schemes) = lay
    (; decomp, truncation, orig, patch) = root
    metric, sources, stretch = prob.metric, prob.sources, num.stretch
    patches = [patch]
    solver = Solver{T,typeof(equations),typeof(eos),typeof(transport),typeof(metric),
                    typeof(stretch),typeof(sources),typeof(patch)}(
                  equations, eos, transport, art, sources,
                  GridGeometry{T,typeof(metric),typeof(stretch)}(
                      metric, stretch, Lt, orig, coord_shift, h, n_global),
                  T(num.cfl), num.filter.interval, T(num.filter.cfl),
                  num.filter.weighting, num.control,
                  ClockState{T}(zero(T), zero(T), 0, zero(T), zero(T),
                                ntuple(_ -> zero(T), 3)),
                  patches, regions, decomp.comm,
                  [Level{T}(0, root_level_comm(num.execution.comm), [1],
                            LevelTransfer{T}[])], false, nothing,
                  WallAccounting(0.0, 0.0, 0.0, 0.0), FloorTally(),
                  RefluxState(0, equations.n_cons),
                  interface_flux, schemes, truncation, nothing, nothing, nothing,
                  false)
    init_geometry!(solver)
    return _attach_positivity_and_implicit!(solver, inp, lay)
end

# Phase 5: each refined level's tile owners, communicators, patches,
# transfers and exchange records, and the patch vector.
function _build_refined_hierarchy(inp::BuildInputs{T}, geom::GeometrySetup{T},
                                  lay::LayoutSetup{T}, root::RootSetup{T}) where {T}
    (; num, lv, n_global, art, deriv, filt, interface_divergence, bcs, tile, tiled) = inp
    (; periodic, active_g, h) = geom
    (; transport, interface_flux, level_interpolation_order, refines, nlev, smoo,
       n_species, n_cons) = lay
    (; decomp, folds, ws_pool, patch) = root
    (; comm, backend) = num.execution
    n_halo, interface_rhs = num.n_halo, num.patch_interfaces.rhs
    (; level_restriction, subcycle) = lv
    # --- Refined patches and their couplings (levels_*.jl) ----------------
    # Level ℓ covers `refines[ℓ]` of level ℓ − 1: one patch over the region
    # exactly with `tile = 0`, the lattice tiles meeting it otherwise.
    fines = Patch{T}[]
    root_lc = root_level_comm(comm)
    levels = [Level{T}(0, root_lc, [1], LevelTransfer{T}[])]
    parent_regions = [BlockRegion((0, 0, 0), n_global)]
    parent_local = [1]        # solver index of each parent tile; 0 if not held
    # The parent nodes a child may read: the root's are all its own; a
    # refined parent's parent-fed planes are imposed data and are eroded.
    parent_valid = parent_regions
    parent_h = h
    margin = max(n_halo, LEVEL_BUFFER)
    parent_lc = root_lc
    level_tiles = Vector{BlockRegion}[]     # every level's tiles, on every rank
    for (ℓ, rg) in enumerate(refines)
        extent = _level_extent(n_global, active_g, ℓ - 1)
        span = _level_span(n_global, active_g, ℓ - 1, bcs)
        period = _level_period(n_global, periodic, ℓ - 1)
        eligible = _level_boundary_eligible(bcs, active_g, periodic)
        if !tiled
            tregions = [rg]
        else
            # Clip the lattice to the parent patches' bounding box less the
            # margin, or to the box itself at a domain face `rg` reaches; a
            # tile that then still leaves the union is refused. Along a
            # periodic dimension where `rg` reaches past that clip, into the
            # margin band of the seam or across it, the lattice wraps instead:
            # its last cell ends on the seam, and the cells on either side of
            # the seam are neighbors.
            rb = _boundary_faces(rg, span, eligible)
            plo = ntuple(d -> minimum(r.offset[d] for r in parent_regions), 3)
            phi = ntuple(d -> maximum(r.offset[d] + r.extent[d] for r in parent_regions), 3)
            wrap = ntuple(d -> period[d] > 0 &&
                               (rg.offset[d] - margin < plo[d] ||
                                rg.offset[d] + rg.extent[d] + margin > phi[d]) ?
                               period[d] : 0, 3)
            lo = ntuple(d -> wrap[d] > 0 ? 1 : plo[d] + 1 + (rb[d][1] ? 0 : margin), 3)
            hi = ntuple(d -> wrap[d] > 0 ? wrap[d] + 1 :
                             phi[d] - (rb[d][2] ? 0 : margin), 3)
            tregions = _level_tiles(rg, active_g, tile, lo, hi,
                                    ntuple(d -> wrap[d] > 0 ? wrap[d] + 1 : extent[d], 3),
                                    wrap)
            isempty(tregions) &&
                error("level $ℓ region admits no tile of edge $tile inside " *
                      "the nesting margin")
        end
        push!(level_tiles, tregions)
        faces = _tile_faces(tregions, period)
        boundaries = [_boundary_faces(tr, span, eligible) for tr in tregions]
        folded_all = [_level_fold_faces(b, bcs) for b in boundaries]
        for (tr, bnd) in zip(tregions, boundaries)
            _covered_by(_buffered(tr, active_g, margin, bnd), parent_valid, period) ||
                error("level $ℓ tile $tr must be nested at least $margin " *
                      "level-$(ℓ - 1) nodes inside the level-$(ℓ - 1) patches' " *
                      "own (not imposed) nodes")
        end
        # The level's geometry is derived, not read off built patches, so a
        # rank outside the level's subset carries the same node spaces into
        # the next level's nesting checks as its owners do.
        fine_regions = [_fine_region(tr, active_g, fo)
                        for (tr, fo) in zip(tregions, folded_all)]
        imposed_all = [ntuple(d -> (f[d][1] == 0 && !b[d][1], f[d][2] == 0 && !b[d][2]), 3)
                       for (f, b) in zip(faces, boundaries)]
        next_h = ntuple(d -> active_g[d] ? parent_h[d] / 3 : parent_h[d], 3)
        local_of = zeros(Int, length(tregions))   # solver index of each tile
        if parent_lc.owned
            # This level is owned by the first np ranks of the parent's
            # subset, np the union of the tile owner ranges `_tile_owners`
            # lays out, and this rank holds the tiles of its own range.
            # `split_level_comm` and `split_tile_comm` are collective over
            # the parent's and the level's communicators, and the ranges
            # depend only on the tile geometry, which every rank holds, so
            # all ranks pass the same inputs with no communication beyond
            # the splits themselves.
            owners, np_level = _tile_owners(tregions, active_g, parent_lc.size;
                                            whole=tiled)
            lc = split_level_comm(parent_lc, np_level)
            group = lc.owned ? split_tile_comm(lc, owners) : absent_tile_group()
            held = [ti for ti in eachindex(tregions) if owners[ti] == group.ranks]
            id0 = 1 + length(fines)
            built, stacks = _build_level_patches(T, tregions, held, faces, active_g,
                                                 parent_h, n_halo, group.comm, deriv,
                                                 filt, smoo, art.smoother,
                                                 interface_rhs, backend, ws_pool,
                                                 n_species, n_cons,
                                                 _grad_Q_columns(art, n_species, n_cons),
                                                 id0, ℓ, tile; interface_divergence,
                                                 gradient_ring=
                                                     _gradient_ring_built(interface_flux,
                                                                          transport, art),
                                                 ghost_fluxes=
                                                     _ghost_fluxes_built(interface_flux,
                                                                         transport, art),
                                                 ring=_ring_detector(art, n_species),
                                                 boundaries, bcs, root_folds=folds,
                                                 n_sensed=_sensed_field_count(art, tile,
                                                                              n_species))
            append!(fines, built)
            indices = [id0 + k for k in eachindex(held)]
            for (k, ti) in enumerate(held)
                local_of[ti] = id0 + k
            end
            decomp_at(li) = li == 0 ? nothing : li == 1 ? decomp :
                            fines[li - 1].decomp
            transfers = LevelTransfer{T}[]
            for (ti, tr) in enumerate(tregions)
                pids = _parents_of(tr, active_g, collect(eachindex(parent_regions)),
                                   parent_regions, period)
                push!(transfers, build_level_transfer(
                    T, tr, active_g, n_halo, parent_regions[pids],
                    parent_local[pids], local_of[ti], level_restriction, n_cons,
                    subcycle, decomp_at(local_of[ti]), parent_lc.comm,
                    length(owners[ti]), faces[ti];
                    interpolation_order=level_interpolation_order,
                    gradient_deriv=_gradient_ring_built(interface_flux, transport, art) ?
                                   deriv : nothing,
                    parent_h=parent_h, boundary=boundaries[ti],
                    folded=folded_all[ti], period))
            end
            coupling = build_level_coupling(T, parent_lc.comm, transfers,
                                            parent_regions,
                                            Union{Nothing,Decomp{T}}[decomp_at(li)
                                                                     for li in parent_local],
                                            Union{Nothing,Decomp{T}}[decomp_at(li)
                                                                     for li in local_of])
            if lc.owned
                # A record's partner is a rank number in the communicator the
                # exchange runs over, here the level's own; that numbering
                # may differ from a tile's Cartesian communicator's.
                records = _level_records(T, lc.comm, fine_regions, held, indices,
                                         Decomp{T}[fines[li - 1].decomp for li in indices],
                                         n_cons,
                                         _level_period(n_global, periodic, ℓ))
                push!(levels, Level{T}(ℓ, lc, owners, group, held, indices,
                                       transfers, records; stacks, coupling))
            else
                # The level's transfers and coupling are still held: the
                # parent's side of the box and restriction exchanges runs on
                # every rank of the parent's communicator.
                push!(levels, Level{T}(ℓ, lc, owners, group, held, indices,
                                       transfers; stacks, coupling))
            end
            parent_lc = lc
        else
            # Outside the parent's subset, and so outside this level and every
            # level below it: no patch, no transfer, no communicator.
            push!(levels, Level{T}(ℓ, absent_level_comm(), Int[],
                                   LevelTransfer{T}[]))
        end
        parent_local = local_of
        parent_regions = fine_regions
        parent_valid = [_erode(r, imp, active_g)
                        for (r, imp) in zip(fine_regions, imposed_all)]
        parent_h = next_h
    end
    # The levels `refine` does not give, up to `max_levels`, start with no
    # tiles: no owners, no transfers and an absent communicator on every rank,
    # the form a regridded level takes when its last tile is dropped.
    for ℓ in (length(refines) + 1):(nlev - 1)
        push!(levels, Level{T}(ℓ, absent_level_comm(), UnitRange{Int}[],
                               absent_tile_group(), Int[], Int[], LevelTransfer{T}[]))
        push!(level_tiles, BlockRegion[])
    end
    # A `Vector{Patch}`: the element type is fixed for the life of the solver
    # and a regrid may hand this rank tiles later, whose types differ from the
    # root's (the boundary-condition tuple, and on a device backend the view
    # storage). A typed vector, not a splat: `[patch, fines...]` compiles a
    # `promote_typeof` specialization per distinct patch count, 0.5 s on the
    # CPU backend and 1.7 s on the device backend each.
    patches = Patch[patch]
    append!(patches, fines)
    return levels, level_tiles, patches
end

# The `RegridSpec` of a regridding run, `nothing` otherwise.
function _build_regrid_spec(inp::BuildInputs{T}, lay::LayoutSetup{T},
                            root::RootSetup{T}, level_tiles) where {T}
    (; num, lv, tile) = inp
    (; regrid_interval, tag_threshold, tag_buffer, tag_sensor_threshold,
     tag_gradient_threshold, tag_vorticity_threshold, tag_predicate, untag_ratio,
     tile_lifetime, rebalance, rebalance_persist, level_boundaries,
     subdivide_lattice) = lv
    (; smoo) = lay
    (; decomp) = root
    n_halo, backend = num.n_halo, num.execution.backend
    margin = max(n_halo, LEVEL_BUFFER)
    # The tag sweep's scratch spans the root's padded block, whose extent
    # is fixed for the life of the solver (a regrid moves the refined level
    # only).
    regrid_interval == 0 && return nothing
    return RegridSpec{T}(regrid_interval, T(tag_threshold), tag_buffer,
                         margin, n_halo, smoo, backend, tile, 0,
                         Float64(rebalance), rebalance_persist, 0, 1.0,
                         0.0, 0.0, 0.0,
                         T(tag_sensor_threshold), T(tag_gradient_threshold),
                         T(tag_vorticity_threshold), tag_predicate,
                         zeros(Int8, ntuple(d -> decomp.n_local[d] +
                                                 2 * decomp.n_halo_d[d], 3)),
                         T(untag_ratio), tile_lifetime, 0,
                         [Dict(r => 0 for r in regions) for regions in level_tiles],
                         level_boundaries, NTuple{3,Int}[], LatticeCosts(),
                         subdivide_lattice)
end

# Phase 6 with refinement: the solver, the geometry of every patch, the
# limiters and each parent patch's covered mask.
function _refined_solver(inp::BuildInputs{T}, geom::GeometrySetup{T},
                         lay::LayoutSetup{T}, root::RootSetup{T}, levels, patches,
                         regrid) where {T}
    (; prob, num, lv, n_global, eos, art, equations) = inp
    (; periodic, Lt, h, coord_shift) = geom
    (; regions, transport, interface_flux, schemes) = lay
    (; decomp, orig) = root
    metric, sources, stretch = prob.metric, prob.sources, num.stretch
    solver = Solver{T,typeof(equations),typeof(eos),typeof(transport),typeof(metric),
                    typeof(stretch),typeof(sources),eltype(patches)}(
                  equations, eos, transport, art, sources,
                  GridGeometry{T,typeof(metric),typeof(stretch)}(
                      metric, stretch, Lt, orig, coord_shift, h, n_global),
                  T(num.cfl), num.filter.interval, T(num.filter.cfl),
                  num.filter.weighting, num.control,
                  ClockState{T}(zero(T), zero(T), 0, zero(T), zero(T),
                                ntuple(_ -> zero(T), 3)),
                  patches, regions, decomp.comm,
                  levels, lv.subcycle, regrid,
                  WallAccounting(0.0, 0.0, 0.0, 0.0), FloorTally(),
                  RefluxState(length(levels) - 1, equations.n_cons),
                  interface_flux, schemes, ModeTruncation{T}(), nothing, nothing,
                  nothing, false)
    for p in getfield(solver, :patches)
        init_geometry!(PatchSolver(solver, p))
    end
    _attach_positivity_and_implicit!(solver, inp, lay)
    # Each held patch's covered mask from the regions of the level below,
    # which every rank of the patch's level holds (`_fill_covered!`).
    for ℓ in 1:length(levels)-1
        child_regions = [lt.region for lt in levels[ℓ + 1].transfers]
        for li in levels[ℓ].patches
            _fill_covered!(patches[li], child_regions,
                           _level_period(n_global, periodic, ℓ - 1))
        end
    end
    return _check_layout_type(solver)
end


# Refined patch construction over the region `refine` (in the parent level's
# node space; `h` is the parent level's spacing), shared between the `Solver`
# constructor and `regrid!`. It takes the schemes, not plans off an existing
# patch, because a regrid changes the extents and every plan must be
# rebuilt. `ws_pool` carries the rank's RHS scratch sets: a tile of an extent
# already held reuses one, and only an unlike extent allocates.
function _build_fine_patch(::Type{T}, refine::BlockRegion,
                           active_g::NTuple{3,Bool}, h::NTuple{3,T},
                           n_halo::Int, comm::MPI.Comm, deriv, filt, smoo,
                           smoother::Symbol,
                           interface_rhs::Symbol, backend::AbstractBackend,
                           ws_pool::AbstractVector,
                           n_species::Int, n_cons::Int, grad_Q_columns::Int, id::Int,
                           level::Int,
                           faces::NTuple{3,NTuple{2,Int}}=ntuple(d -> (0, 0), 3);
                           interface_divergence=nothing,
                           gradient_ring::Bool=false,
                           ghost_fluxes::Bool=true,
                           ring::Bool=false,
                           boundary::NTuple{3,NTuple{2,Bool}}=_NO_BOUNDARY,
                           bcs=nothing, root_folds=nothing,
                           n_sensed::Int=0, slot::Int=1) where {T}
    folded = bcs === nothing ? _NO_BOUNDARY : _level_fold_faces(boundary, bcs)
    region_f, decomp_f, hf = _fine_decomp(T, refine, active_g, h, n_halo, comm, folded)
    fbcs = _fine_bcs(active_g, faces, boundary, bcs)
    plans = _fine_plans(decomp_f, hf, deriv, filt, smoo, interface_rhs, backend;
                        interface_divergence, ring, boundary,
                        wall_faces=_sensor_wall_faces(fbcs),
                        gaussian=smoother === :gaussian, folded, root_folds,
                        shared=_shared_faces(faces))
    g() = field(backend, decomp_f)
    empty3 = empty_field(backend, T)
    # `ring` adds the `:d8` ringing buffer; `grad_Q_columns` selects the conserved
    # gradients of the shared-D_b species channels, which a refined patch
    # differences as the root does. A refined patch may be a parent itself,
    # so it takes the derivative mask's scratch as a refined root does.
    # `slot`, the tile's place among its level's tiles on this rank, spreads
    # a level evaluated concurrently over several sets (`rhs_workspace!`).
    ws = rhs_workspace!(ws_pool, backend, decomp_f, n_species, n_cons,
                        ring, grad_Q_columns, true, slot)
    # A tile of a level whose artificial coefficients are computed level-wide
    # keeps the velocity gradients of that pass for its right-hand side. A
    # stacked tile has them in its own block of the stack's set already.
    n_sensed > 0 && (ws = _own_gradients(ws, g))
    scratch = _level_scratch(empty3, refine, active_g, n_halo, n_cons,
                             MPI.Comm_size(comm), MPI.Comm_rank(comm);
                             gradient_deriv=gradient_ring ? deriv : nothing,
                             backend, fine_decomp=decomp_f, hf, boundary, folded)
    # Every face of a refined patch but one on the domain boundary is an
    # interface end, a coarse-fine or a same-level one, so each dimension
    # with such an end takes a ghost-flux array where the right-hand side
    # reads one (`_ghost_fluxes_built`).
    gdims = _interface_dims(active_g, boundary)
    gflux = _ghost_flux_arrays(() -> parent(allocate_state(backend, decomp_f, n_cons)),
                               similar(empty3, T, 0, 0, 0, 0),
                               ntuple(d -> ghost_fluxes && gdims[d], 3))
    arrays = _patch_arrays(g, n_species)
    return _assemble_patch(id, level, region_f, comm, decomp_f, hf, faces,
                           fbcs, plans, empty3, arrays, ws,
                           _covered_mask(decomp_f), g(), scratch, gflux,
                           append!(empty(arrays.Y), (g() for _ in 1:n_sensed)))
end

# The dimensions of a refined patch with an interface end: active, and not
# closed by the domain boundary at both faces.
_interface_dims(active_g::NTuple{3,Bool}, boundary::NTuple{3,NTuple{2,Bool}}) =
    ntuple(d -> active_g[d] && !(boundary[d][1] && boundary[d][2]), 3)

# A patch's `ghost_flux` arrays: `g4()` in each dimension of `dims`, the
# zero-extent `empty4` in the others.
_ghost_flux_arrays(g4::F, empty4, dims::NTuple{3,Bool}) where {F} =
    ntuple(d -> dims[d] ? g4() : empty4, 3)

# The refined region's node space, decomposition and spacing: parent-level
# node g is refined-level node 3(g − 1) + 1, and a folded face adds the node
# beyond (`_fine_region`).
function _fine_decomp(::Type{T}, refine::BlockRegion, active_g::NTuple{3,Bool},
                      h::NTuple{3,T}, n_halo::Int, comm::MPI.Comm,
                      folded::NTuple{3,NTuple{2,Bool}}=_NO_BOUNDARY) where {T}
    hf = ntuple(d -> active_g[d] ? h[d] / 3 : h[d], 3)
    region_f = _fine_region(refine, active_g, folded)
    pper_f = ntuple(d -> !active_g[d], 3)
    np_f = (MPI.Initialized() || MPI.Init(threadlevel=:funneled);
            MPI.Comm_size(comm))
    decomp_f = Decomp{T}(region_f.extent, pper_f;
                         dims=_amr_dims(region_f.extent,
                                        ntuple(d -> region_f.extent[d] > 1, 3),
                                        np_f),
                         n_halo=n_halo, comm=comm)
    return region_f, decomp_f, hf
end

# A refined patch's plans on `backend`: gradient, divergence, filter,
# smoother and, where `ring` (`_ring_detector`), the detector. `ntiles` and `stride`
# plan the batched device solve of a stacked level's spanning patch
# (lines_device.jl); the default is one patch's plans.
function _fine_plans(decomp_f::Decomp{T}, hf, deriv, filt, smoo,
                     interface_rhs::Symbol, backend::AbstractBackend;
                     ntiles::Int=1, stride::Int=0, interface_divergence=nothing,
                     ring::Bool=false,
                     boundary::NTuple{3,NTuple{2,Bool}}=_NO_BOUNDARY,
                     wall_faces::NTuple{3,NTuple{2,Bool}}=_NO_BOUNDARY,
                     gaussian::Bool=true,
                     folded::NTuple{3,NTuple{2,Bool}}=_NO_BOUNDARY,
                     root_folds=nothing,
                     shared::NTuple{3,NTuple{2,Bool}}=_NO_BOUNDARY,
                     shared_tiles=nothing) where {T}
    mkf(sch, d; kw...) =
        backend_plan(backend, plan_direction(decomp_f, sch, d, hf[d]; kw...,
                                             lines_factor=ntiles); ntiles, stride)
    ext_f = interface_rhs === :extended
    icd = ext_f ? interface_closures(deriv) : nothing
    icf = ext_f ? interface_closures(filt) : nothing
    # The filter closes a face the patch shares with a tile of its own level
    # with `_filter_interface_rows` and a coarse-fine face with the identity
    # row, whose end node the parent's shell overwrites (`shared`, from the
    # tile's face table). The batched plans of a stack take every member's
    # faces (`shared_tiles`), and a dimension along which they differ closes
    # each tile's lines with its own rows (`device_plan` of the variants).
    icfs = ext_f ? _filter_interface_rows(filt) : nothing
    fside(d, side, s) = boundary[d][side] ? nothing : s ? icfs : icf
    function mkfilt(d; kw...)
        kinds = shared_tiles === nothing ? nothing :
                [(!boundary[d][1] && s[d][1], !boundary[d][2] && s[d][2])
                 for s in shared_tiles]
        if kinds === nothing || allequal(kinds)
            k = kinds === nothing ? shared[d] : first(kinds)
            return mkf(filt, d; kw..., lo_closures=fside(d, 1, k[1]),
                       hi_closures=fside(d, 2, k[2]))
        end
        variants = unique(kinds)
        hosts = [plan_direction(decomp_f, filt, d, hf[d]; kw...,
                                lo_closures=fside(d, 1, k[1]),
                                hi_closures=fside(d, 2, k[2]),
                                lines_factor=j == 1 ? ntiles : 1)
                 for (j, k) in enumerate(variants)]
        return backend_plan(backend, hosts, [findfirst(==(k), variants) for k in kinds];
                            ntiles, stride)
    end
    ivd = ext_f || interface_divergence !== nothing ?
          interface_divergence_rows(deriv, interface_divergence) : nothing
    # Every face of a refined patch but one on the domain boundary closes
    # with the interface rows and reads ghosts; the boundary condition
    # (`_fine_bcs`) only records where they come from. A face on the domain
    # boundary keeps the scheme's own rows (`nothing` here), as the root's
    # face there does. The divergence takes the one-sided interface rows
    # instead (`interface_divergence_rows`), since a flux array has no
    # ghosts. A source scheme selects those rows under either
    # `interface_rhs`; without one, `:onesided` keeps the gradient plans' own
    # rows for the divergence. A dimension closed by the boundary at both
    # faces has no interface end, and its divergence plans are its gradient
    # plans, as the root's are.
    at(d, side, rows) = boundary[d][side] ? nothing : rows
    iface = _interface_dims(ntuple(d -> decomp_f.active[d], 3), boundary)
    dplans_f = ntuple(d -> decomp_f.active[d] ?
        mkf(deriv, d; lo_closures=at(d, 1, icd), hi_closures=at(d, 2, icd)) :
        nothing, 3)
    vplans_f = ntuple(d -> !decomp_f.active[d] ? nothing :
        (ivd !== nothing && iface[d] ?
         mkf(deriv, d; lo_closures=at(d, 1, ivd), hi_closures=at(d, 2, ivd)) :
         dplans_f[d]), 3)
    fplans_f = ntuple(d -> decomp_f.active[d] ? mkfilt(d) : nothing, 3)
    # The sensor smoother's input is built per patch and its coarse-fine
    # ghosts are never filled, so its plans keep the standard closures even
    # under `smoother = :compact`, as the same-level patch path does below.
    # Aliasing `fplans_f` here would read four ghost layers of allocation
    # zeros at every coarse-fine face through the C8 interior rows the
    # interface closures leave in place.
    #
    # A face on the domain boundary that reflects (`wall_faces`) takes the
    # node-centred wall rows of the `:gaussian` smoother, as the root's does
    # (`_sensor_wall_rows`); every other face keeps the scheme's rows.
    sw(d, side) = _sensor_wall_rows(smoo, wall_faces[d][side], 1, gaussian)
    # A tiled level's artificial-property pass fills the ghost layers of the
    # smoother's input at every interface face (`_level_artificial!`): the
    # neighbor's sensor at a shared face, the half-offset mirror at a
    # coarse-fine one. Its plans read them through the smoother's interface
    # rows, none for the `:gaussian` stencil and the identity row of the
    # compact filter, and keep the rows above at a face on the domain
    # boundary. Every other caller takes the plans above (`InterfaceSmoothPlans`).
    isr = interface_closures(smoo)
    swg(d, side) = boundary[d][side] ? sw(d, side) : isr
    function splan(d)
        decomp_f.active[d] || return nothing
        closed = mkf(smoo, d; lo_closures=sw(d, 1), hi_closures=sw(d, 2))
        iface[d] || return InterfaceSmoothPlans(closed, closed)
        return InterfaceSmoothPlans(mkf(smoo, d; lo_closures=swg(d, 1),
                                        hi_closures=swg(d, 2)), closed)
    end
    splans_f = ntuple(splan, 3)
    # The d8 detector reads the interface ghosts of a field recovered over the
    # padded extent through rows of its own (`_ring_interface_rows`), and
    # closes on the scheme's own rows for a field without them. `nothing`
    # where no sensor takes `:d8`, as on the root, so `detect_sum!`
    # dispatches alike. A reflecting face on the domain boundary takes the
    # wall rows of the field's sign there in both plans, one pair per sign
    # where the dimension has such a face.
    rplans_f = nothing
    if ring
        d8 = compact_d8(T)
        rrows = _ring_interface_rows(T)
        wr(d, side, σw, rows) = boundary[d][side] ?
            _sensor_wall_rows(d8, wall_faces[d][side], σw, true) : rows
        function rplans(d)
            decomp_f.active[d] || return nothing
            plan(σw, rows) = mkf(d8, d; lo_closures=wr(d, 1, σw, rows),
                                 hi_closures=wr(d, 2, σw, rows))
            ghost = plan(1, rrows)
            closed = plan(1, nothing)
            any(wall_faces[d]) || return InterfaceRingPlans((ghost, ghost),
                                                            (closed, closed))
            return InterfaceRingPlans((ghost, plan(-1, rrows)),
                                      (closed, plan(-1, nothing)))
        end
        rplans_f = ntuple(rplans, 3)
    end
    # A dimension the root folds and this patch does not reach takes an
    # inactive fold (`_idle_fold`), so that the patch has the type of a tile
    # reaching the plane and of the root.
    idle(d) = decomp_f.active[d] && !any(folded[d]) && root_folds !== nothing &&
              root_folds[d] !== nothing && root_folds[d].pair === nothing
    any(any, folded) || any(idle, 1:3) ||
        return (deriv=dplans_f, div=vplans_f, filter=fplans_f,
                smooth=splans_f, ring=rplans_f, folds=(nothing, nothing, nothing))
    # A dimension with a folded face routes every operator through its fold,
    # as the root's does, and holds no plan of its own. The fold's plans fold
    # the folded end onto the diagonal per ghost parity and close the other
    # end as above, with its interface, wall or scheme rows, so the divergence
    # keeps a pair of its own where that end is an interface (`nothing`
    # elsewhere, as on the root). The signs are the root fold's on the same
    # dimension.
    root_folds === nothing &&
        error("a refined patch on a fold needs the root's folds")
    fp(σ, d) = (lo_fold=folded[d][1] ? σ : nothing, hi_fold=folded[d][2] ? σ : nothing)
    pairof(sch, d, lo, hi) = (mkf(sch, d; fp(1, d)..., lo_closures=lo, hi_closures=hi),
                              mkf(sch, d; fp(-1, d)..., lo_closures=lo, hi_closures=hi))
    function foldspec(d)
        idle(d) && return _idle_fold(root_folds[d], dplans_f[d], vplans_f[d],
                                     fplans_f[d], splans_f[d],
                                     rplans_f === nothing ? nothing : rplans_f[d])
        (decomp_f.active[d] && any(folded[d])) || return nothing
        rf = root_folds[d]
        dp = pairof(deriv, d, at(d, 1, icd), at(d, 2, icd))
        vp = ivd !== nothing && iface[d] ? pairof(deriv, d, at(d, 1, ivd), at(d, 2, ivd)) :
             nothing
        fq = (mkfilt(d; fp(1, d)...), mkfilt(d; fp(-1, d)...))
        sw_f(side) = folded[d][side] ? nothing : sw(d, side)
        swg_f(side) = folded[d][side] ? nothing : swg(d, side)
        sp = FoldRingPlans(pairof(smoo, d, swg_f(1), swg_f(2)),
                           pairof(smoo, d, sw_f(1), sw_f(2)))
        rp = ((nothing, nothing), (nothing, nothing))
        if ring
            d8 = compact_d8(T)
            rrows = _ring_interface_rows(T)
            wrf(side, σw, rows) = folded[d][side] ? nothing :
                boundary[d][side] ? _sensor_wall_rows(d8, wall_faces[d][side], σw, true) :
                rows
            rfold(σg, σw, rows) = mkf(d8, d; fp(σg, d)..., lo_closures=wrf(1, σw, rows),
                                      hi_closures=wrf(2, σw, rows))
            function rpair(σg, rows)
                even = rfold(σg, 1, rows)
                any(wall_faces[d]) ? (even, rfold(σg, -1, rows)) : (even, even)
            end
            rp = FoldRingPlans((rpair(1, rrows), rpair(-1, rrows)),
                               (rpair(1, nothing), rpair(-1, nothing)))
        end
        return FoldSpec(d, folded[d][1], folded[d][2], nothing, rf.sigvel, rf.sigflux,
                        dp, fq, sp, rp, something(vp, dp), vp !== nothing)
    end
    folds = ntuple(foldspec, 3)
    keep(plans) = ntuple(d -> folds[d] === nothing ? plans[d] : nothing, 3)
    return (deriv=keep(dplans_f), div=keep(vplans_f), filter=keep(fplans_f),
            smooth=keep(splans_f), ring=rplans_f === nothing ? nothing : keep(rplans_f),
            folds=folds)
end

# The inactive fold of a refined patch along a dimension the root folds (`rf`,
# self-paired) and the patch does not reach: neither end folds, so
# `fold_fill!` writes nothing, and both parity slots of every role hold the
# patch's own plan along the dimension (`dp`, `vp`, `fp`, the smoother's
# `InterfaceSmoothPlans` `sp`, the detector's `InterfaceRingPlans` `rp` or
# `nothing`), so each operator along it is the one the unfolded patch applies.
# A self-paired fold uses one parity at a time, so the slots may share a plan.
# The fold gives the patch the type of a tile that reaches the plane and of
# the root (the `Patch` docstring gives the reason).
function _idle_fold(rf::FoldSpec, dp, vp, fp, sp, rp)
    twice(p) = (p, p)
    ring = rp === nothing ? ((nothing, nothing), (nothing, nothing)) :
           FoldRingPlans(twice(rp.ghost), twice(rp.closed))
    return FoldSpec(rf.dim, false, false, nothing, rf.sigvel, rf.sigflux, twice(dp),
                    twice(fp), FoldRingPlans(twice(sp.ghost), twice(sp.closed)), ring,
                    twice(vp), vp !== dp)
end

# The refined `Patch` from its parts, with no pair buffers (`empty` stands in
# for both): a refined patch's folds, those of a symmetry plane or the r-z
# axis, are self-paired.
Base.@nospecializeinfer _assemble_patch(id::Int, level::Int, region, comm, decomp, hf,
                faces, @nospecialize(bcs), plans, empty, a, ws, covered, overwritten,
                scratch, gflux, sensed) =
    Patch(id, level, region, comm, decomp, hf, faces, bcs, plans.folds,
          PatchPlans(plans.deriv, plans.div, plans.filter, plans.smooth, plans.ring),
          empty, empty, a, ws,
          PatchAMR(a, ws, covered, overwritten, scratch, gflux, sensed))

# --- Stacked tiles of a device level ------------------------------------------
#
# On a device backend a tiled level's tiles of equal padded extent share one
# allocation per field, the tiles' blocks laid along the third padded
# dimension at a fixed stride (`StackedArray`, pointwise.jl), so that the
# right-hand side, the stage update and the filter launch once per level and
# the compact solves batch every tile's lines behind one interface fence
# (reference/AMR_GPU.md, launch policy). A spanning `Patch` holds the stacked
# arrays, the first tile's decomposition and communicator (every tile of the
# stack has the same extent, process grid and rank range, which the
# construction checks) and the batched device plans; each tile's `Patch`
# holds views of the same arrays and its own unbatched plans, so a tile
# evaluated alone (a diagnostic's gradients) reads and writes the slots the
# batched evaluation does. The stacked storage is rebuilt with the tiles at
# every regrid.

"Whether a tiled level's tiles take stacked storage on `backend`."
_stacked_level(backend::AbstractBackend, tile::NTuple{3,Int}) =
    backend isa DeviceBackend && _tiled(tile)

# Build this rank's tiles `held` (indices into `tregions`) of one level, ids
# `id0 + 1, id0 + 2, ...` in `held` order: through `_build_fine_patch` on the
# host backend, and as stacked storage on a device backend, one stack per
# padded extent. Returns the patches in `held` order and the stacks, whose
# members are the patches' solver indices.
function _build_level_patches(::Type{T}, tregions::Vector{BlockRegion},
                              held::Vector{Int}, faces, active_g::NTuple{3,Bool},
                              h::NTuple{3,T}, n_halo::Int, comm::MPI.Comm,
                              deriv, filt, smoo, smoother::Symbol,
                              interface_rhs::Symbol, backend::AbstractBackend,
                              ws_pool::AbstractVector, n_species::Int, n_cons::Int,
                              grad_Q_columns::Int, id0::Int, level::Int,
                              tile::NTuple{3,Int};
                              interface_divergence=nothing,
                              gradient_ring::Bool=false,
                              ghost_fluxes::Bool=true,
                              ring::Bool=false,
                              boundaries=fill(_NO_BOUNDARY, length(tregions)),
                              bcs=nothing, root_folds=nothing,
                              n_sensed::Int=0) where {T}
    patches = Patch[]
    stacks = TileStack[]
    if !_stacked_level(backend, tile)
        for (k, ti) in enumerate(held)
            push!(patches, _build_fine_patch(T, tregions[ti], active_g, h, n_halo,
                                             comm, deriv, filt, smoo, smoother,
                                             interface_rhs, backend, ws_pool,
                                             n_species, n_cons, grad_Q_columns, id0 + k,
                                             level, faces[ti]; interface_divergence,
                                             gradient_ring, ghost_fluxes, ring,
                                             boundary=boundaries[ti], bcs,
                                             root_folds, n_sensed, slot=k))
        end
        return patches, stacks
    end
    resize!(patches, length(held))
    # One stack per padded extent and set of boundary faces, the tiles of each
    # in `held` order: the batched plans close every member's lines alike,
    # but for the state filter's rows at a face shared with a tile, which the
    # batched filter plan takes per tile (`_fine_plans`). A dimension along
    # which the tile's ranks split it has a reduced interface stage taking
    # one set of rows for every line, so its shared faces join the key.
    function split_shared(ti)
        folded = bcs === nothing ? _NO_BOUNDARY : _level_fold_faces(boundaries[ti], bcs)
        ext = _fine_region(tregions[ti], active_g, folded).extent
        dims = _amr_dims(ext, ntuple(d -> ext[d] > 1, 3), MPI.Comm_size(comm))
        s = _shared_faces(faces[ti])
        return ntuple(d -> dims[d] > 1 ? s[d] : (false, false), 3)
    end
    groups = [(fine_extent(tregions[ti], active_g), boundaries[ti], split_shared(ti))
              for ti in held]
    for key in unique(groups)
        ks = [k for k in eachindex(held) if groups[k] == key]
        members = [id0 + k for k in ks]
        span, tiles = _build_tile_stack(T, [tregions[held[k]] for k in ks],
                                        [faces[held[k]] for k in ks], members,
                                        active_g, h, n_halo, comm, deriv, filt, smoo,
                                        interface_rhs, backend, n_species, n_cons,
                                        grad_Q_columns, level; interface_divergence,
                                        gradient_ring, ghost_fluxes, ring,
                                        boundary=key[2], bcs,
                                        smoother, root_folds, n_sensed,
                                        shared_tiles=[_shared_faces(faces[held[k]])
                                                      for k in ks])
        for (slot, k) in enumerate(ks)
            patches[k] = tiles[slot]
        end
        push!(stacks, TileStack(span, members))
    end
    return patches, stacks
end

# One stack: the spanning patch and its member tiles, in slot order.
function _build_tile_stack(::Type{T}, tregions::Vector{BlockRegion}, faces,
                           ids::Vector{Int}, active_g::NTuple{3,Bool},
                           h::NTuple{3,T}, n_halo::Int, comm::MPI.Comm,
                           deriv, filt, smoo, interface_rhs::Symbol,
                           backend::DeviceBackend, n_species::Int, n_cons::Int,
                           grad_Q_columns::Int, level::Int;
                           interface_divergence=nothing,
                           gradient_ring::Bool=false,
                           ghost_fluxes::Bool=true,
                           ring::Bool=false,
                           boundary::NTuple{3,NTuple{2,Bool}}=_NO_BOUNDARY,
                           bcs=nothing, smoother::Symbol=:gaussian,
                           root_folds=nothing, n_sensed::Int=0,
                           shared_tiles=fill(_NO_BOUNDARY, length(tregions))) where {T}
    ntiles = length(tregions)
    # The members share their boundary faces and so fold alike: at a symmetry
    # plane or the r-z axis the spanning patch holds the fold with batched
    # plans, and each member holds it with its own, as a host tile does.
    folded = bcs === nothing ? _NO_BOUNDARY : _level_fold_faces(boundary, bcs)
    region1, decomp1, hf = _fine_decomp(T, tregions[1], active_g, h, n_halo, comm,
                                        folded)
    npad = padded_extent(decomp1)
    stride = npad[3]
    wall_faces = _sensor_wall_faces(_fine_bcs(active_g, faces[1], boundary, bcs))
    span_plans = _fine_plans(decomp1, hf, deriv, filt, smoo, interface_rhs, backend;
                             ntiles, stride, interface_divergence, ring, boundary,
                             wall_faces, gaussian=smoother === :gaussian, folded,
                             root_folds, shared_tiles)
    empty_raw = empty_field(backend, T)
    stacked() = StackedArray(KernelAbstractions.zeros(backend.ka, T, npad[1], npad[2],
                                                      ntiles * stride),
                             ntiles, stride)
    empty_s = StackedArray(empty_raw, ntiles, stride)
    arrays = _patch_arrays(stacked, n_species)
    overwritten = stacked()
    sensed = append!(empty(arrays.Y), (stacked() for _ in 1:n_sensed))
    ws_span = _rhs_workspace(stacked, empty_s, n_species, n_cons,
                             ring, grad_Q_columns; active=decomp1.active)
    empty4 = similar(empty_raw, T, 0, 0, 0, 0)
    gflux_span = _ghost_flux_arrays(
        () -> StackedArray(KernelAbstractions.zeros(backend.ka, T, npad[1], npad[2],
                                                    ntiles * stride, n_cons),
                           ntiles, stride),
        StackedArray(empty4, ntiles, stride),
        ntuple(d -> ghost_fluxes && _interface_dims(active_g, boundary)[d], 3))
    # The spanning patch: id 0 (it is not in `solver.patches`), the first
    # tile's region, faces and boundary conditions (the batched phases read
    # only their kind: the members share the boundary faces, every other
    # face closes with the interface rows, and the markers enforce nothing),
    # no covered mask, no scratch.
    span = _assemble_patch(0, level, region1, comm, decomp1, hf, faces[1],
                           _fine_bcs(active_g, faces[1], boundary, bcs),
                           span_plans, empty_s,
                           arrays, ws_span, zeros(UInt8, 0, 0, 0), overwritten,
                           _empty_level_scratch(empty_raw), gflux_span, sensed)
    tiles = Patch[]
    for (slot, refine) in enumerate(tregions)
        region_t, decomp_t, _ = slot == 1 ? (region1, decomp1, hf) :
                                _fine_decomp(T, refine, active_g, h, n_halo, comm,
                                             folded)
        # Every member sits in the span's slots the way the first tile does:
        # same extent, same process grid, same block of it on this rank.
        (padded_extent(decomp_t) == npad && decomp_t.dims == decomp1.dims &&
         decomp_t.coords == decomp1.coords && decomp_t.offset == decomp1.offset) ||
            error("tile $refine cannot join the stack of $(tregions[1]): the " *
                  "two tiles decompose differently on this rank")
        kr = ((slot - 1) * stride + 1):(slot * stride)
        v(a) = view(a, :, :, kr)
        tile_arrays = (rho=v(arrays.rho), u=v(arrays.u), v=v(arrays.v),
                       w=v(arrays.w), p=v(arrays.p), T_ion=v(arrays.T_ion),
                       c=v(arrays.c), cp_mix=v(arrays.cp_mix), Y=map(v, arrays.Y),
                       mu_art=v(arrays.mu_art), beta_art=v(arrays.beta_art),
                       kappa_art=v(arrays.kappa_art), D_art=map(v, arrays.D_art),
                       inv_J=v(arrays.inv_J), area_d=map(v, arrays.area_d),
                       inv_h=map(v, arrays.inv_h), inv_r=v(arrays.inv_r),
                       cot_over_r=v(arrays.cot_over_r))
        plans_t = _fine_plans(decomp_t, hf, deriv, filt, smoo, interface_rhs, backend;
                              interface_divergence, ring, boundary, wall_faces,
                              gaussian=smoother === :gaussian, folded, root_folds,
                              shared=shared_tiles[slot])
        scratch = _level_scratch(empty_raw, refine, active_g, n_halo, n_cons,
                                 MPI.Comm_size(comm), MPI.Comm_rank(comm);
                                 gradient_deriv=gradient_ring ? deriv : nothing,
                                 backend, fine_decomp=decomp_t, hf, boundary, folded)
        push!(tiles, _assemble_patch(ids[slot], level, region_t, comm, decomp_t, hf,
                                     faces[slot],
                                     _fine_bcs(active_g, faces[slot], boundary, bcs),
                                     plans_t, view(empty_raw, :, :, 1:0),
                                     tile_arrays, _view_workspace(ws_span, kr),
                                     _covered_mask(decomp_t), v(overwritten), scratch,
                                     map(a -> size(a, 3) == 0 ?
                                              view(parent(a), :, :, 1:0, :) :
                                              view(parent(a), :, :, kr, :),
                                         gflux_span),
                                     # Typed as `Y`'s views also when there is none.
                                     append!(empty(tile_arrays.Y),
                                             (v(a) for a in sensed))))
    end
    return span, tiles
end

# A refined patch's face conditions: the root's condition `bcs[d][side]` at a
# face on the domain boundary, the same object; an interface marker elsewhere.
_fine_bcs(active_g::NTuple{3,Bool}, faces::NTuple{3,NTuple{2,Int}},
          boundary::NTuple{3,NTuple{2,Bool}}=_NO_BOUNDARY, bcs=nothing) =
    ntuple(d -> !active_g[d] ? (PeriodicBC(), PeriodicBC()) :
                ntuple(side -> _fine_bc(faces[d][side], boundary[d][side],
                                        bcs === nothing ? nothing : bcs[d][side]), 2), 3)

_fine_bc(face::Int, on_boundary::Bool, bc) =
    on_boundary ? bc : face == 0 ? CoarseFineBC() : InterfaceBC(face)

# A patch with new id, faces and boundary conditions sharing every array and
# plan of `p`: what a regrid hands a surviving tile whose neighbors changed.
# `comm` is the tile group's new communicator over the same ranks: the regrid
# frees the group `p.comm` belongs to, and `MPI.free` nulls that handle.
# `plans`, where given (`_survivor_plans`), replaces the filter plans and the
# folds that hold them.
function _repatch(p::Patch, id::Int, faces::NTuple{3,NTuple{2,Int}}, bcs,
                  comm::MPI.Comm, plans=nothing)
    # `field_tuples` is derived, and the junction captures are rebuilt for
    # the new layout, their deferral clear.
    old, amr = p.plans, p.amr
    kept = plans === nothing ? old :
           PatchPlans(old.deriv_plans, old.div_plans, plans.filter, old.smooth_plans,
                      old.ring_plans)
    return Patch(id, p.level, p.region, comm, p.decomp, p.h, faces, bcs,
                 plans === nothing ? p.folds : plans.folds, kept, p.pairbuf, p.pairout,
                 _patch_arrays(p), p.rhs_workspace,
                 PatchAMR(amr.covered, amr.overwritten, amr.level_scratch,
                          amr.ghost_flux, amr.sensed_fields, amr.child_deep,
                          amr.child_masked, empty(amr.reflux_captures), false))
end

# The faces a refined patch shares with a patch of its own level, from its
# face table (a neighbor's index, 0 at a coarse-fine or domain face).
_shared_faces(faces::NTuple{3,NTuple{2,Int}}) = map(f -> (f[1] != 0, f[2] != 0), faces)

# The plans of a tile a regrid keeps whose faces change kind, a same-level
# neighbor appearing or going: under the conservative filter rows its filter
# plans close the two kinds of face with different rows, so they are rebuilt
# for the new faces and the rest of the patch stands. `nothing` where the
# plans stand. A tile is whole on one rank, so the rebuild is rank-local.
function _survivor_plans(p::Patch, faces::NTuple{3,NTuple{2,Int}}, fbcs,
                         boundary::NTuple{3,NTuple{2,Bool}}, bcs, root_folds, spec,
                         schemes::SchemeSettings, smoother::Symbol, ring::Bool)
    _shared_faces(p.faces) != _shared_faces(faces) || return nothing
    return _fine_plans(p.decomp, p.h, schemes.deriv, schemes.filt, spec.smoo,
                       schemes.interface_rhs, spec.backend;
                       interface_divergence=schemes.interface_divergence, ring,
                       boundary, wall_faces=_sensor_wall_faces(fbcs),
                       gaussian=smoother === :gaussian,
                       folded=_level_fold_faces(boundary, bcs), root_folds,
                       shared=_shared_faces(faces))
end

# Multi-patch construction: the rank set is partitioned over the patch slabs,
# each patch builds its own decomposition, plans and arrays over its own
# communicator, and the interface exchange records are derived from one
# world Allgather. Folds, a banded filter, the :d8 detector on every sensor,
# and an explicit process grid are rejected by the caller before this runs.
function _build_patched_solver(::Type{T}, n_global, periodic, regions, faces_all,
                               patch_grid, bcs, eos, equations, transport, art,
                               metric, stretch, sources, origin, Lt, coord_shift,
                               h, deriv, filt, smoo, cfl, filter_interval,
                               filter_cfl, filter_weighting, control, n_halo,
                               comm, backend,
                               interface_rhs, n_cons, n_species;
                               interface_divergence=nothing,
                               interface_flux::Symbol=:closure,
                               schemes::SchemeSettings) where {T}
    MPI.Initialized() || MPI.Init(threadlevel=:funneled)
    world = comm
    np = MPI.Comm_size(world)
    npatch = length(regions)
    if np == 1
        my_pids = collect(1:npatch)
        pcomm = world
    else
        counts = patch_rank_counts(regions, np)
        myrank = MPI.Comm_rank(world)
        color = searchsortedfirst(cumsum(counts), myrank + 1)
        pcomm = MPI.Comm_split(world, color, myrank)
        my_pids = [color]
    end
    ext = interface_rhs === :extended
    icd = ext ? interface_closures(deriv) : nothing
    icf = ext ? _filter_interface_rows(filt) : nothing
    ivd = ext || interface_divergence !== nothing ?
          interface_divergence_rows(deriv, interface_divergence) : nothing
    nofold = (nothing, nothing, nothing)
    ring = compact_d8(T)
    ring_det = _ring_detector(art, n_species)
    # One RHS scratch pool for the rank's patches. A partitioned run gives each
    # rank one patch; a serial one holds every slab, and equal-extent slabs
    # then share a single set (patches.jl).
    ws_pool = rhs_workspace_pool(backend, T)
    patches = map(my_pids) do pid
        region = regions[pid]
        faces = faces_all[pid]
        pper = ntuple(d -> patch_grid[d] > 1 ? false : periodic[d], 3)
        dcp = Decomp{T}(region.extent, pper; n_halo=n_halo, comm=pcomm)
        pbcs = ntuple(d -> (faces[d][1] == 0 ? bcs[d][1] : InterfaceBC(faces[d][1]),
                            faces[d][2] == 0 ? bcs[d][2] : InterfaceBC(faces[d][2])), 3)
        mk(sch, d; kw...) =
            backend_plan(backend, plan_direction(dcp, sch, d, h[d]; kw...))
        locl(rows, d) = faces[d][1] == 0 ? nothing : rows
        hicl(rows, d) = faces[d][2] == 0 ? nothing : rows
        dplans = ntuple(d -> dcp.active[d] ?
            mk(deriv, d; lo_closures=locl(icd, d), hi_closures=hicl(icd, d)) :
            nothing, 3)
        # The flux divergence keeps one-sided closures at an interface (ghost
        # fluxes are unavailable; see patches.jl), the scheme's own rows or
        # the cascade's for the neutral set (`interface_divergence_rows`), or
        # a source scheme's rows under either `interface_rhs`, so it takes
        # separate plans wherever an interface end takes rows of its own; a
        # physical end keeps the scheme's rows on both.
        vplans = ntuple(d -> !dcp.active[d] ? nothing :
            (ivd !== nothing && (faces[d][1] != 0 || faces[d][2] != 0) ?
             mk(deriv, d; lo_closures=locl(ivd, d), hi_closures=hicl(ivd, d)) :
             dplans[d]), 3)
        fplans = ntuple(d -> dcp.active[d] ?
            mk(filt, d; lo_closures=locl(icf, d), hi_closures=hicl(icf, d)) :
            nothing, 3)
        # The sensor smoother's input is built per patch, so its interface
        # ghosts carry no data and its plans keep the standard closures even
        # under `smoother = :compact`. A face carrying a physical wall takes
        # the node-centred rows, as the single-patch path does.
        wface = _sensor_wall_faces(pbcs)
        swp(d, side) = _sensor_wall_rows(smoo, wface[d][side], 1,
                                         art.smoother === :gaussian)
        splans = ntuple(d -> dcp.active[d] ?
            mk(smoo, d; lo_closures=swp(d, 1), hi_closures=swp(d, 2)) : nothing, 3)
        # Under `:species_d8` the species sensors take the `:d8` detector (a
        # patched run is rejected under `:d8` on every sensor). It reads the
        # interface ghosts of the mass and mole fractions through rows of its
        # own (`_ring_interface_rows`), as a refined patch does, and closes a
        # wall face on the even node-centred rows. No other field reaches
        # these plans (`detect_sum!`), and those fractions carry valid ghosts
        # and are even at a wall, so one plan serves both wall signs.
        rwp(d, side) = faces[d][side] != 0 ? _ring_interface_rows(T) :
                       _sensor_wall_rows(ring, wface[d][side], 1, true)
        function rpair(d)
            dcp.active[d] || return nothing
            plan = mk(ring, d; lo_closures=rwp(d, 1), hi_closures=rwp(d, 2))
            return (plan, plan)
        end
        rplans = ring_det ? ntuple(rpair, 3) : nothing
        g() = field(backend, dcp)
        empty3 = empty_field(backend, T)
        # The `:d8` ringing buffer exists where the species plans above do;
        # the bulk channel's conserved gradients go through the same
        # interface plans as `grad_Y`.
        ws = rhs_workspace!(ws_pool, backend, dcp, n_species, n_cons, ring_det,
                            _grad_Q_columns(art, n_species, n_cons))
        arrays = _patch_arrays(g, n_species)
        Patch(pid, 0, region, pcomm, dcp, h, faces, pbcs, nofold,
              PatchPlans(dplans, vplans, fplans, splans, rplans), empty3, empty3,
              arrays, ws,
              PatchAMR(arrays, ws, _covered_mask(dcp), empty3,
                       _empty_level_scratch(empty3),
              _ghost_flux_arrays(() -> parent(allocate_state(backend, dcp, n_cons)),
                                 similar(empty3, T, 0, 0, 0, 0),
                                 ntuple(d -> _ghost_fluxes_built(interface_flux,
                                                                 transport, art) &&
                                             dcp.active[d] &&
                                             (pbcs[d][1] isa InterfaceBC ||
                                              pbcs[d][2] isa InterfaceBC), 3))))
    end
    # The slabs' records are the root level's, in the slot of the dimension
    # the slabs are stacked along.
    records = build_interface_records(
        T, world, regions, faces_all, my_pids, [p.decomp for p in patches], n_cons)
    ds = something(findfirst(>(1), patch_grid), 1)
    slot(r) = ntuple(d -> d == ds ? r : empty(r), 3)
    root_lc = root_level_comm(world)
    root = Level{T}(0, root_lc, [0:(root_lc.size - 1)],
                    TileGroup(root_lc.comm, 0:(root_lc.size - 1), false),
                    collect(eachindex(patches)), collect(eachindex(patches)),
                    LevelTransfer{T}[],
                    (slot(records[1]), slot(records[2]), slot(records[3]),
                     ntuple(d -> d == ds && npatch > 1, 3)))
    orig = ntuple(d -> stretch[d] === nothing ? T(origin[d]) : zero(T), 3)
    # A `Vector{Patch}`, as a refined hierarchy holds: the abstract element
    # type is what marks a solver's layout as a composite one (`_multipatch`).
    patches = convert(Vector{Patch}, patches)
    solver = Solver{T,typeof(equations),typeof(eos),typeof(transport),typeof(metric),
                    typeof(stretch),typeof(sources),Patch}(
                  equations, eos, transport, art, sources,
                  GridGeometry{T,typeof(metric),typeof(stretch)}(
                      metric, stretch, Lt, orig, coord_shift, h, n_global),
                  T(cfl), filter_interval, T(filter_cfl), filter_weighting, control,
                  ClockState{T}(zero(T), zero(T), 0, zero(T), zero(T),
                                ntuple(_ -> zero(T), 3)),
                  patches, regions, world,
                  [root], false, nothing,
                  WallAccounting(0.0, 0.0, 0.0, 0.0), FloorTally(),
                  RefluxState(0, equations.n_cons),
                  interface_flux, schemes, ModeTruncation{T}(), nothing, nothing,
                  nothing, false)
    for p in getfield(solver, :patches)
        init_geometry!(PatchSolver(solver, p))
    end
    return _check_layout_type(solver)
end
