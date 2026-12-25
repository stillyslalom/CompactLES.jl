# Volume-integrated and plane-averaged reductions, and the mixing diagnostics
# built on them.
#
# Variable-density mixing is commonly characterized by mix width, molecular
# mixing fraction, composition PDF, and kinetic-energy evolution. Providing
# these diagnostics here centralizes the required MPI reductions and applies
# the metric weights consistently in curvilinear coordinates.
#
# Everything here reduces over the `Decomp` communicators: the transverse
# sub-communicators for a plane average, the full Cartesian communicator for a
# volume integral. Every rank in the applicable communicator must call each
# routine, and each rank receives the same result.
#
# Quadrature. The computational grid is uniform, so an integral is a sum over
# the nodes of f = J q in the computational coordinate ξ, J the metric
# Jacobian: the trapezoid rule along a dimension closed on a node (half weight
# at the edge node) and the midpoint rule along one folded at a half-offset
# edge (full weight, the first node half a cell in). Their Euler–Maclaurin
# edge terms are −(h²/12) ∂ₙf and +(h²/24) ∂ₙf, ∂ₙ the ξ-derivative into the
# domain at the edge, and ∂ₙf = q ∂ₙJ + J ∂ₙq. The conserving integrals
# (`volume_integral`, `domain_volume`, the conserved budget and its ledger,
# the positivity floor's tally) remove the metric's share q ∂ₙJ through the
# edge node's weight (`_edge_factor`), with ∂ₙJ from the node and its two
# inward neighbors and q read at the edge node. A J constant along the
# dimension leaves the weight bit for bit as it was.
#
# What remains is the Cartesian rule's own term. At a node-centered edge it is
# −(h²/12) J ∂ₙq, which vanishes for a field even about the face and is
# otherwise second order. At a fold J is even (a symmetry plane, the spherical
# origin), where ∂ₙJ = 0 and the weight is unchanged, or odd (the r-z axis, a
# spherical pole), where J = 0 on the fold and the metric term is the whole
# edge term: the axis node's weight is 11/12 of the midpoint's. Reading q on
# the fold as q at the first node leaves an O(h⁴) term for a field even across
# the fold and an O(h³) one for an odd field (a velocity component normal to
# the axis), at an edge where the midpoint rule was exact for that field. An
# interface end of a patch keeps its half weight, since the conserving
# integrals sum both sides. The rule is exact for a constant and a linear
# function on a Cartesian grid and for J linear or quadratic along the
# dimension (a cylinder, a sphere), constant q. Plane averages and the
# composition PDF keep the uncorrected weights; they are not conserved
# quantities.
#
# Collapsed dimensions contribute a factor of one: a 2-D run integrates per unit
# depth and an axisymmetric run per radian, the same convention the flux
# divergence uses.
#
# Composite forms. A multi-patch solver (a `patch_grid`, a refined level,
# or both) takes the forms whose field argument is a `Vector` aligned with
# `solver.patches`, one full padded array per held patch, or a state
# vector; these accumulate every patch's contribution on this rank and
# reduce once over `solver.comm`, so a rank holding no piece of a refined
# level enters the same reduction and returns the same number. The
# integrals take the quadrature the coarse-fine coupling conserves
# (src/amr/reflux.jl): a coarse node with its whole cell unless a child covers
# all of it (`Patch.covered`), a refined patch's nodes from the third in
# from a face its parent feeds, and the correction Ω on the child's nodes
# beside each such face. A plane average weights a coarse node by the
# in-plane fraction of its cell no child covers, so a child's face plane
# is counted once between its two sides. A profile on a composite grid is sampled at the root's
# stations, each plane average combining the uncovered root nodes and the
# nodes of every finer patch whose planes coincide with it, with each
# patch's own transverse cell measure. The single-array forms are the
# single-patch quadrature as it always was and apply no mask; on a
# refined run they are meaningful on a `PatchSolver` of one patch only.

"""
    quad_weight(solver, d, i) -> Float64

Quadrature weight of local interior index `i` along dimension `d`: 1 in the
interior and on any folded (half-offset) edge, ½ on a node-centered physical
edge, 1 on collapsed and periodic dimensions. The conserving integrals
multiply an edge node's weight by the metric edge factor (see the quadrature
note in `src/solver/diagnostics.jl`).
"""
@inline function quad_weight(solver::PatchSolver, d::Int, i::Int)
    decomp = solver.decomp
    (decomp.active[d] && !decomp.periodic[d]) || return 1.0
    g = decomp.offset[d] + i                          # 1-based global index
    fold = solver.folds[d]
    g == 1 && return (fold !== nothing && fold.lo) ? 1.0 : 0.5
    g == decomp.n_global[d] && return (fold !== nothing && fold.hi) ? 1.0 : 0.5
    return 1.0
end

# The factor on `quad_weight(solver, d, il)` at padded node `I` that removes
# the metric's share of the edge term (the quadrature note above); 1 away
# from a physical edge of the patch along `d`.
@inline function _edge_factor(solver::PatchSolver, d::Int, il::Int, I::CartesianIndex{3})
    decomp = solver.decomp
    (decomp.active[d] && !decomp.periodic[d]) || return 1.0
    g = decomp.offset[d] + il
    g == 1 && return _edge_factor_at(solver, d, 1, I)
    g == decomp.n_global[d] && return _edge_factor_at(solver, d, 2, I)
    return 1.0
end

# The three factors of interior node (i, j, k) at padded index `I`.
@inline _edge_factors(solver::PatchSolver, i::Int, j::Int, k::Int, I::CartesianIndex{3}) =
    _edge_factor(solver, 1, i, I) * _edge_factor(solver, 2, j, I) *
    _edge_factor(solver, 3, k, I)

# h ∂ₙJ from the edge node and its two inward neighbors, exact for a quadratic
# J: on nodes 0, h, 2h from a node-centered edge, and on nodes h/2, 3h/2, 5h/2
# from a fold. Written in differences, so a J constant along `d` gives exactly
# zero. `inv_J` is filled analytically over the padded array, so a neighbor in
# the halo of a thin block is the same value its owner holds.
@noinline function _edge_factor_at(solver::PatchSolver, d::Int, side::Int,
                                   I::CartesianIndex{3})
    solver.bcs[d][side] isa InterfaceBC && return 1.0
    fold = solver.folds[d]
    folded = fold !== nothing && (side == 1 ? fold.lo : fold.hi)
    folded && volume_parity(solver.metric, d) == 1 && return 1.0
    step = CartesianIndex(ntuple(t -> t == d ? (side == 1 ? 1 : -1) : 0, 3))
    inv_J = solver.inv_J
    J1 = 1 / Float64(inv_J[I])
    J2 = 1 / Float64(inv_J[I + step])
    J3 = 1 / Float64(inv_J[I + 2step])
    # Fold: weight h J₁ less (h²/24) ∂ₙJ; node: h J₁/2 plus (h²/12) ∂ₙJ.
    folded && return 1 - (2 * (J2 - J1) - (J3 - J2)) / (24 * J1)
    return 1 + (2 * (J2 - J1) - (J3 - J1) / 2) / (6 * J1)
end

"Computational cell measure Πh_d over active dimensions (collapsed dims give 1)."
cell_measure(solver::PatchSolver) = prod(ntuple(d -> solver.decomp.active[d] ?
                                           solver.h[d] : one(eltype(solver.h)), 3))

# Whether a solver's diagnostics take the composite (multi-patch, masked)
# forms: several patches on this rank, or a refined level somewhere in the
# run, which a rank holding only the root must still enter the reductions
# of. A `PatchSolver` is one patch by construction.
_composite(solver::Solver) = _multipatch(solver)
_composite(::PatchSolver) = false

"""
    volume_integral(solver, f) -> Float64

∫ f dV over the global domain, with `f` a full padded scalar array. Only the
interior is read, so halo values do not enter the result. Every rank in
`solver.comm` must call this function. The rule is the trapezoid rule in the
computational coordinate, the midpoint rule along a folded dimension, with the
metric Jacobian's share of each edge error removed at the edge node. It is
fourth order for a field whose normal derivative vanishes on each
node-centered face and which is even across each fold, on Cartesian,
stretched, cylindrical and spherical grids alike, and second order otherwise,
as the Cartesian trapezoid rule is; see the quadrature note at the top of this
file. This is the single-patch quadrature; use the `Vector` form below on a
refined run.
"""
function volume_integral(solver::PatchSolver, f::AbstractArray{<:Real,3})
    return MPI.Allreduce(_local_volume_integral(solver, f, false), +, solver.comm)
end

"""
    volume_integral(solver, fs::Vector) -> Float64

Multi-patch form: `fs` holds one full padded array per local patch, aligned
with `solver.patches`. Patch contributions accumulate locally and reduce over
`solver.comm` once. A shared interface-plane node carries a half weight on each
side (each patch's interface end is a node-centered closed edge to its own
quadrature), so the plane is counted exactly once in the total. Across a
coarse-fine face a coarse node takes its whole cell unless a child covers all
of it, and a refined patch's nodes count from the third in from a face its
parent feeds, so the two grids' cells meet half a coarse cell inside the
child without overlapping. Where the coarse-fine coupling reconciles the
face fluxes, the child's nodes beside each such face add the correction Ω
that makes this the integral the coupling conserves. Ω vanishes on a
constant and takes ±(H² − h²) g′/24 per unit face area from a linear
integrand g = f J at a face on the child's low or high side, H and h the two
spacings, so it cancels across a child whose two faces along a dimension are
both coarse-fine. Every rank of `solver.comm` must call it, a rank holding
no piece of a refined level included.
"""
function volume_integral(solver::Solver, fs::Vector{<:AbstractArray{<:Real,3}})
    _reflux_current!(solver)
    acc = 0.0
    for (i, p) in enumerate(getfield(solver, :patches))
        ps = PatchSolver(solver, p)
        acc += _local_volume_integral(ps, fs[i], true) + _junction_integral(ps, fs[i])
    end
    return MPI.Allreduce(acc, +, solver.comm)
end

# One patch's interior contribution. `masked` applies the covered mask
# (the composite forms); the single-patch forms leave it off.
function _local_volume_integral(solver::PatchSolver, f::AbstractArray{<:Real,3},
                                masked::Bool)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    dV = cell_measure(solver)
    covered = solver.amr.covered
    acc = 0.0
    @inbounds for k in 1:nz
        wk = quad_weight(solver, 3, k)
        for j in 1:ny
            wj = wk * quad_weight(solver, 2, j)
            for i in 1:nx
                I = CartesianIndex(i + o1, j + o2, k + o3)
                w = wj * quad_weight(solver, 1, i) * _edge_factors(solver, i, j, k, I)
                masked && (w *= _conserved_fraction(solver, covered[I], i, j, k))
                # J = 1/inv_J is the metric Jacobian; inv_J carries any
                # stretching, so this is the physical cell volume.
                acc += w * f[I] / solver.inv_J[I]
            end
        end
    end
    return acc * dV
end

# One collective snapshot of the extensive conserved quantities, for
# `bench/interfaceconservation.jl` and its tests. Private until a use
# establishes which history or drift representation belongs in the API;
# unlike separate `volume_integral` calls, every channel here uses the same
# state, mask and reduction.
function _conserved_budget(solver::Solver, Q; junctions::Bool=true)
    _composite(solver) &&
        return _composite_budget(solver, _patch_states(Q), junctions)
    return _conserved_budget(sole_patch(solver), _patch_arg(Q))
end
function _conserved_budget(solver::PatchSolver, Q::ConservedState)
    local_budget = _local_conserved_budget(solver, Q, false)
    return _budget_tuple(MPI.Allreduce(local_budget, +, solver.comm),
                         solver.equations)
end

# On a composite solver the budget is the quantity the coarse-fine coupling
# conserves: the cells of `volume_integral` and, under `junctions`, the
# correction Ω beside each coarse-fine face (src/amr/reflux.jl), which makes the
# rule's rate high-order there and is not exact for a linear field on its own.
# `held` is what the coupling's positivity guard has still to add to the state
# and `dropped` what regrids have discarded of it, in the order species, momentum,
# energy: the state's budget plus both is what the correction conserves.
function _composite_budget(solver::Solver, states, junctions::Bool)
    length(states) == npatches(solver) || throw(ArgumentError(
        "state vector has $(length(states)) entries for $(npatches(solver)) local patches"))
    # The junctions' corrections of the quadrature are the captures'.
    _reflux_current!(solver)
    n = solver.equations.n_species + 4
    local_budget = zeros(Float64, n)
    for (ps, Q) in eachpatch(solver, states)
        local_budget .+= _local_conserved_budget(ps, Q, true, junctions)
    end
    pending = _correction_budget(solver)
    total = MPI.Allreduce(vcat(local_budget, pending[1, :], pending[2, :]), +,
                          solver.comm)
    return _budget_tuple(total[1:n], solver.equations, total[n+1:2n], total[2n+1:3n])
end

function _local_conserved_budget(solver::PatchSolver, Q::ConservedState,
                                 masked::Bool, junctions::Bool=masked)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    eq = solver.equations
    nsp = eq.n_species
    out = zeros(Float64, nsp + 4)
    covered = solver.amr.covered
    dV = Float64(cell_measure(solver))
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        I = CartesianIndex(i + o1, j + o2, k + o3)
        w = quad_weight(solver, 1, i) * quad_weight(solver, 2, j) *
            quad_weight(solver, 3, k) * _edge_factors(solver, i, j, k, I)
        masked && (w *= _conserved_fraction(solver, covered[I], i, j, k))
        vol = Float64(w / solver.inv_J[I]) * dV
        for sp in 1:nsp
            out[sp] += vol * Float64(Q[I, sp])
        end
        for c in 1:3
            out[nsp + c] += vol * Float64(Q[I, eq.i_mom[c]])
        end
        out[nsp + 4] += vol * Float64(Q[I, eq.i_energy])
    end
    junctions && _junction_budget!(out, solver, Q)
    return out
end

# The composite budget's weight factor at an interior node, the conserved
# quadrature of src/amr/reflux.jl: none where a child covers the node's whole
# cell, the whole cell at a parent's face node however much of it a child
# covers, and none at a refined patch's two nodes nearest a parent-fed face.
@inline function _conserved_fraction(solver::PatchSolver, m::UInt8, i::Int, j::Int,
                                     k::Int)
    m == 0xff && return 0.0
    decomp = solver.decomp
    bcs = solver.bcs
    il = (i, j, k)
    for d in 1:3
        decomp.active[d] || continue
        g = decomp.offset[d] + il[d]
        n = decomp.n_global[d]
        (parent_fed(bcs[d][1]) && g <= 2 || parent_fed(bcs[d][2]) && g >= n - 1) &&
            return 0.0
    end
    return 1.0
end

function _budget_tuple(values::Vector{Float64}, equations,
                       held=zero(values), dropped=zero(values))
    nsp = equations.n_species
    species = values[1:nsp]
    return (species_masses=species,
            total_mass=sum(species),
            momentum=(values[nsp + 1], values[nsp + 2], values[nsp + 3]),
            total_energy=values[nsp + 4], held, dropped)
end

"""
    domain_volume(solver) -> Float64

∫ dV, i.e. `volume_integral` of unity. Every rank in `solver.comm` must call
this function. On a multi-patch or refined solver this is the composite
quadrature of `volume_integral`, so it is the physical volume exactly once.
"""
function domain_volume(solver::Solver)
    _composite(solver) || return domain_volume(sole_patch(solver))
    _reflux_current!(solver)
    acc = 0.0
    for p in getfield(solver, :patches)
        ps = PatchSolver(solver, p)
        acc += _local_domain_volume(ps, true) + _junction_integral(ps, nothing)
    end
    return MPI.Allreduce(acc, +, solver.comm)
end
domain_volume(solver::PatchSolver) =
    MPI.Allreduce(_local_domain_volume(solver, false), +, solver.comm)

function _local_domain_volume(solver::PatchSolver, masked::Bool)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    covered = solver.amr.covered
    acc = 0.0
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        I = CartesianIndex(i + o1, j + o2, k + o3)
        w = quad_weight(solver, 1, i) * quad_weight(solver, 2, j) *
            quad_weight(solver, 3, k) * _edge_factors(solver, i, j, k, I)
        masked && (w *= _conserved_fraction(solver, covered[I], i, j, k))
        acc += w / solver.inv_J[I]
    end
    return acc * cell_measure(solver)
end

"""
    volume_average(solver, f) -> Float64
    volume_average(solver, fs::Vector) -> Float64

∫ f dV / ∫ dV. Every rank in `solver.comm` must call this function. The
`Vector` form is the composite one.
"""
volume_average(solver::Union{Solver,PatchSolver}, f) =
    volume_integral(solver, f) / domain_volume(solver)

"""
    plane_profile(solver, f, d) -> Vector{Float64}

Area-weighted average of `f` over the two dimensions transverse to `d`, as a
freshly allocated profile of length `n_global[d]` returned on every rank. `f` is
a full padded scalar array, of which only the interior is read. The weight is the
transverse area element `area_d[d]`, so this is the plain arithmetic mean on a
Cartesian grid and the correct area average on a curvilinear one. Every rank
in the relevant decomposition communicators must call this function. This is
the single-patch form; see the `Vector` form for a multi-patch or refined solver.
"""
function plane_profile(solver::PatchSolver, f::AbstractArray{<:Real,3}, d::Int)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    n_d = decomp.n_local[d]
    num = zeros(n_d)
    den = zeros(n_d)
    Ad = solver.area_d[d]
    @inbounds for k in 1:nz
        wk = quad_weight(solver, 3, k)
        for j in 1:ny
            wj = wk * quad_weight(solver, 2, j)
            for i in 1:nx
                w = wj * quad_weight(solver, 1, i)
                # Undo the weight along d itself: this averages over the plane,
                # it does not integrate along the profile direction.
                w /= quad_weight(solver, d, (d == 1 ? i : d == 2 ? j : k))
                I = CartesianIndex(i + o1, j + o2, k + o3)
                idx = d == 1 ? i : d == 2 ? j : k
                num[idx] += w * Ad[I] * f[I]
                den[idx] += w * Ad[I]
            end
        end
    end
    # Sum over the two transverse sub-communicators; the one along d is left
    # alone, then used to gather the stations into the global profile.
    for t in 1:3
        t == d && continue
        decomp.active[t] || continue
        # An undivided transverse dimension has a one-rank sub-communicator,
        # where the reduction is a copy of a length-n_d vector for no effect.
        # The same guard covers the gather along `d` below.
        decomp.sub_size[t] == 1 && continue
        num = MPI.Allreduce(num, +, decomp.sub[t])
        den = MPI.Allreduce(den, +, decomp.sub[t])
    end
    local_prof = num ./ den
    decomp.sub_size[d] == 1 && return local_prof
    counts = MPI.Allgather(Int32(n_d), decomp.sub[d])
    out = Vector{Float64}(undef, sum(counts))
    MPI.Allgatherv!(local_prof, MPI.VBuffer(out, counts), decomp.sub[d])
    return out
end

# One patch's contribution to the composite plane average along `d`, into
# the root-station accumulators `num`/`den` (length `n_global[d]`). A
# level-ℓ node m (this level's node space) lies on root station
# (m − 1) / 3^ℓ + 1 when 3^ℓ divides m − 1; the other planes of a finer
# patch are not sampled. The weight is the transverse quadrature weights,
# the in-plane uncovered fraction, the patch's transverse cell measure
# (patches differ in spacing, so it does not cancel as it does on one
# grid) and the area element.
function _plane_accumulate!(num::Vector{Float64}, den::Vector{Float64},
                            solver::PatchSolver, f::AbstractArray{<:Real,3},
                            d::Int; masked::Bool=true)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    patch = solver.patch
    stride = 3^patch.level
    base = patch.region.offset[d] + decomp.offset[d]
    # A plane shared with a same-level neighbor along `d` is present in
    # both patches, so each side contributes half of it; a plane facing
    # the parent is the patch's alone, the parent's in-plane fraction
    # there being zero.
    shared_lo = patch.faces[d][1] != 0
    shared_hi = patch.faces[d][2] != 0
    n_patch = patch.region.extent[d]
    area = 1.0
    for t in 1:3
        t == d && continue
        decomp.active[t] && (area *= solver.h[t])
    end
    Ad = solver.area_d[d]
    covered = solver.amr.covered
    @inbounds for k in 1:nz
        wk = d == 3 ? 1.0 : quad_weight(solver, 3, k)
        for j in 1:ny
            wj = wk * (d == 2 ? 1.0 : quad_weight(solver, 2, j))
            for i in 1:nx
                il = d == 1 ? i : d == 2 ? j : k
                m = base + il
                (m - 1) % stride == 0 || continue
                # A periodic same-level slab carries its wrapped high plane as
                # global station n + 1.  It is station 1 in the root profile.
                g = mod1((m - 1) ÷ stride + 1, length(num))
                w = wj * (d == 1 ? 1.0 : quad_weight(solver, 1, i)) * area
                node = decomp.offset[d] + il
                ((node == 1 && shared_lo) || (node == n_patch && shared_hi)) &&
                    (w *= 0.5)
                I = CartesianIndex(i + o1, j + o2, k + o3)
                if masked
                    c = covered[I]
                    c == 0 || (w *= uncovered_plane_fraction(c, d))
                end
                w *= Ad[I]
                num[g] += w * f[I]
                den[g] += w
            end
        end
    end
    return num
end

# Root-grid plane average assembled across every same-level root patch and
# every rank.  Unlike the composite solution profile it deliberately ignores
# fine-level cover masks: coordinate and spacing profiles describe the root
# stations themselves.
function _root_profile(field::F, solver::Solver, d::Int) where {F}
    n = solver.n_global[d]
    num = zeros(n)
    den = zeros(n)
    for (i, p) in enumerate(getfield(solver, :patches))
        p.level == 0 || continue
        ps = PatchSolver(solver, p)
        _plane_accumulate!(num, den, ps, field(ps, i), d; masked=false)
    end
    red = MPI.Allreduce([num; den], +, solver.comm)
    return red[1:n] ./ red[n+1:2n]
end

# The composite plane average: `field(ps, i)` hands back the array to
# average for patch `i` (bound as `ps`), evaluated and consumed one patch
# at a time, so a shared workspace scratch may serve every patch in turn.
# One Allreduce over `solver.comm` of both accumulators.
function _composite_profile(field::F, solver::Solver, d::Int) where {F}
    n = solver.n_global[d]
    num = zeros(n)
    den = zeros(n)
    for (i, p) in enumerate(getfield(solver, :patches))
        ps = PatchSolver(solver, p)
        _plane_accumulate!(num, den, ps, field(ps, i), d)
    end
    red = MPI.Allreduce([num; den], +, solver.comm)
    return red[1:n] ./ red[n+1:2n]
end

"""
    plane_profile(solver, fs::Vector, d) -> Vector{Float64}

The composite form: `fs` holds one full padded array per held patch,
aligned with `solver.patches`, and the profile is sampled at the root's
`n_global[d]` stations, each plane average combining the uncovered root
nodes with the nodes of every finer patch whose planes coincide with it.
Every rank in `solver.comm` must enter the reduction.
"""
plane_profile(solver::Solver, fs::Vector{<:AbstractArray{<:Real,3}}, d::Int) =
    _composite_profile((ps, i) -> fs[i], solver, d)

"""
    profile_coordinate(solver, d) -> Vector{Float64}

Physical coordinate of each station of a `plane_profile` along `d`, as a vector
of length `n_global[d]`. The companion length element is `profile_spacing`.
Every rank in the dimension's sub-communicator must call the single-patch form.
The composite form is local (the root coordinates follow from global solver
configuration) and returns the same vector on every rank. On a refined solver
the stations are the root's.
"""
profile_coordinate(solver::Solver, d::Int) =
    _composite(solver) ? _root_coordinates(solver, d) :
                         profile_coordinate(sole_patch(solver), d)
function profile_coordinate(solver::PatchSolver, d::Int)
    decomp = solver.decomp
    loc = Float64[xcoord(solver, d, i) for i in 1:decomp.n_local[d]]
    decomp.sub_size[d] == 1 && return loc
    counts = MPI.Allgather(Int32(length(loc)), decomp.sub[d])
    out = Vector{Float64}(undef, sum(counts))
    MPI.Allgatherv!(loc, MPI.VBuffer(out, counts), decomp.sub[d])
    return out
end

"""
    profile_spacing(solver, d) -> Vector{Float64}

Physical length element at each station along `d`, including the half weight at
a node-centered edge. `sum(profile_spacing(solver, d))` is therefore the domain
extent. On a curvilinear grid the scale factor varies across the transverse
plane. The returned spacing is therefore its area-weighted plane average, using
the same weights as `plane_profile`, so the two quantities compose into a line
integral.

For an active dimension, every rank that participates in the plane average must
call this function; the composite form reduces across `solver.comm`. A collapsed
dimension instead returns `[1.0]` without communication; every rank takes that
branch together. On a refined solver the stations are the root's, and this is
the unmasked root-grid spacing because the profile length element describes
geometry rather than solution coverage.
"""
function profile_spacing(solver::Solver, d::Int)
    _composite(solver) || return profile_spacing(sole_patch(solver), d)
    solver.n_global[d] == 1 && return [1.0]
    prof = _root_profile(solver, d) do ps, i
        scale = ps.tmp_a
        invh = ps.inv_h[d]
        @inbounds for idx in eachindex(scale)
            scale[idx] = 1 / invh[idx]
        end
        scale
    end .* _root_spacing(solver)[d]
    half = zeros(Int, 2) # physical node-centered low and high edges
    for p in getfield(solver, :patches)
        p.level == 0 || continue
        ps = PatchSolver(solver, p)
        fold = ps.folds[d]
        lo_fold = fold !== nothing && fold.lo
        hi_fold = fold !== nothing && fold.hi
        p.region.offset[d] == 0 && p.faces[d][1] == 0 &&
            !ps.decomp.periodic[d] && !lo_fold && (half[1] = 1)
        p.region.offset[d] + p.region.extent[d] == solver.n_global[d] &&
            p.faces[d][2] == 0 && !ps.decomp.periodic[d] && !hi_fold &&
            (half[2] = 1)
    end
    half = MPI.Allreduce(half, max, solver.comm)
    half[1] == 1 && (prof[1] *= 0.5)
    half[2] == 1 && (prof[end] *= 0.5)
    return prof
end
function profile_spacing(solver::PatchSolver, d::Int)
    decomp = solver.decomp
    decomp.active[d] || return [1.0]
    # 1/inv_h[d] is the physical arclength per unit computational coordinate.
    invh = solver.inv_h[d]
    o1, o2, o3 = decomp.n_halo_d
    scale = similar(invh)
    @inbounds for k in axes(invh, 3), j in axes(invh, 2), i in axes(invh, 1)
        scale[i, j, k] = 1 / invh[i, j, k]
    end
    prof = plane_profile(solver, scale, d) .* solver.h[d]
    w = ones(length(prof))
    fold = solver.folds[d]
    if !decomp.periodic[d]
        (fold !== nothing && fold.lo) || (w[1] = 0.5)
        (fold !== nothing && fold.hi) || (w[end] = 0.5)
    end
    return prof .* w
end

# ---------------------------------------------------------------------------
# Mixing diagnostics.
#
# Conventions follow the variable-density turbulent-mixing literature (Youngs;
# Cook & Dimotakis). `dim` is the inhomogeneous direction, the one the
# interface moves along, and everything is an integral of plane averages along
# it. Those authors define W and θ with volume or mole fractions. A mass
# fraction maps one arrangement of the two gases in space to values that depend
# on their density ratio, so W and θ formed from it vary with the Atwood number
# at a fixed geometry; it is available as `basis = :mass`.

"""
    mix_width(solver, Q; dim=1, species=(1, 2), basis=:mole) -> Float64

Integral mix width W = ∫ 4⟨X_a⟩⟨X_b⟩ dx along `dim`, with ⟨·⟩ the plane average
and X the mole fraction. The factor of 4 normalizes a fully mixed layer of
thickness L to W = L. This bulk measure describes the extent of a
Rayleigh–Taylor or Richtmyer–Meshkov layer but does not distinguish stirring
from molecular mixing: two unmixed fluids interleaved at the grid scale give
the same W as a molecularly mixed layer. [`molecular_mixing`](@ref) provides
that distinction. `species` names the pair `(a, b)` of species indices.

At each node the mole fraction of an ideal-gas mixture is the volume fraction
its gases take when separated at the pressure and temperature they share there,
so W and θ of one arrangement of the gases in space do not depend on their
density ratio. Under `basis = :mass` they are formed from the mass fractions
and do depend on it; the two agree for gases of equal molar mass.

Calls [`refresh_primitives!`](@ref) before evaluating the diagnostic, including
when invoked from a `run!` callback, and overwrites `solver.tmp_a` as scratch.

On a refined or patched solver the plane averages are the composite ones at the
root's stations. Every rank in `solver.comm` must call this function.
"""
function mix_width(solver::Solver, Q; dim::Int=1, species=(1, 2), basis::Symbol=:mole)
    _check_mixing_arguments(solver, species, basis)
    _refresh_for_mixing!(solver, Q)
    a, b = species
    Xa = _fraction_profile(solver, (a,), basis, dim)
    Xb = _fraction_profile(solver, (b,), basis, dim)
    dx = profile_spacing(solver, dim)
    return sum(4 .* Xa .* Xb .* dx)
end

# The fractions are read without bounds checks, so the species are checked here.
function _check_mixing_arguments(solver::Solver, species, basis::Symbol)
    basis in (:mole, :mass) ||
        throw(ArgumentError("basis must be :mole or :mass, got :$basis"))
    n_species = solver.equations.n_species
    all(in(1:n_species), species) ||
        throw(ArgumentError("species must name two of the mixture's $n_species " *
                            "species, got $species"))
    return nothing
end

_refresh_for_mixing!(solver::Solver, Q) =
    refresh_primitives!(solver, _composite(solver) ? _patch_states(Q) : Q)

# The plane average along `dim` of the product of the fractions of `species`.
# The product is formed in each patch's `tmp_a` and consumed before the next
# patch's, since equal-extent tiles share that scratch.
_fraction_profile(solver::Solver, species, basis::Symbol, dim::Int) =
    _composite(solver) ?
        _composite_profile((ps, i) -> _fraction_product!(ps, species, basis), solver, dim) :
        plane_profile(solver, _fraction_product!(sole_patch(solver), species, basis), dim)

function _fraction_product!(solver::PatchSolver, species, basis::Symbol)
    out, Y = solver.tmp_a, solver.Y
    nodes = interior(solver.decomp)
    if basis === :mass
        _fraction_product!(out, (sp, I) -> Y[sp][I], species, nodes)
    else
        eos, n_species = solver.eos, solver.equations.n_species
        _fraction_product!(out, (sp, I) -> mole_fraction(eos, sp, Y, I, n_species),
                           species, nodes)
    end
    return out
end
function _fraction_product!(out, fraction::F, species, nodes) where {F}
    @inbounds for I in nodes
        out[I] = prod(sp -> fraction(sp, I), species)
    end
    return out
end

"""
    molecular_mixing(solver, Q; dim=1, species=(1, 2), basis=:mole) -> Float64

Youngs' molecular mixing fraction θ = ∫⟨X_a X_b⟩ dx / ∫⟨X_a⟩⟨X_b⟩ dx along
`dim`, with X the mole fraction, or the mass fraction under `basis = :mass`;
see [`mix_width`](@ref) for the two. A value of 0 denotes interleaved but
unmixed fluids, and a value of 1 denotes uniform composition across the layer.
The result is 0 when the denominator is not positive, which is the case where
the two species overlap nowhere. Every rank in `solver.comm` must call this
function.

Calls [`refresh_primitives!`](@ref) before evaluating the diagnostic, including
when invoked from a `run!` callback, and overwrites `solver.tmp_a` as scratch.
On a refined or patched solver the plane averages are the composite ones at the
root's stations.
"""
function molecular_mixing(solver::Solver, Q; dim::Int=1, species=(1, 2),
                          basis::Symbol=:mole)
    _check_mixing_arguments(solver, species, basis)
    _refresh_for_mixing!(solver, Q)
    a, b = species
    num = _fraction_profile(solver, (a, b), basis, dim)
    Xa = _fraction_profile(solver, (a,), basis, dim)
    Xb = _fraction_profile(solver, (b,), basis, dim)
    dx = profile_spacing(solver, dim)
    den = sum(Xa .* Xb .* dx)
    return den > 0 ? sum(num .* dx) / den : 0.0
end

"""
    species_pdf(solver, sp; nbins=32) -> (centers, pdf)

Volume-weighted probability density of mass fraction Y_sp over the whole domain,
on `nbins` uniform bins of [0, 1]. Its normalization gives
`sum(pdf) * binwidth == 1`. Peaks at 0 and 1 indicate separated fluids, whereas
an interior distribution indicates mixed compositions. Every rank in
`solver.comm` must call this function.

This method reads `solver.Y` directly and does not accept `Q`; call
[`refresh_primitives!`](@ref) first when current primitive fields are not
otherwise guaranteed, including from a `run!` callback. On a multi-patch or
refined solver it reads every held patch's `Y` and applies the covered
masks, the composite quadrature.
"""
function species_pdf(solver::Solver, sp::Int; nbins::Int=32)
    bins = zeros(nbins)
    if _composite(solver)
        for p in getfield(solver, :patches)
            _pdf_accumulate!(bins, PatchSolver(solver, p), sp, true)
        end
    else
        _pdf_accumulate!(bins, sole_patch(solver), sp, false)
    end
    bins = MPI.Allreduce(bins, +, solver.comm)
    width = 1 / nbins
    total = sum(bins)
    total > 0 && (bins ./= total * width)
    return ([(b - 0.5) * width for b in 1:nbins], bins)
end

function _pdf_accumulate!(bins::Vector{Float64}, solver::PatchSolver, sp::Int,
                          masked::Bool)
    nbins = length(bins)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    dV = cell_measure(solver)
    Y = solver.Y[sp]
    covered = solver.amr.covered
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        I = CartesianIndex(i + o1, j + o2, k + o3)
        w = quad_weight(solver, 1, i) * quad_weight(solver, 2, j) *
            quad_weight(solver, 3, k) * dV / solver.inv_J[I]
        if masked
            m = covered[I]
            m == 0 || (w *= uncovered_fraction(m))
        end
        b = clamp(1 + floor(Int, Y[I] * nbins), 1, nbins)
        bins[b] += w
    end
    return bins
end

"""
    tke_profile(solver, Q; dim=1) -> Vector{Float64}

Favre-averaged turbulent kinetic energy ⟨ρ|u − ũ|²⟩ / (2⟨ρ⟩) as a profile along
`dim`, where ũ is the Favre (density-weighted) plane mean. Subtracting the plane
mean removes the bulk translation of the interface and retains velocity
fluctuations associated with the instability. The means are taken of the stored
velocity components, which on a cylindrical or spherical grid are the components
along the local basis vectors. A uniform translation across the axis varies with
θ in those components, so an average that includes θ counts it as turbulence.
The profile has length
`n_global[dim]` and is the same on every rank. Every rank in the plane-average
communicators must call this function.

Calls [`refresh_primitives!`](@ref) before evaluating the diagnostic, and
overwrites `solver.tmp_a` as scratch.

On a refined or patched solver the Favre
means are the composite plane averages at the root's stations, and a finer
patch's node reads the mean of the root station its plane coincides with.
Each patch fills its `tmp_a` in turn. Every rank in `solver.comm` must call this
function.
"""
function tke_profile(solver::Solver, Q; dim::Int=1)
    _composite(solver) && return _composite_tke_profile(solver, _patch_states(Q); dim)
    refresh_primitives!(solver, Q)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    ρ = solver.rho
    vel = (solver.u, solver.v, solver.w)
    tmp = solver.tmp_a
    # Favre mean of each velocity component: ũ = ⟨ρu⟩/⟨ρ⟩.
    ρbar = plane_profile(solver, ρ, dim)
    favre = ntuple(3) do c
        @inbounds for idx in eachindex(tmp)
            tmp[idx] = ρ[idx] * vel[c][idx]
        end
        plane_profile(solver, tmp, dim) ./ ρbar
    end
    off = decomp.offset[dim]
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        I = CartesianIndex(i + o1, j + o2, k + o3)
        g = off + (dim == 1 ? i : dim == 2 ? j : k)
        s = 0.0
        for c in 1:3
            du = vel[c][I] - favre[c][g]
            s += du * du
        end
        tmp[I] = ρ[I] * s
    end
    return plane_profile(solver, tmp, dim) ./ (2 .* ρbar)
end

function _composite_tke_profile(solver::Solver, states; dim::Int=1)
    refresh_primitives!(solver, states)
    ρbar = _composite_profile((ps, i) -> ps.rho, solver, dim)
    favre = ntuple(3) do c
        function momentum(ps, i)
            tmp = ps.tmp_a
            ρ = ps.rho
            vel = (ps.u, ps.v, ps.w)[c]
            @inbounds for idx in eachindex(tmp)
                tmp[idx] = ρ[idx] * vel[idx]
            end
            return tmp
        end
        _composite_profile(momentum, solver, dim) ./ ρbar
    end
    function fluctuation(ps, i)
        decomp = ps.decomp
        o1, o2, o3 = decomp.n_halo_d
        nx, ny, nz = decomp.n_local
        ρ = ps.rho
        vel = (ps.u, ps.v, ps.w)
        tmp = ps.tmp_a
        stride = 3^ps.patch.level
        base = ps.patch.region.offset[dim] + decomp.offset[dim]
        @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
            I = CartesianIndex(i + o1, j + o2, k + o3)
            m = base + (dim == 1 ? i : dim == 2 ? j : k)
            # Only coincident planes enter the average; the others take
            # any finite value.
            g = (m - 1) % stride == 0 ? (m - 1) ÷ stride + 1 : 1
            s = 0.0
            for c in 1:3
                du = vel[c][I] - favre[c][g]
                s += du * du
            end
            tmp[I] = ρ[I] * s
        end
        return tmp
    end
    return _composite_profile(fluctuation, solver, dim) ./ (2 .* ρbar)
end

"""
    turbulent_kinetic_energy(solver, Q; dim=1) -> Float64

Average of [`tke_profile`](@ref) along `dim` weighted by `profile_spacing`, so
one number for the whole layer. Every rank participating in `tke_profile` must
call this function. It inherits that function's primitive refresh and use of
`solver.tmp_a` as scratch. On a refined or patched solver it is the composite
form.
"""
function turbulent_kinetic_energy(solver::Solver, Q; dim::Int=1)
    k = tke_profile(solver, Q; dim=dim)
    dx = profile_spacing(solver, dim)
    return sum(k .* dx) / sum(dx)
end

"""
    dissipation_rate(solver, Q) -> Float64

Volume-averaged resolved dissipation ⟨τ_ij ∂u_i/∂x_j⟩ / ⟨ρ⟩, with τ built from
the total viscosity: local molecular μ plus the artificial μ\\* and β\\*. The
artificial terms represent the subgrid model in this scheme and can dominate
the energy sink at a shock; they are therefore included in the reported rate.
The dissipation of the state filter is not included. It acts between steps, has no
stress, and on a coarse grid is often the largest sink, so the decay of the
kinetic energy can exceed the reported rate by a wide margin.

Calls `compute_primitives_and_gradients!` and `compute_artificial!`, so
the result is independent of the current RK stage. This requires one additional
gradient pass, so the diagnostic is intended for periodic, not per-step,
evaluation. Those two passes overwrite `solver.grad_u` and the sensor and
scratch fields, and the integrand is then accumulated into `solver.tmp_b`;
`compute_rhs!` rebuilds all of them at the next stage. The artificial
coefficient arrays are restored to the values the integrator left, so calling
this between steps does not change the next timestep or a regrid decision.
Every rank in `solver.comm` must call this function.

On a refined or patched solver each held patch
takes its gradient and artificial passes in turn (its shared scratch is
consumed before the next patch's), the integrand is accumulated under the
covered masks, and both integrals reduce once over `solver.comm`. The
gradients read each patch's ghost and shell nodes, so the state must be as
`run!` leaves it after a step, shells imposed and shared planes exchanged
([`sync_patches!`](@ref), [`sync_levels!`](@ref)); a state that has only been
initialized needs those first. Every patch's artificial coefficient arrays are
restored to the values the integrator left. On a refined level of several
tiles μ\\* and β\\* are those the level's right-hand side computes over the
whole level, which differ from a tile's own within a few nodes of a face
shared with another tile.
"""
function dissipation_rate(solver::Solver, Q)
    _composite(solver) && return _composite_dissipation_rate(solver, _patch_states(Q))
    _validate_transport_state!(solver, Q)
    red = preserving_artificial(solver) do
        compute_primitives_and_gradients!(solver, Q)
        compute_artificial!(solver, Q)
        decomp = solver.decomp
        o1, o2, o3 = decomp.n_halo_d
        nx, ny, nz = decomp.n_local
        grad_u = solver.grad_u
        diss = solver.tmp_b
        fill!(diss, 0)
        @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
            I = CartesianIndex(i + o1, j + o2, k + o3)
            mu0 = transport_at(solver.transport, solver.eos, solver.T_ion,
                               solver.rho, solver.cp_mix, solver.field_tuples.Y, I).mu
            μ = mu0 + solver.mu_art[I]
            β = solver.beta_art[I]
            divu = grad_u[1, 1][I] + grad_u[2, 2][I] + grad_u[3, 3][I]
            acc = 0.0
            for b in 1:3, a in 1:3
                τ = μ * (grad_u[a, b][I] + grad_u[b, a][I]) +
                    (a == b ? (β - 2μ / 3) * divu : 0.0)
                acc += τ * grad_u[a, b][I]
            end
            diss[I] = acc
        end
        # One collective, not two: both integrals are sums over the same rank
        # set, and this is called once per diagnostic output on every rank.
        MPI.Allreduce([_local_volume_integral(solver, diss, false),
                       _local_volume_integral(solver, solver.rho, false)], +,
                      solver.comm)
    end
    return red[1] / red[2]
end

function _composite_dissipation_rate(solver::Solver, states)
    _validate_transport_state!(solver, states)
    acc = zeros(2)
    preserving_artificial(solver) do
        held = _output_level_artificial!(solver, states)
        for (li, (ps, Q)) in enumerate(eachpatch(solver, states))
            compute_primitives_and_gradients!(ps, Q)
            _output_artificial!(ps, Q, get(held, li, nothing))
            decomp = ps.decomp
            o1, o2, o3 = decomp.n_halo_d
            nx, ny, nz = decomp.n_local
            grad_u = ps.grad_u
            diss = ps.tmp_b
            fill!(diss, 0)
            @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
                I = CartesianIndex(i + o1, j + o2, k + o3)
                mu0 = transport_at(ps.transport, ps.eos, ps.T_ion,
                                   ps.rho, ps.cp_mix, ps.field_tuples.Y, I).mu
                μ = mu0 + ps.mu_art[I]
                β = ps.beta_art[I]
                divu = grad_u[1, 1][I] + grad_u[2, 2][I] + grad_u[3, 3][I]
                s = 0.0
                for b in 1:3, a in 1:3
                    τ = μ * (grad_u[a, b][I] + grad_u[b, a][I]) +
                        (a == b ? (β - 2μ / 3) * divu : 0.0)
                    s += τ * grad_u[a, b][I]
                end
                diss[I] = s
            end
            acc[1] += _local_volume_integral(ps, diss, true)
            acc[2] += _local_volume_integral(ps, ps.rho, true)
        end
    end
    red = MPI.Allreduce(acc, +, solver.comm)
    return red[1] / red[2]
end
