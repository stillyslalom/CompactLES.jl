# Checkpointing the refinement hierarchy: the record a checkpoint carries
# beyond the root's state, and the restart that rebuilds the level-1 tile set
# from it. The two checkpoint formats (the per-rank files of src/io/io.jl and the
# shared HDF5 file of the extension) store the record differently and share
# everything else here.
#
# --- What the record holds ----------------------------------------------------
#
# Per refined level, the tile layout: the tile regions in the parent level's
# node space, which is what `_regrid_tiles!` derives a level from, and the
# stored owner ranges, which are the authority across regrids
# (`Level.owners`). Then the regrid state: the step of the last check
# (`RegridSpec.last_step`, so the cadence continues), the check count and the
# per-tile creation record (`checks`, `created`, which the lifetime and the
# hold band read), and the rebalance streak. The tag thresholds, the buffer and
# the interval are configuration the solver constructor supplies, recorded for
# provenance and not restored; the tile edge is recorded and checked, since a
# layout on one lattice cannot be placed on another, and so is the lattice
# each level's regrid has subdivided it to, which is restored. Last, what the
# positivity guard of the coarse-fine coupling has held back (`HeldCorrections`),
# which the restored state is still owed.
#
# --- Restart on any rank count ------------------------------------------------
#
# A restart rebuilds level 1 from the layout when it differs from the solver's
# (or when the ownership does, on the writing rank count), all tiles fresh and
# their state read from the file afterwards, so no carry-over or migration
# arises. On the rank count that wrote the file the stored ownership is
# restored: the same tiles on the same rank ranges are the same
# decompositions, and the run then continues bit for bit. On another rank
# count the level is partitioned afresh by `_tile_owners`, a different
# decomposition of the same tiles, and the continuation agrees to round-off,
# the tier a subset-owned tile already holds against the serial answer. In a
# regridded hierarchy of more than two levels every level is rebuilt from the
# record the same way, top-down (`_restore_levels!`); in a static one a level
# below the first cannot be rebuilt, so its layout must be the solver's own,
# and the constructor's `refine` keyword supplies it.
#
# Every decision here is derived from the record, which is identical on every
# rank (broadcast from rank 0 at the write, read by every rank at the load and
# compared across them by `_check_one_record`), so the collective communicator
# splits inside `_replace_level!` are reached by every rank with the same
# arguments.

"""
    LevelRecord

One refined level's layout as a checkpoint records it: the tile regions in
the parent level's node space and the owner rank range of each, in the
level's communicator.
"""
struct LevelRecord
    regions::Vector{BlockRegion}
    owners::Vector{UnitRange{Int}}
end

"""
    HierarchyRecord

What a checkpoint carries of the refinement hierarchy beyond the root's
state: the rank count of the writing run, one [`LevelRecord`](@ref) per
refined level, and the regrid state (`tile`, the lattice edge per
dimension, `interval`, `threshold` and `buffer` for provenance and the tile
check; `last_step`, `checks`, the per-tile `created` record aligned with the
levels' regions in level order, `streak`, `imbalance` and `edges`, each
refined level's lattice edges, restored onto the `RegridSpec`), and `held`, the
corrections held back under each parent level (`HeldCorrections`).
`tile` is −1 along every dimension when the writing run had no `RegridSpec`, and
`edges` is then empty. Built by
[`hierarchy_record`](@ref) and consumed by [`restore_hierarchy!`](@ref).
"""
struct HierarchyRecord
    np::Int
    levels::Vector{LevelRecord}
    tile::NTuple{3,Int}
    interval::Int
    threshold::Float64
    buffer::Int
    last_step::Int
    checks::Int
    created::Vector{Int}
    streak::Int
    imbalance::Float64
    edges::Vector{NTuple{3,Int}}
    held::Vector{HeldCorrections}
end

"""
    hierarchy_record(solver) -> HierarchyRecord

The [`HierarchyRecord`](@ref) of `solver`'s current hierarchy, identical on
every rank: rank 0 assembles it, since the level subsets are prefixes of the
rank list and rank 0 therefore holds every level's layout and what each has
held back, and broadcasts it over the run's communicator. Collective.
"""
function hierarchy_record(solver::Solver)
    comm = getfield(solver, :comm)
    rec = nothing
    if MPI.Comm_rank(comm) == 0
        levels = getfield(solver, :levels)
        spec = getfield(solver, :regrid)
        recs = [LevelRecord([lt.region for lt in lev.transfers], copy(lev.owners))
                for lev in levels[2:end]]
        created = spec === nothing ? Int[] :
                  [get(_created(spec, ℓ), r, 0) for ℓ in eachindex(recs)
                   for r in recs[ℓ].regions]
        held = _bank_held(solver)
        rec = spec === nothing ?
              HierarchyRecord(MPI.Comm_size(comm), recs, (-1, -1, -1), 0, 0.0, 0, 0, 0,
                              created, 0, 1.0, NTuple{3,Int}[], held) :
              HierarchyRecord(MPI.Comm_size(comm), recs, spec.tile, spec.interval,
                              Float64(spec.threshold), spec.buffer, spec.last_step,
                              spec.checks, created, spec.streak, spec.imbalance,
                              [_level_edges(spec, ℓ) for ℓ in eachindex(recs)], held)
    end
    return MPI.bcast(rec, comm; root=0)
end

# Flat integer and float images of a record, the form the per-rank checkpoint
# stores; the HDF5 checkpoint stores the same fields as named datasets.
function _record_image(rec::HierarchyRecord)
    ints = Int64[rec.np, length(rec.levels), rec.tile..., rec.interval, rec.buffer,
                 rec.last_step, rec.checks, rec.streak, length(rec.created)]
    floats = Float64[rec.threshold, rec.imbalance]
    append!(ints, rec.created)
    for lev in rec.levels
        push!(ints, length(lev.regions))
        for r in lev.regions
            append!(ints, r.offset)
            append!(ints, r.extent)
        end
        for o in lev.owners
            push!(ints, first(o), last(o))
        end
    end
    push!(ints, length(rec.edges))
    for e in rec.edges
        append!(ints, e)
    end
    push!(ints, length(rec.held))
    for h in rec.held
        push!(ints, h.n_cons, length(h.lines))
        for line in h.lines
            append!(ints, line)
        end
        append!(floats, h.values)
    end
    return ints, floats
end

function _record_from_image(ints::AbstractVector{<:Integer},
                            floats::AbstractVector{<:Real})
    pos = Ref(0)
    next!() = (pos[] += 1; Int(ints[pos[]]))
    np = next!()
    nlev = next!()
    tile = (next!(), next!(), next!())
    interval = next!()
    buffer = next!()
    last_step = next!()
    checks = next!()
    streak = next!()
    created = [next!() for _ in 1:next!()]
    levels = LevelRecord[]
    for _ in 1:nlev
        n = next!()
        regions = [BlockRegion((next!(), next!(), next!()),
                               (next!(), next!(), next!())) for _ in 1:n]
        owners = [(lo = next!(); hi = next!(); lo:hi) for _ in 1:n]
        push!(levels, LevelRecord(regions, owners))
    end
    edges = [(next!(), next!(), next!()) for _ in 1:next!()]
    at = 2      # behind the threshold and the imbalance
    held = map(1:next!()) do _
        n_cons, n = next!(), next!()
        lines = HeldLine[ntuple(_ -> next!(), 6) for _ in 1:n]
        values = Float64[floats[at+m] for m in 1:n*n_cons]
        at += n * n_cons
        HeldCorrections(n_cons, lines, values)
    end
    pos[] == length(ints) ||
        error("hierarchy record: $(length(ints)) words where $(pos[]) were read")
    at == length(floats) ||
        error("hierarchy record: $(length(floats)) real values where $at were read")
    return HierarchyRecord(np, levels, tile, interval, Float64(floats[1]), buffer,
                           last_step, checks, created, streak, Float64(floats[2]), edges,
                           held)
end

# A checkpoint of a patch layout serves the refinement hierarchy: one root
# patch and its levels. The same-level slab layout (`patch_grid`) has no
# checkpoint yet.
function _check_hierarchy_layout(solver::Solver, name::AbstractString)
    length(getfield(solver, :patch_regions)) == 1 ||
        error("$name: a same-level patch layout (patch_grid) has no checkpoint; " *
              "a checkpoint serves the refinement hierarchy")
    return solver
end

"""
    restore_hierarchy!(solver, states, rec, source)

Bring `solver`'s hierarchy to the one `rec` records, resizing `states` (the
vector aligned with `solver.patches`) with it, and restore the regrid state
onto the solver's `RegridSpec` and the corrections held back
(`_install_held!`). `source` names the file in error messages.

Level 1 is rebuilt through `_replace_level!` when its tile regions differ
from the solver's, or when the rank count is the one that wrote `rec` and
the stored ownership differs; the rebuilt tiles are fresh, and the caller
reads their state from the checkpoint afterwards. Rebuilding requires a
`RegridSpec` (the schemes a fresh tile is planned with live there) with the
recorded tile edge. A regridded hierarchy of more than two levels rebuilds
each level the same way, top-down, a level also when its parent was
rebuilt; in a static hierarchy every level below the first must already
match. A layout that cannot be restored raises on every rank. Collective over
the run.
"""
function restore_hierarchy!(solver::Solver, states::AbstractVector,
                            rec::HierarchyRecord, source::AbstractString)
    levels = getfield(solver, :levels)
    spec = getfield(solver, :regrid)
    comm = getfield(solver, :comm)
    _check_one_record(rec, source, comm)
    _check_held(rec, solver.equations.n_cons, source)
    # What the solver holds back is another state's, and a level replaced below
    # would count it as dropped.
    _forget_held!(solver)
    length(rec.levels) == length(levels) - 1 ||
        error("refinement mismatch: $source records $(length(rec.levels)) refined " *
              "level(s) and this solver has $(length(levels) - 1)")
    same_np = rec.np == MPI.Comm_size(comm)
    # Every level of a regridded hierarchy deeper than two is rebuilt from
    # the record, top-down.
    regridded = spec !== nothing && length(levels) > 2
    if regridded
        spec.tile == rec.tile ||
            error("tile mismatch: $source was written with tile = $(rec.tile) " *
                  "and this solver has tile = $(spec.tile); a layout on one " *
                  "lattice cannot be placed on another")
        _restore_levels!(solver, states, rec, same_np, source)
    end
    # A static level: nothing can rebuild it, so the solver must have been
    # built with its regions. A rank outside the parent's subset holds no
    # transfer to compare, so the verdict is reduced: it would otherwise go on
    # to the collectives after the restore alone.
    if !regridded && length(rec.levels) > 1
        _reduced_step(comm, "match the static levels to $source") do
            for ℓ in 2:length(rec.levels)
                lev = levels[ℓ + 1]
                isempty(lev.transfers) && continue
                current = [lt.region for lt in lev.transfers]
                current == rec.levels[ℓ].regions ||
                    error("level $ℓ layout mismatch: $source records the regions " *
                          "$(rec.levels[ℓ].regions) and this solver was built with " *
                          "$current; a level below the first is static, so build " *
                          "the solver with the regions the checkpoint records")
            end
        end
    end
    if !isempty(rec.levels) && !regridded
        lev = levels[2]
        want = rec.levels[1]
        current = [lt.region for lt in lev.transfers]
        if current != want.regions || (same_np && lev.owners != want.owners)
            length(levels) == 2 ||
                error("level 1 layout mismatch: $source records the regions " *
                      "$(want.regions) and this solver was built with $current; " *
                      "a hierarchy of more than two levels is static, so build " *
                      "the solver with the regions the checkpoint records")
            spec === nothing &&
                error("level 1 layout mismatch: $source records the regions " *
                      "$(want.regions) and this solver was built with $current; " *
                      "a solver without regridding cannot rebuild its level, so " *
                      "build it with refine set to the recorded region, or with " *
                      "regrid_interval > 0 and the recorded tile")
            spec.tile == rec.tile ||
                error("tile mismatch: $source was written with tile = $(rec.tile) " *
                      "and this solver has tile = $(spec.tile); a layout on one " *
                      "lattice cannot be placed on another")
            _replace_level!(solver, states, want.regions,
                            same_np ? want.owners : nothing)
        end
    end
    if spec !== nothing
        spec.last_step = rec.last_step
        spec.checks = rec.checks
        spec.streak = rec.streak
        spec.imbalance = rec.imbalance
        # The lattice each level's regrid had subdivided to, which the next
        # check's choice of lattice starts from.
        empty!(spec.edges)
        append!(spec.edges, rec.edges)
        # The busy-time marks are wall-clock readings of the writing process;
        # the interval measured at the next check starts here.
        spec.wall_mark = solver.wall_total
        spec.wait_mark = solver.wait_total
        spec.wall_regrid = 0.0
        # A file written without regridding records no creation check; its
        # tiles date from check 0, as at setup.
        created = rec.created
        n_tiles = sum(length(lr.regions) for lr in rec.levels; init=0)
        isempty(created) || length(created) == n_tiles ||
            error("hierarchy record: $(length(created)) creation checks for " *
                  "$n_tiles tiles")
        empty!(_created(spec, 1))
        at = 0
        for ℓ in eachindex(rec.levels)
            ℓ <= length(spec.created) || break
            record = _created(spec, ℓ)
            empty!(record)
            for r in rec.levels[ℓ].regions
                at += 1
                record[r] = isempty(created) ? 0 : created[at]
            end
        end
    end
    # Named by grid nodes and placed by the restored layout, whichever ranks
    # hold it.
    return _install_held!(solver, rec.held)
end

# Every rank must hold the same record: the communicator splits of the restore
# are derived from it, and ranks that read different ones, from files of two
# saves of one step or from a damaged file, would wait on each other there.
function _check_one_record(rec::HierarchyRecord, source::AbstractString, comm::MPI.Comm)
    ints, floats = _record_image(rec)
    # Folded over every word, since `hash` of a long array reads a part of it.
    digest = foldl((h, x) -> hash(x, h), floats; init=foldl((h, x) -> hash(x, h), ints;
                                                            init=UInt64(0)))
    MPI.Allreduce(digest, min, comm) == MPI.Allreduce(digest, max, comm) ||
        error("mixed checkpoint set: the hierarchy record of $source is not the " *
              "one another rank read, so the files were written by different " *
              "saves or one of them is damaged")
    return rec
end

# A shared file holds the lines held back and their values as separate tables. Rank 0
# alone reads them in `_install_held!`, where a shape that does not fit would leave
# the other ranks waiting, so each rank checks the record, which is the same on all.
function _check_held(rec::HierarchyRecord, n_cons::Int, source::AbstractString)
    length(rec.held) == length(rec.levels) &&
        all(h -> h.n_cons == n_cons && length(h.values) == n_cons * length(h.lines),
            rec.held) ||
        error("hierarchy record: the held-back corrections of $source do not have " *
              "$n_cons values a line on each of $(length(rec.levels)) parent level(s)")
    return rec
end

# Rebuild level 1 over `regions` (root node space) with the owner ranges
# `owners`, or with a fresh partition when `owners` is `nothing`, every tile
# fresh and its state zero. The shape of `_regrid_tiles!` without the tag
# decision, the carry and the migration: the current tiles are dropped
# (their last restriction is not taken, since the root's state is about to be
# replaced as well), the level and tile communicators are split afresh, and
# the covered mask and the geometry follow. `states` is resized with the
# patch vector. Collective over the run: `regions` and `owners` are the same
# on every rank.
function _replace_level!(solver::Solver{T}, states::AbstractVector,
                         regions::Vector{BlockRegion},
                         stored_owners::Union{Nothing,Vector{UnitRange{Int}}}) where {T}
    spec = getfield(solver, :regrid)
    schemes = getfield(solver, :schemes)
    levels = getfield(solver, :levels)
    patches = getfield(solver, :patches)
    lev = levels[2]
    root = patches[1]
    n_global = solver.n_global
    active = ntuple(d -> n_global[d] > 1, 3)
    root_lc = levels[1].level_comm
    old_lc = lev.level_comm
    n_cons = solver.equations.n_cons
    !_tiled(spec.tile) && length(regions) != 1 &&
        error("restart: the checkpoint records $(length(regions)) tiles on level " *
              "1 and this solver refines one box (tile = 0)")
    boundaries = _region_boundaries(solver, regions, 1)
    folds = _region_folds(solver, boundaries)
    period = _level_period(solver, 0)
    for (r, bnd) in zip(regions, boundaries)
        _covered_by(_buffered(r, active, spec.margin, bnd), [root.region], period) ||
            error("restart: the recorded region $r is not nested $(spec.margin) " *
                  "root nodes inside the domain")
    end
    if stored_owners === nothing
        owners, np_new = _tile_owners(regions, active, root_lc.size;
                                      whole=_tiled(spec.tile))
    else
        length(stored_owners) == length(regions) ||
            error("restart: $(length(stored_owners)) owner ranges for " *
                  "$(length(regions)) tiles")
        owners = stored_owners
        np_new = maximum(last, owners; init=-1) + 1
        np_new <= root_lc.size ||
            error("restart: the recorded ownership reaches rank $(np_new - 1) " *
                  "of $(root_lc.size)")
    end
    # The dropped tiles' decompositions, freed after the swap; the old
    # transfers' chains go with them. Every rank drops the whole level.
    dropped_decomps = [patches[li].decomp for li in lev.patches]
    free_tile_group!(lev.group)
    resized = np_new != old_lc.size
    resized && free_level_comm!(old_lc)
    new_lc = resized ? split_level_comm(root_lc, np_new) : old_lc
    group = new_lc.owned ? split_tile_comm(new_lc, owners) : absent_tile_group()
    held = [ti for ti in eachindex(regions) if owners[ti] == group.ranks]
    faces = _tile_faces(regions, period)
    ws_pool = [p.rhs_workspace for p in patches]
    local_of = zeros(Int, length(regions))
    indices = [k + 1 for k in eachindex(held)]
    for (k, ti) in enumerate(held)
        local_of[ti] = k + 1
    end
    # Every tile is fresh: on the host through `_build_fine_patch`, on a
    # device backend as stacked storage (construction.jl).
    new_patches, stacks = _build_level_patches(T, regions, held, faces, active,
                                               root.h, spec.n_halo, group.comm,
                                               schemes.deriv, schemes.filt, spec.smoo,
                                               solver.art.smoother,
                                               schemes.interface_rhs, spec.backend,
                                               ws_pool, solver.equations.n_species,
                                               n_cons,
                                               _grad_Q_columns(solver),
                                               1, 1, spec.tile;
                                               interface_divergence=
                                                   schemes.interface_divergence,
                                               gradient_ring=_gradient_ring_built(solver),
                                               ghost_fluxes=_ghost_fluxes_built(solver),
                                               ring=_ring_detector(solver),
                                               boundaries, bcs=root.bcs,
                                               root_folds=root.folds,
                                               n_sensed=_sensed_field_count(solver,
                                                                            spec.tile))
    restriction = schemes.level_restriction
    fine_decomp(ti) = local_of[ti] == 0 ? nothing : new_patches[local_of[ti] - 1].decomp
    transfers = LevelTransfer{T}[build_level_transfer(
        T, tr, active, spec.n_halo, [root.region], [1], local_of[ti], restriction,
        n_cons, getfield(solver, :subcycle), fine_decomp(ti),
        root_lc.comm, length(owners[ti]), faces[ti];
        interpolation_order=schemes.level_interpolation_order,
        gradient_deriv=_gradient_ring_built(solver) ? schemes.deriv : nothing,
        parent_h=root.h, boundary=boundaries[ti], folded=folds[ti], period)
        for (ti, tr) in enumerate(regions)]
    coupling = build_level_coupling(T, root_lc.comm, transfers, [root.region],
                                    Union{Nothing,Decomp{T}}[root.decomp],
                                    Union{Nothing,Decomp{T}}[fine_decomp(ti)
                                                             for ti in eachindex(regions)])
    resize!(patches, 1 + length(held))
    resize!(states, 1 + length(held))
    stacked = Set(li for st in stacks for li in st.members)
    for (k, p) in enumerate(new_patches)
        patches[k + 1] = p
        k + 1 in stacked || (states[k + 1] = _state_like(p.rho, n_cons))
    end
    for st in stacks
        _stacked_states!(states, st, n_cons)
    end
    if new_lc.owned
        fine_regions = [_fine_region(tr, active, fo) for (tr, fo) in zip(regions, folds)]
        records = _level_records(T, new_lc.comm, fine_regions, held, indices,
                                 Decomp{T}[p.decomp for p in new_patches], n_cons,
                                 _level_period(solver, 1))
        levels[2] = Level{T}(1, new_lc, owners, group, held, indices, transfers,
                             records; stacks, coupling)
    else
        levels[2] = Level{T}(1, new_lc, owners, group, held, indices, transfers;
                             stacks, coupling)
    end
    _fill_covered!(root, regions, period)
    for li in indices
        init_geometry!(PatchSolver(solver, patches[li]))
    end
    for old_lt in lev.transfers
        free_transfer_decomps!(old_lt)
    end
    for decomp in dropped_decomps
        free_communicators!(decomp)
    end
    return solver
end

# Rebuild the refined levels of a regridded hierarchy of more than two
# levels to the record, top-down: a level whose regions differ, whose stored
# ownership differs on the writing rank count, or whose parent was rebuilt is
# replaced by fresh tiles (`_swap_level!` without initialization; the caller
# reads their state from the checkpoint). Rank 0, which belongs to every level
# holding a tile, takes each decision and broadcasts it. Collective over the
# run.
function _restore_levels!(solver::Solver, states::AbstractVector,
                          rec::HierarchyRecord, same_np::Bool,
                          source::AbstractString)
    levels = getfield(solver, :levels)
    comm = getfield(solver, :comm)
    active = ntuple(d -> solver.n_global[d] > 1, 3)
    rebuilt = false
    resplit = false
    for ℓ in 1:length(levels)-1
        decision = _reduced_step(comm, "place level $ℓ of $source") do
            MPI.Comm_rank(comm) == 0 || return nothing
            _restore_decision(levels, rec.levels[ℓ], ℓ, active, rebuilt, same_np, source)
        end
        decision = MPI.bcast(decision, comm; root=0)
        decision = decision::LevelDecision
        if decision.changed
            resplit = _swap_level!(solver, states, nothing, ℓ, decision, resplit,
                                   false)
            rebuilt = true
        else
            rebuilt = false
            resplit = false
        end
    end
    return solver
end

# Rank 0's decision on refined level ℓ: unchanged, or rebuilt over the regions
# `want` records with their owners.
function _restore_decision(levels, want::LevelRecord, ℓ::Int, active, rebuilt::Bool,
                           same_np::Bool, source::AbstractString)
    lev = levels[ℓ + 1]
    current = [lt.region for lt in lev.transfers]
    rebuilt || current != want.regions || (same_np && lev.owners != want.owners) ||
        return LevelDecision((0, 0, 0))
    parent_np = levels[ℓ].level_comm.size
    n = length(want.regions)
    n > 0 && parent_np == 0 &&
        error("restart: $source records $n tiles on level $ℓ, whose parent holds none")
    if same_np
        owners = want.owners
        np_new = maximum(last, owners; init=-1) + 1
    else
        owners, np_new = _tile_owners(want.regions, active, parent_np)
    end
    np_new > parent_np &&
        error("restart: the recorded ownership of level $ℓ reaches rank " *
              "$(np_new - 1) of $parent_np")
    # The lattice edges are the regrid's; a restart reads none.
    return LevelDecision(true, (0, 0, 0), want.regions, owners, np_new,
                         lev.level_comm.size, zeros(Int, n), fill(false, n),
                         Dict{BlockRegion,Int}(), nothing)
end

# This rank's tiles of the refined levels, as `(level, tile, patch index)`
# triples in the order the patch vector holds them: what a checkpoint writes
# blocks for beyond the root, and what a restart reads them back into.
function _held_tiles(solver::Solver)
    levels = getfield(solver, :levels)
    return [(ℓ - 1, ti, li) for ℓ in 2:length(levels)
            for (li, ti) in zip(levels[ℓ].patches, levels[ℓ].tiles)]
end
