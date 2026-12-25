# Checkpoint / restart: per-rank raw binary files with a small validating
# header. It has no dependencies (no HDF5); restart requires the same
# global grid, decomposition, and conserved layout. Parallel-aware
# postprocessing formats are a separate concern.
#
# --- Header validation -------------------------------------------------------
#
# The payload is a block of conserved components, and nothing in it records what
# those components mean or where the points are, so a restart onto a solver that
# disagrees is not detectable from the payload: it reads cleanly and decodes
# to a different state. The extents and the rank's Cartesian coordinates rule out a
# different decomposition, and the rest of the header rules out the cases they
# do not see. This is the same set the shared-file path records, and
# `type_name`, `global_axis` and `axis_matches` below are shared with it so the
# two cannot drift apart.
#
#   The conserved layout needs the species set, not only `n_cons`. Two species
#   sets of the same size give the same `n_cons`, so only `component_names`
#   separates them, and it covers the momentum and energy slots at the same time.
#
#   The grid needs the coordinates, not the extent. `n_global` alone admits a
#   different domain length, a different origin, and any `Stretch` mapping; the
#   global coordinate vector along each dimension pins all three at once, and is
#   also the only form a `Stretch` can be stored in, being a pair of closures.
#   Every rank writes the whole of it, not its own slice, allowing one file to
#   validate the grid: three vectors of `n_global[d]` doubles against a
#   block of `prod(n_local) * n_cons` values.
#
#   The metric and the EOS are stored by type name. For the metric that is a
#   complete description, the types being singletons. For the EOS it is a coarse
#   check that catches a different model at the same `n_cons`; the configuration
#   record below compares the constants, so two species sets sharing names while
#   differing in their thermodynamic constants are distinguished there.
#
#   The element type is stored by name too. The payload is raw binary, so the
#   element type fixes both the length of the block and the meaning of its
#   bytes; a Float32 block read at Float64 is half the expected length and
#   decodes to unrelated numbers. The reader allocates at `eltype(Q)` and
#   rejects a stored name that disagrees.
#
# --- Mutable run state -------------------------------------------------------
#
# A restart requires more mutable state than `(t, step)`. `run!` also reads
# `solver.cfl`, which a `StepControl` retry lowers and which must persist across
# rollback. The growth cap, rate predictor, and `filter_weight` read `dt_prev`,
# `rate_prev` and `filter_rate_prev`.
#
# The artificial coefficient arrays are state as well. `max_rate` sizes a
# step from the μ*, β*, κ* and D* the previous step's last right-hand side
# left on the patch (`_diffusive_rate`), so a restart from the conserved
# state alone measures its first rate with zero coefficients and takes a first
# step the uninterrupted run would not have; the trajectories then differ by
# one step size, which the nonlinear sensors amplify over the run. The
# checkpoint carries the four arrays beside Q, written only when the
# artificial properties are enabled (they are zero from allocation
# otherwise), with the field count recorded and checked.
#
# Four more parts of a run hold something over steps, and the header or the
# hierarchy record carries each of them:
#
#   The positivity limiter's bounds are a fraction of the initial state's
#   minima (`_positivity_bounds!`), which the restarted state no longer shows.
#
#   The implicit step limits the next step by its error estimate (`dt_limit`)
#   and every later one after a rollback (`dt_cap`).
#
#   The part of a coarse-fine correction the positivity guard held back
#   (reflux.jl) is owed to the state. Its lines are named by grid nodes, so
#   the record places it on any rank count.
#
#   A source may keep something of its own (`_source_state`), as the ablation
#   drive keeps the front that places its refinement band.
#
# The bounds and limits are stored in Float64, which every element type of the
# solver converts to and from exactly. A solver that does not use one (the next
# phase of phases.jl, or a load that allows the difference) leaves it.
#
# The tallies of a run (the failsafe's, the held and dropped corrections, the
# implicit solver's iteration counts, the wall clock) enter no step and are not
# recorded.
#
# The sensor tag
# criterion needs nothing carried: a regrid check computes the coefficients
# and the primitives it reads from the state (`_tag_coefficients!`), and
# every other criterion reads Q.
#
# The checkpoint does not carry the caller's own bookkeeping. Callback schedules
# and a `FieldWriter`'s frame index live outside the solver, and both docstrings
# below say that restoring them is the caller's part.
#
# --- The format word ---------------------------------------------------------
#
# The header is a fixed binary layout, so a field added to it shifts every field
# after it, and a file of another layout would be misread rather than rejected.
# The version word after the magic names the layout, and the reader accepts
# only its own.

const CKPT_MAGIC = 0x434c4553_52434b50      # "CLESRCKP"
const CKPT_VERSION = 8

_ckpt_name(prefix::AbstractString, rank::Int) =
    string(prefix, ".r", lpad(rank, 4, '0'), ".ckpt")

# Strings in a format that has no other framing: a byte length, then the UTF-8
# bytes; a list of them is prefixed by its own count.
function _write_string(io, s::AbstractString)
    b = codeunits(String(s))
    write(io, Int64(length(b)))
    write(io, b)
    return io
end

# A count read back, refused far above any that a checkpoint header holds (its
# longest arrays are entered as digests): a damaged count would otherwise be
# allocated before the read could fail at the end of the file.
function _read_count(io)
    count = Int(read(io, Int64))
    0 <= count <= 1 << 24 || error("damaged file: $count entries in a header list")
    return count
end

_read_string(io) = String(read(io, _read_count(io)))

function _write_strings(io, strings)
    write(io, Int64(length(strings)))
    for s in strings
        _write_string(io, s)
    end
    return io
end

_read_strings(io) = [_read_string(io) for _ in 1:_read_count(io)]

"""
Type name of `x`, the form in which a checkpoint header records a metric or an
equation of state. Both are compared by name, not by value: a metric type
is a singleton and so fully described by its name, while an EOS carries
thermodynamic constants that no serialization contract covers yet.
"""
type_name(x) = string(nameof(typeof(x)))

"""
Global coordinate vector along dimension `d`, covering the whole domain, not
this rank's block. It is identical on every rank, so building it needs no
communication.
"""
global_axis(solver::PatchSolver, d::Int) =
    Float64[global_xcoord(solver, d, i) for i in 1:solver.decomp.n_global[d]]

"""
Whether the coordinate vector `stored` read from a checkpoint and the vector
`mine` rebuilt from a solver describe the same grid, to a relative tolerance of
1e-10. The comparison carries a tolerance because the two come from the same
expression, but a [`Stretch`](@ref) mapping evaluated on a different machine or
Julia version may land a few ulp away, while a different grid differs by orders
of magnitude more than this.
"""
function axis_matches(stored, mine)
    length(stored) == length(mine) || return false
    scale = max(1.0, maximum(abs, mine; init=0.0))
    return maximum(abs.(stored .- mine); init=0.0) <= 1e-10 * scale
end

"""
Number of artificial-coefficient fields a checkpoint of `solver` carries: μ*,
β*, κ* and one D* per species when the artificial properties are enabled,
none otherwise. Shared between the per-rank and shared-file checkpoint paths.
"""
n_art_fields(solver::Union{Solver,PatchSolver}) =
    solver.art.enabled ? 3 + solver.equations.n_species : 0

# The arrays behind those fields, in the order the checkpoint stores them.
art_arrays(solver::PatchSolver) =
    n_art_fields(solver) == 0 ? () :
    (solver.mu_art, solver.beta_art, solver.kappa_art, solver.D_art...)

"""
The interior of the artificial coefficient arrays of one patch, stacked along
a trailing index in the order μ*, β*, κ*, D*_1 .. D*_n (see
`n_art_fields`); empty along that index when the artificial properties are
disabled. The block a checkpoint writes beside the state.
"""
function art_block(solver::PatchSolver)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    arrays = art_arrays(solver)
    block = Array{eltype(solver.rho)}(undef, nx, ny, nz, length(arrays))
    for (c, a) in enumerate(arrays)
        block[:, :, :, c] .= _host_field(view(a, o1+1:o1+nx, o2+1:o2+ny, o3+1:o3+nz))
    end
    return block
end

"""
Write `block`, as `art_block` produced it, onto the interior of the
patch's artificial coefficient arrays. Halos are left untouched; nothing reads
them before the next evaluation rewrites the arrays.
"""
function set_art_block!(solver::PatchSolver, block)
    decomp = solver.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    for (c, a) in enumerate(art_arrays(solver))
        _upload!(view(a, o1+1:o1+nx, o2+1:o2+ny, o3+1:o3+nz), block[:, :, :, c])
    end
    return solver
end

# --- The configuration record ------------------------------------------------
#
# The header checks above identify how the payload is laid out. They do not
# identify the model the state was advanced under: two species sets with the
# same names and different constants pass them, as do a different derivative
# operator, filter, transport model or boundary condition. The configuration
# record compares those. It is a list of `(group, path, value)` entries built
# from the solver's content, one per leaf value, written with every checkpoint
# and compared entry by entry at the load.
#
#   Content, not type identity. A struct is entered as the unqualified name of
#   its type (`nameof`) plus any type parameter that is a value rather than a
#   type, then one entry per field. No module path is recorded, so a type moved
#   into another module or package keeps its record, and old checkpoints stay
#   loadable. A type parameter that is a type (the element type) is left out;
#   the precision has an entry of its own.
#
#   Exact values. A float is entered as its shortest round-trip text, which is
#   exact and does not depend on the session. A numeric array longer than
#   `CONFIG_ARRAY_INLINE` is entered as its size and an FNV-1a digest of the
#   element texts, so a large table costs one entry. `hash` is not used: it is
#   not stable across Julia versions or sessions.
#
#   What cannot be compared. A function, closures included, is entered as
#   `function`, so two different functions compare equal; the coordinates
#   checked above cover a `Stretch`, and nothing covers a user boundary or
#   source function. A mutable object other than an array is entered as
#   `opaque` with its type name unless `_record_fields` names the fields to
#   enter, since its state may change during a run (a `CompositeBC` holds
#   per-face scratch).
#
#   Derived fields. `_record_fields` also drops fields computed from others at
#   construction (an `IdealMixture`'s coefficient vectors, a `Nasa9Mixture`'s
#   interval table, seed values and energy zeros), which would repeat a
#   difference or, where the derivation calls `log`, could differ in the last
#   bit between builds.
#
# The groups divide into two classes. `thermodynamics` (the EOS, its model
# identity, the species order) and `layout` (the equation set, the precision,
# the metric, the grid extent, the stretch) decide what the stored numbers mean,
# so a difference there always refuses the load. `numerics`, `transport`,
# `boundaries` and `sources` decide how the state evolves from here; a
# difference refuses the load unless the caller names the group in `allow`,
# in which case the load goes ahead and reports the difference.
#
# The record is built from data every rank holds identically, and the verdict
# is reduced over the run's communicator, so a mismatch raises on every rank
# and no rank goes on to the collective primitive refresh alone.

const CONFIG_RECORD_VERSION = 1
const CONFIG_STRICT_GROUPS = ("thermodynamics", "layout")
const CONFIG_ALLOWABLE_GROUPS = (:numerics, :transport, :boundaries, :sources)
const CONFIG_ARRAY_INLINE = 64

"""
    ConfigurationRecord

The configuration record a checkpoint carries: the record `version` and three
parallel string vectors, `groups`, `paths` and `values`, one element per entry.
Built by `configuration_record` and compared by `configuration_differences`.
"""
struct ConfigurationRecord
    version::Int
    groups::Vector{String}
    paths::Vector{String}
    values::Vector{String}
end

ConfigurationRecord() =
    ConfigurationRecord(CONFIG_RECORD_VERSION, String[], String[], String[])

function _push_entry!(rec::ConfigurationRecord, group, path, value)
    push!(rec.groups, group)
    push!(rec.paths, path)
    push!(rec.values, value)
    return rec
end

# FNV-1a, 64 bit: a fixed arithmetic definition, so the digest of a given text
# is the same in every session and every Julia version. It identifies content
# in a message and in the HDF5 summary; the load compares the entries.
function _fnv1a64(s::AbstractString)
    h = 0xcbf29ce484222325
    for b in codeunits(s)
        h = (h ⊻ b) * 0x00000100000001b3
    end
    return h
end

_leaf_text(x::AbstractFloat) = repr(x)
_leaf_text(x::Integer) = string(x)
_leaf_text(x::Number) = repr(x)
_leaf_text(x::Symbol) = repr(x)
_leaf_text(x::AbstractString) = repr(String(x))
_leaf_text(x::Char) = repr(x)

_is_leaf(x) = x isa Union{Number,Symbol,AbstractString,Char}

# The name a struct is entered under: the unqualified type name and the value
# parameters (a species-name tuple, a count), never a module path.
function _record_tag(x)
    T = typeof(x)
    values = [repr(p) for p in T.parameters if !(p isa Type || p isa TypeVar)]
    name = string(nameof(T))
    return isempty(values) ? name : name * "{" * join(values, ", ") * "}"
end

"""
    _record_fields(x)

The fields of `x` the configuration record enters, or `nothing` to enter `x`
as opaque. Every field of an immutable struct by default and nothing of a
mutable one; a method narrows the set to a type's primary data or names the
comparable fields of a mutable type.
"""
_record_fields(x) = ismutable(x) ? nothing : fieldnames(typeof(x))
_record_fields(::IdealMixture) = (:sp,)
_record_fields(::Nasa9Mixture) = (:sp, :T_guess, :extrapolate)
_record_fields(::CeaTransport) = (:species, :diffusion, :Lewis)
_record_fields(::CompositeBC) = (:members, :selector)

# Enter `x` under `path` in `group`, and its parts beneath it.
function _record!(rec::ConfigurationRecord, group::String, path::String, x,
                  depth::Int=0)
    depth > 16 && return _push_entry!(rec, group, path, "nested too deeply")
    if x === nothing
        _push_entry!(rec, group, path, "nothing")
    elseif _is_leaf(x)
        _push_entry!(rec, group, path, _leaf_text(x))
    elseif x isa Function
        _push_entry!(rec, group, path, "function")
    elseif x isa Type
        _push_entry!(rec, group, path,
                     "type " * (x isa DataType ? string(nameof(x)) : string(x)))
    elseif x isa AbstractArray && eltype(x) <: Number &&
           length(x) > CONFIG_ARRAY_INLINE
        digest = _fnv1a64(join((_leaf_text(v) for v in x), '\n'))
        _push_entry!(rec, group, path,
                     "array " * join(size(x), "x") * " fnv1a64 " *
                     string(digest; base=16, pad=16))
    elseif x isa Union{Tuple,AbstractArray}
        _push_entry!(rec, group, path, x isa Tuple ? "tuple $(length(x))" :
                                       "array " * join(size(x), "x"))
        for (i, v) in enumerate(x)
            _record!(rec, group, path * "[$i]", v, depth + 1)
        end
    elseif x isa NamedTuple
        _push_entry!(rec, group, path, "named tuple")
        for (k, v) in pairs(x)
            _record!(rec, group, path * ".$k", v, depth + 1)
        end
    else
        fields = x isa Union{Module,IO,Ptr} ? nothing : _record_fields(x)
        if fields === nothing
            _push_entry!(rec, group, path, "opaque " * string(nameof(typeof(x))))
        else
            _push_entry!(rec, group, path, _record_tag(x))
            for f in fields
                _record!(rec, group, path * ".$f", getfield(x, f), depth + 1)
            end
        end
    end
    return rec
end

"""
    thermodynamic_model(eos) -> Vector{Pair{String,String}}

The modelling assumptions of `eos` that its constants do not show: the
composition basis, the mixing rule, the energy reference, the phase and
equilibrium assumption and, for a table, how it is evaluated, with a model
`version`. The configuration record enters them in its `thermodynamics`
group, so a change to what a model type computes, made under the same type
name, is caught by bumping `version`. Empty for an EOS without a method.
"""
thermodynamic_model(::EOS) = Pair{String,String}[]

const _PARTIAL_DENSITY_BASIS = "partial densities rho_k; Y_k = rho_k / rho"

thermodynamic_model(::IdealMixture) = [
    "version" => "1",
    "composition" => _PARTIAL_DENSITY_BASIS,
    "mixing" => "ideal-gas mixture: R and c_v weighted by mass fraction",
    "energy" => "e_k = c_v,k T_ion, zero at T_ion = 0",
    "phase" => "single gas phase, frozen composition"]

thermodynamic_model(::Nasa9Mixture) = [
    "version" => "1",
    "composition" => _PARTIAL_DENSITY_BASIS,
    "mixing" => "ideal-gas mixture of thermally perfect species, weighted " *
                "by mass fraction",
    "energy" => "e_k = h_k(T_ion) - R_k T_ion from the fit; the reference " *
                "is carried by each interval's b1",
    "table" => "NASA-9 intervals selected by temperature; outside the fitted " *
               "range as `extrapolate` states",
    "phase" => "single gas phase, frozen composition"]

thermodynamic_model(::StiffenedGas) = [
    "version" => "1",
    "composition" => "single component",
    "energy" => "e = c_v T_ion + p_inf / rho",
    "phase" => "single phase"]

_precision(::Solver{T}) where {T} = T

"""
    configuration_record(solver) -> ConfigurationRecord

The configuration record of `solver`, identical on every rank. Groups:

- `thermodynamics`: the EOS and its constants, `thermodynamic_model`, and the
  species names in order.
- `layout`: the equation set, the precision, the metric, `n_global` and the
  stretch mappings.
- `numerics`: the derivative and filter schemes, the filter cadence and
  relaxation, the artificial-property parameters, `polar_truncation`,
  `positivity_limiter` and the settings of `implicit` when each is on, and on a
  refined solver
  `interface_rhs`, `interface_flux`, `interface_divergence`,
  `interface_conservative` when it is off,
  `level_interpolation_order`, `level_restriction` and `subcycle`,
  `max_levels` when more than one refined level regrids, and each switch and
  threshold of the parent-level masks (`CHILD_MASK_DEFAULTS`) that is changed.
- `transport` (the model given to the solver, also under implicit conduction),
  `boundaries` (each face of the root patch) and `sources`.

Not entered: the CFL number and the step history (restored from the
checkpoint), the [`StepControl`](@ref), the backend, the process grid, the
regrid cadence and tag criteria (the hierarchy record carries the tile edge
and checks it), and everything outside the solver.
"""
function configuration_record(solver::Solver)
    rec = ConfigurationRecord()
    eos = solver.eos
    root = getfield(solver, :patches)[1]
    g = "thermodynamics"
    _record!(rec, g, "eos", eos)
    for (key, value) in thermodynamic_model(eos)
        _push_entry!(rec, g, "model." * key, value)
    end
    _record!(rec, g, "species", species_names(eos))
    g = "layout"
    _record!(rec, g, "equations", solver.equations)
    _push_entry!(rec, g, "precision", string(_precision(solver)))
    _record!(rec, g, "metric", solver.metric)
    _record!(rec, g, "n_global", solver.n_global)
    _record!(rec, g, "stretch", solver.stretch)
    g = "numerics"
    schemes = getfield(solver, :schemes)
    _record!(rec, g, "deriv", schemes.deriv)
    _record!(rec, g, "filt", schemes.filt)
    _record!(rec, g, "filter_interval", solver.filter_interval)
    _record!(rec, g, "filter_cfl", solver.filter_cfl)
    _record!(rec, g, "filter_weighting", solver.filter_weighting)
    _record!(rec, g, "art", solver.art)
    # The options that are off by default are entered only when on, so that the
    # record of a default solver does not grow with each of them.
    kappa = getfield(solver, :truncation).kappa
    kappa > 0 && _record!(rec, g, "polar_truncation", kappa)
    getfield(solver, :positivity) === nothing ||
        _record!(rec, g, "positivity_limiter", true)
    implicit = getfield(solver, :implicit)
    implicit === nothing || _record!(rec, g, "implicit", implicit.settings)
    if nlevels(solver) > 1
        _record!(rec, g, "interface_rhs", schemes.interface_rhs)
        _record!(rec, g, "interface_flux", getfield(solver, :interface_flux))
        _record!(rec, g, "interface_divergence", schemes.interface_divergence)
        # Entered only when off, as `polar_truncation` is only when on.
        schemes.interface_conservative ||
            _record!(rec, g, "interface_conservative", false)
        _record!(rec, g, "level_interpolation_order",
                 schemes.level_interpolation_order)
        _record!(rec, g, "level_restriction", schemes.level_restriction)
        _record!(rec, g, "subcycle", getfield(solver, :subcycle))
        # The parent-level masks (instrumentation.jl), entered where changed.
        for (name, value) in pairs(_child_mask_settings())
            value == CHILD_MASK_DEFAULTS[name] ||
                _record!(rec, g, "child_mask.$name", value)
        end
        # The depth of a hierarchy whose levels are all regridded; a static
        # hierarchy's depth is its layout, which the hierarchy record checks.
        getfield(solver, :regrid) !== nothing && nlevels(solver) > 2 &&
            _record!(rec, g, "max_levels", nlevels(solver))
    end
    # The caller's model: the implicit conduction, entered above, wraps it.
    _record!(rec, "transport", "transport", _given_transport(solver.transport))
    for d in 1:3, side in 1:2
        _record!(rec, "boundaries", "face[$d," * (side == 1 ? "lo" : "hi") * "]",
                 root.bcs[d][side])
    end
    _record!(rec, "sources", "sources", solver.sources)
    return rec
end

_given_transport(tr) = tr
_given_transport(tr::WithoutConduction) = tr.transport

# The entries of one group as (path, value) pairs, in record order.
_group_entries(rec::ConfigurationRecord, group) =
    [rec.paths[i] => rec.values[i] for i in eachindex(rec.groups)
     if rec.groups[i] == group]

"""
    configuration_digests(rec) -> Vector{Pair{String,String}}

One FNV-1a digest per group of `rec`, in hexadecimal, over the group's
`path=value` lines: a short identifier of the group's content for messages
and file summaries. Two records compare equal exactly when their entries do;
the digests are not used for the comparison.
"""
function configuration_digests(rec::ConfigurationRecord)
    return [group => string(_fnv1a64(join((p * "=" * v * "\n"
                                           for (p, v) in _group_entries(rec, group)))),
                            base=16, pad=16)
            for group in unique(rec.groups)]
end

"""
    configuration_differences(stored, current) -> Vector{Pair{String,Vector{String}}}

The groups in which two records differ, in the order the groups first appear,
each with one line per differing path giving the stored and the current
value. Empty when the records agree.
"""
function configuration_differences(stored::ConfigurationRecord,
                                   current::ConfigurationRecord)
    out = Pair{String,Vector{String}}[]
    for group in unique(vcat(stored.groups, current.groups))
        a = _group_entries(stored, group)
        b = _group_entries(current, group)
        a == b && continue
        da, db = Dict(a), Dict(b)
        lines = String[]
        for path in unique(vcat(first.(a), first.(b)))
            va, vb = get(da, path, "(absent)"), get(db, path, "(absent)")
            va == vb || push!(lines, "$path: file $va, solver $vb")
        end
        isempty(lines) && push!(lines, "the same entries in a different order")
        push!(out, group => lines)
    end
    return out
end

# `allow` as a set of group names, rejecting a strict or unknown group.
function _allowed_groups(allow)
    names = allow isa Symbol ? (allow,) : Tuple(allow)
    for name in names
        name isa Symbol ||
            throw(ArgumentError("allow takes group names as Symbols, got $(repr(name))"))
        String(name) in CONFIG_STRICT_GROUPS &&
            throw(ArgumentError("allow: a $name difference changes what the stored " *
                                "state means and cannot be allowed"))
        name in CONFIG_ALLOWABLE_GROUPS ||
            throw(ArgumentError("allow: unknown group :$name; the groups that " *
                                "can be allowed are " *
                                join((":$g" for g in CONFIG_ALLOWABLE_GROUPS), ", ")))
    end
    return Set(String(n) for n in names)
end

const _SHOWN_DIFFERENCES = 6

function _describe_differences(diffs)
    io = IOBuffer()
    for (group, lines) in diffs
        print(io, "\n  ", group, ":")
        for line in first(lines, _SHOWN_DIFFERENCES)
            print(io, "\n    ", line)
        end
        length(lines) > _SHOWN_DIFFERENCES &&
            print(io, "\n    ($(length(lines) - _SHOWN_DIFFERENCES) more)")
    end
    return String(take!(io))
end

# Compare the record `stored` (`nothing` for a file written before records
# existed) with `solver`'s, accept the groups `allow` names, and raise on
# every rank when any rank refuses. Collective over the solver's communicator.
function _verify_configuration(stored::ConfigurationRecord,
                               solver::Solver, allow, source::AbstractString,
                               report::Bool=true)
    allowed = _allowed_groups(allow)
    comm = getfield(solver, :comm)
    message = nothing
    accepted = Pair{String,Vector{String}}[]
    if stored.version != CONFIG_RECORD_VERSION
        message = "configuration record version mismatch: $source carries " *
                  "version $(stored.version) and this build reads version " *
                  "$CONFIG_RECORD_VERSION"
    else
        diffs = configuration_differences(stored, configuration_record(solver))
        refused = filter(d -> !(first(d) in allowed), diffs)
        accepted = filter(d -> first(d) in allowed, diffs)
        if !isempty(refused)
            open_groups = [first(d) for d in refused
                           if !(first(d) in CONFIG_STRICT_GROUPS)]
            hint = isempty(open_groups) ? "" :
                   "\nTo continue under the changed " * join(open_groups, ", ") *
                   ", pass allow = (" *
                   join((":$g," for g in open_groups), " ") * ") to the load."
            strict = any(d -> first(d) in CONFIG_STRICT_GROUPS, refused)
            message = "configuration mismatch: $source was written under a " *
                      "different configuration" * _describe_differences(refused) *
                      (strict ? "\nA thermodynamics or layout difference cannot " *
                                "be allowed." : "") * hint
        end
    end
    failed = MPI.Allreduce(Int(message !== nothing), max, comm)
    failed == 0 ||
        error(something(message, "configuration mismatch on another rank of " *
                                 "this run while reading $source"))
    if MPI.Comm_rank(comm) == 0
        isempty(accepted) || !report ||
            @info "Checkpoint $source: continuing under an allowed configuration " *
                  "change" * _describe_differences(accepted)
    end
    return accepted
end

# The per-rank checkpoint's image of a record: the version, then the three
# string lists. The layout does not depend on the version, so a reader can
# read any version's record before deciding whether it can compare it.
function _write_configuration(io, rec::ConfigurationRecord)
    write(io, Int64(rec.version))
    _write_strings(io, rec.groups)
    _write_strings(io, rec.paths)
    _write_strings(io, rec.values)
    return io
end

_read_configuration(io) = ConfigurationRecord(Int(read(io, Int64)), _read_strings(io),
                                              _read_strings(io), _read_strings(io))

"""
    ensure_output_dir(prefix, comm)

Create `dirname(prefix)` if it does not exist and return `prefix`. Rank 0 makes
the directory and the others wait for it: concurrent `mkpath` of one path is not
reliably idempotent across filesystems, and a rank writing into a directory that
does not yet exist fails at `open` without indicating the cause. Every rank in
`comm` must call this function, and a directory that cannot be made throws on
every rank. Every writer that accepts a caller-selected path uses it.
"""
function ensure_output_dir(prefix::AbstractString, comm::MPI.Comm)
    dir = dirname(String(prefix))
    _reduced_step(comm, "create the output directory $dir") do
        MPI.Comm_rank(comm) == 0 && !isempty(dir) && mkpath(dir)
    end
    return prefix
end

"""
    save_checkpoint(solver, Q, prefix)

Write the interior of `Q` plus the solver's mutable run state to
`prefix.rNNNN.ckpt`, one file per rank, and return `prefix`. `NNNN` is the rank
zero-padded to four digits. Rank 0 creates `dirname(prefix)`. Collective.

The new set replaces an existing one only once it is complete. Each rank
writes `prefix.rNNNN.ckpt.tmp` and syncs it to storage; when every rank has
done so, rank 0 writes the marker `prefix.ckpt.commit`, every rank renames
its file over the old one, and rank 0 removes the marker. A job killed at any
point leaves either the previous set or the new one: before the marker the
previous files are untouched, and once it exists the next
`save_checkpoint` or [`load_checkpoint!`](@ref) of `prefix` on the same number
of ranks completes the renames. On any other number of ranks both throw on
every rank, name the number that can complete the commit, and leave the marker
and the `.tmp` files in place. A rank that fails to write throws on every rank
and leaves the previous set in place.

The header describes the state well enough for [`load_checkpoint!`](@ref) to
reject a solver it does not belong to: the format version, the conserved and
species counts, the level count, the global and local extents, this rank's
Cartesian coordinates, the conserved component names, the metric and EOS type
names, the element type of `Q`, and the global coordinate vector along each
dimension. The coordinates carry the domain extent, the origin and any
[`Stretch`](@ref) mapping, none of which the extent alone constrains. The
header also carries a configuration record: the EOS constants and model
assumptions, the species order, the derivative and filter schemes, the
artificial-property parameters, the refinement options, the transport model,
the boundary conditions and the sources, entered by value.

The run state is `t`, `step`, `cfl`, `dt_prev`, `rate_prev`,
`filter_rate_prev`, the artificial coefficient arrays μ*, β*, κ* and D* when the
artificial properties are enabled, the bounds `Numerics(positivity_limiter =
true)` took from the first [`run!`](@ref), the limits
[`ImplicitConduction`](@ref) sets on the next steps, and the front an
[`ablation_band`](@ref) follows. `cfl` is recorded because a
[`StepControl`](@ref) retry lowers it, `dt_prev` / `rate_prev` /
`filter_rate_prev` because the growth cap, the rate predictor and
[`filter_weight`](@ref) read them, and the coefficients because
[`max_rate`](@ref) sizes the next step from the ones the last right-hand side
left behind. With them a restarted run on the same layout continues the
uninterrupted one bit for bit, with these exceptions:

- The floors of `StepControl(floor_ratio = ...)`, which every call of `run!`
  takes from the state it starts from. They differ from those of the
  uninterrupted run when the minimum density or internal energy has changed
  since its start, as they do in a second call of `run!`.
- The savepoint of `StepControl(retries = ...)` and the reference of its
  `dt_min_ratio`, which every call of `run!` takes anew as well. A failure
  shortly after the restart returns to the loaded state and not to an earlier
  one.
- A decomposed run on tiled levels under `AMR(subdivide_lattice = true)` or
  `rebalance > 0`, whose tile layout follows measured wall-clock times. It does
  not repeat itself bit for bit without a restart either.

Callback schedules and a [`FieldWriter`](@ref)'s frame index are the caller's
responsibility: both live outside the solver, and nothing here records or
restores them. Give a restarted writer a `start_index` to continue the frame
sequence without overwriting it.

On a refined hierarchy the root's block is followed by the hierarchy record
(the tile layout and stored ownership of every refined level, the regrid
state: the last check's step, the check count, each tile's creation check and
the rebalance streak, and the part of a coarse–fine flux correction that the
positivity guard held back for a later step, as a strong shock crossing a
level's face causes) and by this rank's block of every tile it holds, each
with the tile's level and index. The file is per rank, so
[`load_checkpoint!`](@ref) restores it onto the rank count that wrote it and,
with the stored ownership, onto the same decompositions;
[`save_checkpoint_hdf5`](@ref) is the rank-count-independent form. A
same-level `patch_grid` layout has no checkpoint.
"""
function save_checkpoint(solver::Solver, Q::SimulationState, prefix::AbstractString)
    rec = nothing
    if _multipatch(solver)
        _check_hierarchy_layout(solver, "save_checkpoint")
        rec = hierarchy_record(solver)
    end
    set_id = _draw_set_id(solver.comm)
    _commit_checkpoint(io -> _write_checkpoint(io, solver, Q, rec, set_id), prefix,
                       solver.comm)
    return prefix
end

# A number for one save, the same on every rank and shared by no other save: a
# hash of the clocks and the process of rank 0. The step and the time do not tell
# two saves of one step apart, as those before and after an edit of the state
# are. It is not drawn from the random stream, which belongs to the caller.
# Collective.
_draw_set_id(comm::MPI.Comm) =
    MPI.bcast(UInt64(hash((time_ns(), time(), getpid()))), comm; root=0)::UInt64

# --- Committing a checkpoint set ---------------------------------------------
#
# A checkpoint is one file per rank, and a job killed while writing one must
# leave a complete set behind, the old or the new. Each rank writes
# `<file>.tmp` and syncs it to storage. Once every rank has done so, rank 0
# writes the commit marker `prefix.ckpt.commit`, every rank renames its file
# over the old one, and rank 0 removes the marker. A rename replaces a file
# atomically, but the renames of different ranks are separate operations, so
# a kill between them leaves ranks on both sets. The marker records that every
# new file is complete, and `_finish_commit!` performs the remaining renames
# wherever it finds one. Without a marker a `.tmp` file is the remainder of an
# interrupted write and is never read. The writer finishes a pending commit
# before it writes, and the loader before it reads.
#
# The marker holds the rank count of the run that wrote it, since only that
# many ranks reach every file of the set. A run on fewer would rename a part of
# the files and then remove the one record that the others are complete.

_ckpt_marker(prefix::AbstractString) = string(prefix, ".ckpt.commit")

# Flushed and synced, so that a marker cannot reach storage ahead of the data
# it records as complete when the node itself fails; a process kill alone
# loses nothing the kernel has accepted. A file system without the call
# (EINVAL) is passed over.
function _sync_file(io::IOStream)
    flush(io)
    status = Sys.iswindows() ? ccall(:_commit, Cint, (Cint,), fd(io)) :
                               ccall(:fsync, Cint, (Cint,), fd(io))
    status == 0 || Libc.errno() == Libc.EINVAL || Base.systemerror("fsync", true)
    return io
end

function _commit_checkpoint(write_body, prefix::AbstractString, comm::MPI.Comm)
    rank = MPI.Comm_rank(comm)
    ensure_output_dir(prefix, comm)
    _finish_commit!(prefix, comm)
    path = _ckpt_name(prefix, rank)
    tmp = string(path, ".tmp")
    _reduced_step(comm, "write $tmp (the previous checkpoint set is unchanged)") do
        open(tmp, "w") do io
            write_body(io)
            _sync_file(io)
        end
    end
    marker = _ckpt_marker(prefix)
    _reduced_step(comm, "write the commit marker $marker (the previous checkpoint " *
                        "set is unchanged)") do
        if rank == 0
            open(io -> (print(io, MPI.Comm_size(comm)); _sync_file(io)),
                 string(marker, ".tmp"), "w")
            Base.Filesystem.rename(string(marker, ".tmp"), marker)
        end
    end
    _reduced_step(comm, "rename $tmp into place (the next save or load of $prefix " *
                        "completes the commit)") do
        Base.Filesystem.rename(tmp, path)
    end
    _reduced_step(comm, "remove the commit marker $marker (the new set is in place)") do
        rank == 0 && rm(marker; force=true)
    end
    return prefix
end

# One rank-local step of a collective operation, `body()` on every rank, closed
# by a reduction that doubles as its barrier; returns this rank's value. When it
# fails anywhere it raises on every rank, so that no rank goes on to a
# collective that a rank which has thrown never reaches. The message carries
# the cause: a rank that failed gives its own and the others that of the first
# rank that did. `what` completes "rank r failed to ..." and names the file.
#
# `body` must hold no collective operation. A rank failing ahead of one enters
# the reduction below while the others wait in the collective.
function _reduced_step(body, comm::MPI.Comm, what::AbstractString)
    rank = MPI.Comm_rank(comm)
    np = MPI.Comm_size(comm)
    value = message = nothing
    try
        value = body()
    catch e
        message = "rank $rank failed to $what: " * sprint(showerror, e)
    end
    failed = MPI.Allreduce(message === nothing ? np : rank, min, comm)
    failed == np && return value
    shared = MPI.bcast(message, comm; root=failed)
    error(something(message, shared))
end

# `body(file)` on every rank for the handle `opener()` gives on each. A failure
# to open raises on every rank, and a rank that did open closes its handle.
# `body` may be collective.
function _with_every_rank_open(body, opener, path::AbstractString, comm::MPI.Comm)
    file = nothing
    try
        _reduced_step(comm, "open $path") do
            file = opener()
        end
        return body(file)
    finally
        file === nothing || close(file)
    end
end

# The rank count a commit marker holds: 0 without a marker, -1 for one that
# cannot be read or holds no count. It never throws, since rank 0 alone calls it.
function _marker_rank_count(marker::AbstractString)
    try
        isfile(marker) || return 0
        count = tryparse(Int, strip(read(marker, String)))
        return count !== nothing && count > 0 ? count : -1
    catch
        return -1
    end
end

# Complete the renames of a commit a kill interrupted. Collective. The rank
# count is compared before anything is renamed or removed, so a refusal leaves
# the set to the run that can complete it. The barrier after the marker's
# removal keeps a writer's new `.tmp` files from appearing while the marker
# still records the set as complete.
function _finish_commit!(prefix::AbstractString, comm::MPI.Comm)
    rank = MPI.Comm_rank(comm)
    np = MPI.Comm_size(comm)
    marker = _ckpt_marker(prefix)
    stored = MPI.bcast(rank == 0 ? _marker_rank_count(marker) : 0, comm; root=0)
    stored == 0 && return false
    stored == -1 &&
        error("unreadable commit marker: $marker records an interrupted commit " *
              "of $prefix and does not hold the number of ranks that wrote the " *
              "set; nothing was changed")
    stored == np ||
        error("interrupted commit of $prefix: the set was written by $stored " *
              "rank(s) and this run has $np, so save_checkpoint or " *
              "load_checkpoint! of $prefix on $stored rank(s) must complete it " *
              "first; $marker and the .tmp files were left in place, and a save " *
              "under another prefix is not affected")
    path = _ckpt_name(prefix, rank)
    tmp = string(path, ".tmp")
    _reduced_step(comm, "rename $tmp into place, completing an interrupted commit") do
        isfile(tmp) && Base.Filesystem.rename(tmp, path)
    end
    _reduced_step(comm, "remove the commit marker $marker") do
        rank == 0 && rm(marker; force=true)
    end
    return true
end

# This rank's checkpoint image, onto any stream: the file of `save_checkpoint`,
# or the buffer through which a phase change carries the run (phases.jl).
# `rec` is `hierarchy_record(solver)`, formed by the caller since it is
# collective, or `nothing` for a single-patch solver, whose image ends with
# the root's block. `set_id` is `_draw_set_id`'s, for the same reason, and 0 in an
# image that is no part of a set.
function _write_checkpoint(io, solver::Solver, Q, rec, set_id::UInt64=UInt64(0))
    states = _patch_states(Q)
    patches = getfield(solver, :patches)
    root = PatchSolver(solver, patches[1])
    _write_ckpt_header(io, checkpoint_header(solver, root, states[1], set_id;
                                             block=true, n_art=false))
    _write_ckpt_block(io, root, states[1])
    rec === nothing && return io
    ints, floats = _record_image(rec)
    write(io, Int64(length(ints)))
    write(io, ints)
    write(io, Int64(length(floats)))
    write(io, floats)
    held = _held_tiles(solver)
    write(io, Int64(length(held)))
    for (ℓ, ti, li) in held
        ps = PatchSolver(solver, patches[li])
        block = owned_region(ps.decomp)
        write(io, Int64(ℓ), Int64(ti))
        write(io, Int64[block.offset..., block.extent...])
        _write_ckpt_block(io, ps, states[li])
    end
    return io
end

# --- The header, in either format -----------------------------------------------
#
# What a checkpoint records beside its state blocks: the fields the reader
# compares against the solver it restores onto, and the mutable run state it
# then assigns. The per-rank file (below) and the shared HDF5 file
# (ext/CompactLESHDF5Ext.jl) encode the same record, gathered by
# `checkpoint_header` and checked by `_verify_header`, so the two readers
# refuse the same restarts with the same messages. `block` holds the per-rank
# file's decomposition, the local extent and the process-grid coordinates,
# which the decomposition-independent shared file does not record, and
# `n_art` the coefficient field count that the shared file records once and
# the per-rank file with each block.
struct CheckpointHeader
    n_cons::Int
    n_species::Int
    n_levels::Int
    n_global::NTuple{3,Int}
    block::Union{Nothing,NTuple{2,NTuple{3,Int}}}
    n_art::Union{Nothing,Int}
    component_names::Vector{String}
    metric::String
    eos::String
    eltype::String
    axes::NTuple{3,Vector{Float64}}
    configuration::ConfigurationRecord
    t::Float64
    step::Int
    cfl::Float64
    dt_prev::Float64
    rate_prev::Float64
    filter_rate_prev::NTuple{3,Float64}
    limiter::NTuple{2,Float64}      # the run's bounds on ρ and ρe, 0 where unset
    implicit::NTuple{2,Float64}     # dt_limit and dt_cap, Inf without the scheme
    sources::Vector{Vector{Float64}}    # `_source_state` of each source
    set_id::UInt64
end

# The header of `solver`, describing the state `Q` of the root patch `root`
# (the solver's sole patch when it holds one). `block` and `n_art` select the
# per-rank and the shared file's optional fields.
function checkpoint_header(solver::Solver, root::PatchSolver, Q, set_id::UInt64;
                           block::Bool, n_art::Bool)
    decomp = root.decomp
    eq = solver.equations
    limiter, implicit = getfield(solver, :positivity), getfield(solver, :implicit)
    return CheckpointHeader(
        eq.n_cons, eq.n_species, nlevels(solver), Tuple(decomp.n_global),
        block ? (Tuple(decomp.n_local), Tuple(decomp.coords)) : nothing,
        n_art ? n_art_fields(root) : nothing,
        eq.component_names, type_name(solver.metric), type_name(solver.eos),
        string(eltype(Q)), ntuple(d -> global_axis(root, d), 3),
        configuration_record(solver), Float64(solver.t), solver.step,
        Float64(solver.cfl), Float64(solver.dt_prev), Float64(solver.rate_prev),
        ntuple(d -> Float64(solver.filter_rate_prev[d]), 3),
        limiter === nothing ? (0.0, 0.0) : (limiter.eps_rho, limiter.eps_e),
        implicit === nothing ? (Inf, Inf) :
                               (Float64(implicit.dt_limit), Float64(implicit.dt_cap)),
        Vector{Float64}[_source_state(source) for source in solver.sources], set_id)
end

# The checks of a header read from `path` against the other ranks' headers and
# against `solver`, its root patch `root` and the state `Q` it will be read
# into. Collective, and a mismatch on one rank raises on every rank.
# `report` is `_verify_configuration`'s: false for the buffer of a phase change
# (phases.jl), whose differences in the allowed groups are its purpose.
function _verify_header(h::CheckpointHeader, solver::Solver, root::PatchSolver, Q,
                        path::AbstractString, allow, report::Bool=true)
    comm = getfield(solver, :comm)
    _check_one_set(h, path, comm)
    _reduced_step(() -> _check_header(h, solver, root, Q, path), comm,
                  "restart from $path")
    _verify_configuration(h.configuration, solver, allow, path, report)
    return h
end

# Every file of a set records the same step, time and set id. A set whose files
# do not is a mixture of two saves, each file of which passes every other check.
# The time is compared by its bits, which are the same on every rank of a run
# and which an integer reduction orders even for a NaN.
function _check_one_set(h::CheckpointHeader, path::AbstractString, comm::MPI.Comm)
    mine = Int64[h.step, reinterpret(Int64, h.t), reinterpret(Int64, h.set_id)]
    low = MPI.Allreduce(mine, min, comm)
    high = MPI.Allreduce(mine, max, comm)
    low == high && return h
    low[1:2] == high[1:2] &&
        error("mixed checkpoint set: $path and the file another rank read both hold " *
              "step $(h.step) at t = $(h.t) and carry different set ids, so the " *
              "files were written by two saves of that step")
    error("mixed checkpoint set: $path holds step $(h.step) at t = $(h.t), and " *
          "another rank read another step or time (steps $(low[1]) to " *
          "$(high[1])), so the files were written by different saves")
end

# The rank-local checks of a header, each throwing on a mismatch.
function _check_header(h::CheckpointHeader, solver::Solver, root::PatchSolver, Q,
                       path::AbstractString)
    decomp = root.decomp
    eq = solver.equations
    h.n_cons == eq.n_cons ||
        error("conserved layout mismatch: file has $(h.n_cons), solver has $(eq.n_cons)")
    # `n_cons` alone does not identify the conserved layout: two species
    # sets of the same size agree on it and mean different things.
    h.n_species == eq.n_species ||
        error("species count mismatch: file has $(h.n_species), solver has " *
              "$(eq.n_species)")
    _check_level_count(h.n_levels, solver, path)
    h.n_global == Tuple(decomp.n_global) ||
        error("global grid mismatch: file has $(h.n_global), solver has " *
              "$(Tuple(decomp.n_global))")
    if h.block !== nothing
        n_local, coords = h.block
        n_local == Tuple(decomp.n_local) ||
            error("decomposition mismatch: file has a block of $n_local, this " *
                  "rank holds $(Tuple(decomp.n_local))")
        coords == Tuple(decomp.coords) ||
            error("rank layout mismatch: file was written at process-grid " *
                  "coordinates $coords, this rank is at $(Tuple(decomp.coords))")
    end
    h.n_art === nothing || _check_art_count(h.n_art, root, path)
    h.component_names == eq.component_names ||
        error("conserved component mismatch: file has $(h.component_names), " *
              "solver has $(eq.component_names)")
    h.metric == type_name(solver.metric) ||
        error("metric mismatch: file has $(h.metric), solver has " *
              "$(type_name(solver.metric))")
    h.eos == type_name(solver.eos) ||
        error("equation of state mismatch: file has $(h.eos), solver has " *
              "$(type_name(solver.eos))")
    # The per-rank payload is raw binary, so its element type fixes both the
    # length of the block and the decoding of its bytes; a Float32 file read
    # as Float64 runs off the end, a read error, not wrong numbers.
    h.eltype == string(eltype(Q)) ||
        error("element type mismatch: file holds $(h.eltype), this state array " *
              "holds $(eltype(Q))")
    # The coordinates carry the domain extent, the origin and any `Stretch`,
    # none of which the extents above constrain.
    for d in 1:3
        axis_matches(h.axes[d], global_axis(root, d)) ||
            error("grid coordinate mismatch on dimension $d: the stored " *
                  "coordinates differ from this solver's, so the domain " *
                  "extent, the origin or a Stretch mapping is not the one " *
                  "the checkpoint was written on")
    end
    rec = h.configuration
    length(rec.groups) == length(rec.paths) == length(rec.values) ||
        error("damaged configuration record: $(length(rec.groups)) groups, " *
              "$(length(rec.paths)) paths and $(length(rec.values)) values")
    return h
end

# The run state a header carries, onto `solver`, after `_verify_header`: the
# comparison precedes every write to the solver. The limiter's bounds and the
# implicit step's limits go to a solver that has the scheme; without bounds in
# the file the limiter takes its own from the state the next `run!` starts from.
# The sources are matched by their place in the tuple, so a changed number of
# them (a phase change, or a load that allows the difference) leaves them be.
function _apply_run_state!(solver::Solver, h::CheckpointHeader)
    solver.t = solver.tstage = h.t
    solver.step = h.step
    solver.cfl = h.cfl
    solver.dt_prev = h.dt_prev
    solver.rate_prev = h.rate_prev
    solver.filter_rate_prev = ntuple(d -> oftype(solver.dt_prev, h.filter_rate_prev[d]),
                                     3)
    limiter, implicit = getfield(solver, :positivity), getfield(solver, :implicit)
    limiter === nothing || ((limiter.eps_rho, limiter.eps_e) = h.limiter)
    implicit === nothing || ((implicit.dt_limit, implicit.dt_cap) = h.implicit)
    length(h.sources) == length(solver.sources) &&
        foreach(_restore_source_state!, solver.sources, h.sources)
    return solver
end

# The per-rank file's encoding of the header, in the order of `CKPT_VERSION`.
function _write_ckpt_header(io, h::CheckpointHeader)
    n_local, coords = h.block
    write(io, UInt64(CKPT_MAGIC))
    write(io, Int64(CKPT_VERSION))
    write(io, Int64(h.n_cons))
    write(io, Int64(h.n_species))
    write(io, Int64(h.n_levels))
    write(io, Int64[h.n_global...])
    write(io, Int64[n_local...])
    write(io, Int64[coords...])
    _write_strings(io, h.component_names)
    _write_string(io, h.metric)
    _write_string(io, h.eos)
    _write_string(io, h.eltype)
    foreach(a -> write(io, a), h.axes)
    _write_configuration(io, h.configuration)
    write(io, h.t)
    write(io, Int64(h.step))
    write(io, h.cfl)
    write(io, h.dt_prev)
    write(io, h.rate_prev)
    write(io, Float64[h.filter_rate_prev..., h.limiter..., h.implicit...])
    write(io, Int64(length(h.sources)))
    for values in h.sources
        write(io, Int64(length(values)))
        write(io, values)
    end
    write(io, h.set_id)
    return io
end

# Its decoding. The magic number and the version are tested as they are read,
# since the rest of a file of another version is laid out otherwise; every
# other field is checked by `_verify_header` once the whole header is in.
function _read_ckpt_header(io, path::AbstractString)
    read(io, UInt64) == CKPT_MAGIC || error("$path is not a CompactLES checkpoint")
    version = Int(read(io, Int64))
    version == CKPT_VERSION ||
        error("checkpoint version mismatch in $path: the file is version " *
              "$version, and this build reads and writes version $CKPT_VERSION")
    ints(n) = ntuple(_ -> Int(read(io, Int64)), n)
    n_cons, n_species, n_levels = ints(3)
    n_global = ints(3)
    block = (ints(3), ints(3))
    names = _read_strings(io)
    metric, eos, eltype = _read_string(io), _read_string(io), _read_string(io)
    axes = ntuple(d -> read!(io, Vector{Float64}(undef, n_global[d])), 3)
    configuration = _read_configuration(io)
    t = read(io, Float64)
    step = Int(read(io, Int64))
    cfl, dt_prev, rate_prev = read(io, Float64), read(io, Float64), read(io, Float64)
    floats(n) = ntuple(_ -> read(io, Float64), n)
    filter_rate_prev, limiter, implicit = floats(3), floats(2), floats(2)
    sources = [read!(io, Vector{Float64}(undef, _read_count(io)))
               for _ in 1:_read_count(io)]
    set_id = read(io, UInt64)
    return CheckpointHeader(n_cons, n_species, n_levels, n_global, block, nothing,
                            names, metric, eos, eltype, axes, configuration, t, step,
                            cfl, dt_prev, rate_prev, filter_rate_prev, limiter,
                            implicit, sources, set_id)
end

# One patch's interior block of `Q`, then its artificial coefficient block
# behind the field count. A slice of device storage is a device array, which
# `write` would dump by its pointer as host memory; it is downloaded first.
function _write_ckpt_block(io, ps::PatchSolver, Q)
    decomp = ps.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    block = parent(Q)[o1+1:o1+nx, o2+1:o2+ny, o3+1:o3+nz, :]
    write(io, _host_field(block))
    write(io, Int64(n_art_fields(ps)))
    write(io, art_block(ps))
    return io
end

"""
    load_checkpoint!(solver, Q, prefix; allow = ())

Restore the interior of `Q` and the solver's run state from `prefix.rNNNN.ckpt`,
and return `Q`. Collective: a commit that [`save_checkpoint`](@ref) left
unfinished is completed first, which requires the rank count that wrote it.
A file that is missing, truncated or damaged on any rank throws on every rank
with the file's name and the cause, and so do files that were not all written
by one save, even by two saves of the same step. A load that throws may have
changed the state and the run state; load a complete set, or build the solver
again, before continuing.
Halos are left untouched. Every field of the header
[`save_checkpoint`](@ref) records is compared against `solver` and any mismatch
throws, so a checkpoint restores only onto the decomposition that wrote it and
only onto a solver whose species set, metric, EOS, element type and grid
coordinates are the ones it was written from. Coordinates are compared to a
relative tolerance of 1e-10, which separates a rebuilt identical grid from any
different one.

The configuration record is compared entry by entry. A difference in the
thermodynamics (the EOS type and constants, its model assumptions, the species
order) or the layout (the equation set, precision, metric, grid extent) always
throws. A difference in the `:numerics` (schemes, filter settings,
artificial-property parameters, refinement options, the positivity limiter, the
settings of [`ImplicitConduction`](@ref)), `:transport`,
`:boundaries` or `:sources` throws unless `allow` names that group, as in
`allow = (:numerics,)`; the load then proceeds and rank 0 logs the
difference. Functions, such as a boundary target or a stretch mapping, are
recorded as `function` and not compared. The CFL number, the
[`StepControl`](@ref), the backend and the process grid are not compared.

The run state restored is `t`, `step`, `cfl`, `dt_prev`, `rate_prev`,
`filter_rate_prev`, the artificial coefficient arrays when the artificial
properties are enabled, and the bounds, limits and held-back corrections that
[`save_checkpoint`](@ref) lists; a file whose coefficient record disagrees with the
solver's `art.enabled` is rejected. The primitive fields are refreshed from
the restored state before returning, so a callback may read them. Callback
schedules and a [`FieldWriter`](@ref)'s frame index are not recorded and
remain the caller's to restore.

Only a file of the current format version is read. A file of any other
version, or of the original unversioned format, is rejected with an error that
names the version: its header holds a different record, so a partial validation
would accept a restart the full one refuses.

[`load_checkpoint_hdf5!`](@ref) is the decomposition-independent alternative,
and checks the same fields.

A file written from a refined hierarchy records the rank count that wrote it,
which must be this run's. After the root's block and header checks, the
hierarchy is brought to the recorded one through `restore_hierarchy!`: level 1
is rebuilt from the recorded tile layout with the recorded ownership when it
differs from the solver's, so the solver may be built with any initial
`refine` region, and `Q.patches` is resized in place to match
`solver.patches` (build a [`Workspace`](@ref) after this call, not before).
The `RegridSpec` takes the recorded regrid state, and the solver the corrections
held back at the coarse–fine faces. Every tile block is then
read into the patch that holds it, the refined tiles' ghost rings are rebuilt
from the loaded interiors, and the primitives of every patch are refreshed.
The tile edge must be the recorded one. A regridded hierarchy of more than two
levels rebuilds every level from the record; a static one must have been built
with the recorded regions.
"""
function load_checkpoint!(solver::Solver, Q::SimulationState, prefix::AbstractString;
                          allow=())
    _multipatch(solver) && _check_hierarchy_layout(solver, "load_checkpoint!")
    comm = solver.comm
    _finish_commit!(prefix, comm)
    path = _ckpt_name(prefix, MPI.Comm_rank(comm))
    _with_every_rank_open(() -> open(path, "r"), path, comm) do io
        _read_checkpoint!(io, solver, Q, path, allow)
    end
    # A block is a patch's interior. The ghost rings of the refined tiles are
    # rebuilt here as the post-step synchronization left them, since the
    # first regrid check after the load tags on those rings, before the step
    # refreshes them; left unfilled they move the tagged tiles.
    _presync!(solver, Q, false)
    refresh_primitives!(solver, Q)
    return Q
end

# The reverse of `_write_checkpoint`. `phase` marks the buffer of a phase
# change (phases.jl), whose differences in the allowed groups are its purpose
# and are not reported, and whose boundary conditions are its own.
#
# Collective. What each rank reads from its own stream is grouped into reduced
# steps, so that a file damaged on one rank raises on all of them; the header
# checks and the hierarchy restore, which communicate, stand between the steps.
function _read_checkpoint!(io, solver::Solver, Q, path::AbstractString, allow;
                           phase::Bool=false)
    states = _patch_states(Q)
    patches = getfield(solver, :patches)
    comm = getfield(solver, :comm)
    root = PatchSolver(solver, patches[1])
    header = _reduced_step(comm, "read the header of $path") do
        _read_ckpt_header(io, path)
    end
    _verify_header(header, solver, root, states[1], path, allow, !phase)
    _apply_run_state!(solver, header)
    _reduced_step(comm, "read the state block of $path") do
        _read_ckpt_block!(io, root, states[1], path, phase)
    end
    _multipatch(solver) || return Q
    rec = _reduced_step(() -> _read_ckpt_record(io, MPI.Comm_size(comm), path), comm,
                        "read the hierarchy record of $path")
    restore_hierarchy!(solver, states, rec, path)
    _reduced_step(() -> _read_ckpt_tiles!(io, solver, states, path, phase), comm,
                  "read the tile blocks of $path")
    return Q
end

# The hierarchy record of a per-rank file, which `np` ranks must have written.
function _read_ckpt_record(io, np::Int, path::AbstractString)
    ints = read!(io, Vector{Int64}(undef, Int(read(io, Int64))))
    floats = read!(io, Vector{Float64}(undef, Int(read(io, Int64))))
    rec = _record_from_image(ints, floats)
    rec.np == np ||
        error("rank count mismatch: $path was written by $(rec.np) rank(s) " *
              "and this run has $np; the per-rank checkpoint restores onto " *
              "the rank count that wrote it, and load_checkpoint_hdf5! " *
              "restores onto any")
    return rec
end

# This rank's tile blocks, once the hierarchy is the recorded one.
function _read_ckpt_tiles!(io, solver::Solver, states, path::AbstractString,
                           phase::Bool)
    patches = getfield(solver, :patches)
    n_blocks = Int(read(io, Int64))
    held = _held_tiles(solver)
    n_blocks == length(held) ||
        error("decomposition mismatch: $path holds $n_blocks tile block(s) " *
              "and this rank holds $(length(held)) tile(s) after the rebuild")
    for (ℓ, ti, li) in held
        ps = PatchSolver(solver, patches[li])
        (Int(read(io, Int64)), Int(read(io, Int64))) == (ℓ, ti) ||
            error("decomposition mismatch: the tile blocks of $path are not " *
                  "the tiles this rank holds")
        stored = read!(io, Vector{Int64}(undef, 6))
        block = owned_region(ps.decomp)
        stored == Int64[block.offset..., block.extent...] ||
            error("decomposition mismatch: level $ℓ tile $ti's block in " *
                  "$path is not this rank's")
        _read_ckpt_block!(io, ps, states[li], path, phase)
    end
    return states
end

# One patch's blocks, as `_write_ckpt_block` laid them out. A phase change may
# switch the artificial properties on or off (phases.jl): a block of the
# previous phase's coefficients is then read past, and a solver expecting one
# the previous phase did not compute is primed there instead.
function _read_ckpt_block!(io, ps::PatchSolver, Q, path::AbstractString,
                           phase::Bool=false)
    decomp = ps.decomp
    o1, o2, o3 = decomp.n_halo_d
    nx, ny, nz = decomp.n_local
    buf = Array{eltype(Q)}(undef, nx, ny, nz, ps.equations.n_cons)
    read!(io, buf)
    interior = view(parent(Q), o1+1:o1+nx, o2+1:o2+ny, o3+1:o3+nz, :)
    _upload!(interior, buf)
    stored = Int(read(io, Int64))
    phase || _check_art_count(stored, ps, path)
    block = read!(io, Array{eltype(Q)}(undef, nx, ny, nz, stored))
    stored == n_art_fields(ps) && set_art_block!(ps, block)
    return Q
end

# The two header checks the per-rank and shared-file readers share beyond the
# ones `type_name`, `global_axis` and `axis_matches` already cover.
function _check_level_count(stored::Int, solver::Solver, source::AbstractString)
    stored == nlevels(solver) ||
        error("refinement mismatch: $source was written from a run with " *
              "$stored level(s) and this solver has $(nlevels(solver))")
    return stored
end

function _check_art_count(stored::Int, solver::Union{Solver,PatchSolver},
                          source::AbstractString)
    stored == n_art_fields(solver) ||
        error("artificial-property mismatch: $source carries $stored " *
              "coefficient field(s) and this solver expects " *
              "$(n_art_fields(solver)) (μ*, β*, κ* and one D* per species " *
              "when art.enabled, none otherwise)")
    return stored
end

# ---------------------------------------------------------------------------
# The output record: what a reader of a field file or a snapshot needs beyond
# the coordinates and the point data. The species the fields `Y1`, `Y2`, ...
# name, the gas constants that convert their mass fractions to mole fractions,
# the metric, the type of each domain face, the domain's bounds, the time, the
# global node count and the stride. A strided file's coordinates fix neither
# the period of a periodic dimension nor the position of a mirror plane, which
# lies half a spacing outside the first node; the bounds and the node count
# fix both. Every entry is configuration that every rank holds identically,
# so building the record needs no communication.

"""
    boundary_conditions(solver) -> NTuple{3,Tuple{BoundaryCondition,BoundaryCondition}}

The boundary conditions of the domain's faces, `(low, high)` per dimension, as
the solver was built with them. On a refined or patch-partitioned solver these
are the conditions of the whole domain, which the root grid carries; the
interface markers placed on internal patch faces are not among them. Every
rank returns the same conditions without communication.
"""
boundary_conditions(solver::Solver) = getfield(solver, :schemes).bcs

"""
    domain_bounds(solver) -> (lo, hi)

The low and high bounds of the domain along each dimension, as two 3-tuples
in the metric's own coordinates and the solver's element type. They are the
physical faces, not the outermost nodes: a face-centred symmetry plane or a
coordinate fold lies half a spacing outside the nearest node, and the high bound
of a periodic dimension is one spacing past the last node, so `hi[d] - lo[d]`
is the period. On a stretched dimension the bounds are the mapping's
endpoints. On a refined or patch-partitioned solver they are the bounds of the
whole domain. Every rank returns the same bounds without communication; the
node coordinates along a dimension are [`profile_coordinate`](@ref).
"""
function domain_bounds(solver::Solver)
    T = _precision(solver)
    b = ntuple(d -> _domain_bounds(solver, d), 3)
    return ntuple(d -> T(b[d][1]), 3), ntuple(d -> T(b[d][2]), 3)
end

# The type of a face as a reader wraps across it: a periodic face, a mirror
# (the face-centred symmetry plane), a coordinate fold through the axis, the
# origin or a pole, or an open face, which is every wall, inflow and outflow.
_boundary_kind(::BoundaryCondition) = :open
_boundary_kind(::PeriodicBC) = :periodic
_boundary_kind(::SymmetryPlaneBC) = :mirror
_boundary_kind(::Union{AxisBC,OriginBC,PoleBC}) = :axis

boundary_kinds(solver::Solver) =
    map(pair -> map(_boundary_kind, pair), boundary_conditions(solver))

# The metric's name in the record: the type name without its suffix, in
# lower case (`cartesian`, `cylindrical`, `spherical`).
_metric_name(metric::Metric) = lowercase(chopsuffix(type_name(metric), "Metric"))

# The per-species gas constants R_k of an EOS whose mole fraction is
# Y_k R_k / Σ_j Y_j R_j, or `nothing` for one without them, for which no
# gas constant is recorded.
_gas_constants(::EOS) = nothing
_gas_constants(eos::Union{IdealMixture,Nasa9Mixture}) = collect(Float64, eos.Rk)

# The solver a patch routine's argument belongs to.
_owner(solver::Solver) = solver
_owner(ps::PatchSolver) = getfield(ps, :solver)

"""
    output_record(solver, stride, n_sampled; level = nothing)
        -> Vector{Pair{String,Vector}}

The record [`save_vtk`](@ref) writes as `FieldData`, in order: `species_names`,
`gas_constants` (omitted for an EOS without per-species gas constants),
`metric`, `boundary` (`open`, `periodic`, `mirror` or `axis`, low then high per
dimension), `domain` (low then high bound per dimension), `TIME`, `n_global`
(the root grid's node count), `n_sampled` (the node count of the grid as
written, under the stride and the slice; omitted when `n_sampled` is
`nothing`, for an index over several grids) and `stride`, followed by `level`
when one is given. Strings are `Vector{String}`, integers `Vector{Int64}` and
reals `Vector{Float64}`.
"""
function output_record(solver::Solver, stride::NTuple{3,Int}, n_sampled;
                       level=nothing)
    rec = Pair{String,Vector}["species_names" => String.(species_names(solver.eos))]
    R = _gas_constants(solver.eos)
    R === nothing || push!(rec, "gas_constants" => R)
    push!(rec, "metric" => [_metric_name(solver.metric)])
    push!(rec, "boundary" => [String(k) for pair in boundary_kinds(solver) for k in pair])
    lo, hi = domain_bounds(solver)
    push!(rec, "domain" => Float64[x for d in 1:3 for x in (lo[d], hi[d])])
    push!(rec, "TIME" => Float64[solver.t])
    push!(rec, "n_global" => Int64[solver.n_global...])
    n_sampled === nothing || push!(rec, "n_sampled" => Int64[n_sampled...])
    push!(rec, "stride" => Int64[stride...])
    level === nothing || push!(rec, "level" => Int64[level])
    return rec
end

# The record as a VTK `FieldData` element, in the layout VTK's own XML writer
# gives it: a string array as an `Array` of type `String` whose ASCII payload is
# the code units of each string followed by a zero, every other array as a
# `DataArray`. The ASCII payload sits in the header, so the offsets of the
# appended blocks are unchanged.
function _write_field_data(io, record)
    write(io, "<FieldData>\n")
    for (name, value) in record
        n = string(length(value))
        if eltype(value) <: AbstractString
            codes = join((string(c) for s in value for c in (codeunits(s)..., 0x00)), ' ')
            write(io, "<Array type=\"String\" Name=\"", name, "\" NumberOfTuples=\"",
                      n, "\" format=\"ascii\">\n", codes, "\n</Array>\n")
        else
            kind = eltype(value) <: Integer ? "Int64" : "Float64"
            write(io, "<DataArray type=\"", kind, "\" Name=\"", name,
                      "\" NumberOfTuples=\"", n, "\" format=\"ascii\">\n",
                      join((string(v) for v in value), ' '), "\n</DataArray>\n")
        end
    end
    write(io, "</FieldData>\n")
    return io
end

# ---------------------------------------------------------------------------
# VTK output: dependency-free parallel structured output with appended raw
# binary and Float32 payloads. The metric selects one of two grid types.
#
#   RectilinearGrid (.vtr / .pvtr) is used when the physical grid is a tensor
#     product of three coordinate vectors: Cartesian and stretched grids, and
#     polar grids whose angular dimensions are collapsed. An axisymmetric (r, z)
#     run is written this way because the meridional half-plane is the computed
#     domain and a rectangle represents it correctly.
#
#   StructuredGrid (.vts / .pvts) is used when an angular dimension is resolved.
#     Writing (r, θ, z) as a rectilinear grid would draw the domain unwrapped,
#     as an angular box, not an annulus, so these grids carry an
#     explicit Cartesian position per point. Vectors are rotated to the same
#     frame: the solver's velocity components are coordinate-aligned
#     (u_r, u_θ, u_z), and a glyph or streamline drawn from those components on a
#     wrapped grid would point in the wrong direction.
#
# The parallel structured formats count extents in points, and a reader
# assembles the whole extent from the cells of its pieces, so neighboring pieces
# must share their boundary plane: pieces `0 40` and `40 80` cover the cell
# between points 40 and 41, and pieces `0 40` and `41 80` leave it in neither.
# ParaView's reader then refuses the whole file. Each rank therefore writes the
# first output plane of its high neighbor along every split dimension
# (`_close_seams`), and a point on a shared plane appears in two pieces with the
# same value, which `GhostLevel="0"` permits.

_extent_str(lo, hi) = join(("$(lo[d]) $(hi[d])" for d in 1:3), " ")

"""
Byte order declared in every VTK header written here. The appended raw blocks
are `write`n in the host's native order, so the declaration is derived from
`Base.ENDIAN_BOM` and not fixed: a file written on a big-endian host and
labelled `LittleEndian` reads as noise, and the format has no check for it.
"""
const VTK_BYTE_ORDER = Base.ENDIAN_BOM == 0x04030201 ? "LittleEndian" : "BigEndian"

# A resolved angular dimension makes the grid curvilinear; a collapsed angular
# dimension leaves a tensor-product grid.
_curvilinear(solver::Union{Solver,PatchSolver}) = _curvilinear(solver, solver.metric)
_curvilinear(solver::Union{Solver,PatchSolver}, ::CartesianMetric) = false
# Read from the whole-grid extents, which a multi-patch solver also carries.
_curvilinear(solver::Union{Solver,PatchSolver}, ::CylindricalMetric) = solver.n_global[2] > 1
_curvilinear(solver::Union{Solver,PatchSolver}, ::SphericalMetric) =
    solver.n_global[2] > 1 || solver.n_global[3] > 1

"""
Extension of the container `save_vtk` will write for this solver: the
multiblock `.vtm` index for a patch layout, and otherwise the parallel
container of the grid type the metric selects, `.pvts` or `.pvtr`.
"""
container_extension(solver::Solver) =
    _multipatch(solver) ? ".vtm" : (_curvilinear(solver) ? ".pvts" : ".pvtr")

# Coordinate surface → Cartesian position. Conventions are metric.jl's:
# cylindrical (r, θ, z), spherical (r, θ_polar, φ).
_cartesian_position(::CartesianMetric, x1, x2, x3) = (x1, x2, x3)
_cartesian_position(::CylindricalMetric, r, θ, z) = (r * cos(θ), r * sin(θ), z)
_cartesian_position(::SphericalMetric, r, θ, φ) =
    (r * sin(θ) * cos(φ), r * sin(θ) * sin(φ), r * cos(θ))

# ...and the matching rotation of a coordinate-aligned vector into that frame.
_cartesian_vector(::CartesianMetric, v, x1, x2, x3) = v
function _cartesian_vector(::CylindricalMetric, v, r, θ, z)
    vr, vθ, vz = v
    (vr * cos(θ) - vθ * sin(θ), vr * sin(θ) + vθ * cos(θ), vz)
end
function _cartesian_vector(::SphericalMetric, v, r, θ, φ)
    vr, vθ, vφ = v
    st, ct, sp, cp = sin(θ), cos(θ), sin(φ), cos(φ)
    (vr * st * cp + vθ * ct * cp - vφ * sp,
     vr * st * sp + vθ * ct * sp + vφ * cp,
     vr * ct - vθ * st)
end

"""
Field names [`save_vtk`](@ref) writes when none are requested. These are the
fields it wrote before field selection was added, so existing calls are
unaffected.
"""
const DEFAULT_VTK_FIELDS = (:rho, :velocity, :p, :T_ion, :Y)

# Preparation cost per name. A field derived from a velocity gradient requires a
# full gradient pass; an artificial coefficient requires that pass and
# `compute_artificial!`. Requesting neither retains the original cost of a single
# `primitives!` call.
_wants_gradients(name::Symbol) =
    name in (:vorticity, :vorticity_magnitude, :qcriterion, :divergence,
             :schlieren, :strain_mag)
_wants_artificial(name::Symbol) =
    name in (:mu_art, :beta_art, :kappa_art, :D_art, :sensor, :strain_mag)

# `sensor` is the patch's held sensor where its level took the level-wide pass
# (`_output_level_artificial!`), and `nothing` elsewhere.
function _prepare_fields!(solver::PatchSolver, Q, fields, sensor=nothing)
    if any(_wants_gradients, fields) || any(_wants_artificial, fields)
        # This exchanges halos, so ρ and the velocities are valid into the halo
        # and the derivative passes remain accurate at a rank boundary. It also
        # overwrites `grad_u` and the artificial coefficients. `compute_rhs!`
        # rebuilds the gradients at every stage; the coefficients outlive the
        # step, so a caller wanting them holds the request inside
        # `preserving_artificial`.
        compute_primitives_and_gradients!(solver, Q)
        any(_wants_artificial, fields) && _output_artificial!(solver, Q, sensor)
    else
        primitives!(solver, Q)   # halos may be stale but the interior is what we write
    end
    return solver
end

# --- Observation without perturbation ---------------------------------------
#
# The artificial coefficient arrays are the one piece of per-point state the
# integrator carries between steps. `max_rate` reads them for its diffusive
# rate at the top of the next step. `compute_artificial!` rebuilds them from
# whatever state it is handed, so an observational call that asks for a
# coefficient field at a step boundary replaces the coefficients the last
# Runge–Kutta stage left, and the
# next timestep changes although the conserved state did not. Measured on a
# 64-point Sod at cfl = 0.15: one `field_array(solver, Q, :beta_art)` after the
# first step moved the next dt from 1.8692671e-3 to 1.8683252e-3.
#
# The diagnostic still computes in place, and the coefficients are restored
# afterwards, so a run that observes nothing pays nothing. The copies hold one
# padded array per coefficient (three plus one per species) for the duration of
# the call, and none at all where the artificial properties are disabled and
# `art_arrays` is empty.

_artificial_targets(solver::Solver) =
    [art_arrays(PatchSolver(solver, p)) for p in getfield(solver, :patches)]
_artificial_targets(ps::PatchSolver) = [art_arrays(ps)]

"""
    preserving_artificial(f, solver, active = true)

Run `f()` and restore the artificial coefficient arrays of every patch
`solver` holds to the values they carried on entry, so that an observational
call leaves the integrator's next timestep and regrid decision unchanged.
`active = false` runs `f()` with no copies, for a request that does not reach
`compute_artificial!`. The return value is that of `f`.
"""
function preserving_artificial(f, solver::Union{Solver,PatchSolver},
                               active::Bool=true)
    active || return f()
    targets = _artificial_targets(solver)
    saved = [map(_dense_copy, arrays) for arrays in targets]
    try
        return f()
    finally
        for (arrays, copies) in zip(targets, saved),
            (dst, src) in zip(arrays, copies)
            _assign!(dst, src)
        end
    end
end

# --- Subsampling -------------------------------------------------------------
#
# A stride writes every s-th point. Every rank must select the same s-th point,
# so the retained set is defined on the global index as {1, 1+s, 1+2s, ...} and
# each rank writes its own intersection with that set. Striding a rank's block
# from its own first local point would give the pieces offset lattices that
# neither tile nor align. The result is a doubled or missing plane at a rank
# boundary, not an error.
#
# Extents are then expressed in the coarse index space, where global index g
# sits at (g − 1) ÷ s. The resulting per-rank ranges are contiguous, disjoint,
# and cover the coarse grid's points; the shared planes below then cover the
# cells between them.
#
# Subsampling reduces file size and write time by s³. It does not reduce the
# cost of producing the fields: a gradient or schlieren pass still runs over the
# whole local block before any point is sampled.

# Positivity is checked here, separately from the emptiness test below, because
# `_stride_ranges` divides by the stride, and a zero would fault before any
# check could run. Every rank receives the same stride, so a local throw is
# consistent across the communicator.
function _normalize_stride(stride)::NTuple{3,Int}
    st = stride isa Integer ? ntuple(_ -> Int(stride), 3) :
                              ntuple(d -> Int(stride[d]), 3)
    all(>=(1), st) ||
        throw(ArgumentError("save_vtk: stride must be >= 1 in every dimension, " *
                            "got $st"))
    return st
end

# --- Slicing -----------------------------------------------------------------
#
# `slice = (d, g)` writes the single plane at global index `g` of dimension `d`,
# which is the cheap way to watch a 3-D run: a mid-plane of a 512³ grid is 1/512
# of the data. It reuses the stride machinery, since a slice is the degenerate
# retained set {g} along one dimension and the strided set along the other two.
#
# Empty ranges have different meanings for strides and slices. Under a stride,
# an empty range is an error because every rank must contribute a piece. Under
# a slice, an empty range is expected: only the ranks whose block spans `g` hold
# any of the plane, and the rest write nothing. The parallel
# container therefore lists fewer pieces than there are ranks, and the writers
# omit ranks with no points, avoiding degenerate extents.
#
# The plane is kept as a 3-D grid one point thick and is not collapsed to a
# 2-D topology. Readers render it identically, and every extent, sidecar
# dimension and hyperslab below keeps working unchanged.

_slice_dim(slice) = slice === nothing ? 0 : Int(slice[1])

"""
Local interior indices this rank writes along each dimension, given `stride` and
an optional `slice`. Empty along the sliced dimension on a rank whose block does
not span the requested plane.
"""
function _output_ranges(solver::PatchSolver, stride::NTuple{3,Int}, slice)
    decomp = solver.decomp
    sd = _slice_dim(slice)
    sg = slice === nothing ? 0 : Int(slice[2])
    return ntuple(3) do d
        if d == sd
            i = sg - decomp.offset[d]
            (1 <= i <= decomp.n_local[d]) ? (i:1:i) : (1:1:0)
        else
            # Smallest local i ≥ 1 whose global index offset+i satisfies
            # (offset + i − 1) % s == 0.
            i0 = mod(-decomp.offset[d], stride[d]) + 1
            i0:stride[d]:decomp.n_local[d]
        end
    end
end

"Whether this rank holds any part of the output, which a slice makes rank-local."
_has_output(ranges) = all(!isempty, ranges)

# Extent of this rank's piece in the output grid's own index space, and the
# extent of that whole grid. The sliced dimension contributes a single point at
# index 0 on the ranks that hold it.
_output_piece_extent(solver::PatchSolver, stride, slice, ranges) = begin
    off = solver.decomp.offset
    sd = _slice_dim(slice)
    lo = ntuple(d -> d == sd ? 0 :
                     (off[d] + first(ranges[d]) - 1) ÷ stride[d], 3)
    hi = ntuple(d -> lo[d] + length(ranges[d]) - 1, 3)
    lo, hi
end

# --- Shared planes ------------------------------------------------------------
#
# Along dimension d a rank sends its first output plane to its low neighbor and
# appends the plane its high neighbor sends, so its piece ends on the
# neighbor's first point. The plane is the neighbor's own payload, not a value
# read from the halo: the next retained point lies up to `stride[d]` past the
# last owned one, so beyond the halo once the stride exceeds `n_halo`, and a
# derived field need not be valid in the halo at all. The dimensions are taken in order, each
# exchanging the payloads the previous ones extended, so the corner point of a
# 2-D or 3-D split arrives from the diagonal neighbor through the intermediate
# one. The coordinates of the appended plane need no message, since `xcoord` is
# defined at any local index.
#
# No piece extends across a periodic seam: the whole extent ends at the last
# global point, so the last rank along a periodic dimension neither receives
# nor sends there. Partners agree on whether to exchange under a slice as well,
# because two neighbors along d ≠ sd share their block along the sliced
# dimension and so either both hold the plane or neither does.

"""
Per dimension, whether this rank sends its first output plane to its low
neighbor and whether it receives one from its high neighbor (`_close_seams`).
Both are false along the sliced dimension and on a rank with no output.
"""
function _output_seams(solver::PatchSolver, slice, ranges)
    decomp = solver.decomp
    sd = _slice_dim(slice)
    held = _has_output(ranges)
    return ntuple(3) do d
        writes = held && d != sd
        (writes && decomp.offset[d] > 0,
         writes && decomp.offset[d] + decomp.n_local[d] < decomp.n_global[d])
    end
end

"The output `ranges` extended by one retained point on each receiving side."
_seam_ranges(ranges, stride, seams) =
    ntuple(d -> seams[d][2] ? (first(ranges[d]):stride[d]:
                               (last(ranges[d]) + stride[d])) : ranges[d], 3)

"""
    _close_seams(decomp, payloads, ncomp, shape, seams) -> Vector

`payloads[m]` holds `ncomp[m]` components per point of a block of `shape`
points, component fastest and then i, j, k, as the piece writers lay them out.
Return them extended by the first plane of the high neighbor along each
dimension `seams` marks, one `MPI.Sendrecv!` per such dimension over
`decomp.comm`. Every rank of a seam must call this with the same payload
layout.
"""
function _close_seams(decomp::Decomp, payloads::AbstractVector{Vector{T}}, ncomp,
                      shape::NTuple{3,Int}, seams) where {T}
    out = collect(payloads)
    for d in 1:3
        send, recv = seams[d]
        (send || recv) || continue
        blocks = [reshape(p, nc, shape...) for (p, nc) in zip(out, ncomp)]
        planes = [vec(selectdim(b, d + 1, 1:1)) for b in blocks]
        sbuf = reduce(vcat, planes; init=T[])
        rbuf = similar(sbuf)
        lo, hi = decomp.neighbors[d]
        MPI.Sendrecv!(sbuf, rbuf, decomp.comm; dest=send ? lo : PNULL,
                      source=recv ? hi : PNULL, sendtag=50 + d, recvtag=50 + d)
        recv || continue
        at = 0
        for (m, (b, plane)) in enumerate(zip(blocks, planes))
            got = reshape(view(rbuf, at+1:at+length(plane)),
                          size(selectdim(b, d + 1, 1:1)))
            out[m] = vec(cat(b, got; dims=d + 1))
            at += length(plane)
        end
        shape = ntuple(k -> k == d ? shape[k] + 1 : shape[k], 3)
    end
    return out
end

# The field entries of `vtk_field_entries` with the high neighbors' planes
# appended, for the piece over `_seam_ranges`.
function _close_seams(solver::PatchSolver, entries, ranges, seams)
    any(s -> s[1] || s[2], seams) || return entries
    data = _close_seams(solver.decomp, [e[3] for e in entries], [e[2] for e in entries],
                        length.(ranges), seams)
    return Tuple{String,Int,Vector{Float32}}[(e[1], e[2], v)
                                             for (e, v) in zip(entries, data)]
end

_output_whole_extent(solver::PatchSolver, stride, slice) = begin
    n = _output_global(solver, stride, slice)
    ntuple(d -> 0, 3), ntuple(d -> n[d] - 1, 3)
end

_output_global(solver::PatchSolver, stride, slice) = begin
    n = solver.decomp.n_global
    sd = _slice_dim(slice)
    ntuple(d -> d == sd ? 1 : length(1:stride[d]:n[d]), 3)
end

# A stride large enough to leave a rank with no points along a dimension gives
# that rank no valid piece to write. The test is collective, making every rank
# throw; a single rank throwing would leave the others blocked in the Allgather
# below. The sliced dimension is exempt because it is empty off the plane.
function _check_output(solver::PatchSolver, stride::NTuple{3,Int}, slice, ranges)
    sd = _slice_dim(slice)
    if slice !== nothing
        n = solver.decomp.n_global
        1 <= sd <= 3 ||
            throw(ArgumentError("save_vtk: slice dimension must be 1, 2 or 3, " *
                                "got $sd"))
        g = Int(slice[2])
        1 <= g <= n[sd] ||
            throw(ArgumentError("save_vtk: slice index $g is outside " *
                                "1:$(n[sd]) along dimension $sd"))
    end
    bad = MPI.Allreduce(Int[d != sd && isempty(ranges[d]) for d in 1:3], max,
                        solver.decomp.comm)
    any(>(0), bad) || return nothing
    dims = join(("xyz"[d] for d in 1:3 if bad[d] > 0), ", ")
    throw(ArgumentError("save_vtk: stride $stride leaves a rank with no points " *
                        "along $dims; reduce the stride or use fewer ranks in " *
                        "that dimension"))
end

# The output path below indexes fields point by point, which device storage
# does not allow: a device field is downloaded first (`_host_field`, halo.jl).

# The mass fractions of every species on the host, as `mole_fraction` reads them.
_host_mass_fractions(solver::PatchSolver) =
    [_host_field(solver.Y[sp]) for sp in 1:solver.equations.n_species]

_interior(solver::PatchSolver, a, ranges) = begin
    a = _host_field(a)
    o1, o2, o3 = solver.decomp.n_halo_d
    Float32[a[i+o1, j+o2, k+o3]
            for i in ranges[1], j in ranges[2], k in ranges[3]][:]
end

# Interleaved 3-component payload, rotated into the Cartesian frame when the
# grid being written is curvilinear.
function _interior_vector(solver::PatchSolver, a1, a2, a3, rotate::Bool, ranges)
    a1, a2, a3 = _host_field(a1), _host_field(a2), _host_field(a3)
    npts = prod(length.(ranges))
    out = Vector{Float32}(undef, 3 * npts)
    o1, o2, o3 = solver.decomp.n_halo_d
    idx = 1
    for k in ranges[3], j in ranges[2], i in ranges[1]
        I = CartesianIndex(i + o1, j + o2, k + o3)
        v = (a1[I], a2[I], a3[I])
        if rotate
            v = _cartesian_vector(solver.metric, v, xcoord(solver, 1, i),
                                  xcoord(solver, 2, j), xcoord(solver, 3, k))
        end
        out[idx] = v[1]; out[idx+1] = v[2]; out[idx+2] = v[3]
        idx += 3
    end
    return out
end

# |∇ρ|, the numerical schlieren used to visualize shock structure. It requires
# its own derivative pass because `grad_u` carries velocity gradients only.
# `deriv_scaled_along!` is a distributed solve. Every rank traverses the same
# `fields` tuple in the same order, preserving its collective call order.
function _schlieren(solver::PatchSolver)
    g = similar(solver.rho)
    acc = zeros(eltype(solver.rho), size(solver.rho))
    for d in 1:3
        solver.decomp.active[d] || continue
        # a scalar is even across a fold
        deriv_scaled_along!(g, solver.rho, solver, d, 1)
        gh = _host_field(g)
        @inbounds for idx in eachindex(acc)
            acc[idx] += gh[idx] * gh[idx]
        end
    end
    @inbounds for idx in eachindex(acc)
        acc[idx] = sqrt(acc[idx])
    end
    return acc
end

# grad_u[d, j] is ∂u_j/∂x_d, so the curl reads the off-diagonal pairs.
_vorticity_arrays(solver::PatchSolver) = begin
    _check_scratch_writer(solver, :gradients, :vorticity)
    g = _host_gradients(solver)
    w1, w2, w3 = (_host_similar(solver.rho) for _ in 1:3)
    @inbounds for idx in eachindex(w1)
        w1[idx] = g[2, 3][idx] - g[3, 2][idx]
        w2[idx] = g[3, 1][idx] - g[1, 3][idx]
        w3[idx] = g[1, 2][idx] - g[2, 1][idx]
    end
    (w1, w2, w3)
end

# Mole (number) fraction of one species over the padded array, through the EOS
# contract's `mole_fraction`, which the species channels of the artificial
# diffusivity also read. `Y` is `_host_mass_fractions(solver)`, which a caller
# taking every species passes once.
function _mole_fraction_array(solver::PatchSolver, species::Int,
                              Y=_host_mass_fractions(solver))
    out = _host_similar(solver.rho)
    eos = solver.eos
    n_species = solver.equations.n_species
    @inbounds for I in CartesianIndices(out)
        out[I] = mole_fraction(eos, species, Y, I, n_species)
    end
    return out
end

# The velocity gradients on the host, indexed as `solver.grad_u` is.
_host_gradients(solver::PatchSolver) =
    [_host_field(solver.grad_u[a, b]) for a in 1:3, b in 1:3]

# A derived field `f(idx)` on the host; `f` reads the host arrays its caller
# downloaded.
function _scalar_from(solver::PatchSolver, f)
    out = _host_similar(solver.rho)
    @inbounds for idx in eachindex(out)
        out[idx] = f(idx)
    end
    return out
end

"""
Scalar report variables that [`scalar_field`](@ref) resolves to a full padded
array, in the order its error message lists them. The vector names (`:velocity`,
`:vorticity`) are not among them, since `scalar_field` rejects those; the
species-expanded names (`:Y`, `:X`, `:D_art`) are omitted because they name one array
per species, which [`vtk_field_entries`](@ref) and the viz wrappers expand.
"""
const SCALAR_FIELD_NAMES = (:rho, :p, :T_ion, :c, :u, :v, :w, :mach, :divergence,
                            :vorticity_magnitude, :qcriterion, :schlieren,
                            :strain_mag, :sensor, :mu_art, :beta_art, :kappa_art)

"""
    scalar_field(solver, name::Symbol; species=1) -> AbstractArray{<:Real,3}

The full padded array of one named scalar report variable, read from the solver
or derived from its gradient and artificial fields. This is the single catalog
that both [`save_vtk`](@ref) (via `vtk_field_entries`) and the viz extraction API
([`field_array`](@ref)) resolve names through, so the two cannot drift.
The constant `SCALAR_FIELD_NAMES` lists the names other than the per-species
ones. An unrecognized name throws `ArgumentError`, as does a vector name such as
`:velocity`.

The stored fields are returned as the solver's own arrays, not as copies,
so writing to the result writes to the solver: `:rho`, `:p`, `:T_ion`, `:c`, the
velocity components `:u`/`:v`/`:w`, the per-species `:Y` and `:D_art` (selected
by `species`), and `:strain_mag`, `:sensor`, `:mu_art`, `:beta_art`,
`:kappa_art`. The per-species mole (number) fraction `:X` and the derived names
`:mach`, `:divergence`, `:vorticity_magnitude`,
`:qcriterion` and `:schlieren` allocate a new array, a host `Array` whatever
the storage, and assume the relevant gradient and artificial passes have run;
`save_vtk` and `field_array` arrange that, and `field_array` also copies in
every case.

`:strain_mag`, `:sensor`, and the names derived from the velocity gradients
read [`RHSWorkspace`](@ref) scratch, which the patches of equal extent on a
rank share. For a patch other than the one whose pass wrote that scratch last,
they raise `ArgumentError`.

`:schlieren` takes a distributed derivative pass, so every rank in the
directional sub-communicators must reach this call in the same order.

The result is valid only over the interior unless halos have been refreshed.
"""
function scalar_field(solver::PatchSolver, name::Symbol; species::Int=1)
    if name === :rho
        return solver.rho
    elseif name === :p
        return solver.p
    elseif name === :T_ion
        return solver.T_ion
    elseif name === :c
        return solver.c
    elseif name === :u
        return solver.u
    elseif name === :v
        return solver.v
    elseif name === :w
        return solver.w
    elseif name === :Y
        return solver.Y[species]
    elseif name === :X
        return _mole_fraction_array(solver, species)
    elseif name === :D_art
        return solver.D_art[species]
    elseif name === :mach
        u, v, w, c = map(_host_field, (solver.u, solver.v, solver.w, solver.c))
        return _scalar_from(solver, idx -> sqrt(u[idx]^2 + v[idx]^2 + w[idx]^2) / c[idx])
    elseif name === :divergence
        _check_scratch_writer(solver, :gradients, name)
        gd = _host_gradients(solver)
        return _scalar_from(solver, idx -> gd[1, 1][idx] + gd[2, 2][idx] + gd[3, 3][idx])
    elseif name === :vorticity_magnitude
        w1, w2, w3 = _vorticity_arrays(solver)
        return _scalar_from(solver, idx -> sqrt(w1[idx]^2 + w2[idx]^2 + w3[idx]^2))
    elseif name === :qcriterion
        # Q = ½(Ω_ij Ω_ij − S_ij S_ij): positive where rotation beats strain,
        # which is the usual vortex-core criterion.
        _check_scratch_writer(solver, :gradients, name)
        gq = _host_gradients(solver)
        return _scalar_from(solver, idx -> begin
            ss = 0.0; oo = 0.0
            for b in 1:3, a in 1:3
                s = 0.5 * (gq[a, b][idx] + gq[b, a][idx])
                o = 0.5 * (gq[a, b][idx] - gq[b, a][idx])
                ss += s * s; oo += o * o
            end
            0.5 * (oo - ss)
        end)
    elseif name === :schlieren
        return _schlieren(solver)
    elseif name === :strain_mag
        _check_scratch_writer(solver, :sensors, name)
        return solver.strain_mag
    elseif name === :sensor
        _check_scratch_writer(solver, :sensors, name)
        return solver.sensor
    elseif name === :mu_art
        return solver.mu_art
    elseif name === :beta_art
        return solver.beta_art
    elseif name === :kappa_art
        return solver.kappa_art
    end
    throw(ArgumentError("unknown field $name; known scalar names are " *
                        "rho, p, T_ion, c, u, v, w, mach, divergence, " *
                        "vorticity_magnitude, qcriterion, schlieren, strain_mag, " *
                        "sensor, mu_art, beta_art, kappa_art; and per-species " *
                        "Y, X, D_art (also velocity, vorticity as vectors)"))
end

"""
    vtk_field_entries(solver, Q, name, rotate, ranges)
        -> Vector{Tuple{String,Int,Vector{Float32}}}

Expand one requested field name into the Float32 payloads written by `save_vtk`,
each entry a `(label, ncomponents, data)` triple. `ranges` holds the local
interior indices to sample along each dimension, as `_output_ranges` returns
them. `rotate` requests the rotation of a vector field's coordinate-aligned
components into the Cartesian frame, which the curvilinear `.vts` grids need and
the rectilinear ones do not; it has no effect on a scalar name.

Most names produce a single entry via [`scalar_field`](@ref). `:Y`, `:X` and
`:D_art` produce one entry per species, and `:velocity` and `:vorticity` produce one
three-component entry. `Q` is taken for uniformity with the rest of the write
path and is not read.
"""
function vtk_field_entries(solver::PatchSolver, Q, name::Symbol, rotate::Bool, ranges)
    E = Tuple{String,Int,Vector{Float32}}
    if name === :velocity
        return E[("velocity", 3, _interior_vector(solver, solver.u, solver.v,
                                                  solver.w, rotate, ranges))]
    elseif name === :vorticity
        w1, w2, w3 = _vorticity_arrays(solver)
        return E[("vorticity", 3, _interior_vector(solver, w1, w2, w3, rotate, ranges))]
    elseif name === :Y
        return E[("Y$(sp)", 1, _interior(solver, solver.Y[sp], ranges))
                 for sp in 1:solver.equations.n_species]
    elseif name === :X
        Y = _host_mass_fractions(solver)
        return E[("X$(sp)", 1,
                  _interior(solver, _mole_fraction_array(solver, sp, Y), ranges))
                 for sp in 1:solver.equations.n_species]
    elseif name === :D_art
        return E[("D_art$(sp)", 1, _interior(solver, solver.D_art[sp], ranges))
                 for sp in 1:solver.equations.n_species]
    end
    return E[(String(name), 1, _interior(solver, scalar_field(solver, name), ranges))]
end

# Appended-data bookkeeping. Every block is an 8-byte UInt64 length followed by
# the payload (header_type="UInt64"), so an offset is the running sum of both.
function _appended_offsets(sizes)
    offs = Int[]
    total = 0
    for nbytes in sizes
        push!(offs, total)
        total += 8 + nbytes
    end
    return offs
end

function _write_appended(io, blocks)
    write(io, "<AppendedData encoding=\"raw\">\n_")
    for data in blocks
        write(io, UInt64(sizeof(data)))
        write(io, data)
    end
    write(io, "\n</AppendedData>\n</VTKFile>\n")
end

_piece_name(prefix, rank, ext) = string(prefix, ".r", lpad(rank, 4, '0'), ext)

"""
    save_vtk(solver, Q, prefix; fields = DEFAULT_VTK_FIELDS, stride = 1,
             slice = nothing)

Write one piece per rank plus a parallel container on rank 0, as Float32 point
data on the physical grid, including stretch mappings, and return `prefix`. The
pieces are `prefix.rNNNN.vtr` and the container `prefix.pvtr`, becoming `.vts`
and `.pvts` when an angular dimension is resolved; an existing file of either
name is truncated. Neighboring pieces share their boundary plane, as the
parallel formats require, so a point on it is written by both ranks with the
same value. Open the container in ParaView or VisIt. This writes a single
dump; use [`FieldWriter`](@ref) for a sequence.

`fields` selects what is written, as a tuple of names. The default is
[`DEFAULT_VTK_FIELDS`](@ref). Available:

| name | meaning |
|---|---|
| `:rho`, `:p`, `:T_ion`, `:c` | density, pressure, temperature, sound speed |
| `:velocity` | three-component velocity |
| `:Y` | mass fraction, one scalar per species |
| `:X` | mole (number) fraction, one scalar per species |
| `:mach` | \\|u\\|/c |
| `:divergence` | ∇·u |
| `:vorticity`, `:vorticity_magnitude` | ∇×u and its magnitude |
| `:qcriterion` | ½(Ω_ij Ω_ij − S_ij S_ij), positive in a vortex core |
| `:schlieren` | \\|∇ρ\\|, used to visualize shock structure |
| `:strain_mag`, `:sensor` | the artificial-property inputs |
| `:mu_art`, `:beta_art`, `:kappa_art`, `:D_art` | the artificial coefficients |

Preparation cost depends on the request. The default set requires one
`primitives!` pass, as before. A field derived from a velocity gradient adds a
full gradient pass, an artificial coefficient additionally requires
`compute_artificial!`, and `:schlieren` adds a further derivative pass. The
artificial fields report the local action of the regularization directly, which
no integrated diagnostic provides. Their arrays are restored to the values the
integrator left, at the cost of one copy of each for the duration of the call,
so a dump between steps does not change the next timestep or a regrid
decision.

`stride` writes every `stride`-th point, given either as one `Int` for all three
dimensions or as a 3-tuple. Points are selected on the **global** index, so every
rank samples the same lattice and the pieces still tile; extents are written in
the resulting coarse index space. At 512³ a stride of 4 reduces a 2.7 GB default
dump to 43 MB.

`slice = (d, g)` writes only the plane at global index `g` of dimension `d`, as a
grid one point thick in that dimension. A mid-plane of a 512³ run is 1/512 of the
data, which makes a frequent 2-D time series affordable where a 3-D one is
not. Only the ranks whose block spans `g` write a piece, so the container lists
fewer pieces than there are ranks; the rest write nothing. `slice` composes with
`stride`, which then applies to the two dimensions still resolved.

Every piece and the container carry a record of the run as VTK `FieldData`,
from which a reader of the file takes what it would otherwise be given by
keyword:

- `species_names`: the species of `Y1`, `Y2`, ... in that order.
- `gas_constants`: the per-species gas constant R in the EOS's units, written
  for `IdealMixture` and `Nasa9Mixture` only.
- `metric`: `cartesian`, `cylindrical` or `spherical`.
- `boundary`: six strings, the low and the high face of each dimension:
  `periodic`, `mirror` (a [`SymmetryPlaneBC`](@ref)), `axis` (an
  [`AxisBC`](@ref), [`OriginBC`](@ref) or [`PoleBC`](@ref)), or `open` (every
  wall, inflow and outflow).
- `domain`: six reals, the low and the high bound of each dimension, as
  [`domain_bounds`](@ref) gives them.
- `TIME`: the solver time.
- `n_global`: the global node count of the solver's grid, whatever the stride
  and the slice.
- `n_sampled`: the node count of the grid as written, which a stride or a
  slice makes smaller than `n_global`.
- `stride`: the stride of this file.

A strided file's coordinates fix neither the period of a periodic dimension nor
the position of a mirror plane, half a spacing outside the first node; the
bounds and the global node count fix both. A string array is written as VTK's own
writer writes one, the characters' codes with each string zero-terminated.

Subsampling reduces file size and write time only. The fields are still produced
over the whole local block before any point is sampled, so a strided or sliced
dump costs the same to compute as a full one, including on a rank that holds
none of the plane, which must still reach the distributed solves behind the
derived fields. A stride large enough to leave a rank with no points throws, and
does so collectively, so no rank is left blocked while another raises.

Every rank in `solver.comm` must call this function with the same `fields`,
`stride`, and `slice`, since the derived fields run distributed solves in tuple
order.
"""
function save_vtk(solver::PatchSolver, Q, prefix::AbstractString;
                  fields=DEFAULT_VTK_FIELDS, stride=1, slice=nothing)
    return preserving_artificial(solver, any(_wants_artificial, fields)) do
        frame = _field_frame(solver, Q, fields, stride, slice)
        entries, written, _ = _seamed_frame(solver, frame)
        st = frame.stride
        record = output_record(_owner(solver), st, _output_global(solver, st, slice))
        return frame.curvilinear ?
            _save_vts(solver, entries, prefix, st, slice, written, record) :
            _save_vtr(solver, entries, prefix, st, slice, written, record)
    end
end

# --- The frame, in either format ------------------------------------------------
#
# A field dump of one patch extracts the same frame whichever format encodes
# it: the interior nodes this rank holds of the grid the stride and the slice
# select, and each requested field over them as Float32 entries
# (`vtk_field_entries`), after the derived-field pass the names call for.
# `_field_frame` builds it for the VTK writers below and for the HDF5 writer
# (ext/CompactLESHDF5Ext.jl); the VTK pieces then close the seams between
# ranks (`_seamed_frame`), and the HDF5 writer places each rank's block as a
# hyperslab of one dataset.
struct FieldFrame{R}
    stride::NTuple{3,Int}
    slice::Any
    ranges::R
    curvilinear::Bool
    entries::Vector{Tuple{String,Int,Vector{Float32}}}
end

# The frame of `fields` of the patch `ps` in state `Q`. `sensor` is that of
# `_prepare_fields!`. Collective: field extraction still runs on a rank
# holding no part of the plane, since the derived fields perform distributed
# solves, so every rank must reach them in the same order; only the write is
# skipped there. The coefficient arrays are overwritten where a field asks
# for them, so the caller holds this inside `preserving_artificial`.
function _field_frame(ps::PatchSolver, Q, fields, stride, slice;
                      curvilinear::Bool=_curvilinear(ps), sensor=nothing)
    st = _normalize_stride(stride)
    ranges = _output_ranges(ps, st, slice)
    _check_output(ps, st, slice, ranges)
    _prepare_fields!(ps, Q, fields, sensor)
    entries = Tuple{String,Int,Vector{Float32}}[]
    for name in fields
        append!(entries, vtk_field_entries(ps, Q, name, curvilinear, ranges))
    end
    return FieldFrame(st, slice, ranges, curvilinear, entries)
end

# The frame's entries extended by the first plane of each high neighbor
# (`_close_seams`), the ranges they then cover, and the seams themselves, for
# a VTK piece, whose extent must meet its neighbor's.
function _seamed_frame(ps::PatchSolver, frame::FieldFrame)
    seams = _output_seams(ps, frame.slice, frame.ranges)
    entries = _close_seams(ps, frame.entries, frame.ranges, seams)
    return entries, _seam_ranges(frame.ranges, frame.stride, seams), seams
end

# The Cartesian position of each node of `ranges`, component first and then
# i, j, k: the point layout both a structured VTK piece and an XDMF XYZ
# geometry read.
function _cartesian_points(solver::PatchSolver, ranges)
    points = Array{Float64}(undef, 3, length.(ranges)...)
    for (kk, k) in enumerate(ranges[3]), (jj, j) in enumerate(ranges[2]),
        (ii, i) in enumerate(ranges[1])
        x, y, z = _cartesian_position(solver.metric, xcoord(solver, 1, i),
                                      xcoord(solver, 2, j), xcoord(solver, 3, k))
        points[1, ii, jj, kk] = x
        points[2, ii, jj, kk] = y
        points[3, ii, jj, kk] = z
    end
    return points
end

# --- Rectilinear: three coordinate vectors, no per-point geometry.

function _save_vtr(solver::PatchSolver, entries, prefix::AbstractString, stride,
                   slice, ranges, record)
    decomp = solver.decomp
    rank = MPI.Comm_rank(decomp.comm)
    lo, hi = _output_piece_extent(solver, stride, slice, ranges)
    _has_output(ranges) || return _write_parallel_container(
        solver, entries, prefix, lo, hi, false, stride, slice, record)
    _write_vtr_piece(_piece_name(prefix, rank, ".vtr"), solver, entries, lo, hi,
                     ranges, nothing, record)
    _write_parallel_container(solver, entries, prefix, lo, hi, false, stride, slice,
                              record)
    return prefix
end

# One rectilinear piece at `path`, with the physical coordinates of `ranges`,
# the output record as `FieldData` and, when `ghost` is given, the
# `vtkGhostType` point array that blanks the nodes a child level covers (the
# multiblock writer below).
function _write_vtr_piece(path::AbstractString, solver::PatchSolver, entries, lo, hi,
                          ranges, ghost::Union{Nothing,Vector{UInt8}}, record)
    coords = ntuple(d -> Float64[xcoord(solver, d, i) for i in ranges[d]], 3)
    blocks = Any[coords[1], coords[2], coords[3]]
    append!(blocks, (data for (_, _, data) in entries))
    ghost === nothing || push!(blocks, ghost)
    offs = _appended_offsets(sizeof.(blocks))
    open(path, "w") do io
        write(io, "<?xml version=\"1.0\"?>\n")
        write(io, "<VTKFile type=\"RectilinearGrid\" version=\"1.0\" ",
                  "byte_order=\"", VTK_BYTE_ORDER, "\" header_type=\"UInt64\">\n")
        write(io, "<RectilinearGrid WholeExtent=\"", _extent_str(lo, hi), "\">\n")
        _write_field_data(io, record)
        write(io, "<Piece Extent=\"", _extent_str(lo, hi), "\">\n<Coordinates>\n")
        for d in 1:3
            write(io, "<DataArray type=\"Float64\" Name=\"", "xyz"[d],
                  "\" format=\"appended\" offset=\"", string(offs[d]), "\"/>\n")
        end
        write(io, "</Coordinates>\n<PointData>\n")
        for (fi, (name, nc, _)) in enumerate(entries)
            write(io, "<DataArray type=\"Float32\" Name=\"", name,
                  "\" NumberOfComponents=\"", string(nc),
                  "\" format=\"appended\" offset=\"", string(offs[3+fi]), "\"/>\n")
        end
        ghost === nothing ||
            write(io, "<DataArray type=\"UInt8\" Name=\"vtkGhostType\" ",
                      "NumberOfComponents=\"1\" format=\"appended\" offset=\"",
                      string(offs[end]), "\"/>\n")
        write(io, "</PointData>\n</Piece>\n</RectilinearGrid>\n")
        _write_appended(io, blocks)
    end
    return path
end

# --- Structured: an explicit Cartesian position per point.

function _save_vts(solver::PatchSolver, entries, prefix::AbstractString, stride,
                   slice, ranges, record)
    decomp = solver.decomp
    rank = MPI.Comm_rank(decomp.comm)
    lo, hi = _output_piece_extent(solver, stride, slice, ranges)
    _has_output(ranges) || return _write_parallel_container(
        solver, entries, prefix, lo, hi, true, stride, slice, record)

    blocks = Any[_cartesian_points(solver, ranges)]
    append!(blocks, (data for (_, _, data) in entries))
    offs = _appended_offsets(sizeof.(blocks))

    open(_piece_name(prefix, rank, ".vts"), "w") do io
        write(io, "<?xml version=\"1.0\"?>\n")
        write(io, "<VTKFile type=\"StructuredGrid\" version=\"1.0\" ",
                  "byte_order=\"", VTK_BYTE_ORDER, "\" header_type=\"UInt64\">\n")
        write(io, "<StructuredGrid WholeExtent=\"", _extent_str(lo, hi), "\">\n")
        _write_field_data(io, record)
        write(io, "<Piece Extent=\"", _extent_str(lo, hi), "\">\n<Points>\n")
        write(io, "<DataArray type=\"Float64\" NumberOfComponents=\"3\" ",
                  "format=\"appended\" offset=\"", string(offs[1]), "\"/>\n")
        write(io, "</Points>\n<PointData>\n")
        for (fi, (name, nc, _)) in enumerate(entries)
            write(io, "<DataArray type=\"Float32\" Name=\"", name,
                  "\" NumberOfComponents=\"", string(nc),
                  "\" format=\"appended\" offset=\"", string(offs[1+fi]), "\"/>\n")
        end
        write(io, "</PointData>\n</Piece>\n</StructuredGrid>\n")
        _write_appended(io, blocks)
    end
    _write_parallel_container(solver, entries, prefix, lo, hi, true, stride, slice,
                              record)
    return prefix
end

# --- The container, identical in shape for both grid types, and carrying the
# record as its pieces do.

function _write_parallel_container(solver::PatchSolver, entries, prefix, lo, hi,
                                   curvilinear::Bool, stride, slice, record)
    decomp = solver.decomp
    rank = MPI.Comm_rank(decomp.comm)
    P = MPI.Comm_size(decomp.comm)
    # Gather every rank's piece extent so rank 0 can write the container. This
    # is the only communication in the writer, and the reason it is collective.
    allext = MPI.Allgather(Int64[lo..., hi...], decomp.comm)
    rank == 0 || return prefix

    kind = curvilinear ? "StructuredGrid" : "RectilinearGrid"
    piece_ext = curvilinear ? ".vts" : ".vtr"
    open(string(prefix, curvilinear ? ".pvts" : ".pvtr"), "w") do io
        glo, ghi = _output_whole_extent(solver, stride, slice)
        write(io, "<?xml version=\"1.0\"?>\n")
        write(io, "<VTKFile type=\"P", kind, "\" version=\"1.0\" ",
                  "byte_order=\"", VTK_BYTE_ORDER, "\" header_type=\"UInt64\">\n")
        write(io, "<P", kind, " WholeExtent=\"", _extent_str(glo, ghi),
                  "\" GhostLevel=\"0\">\n")
        _write_field_data(io, record)
        if curvilinear
            write(io, "<PPoints>\n<PDataArray type=\"Float64\" ",
                      "NumberOfComponents=\"3\"/>\n</PPoints>\n")
        else
            write(io, "<PCoordinates>\n")
            for d in 1:3
                write(io, "<PDataArray type=\"Float64\" Name=\"", "xyz"[d], "\"/>\n")
            end
            write(io, "</PCoordinates>\n")
        end
        write(io, "<PPointData>\n")
        for (name, nc, _) in entries
            write(io, "<PDataArray type=\"Float32\" Name=\"", name,
                  "\" NumberOfComponents=\"", string(nc), "\"/>\n")
        end
        write(io, "</PPointData>\n")
        for r in 0:(P-1)
            e = allext[6r+1:6r+6]
            plo = (e[1], e[2], e[3]); phi = (e[4], e[5], e[6])
            # A rank holding no part of a slice wrote no piece file, and has
            # hi < lo to say so. Listing it would name a file that is not there.
            any(phi[d] < plo[d] for d in 1:3) && continue
            write(io, "<Piece Extent=\"", _extent_str(plo, phi),
                  "\" Source=\"", basename(_piece_name(prefix, r, piece_ext)),
                  "\"/>\n")
        end
        write(io, "</P", kind, ">\n</VTKFile>\n")
    end
    return prefix
end
# --- Patch layouts and the refinement hierarchy: one piece per patch per
# rank under a multiblock index.
#
# A refined run's patches have different node spacings, so no single
# rectilinear grid holds them: each held patch writes this rank's piece as its
# own `.vtr` in the patch's node index space, and rank 0 lists every piece
# under a `.vtm` multiblock index, one block per level. The pieces are the
# files the single-patch writer produces, physical coordinates included, so a
# reader composes them by position. A coarse node a child level covers
# entirely (`Patch.covered`, all eight orthant bits) is blanked through the
# VTK ghost-point convention (`vtkGhostType` = HIDDENPOINT), so the composite
# shows the finest data at every point; a node on the coarse-fine face is
# half covered, stays visible, and the face is drawn once. `stride` acts in
# each patch's own node space; `slice` names a root node plane, mapped to the
# coincident node of each patch, and a patch the plane misses writes no
# piece. Refinement takes the Cartesian metric or the cylindrical one with θ
# collapsed, so every piece is rectilinear.

const VTK_HIDDENPOINT = UInt8(2)

"The `.vtr` piece of one patch: `prefix.L<level>.T<tile>.r<rank>.vtr`."
_patch_piece_name(prefix, level::Int, tile::Int, rank::Int) =
    string(prefix, ".L", level, ".T", lpad(tile, 4, '0'), ".r", lpad(rank, 4, '0'),
           ".vtr")

# `slice = (d, g)` on the root's node lattice, in the node space of the patch
# `ps` holds: root node g is level-ℓ node 3^ℓ (g − 1) + 1, less the patch's
# offset on that level. A tile across a periodic seam holds a plane near the
# seam's low side a period on (`_level_period`). `nothing` stays `nothing`.
function _patch_slice(ps::PatchSolver, slice)
    slice === nothing && return nothing
    d, g = Int(slice[1]), Int(slice[2])
    m = 3^ps.patch.level * (g - 1) + 1 - ps.patch.region.offset[d]
    P = _level_period(ps.solver, ps.patch.level)[d]
    return (d, P > 0 && m < 1 ? m + P : m)
end

"""
The `vtkGhostType` point array of a patch over the output `ranges`: the
hidden-point flag where a child level covers a node's whole quadrature cell
(`Patch.covered` at every orthant bit), zero elsewhere.
"""
function _vtk_ghost_points(ps::PatchSolver, ranges)
    o1, o2, o3 = ps.decomp.n_halo_d
    covered = ps.amr.covered
    return UInt8[covered[i+o1, j+o2, k+o3] == 0xff ? VTK_HIDDENPOINT : 0x00
                 for i in ranges[1], j in ranges[2], k in ranges[3]][:]
end

"""
    save_vtk(solver, Q, prefix; fields, stride, slice)

The output of a refined (or patch-partitioned) solver: one `.vtr` piece per
patch this rank holds, `prefix.L<level>.T<tile>.r<rank>.vtr`, listed by
rank 0 under the multiblock index `prefix.vtm`, one block per level. Open
the `.vtm`. A coarse node a child level covers entirely is blanked through
the `vtkGhostType` point array, so the composite renders the finest data at
every point and the coarse-fine faces once. `fields` and `stride` mean what
they do above, the stride acting in each patch's own node space; `slice`
names a plane of the **root** lattice, which each patch maps to its own
coincident node, and a patch the plane misses writes no piece. On a refined
level of several tiles the artificial coefficients and `:sensor` are those the
level's right-hand side computes over the whole level, which differ from a
tile's own within a few nodes of a face shared with another tile. Collective:
every rank walks its patches in patch order, each patch's derived fields run
on that patch's communicator, and the index gathers the piece list.

The `.vtm` and every piece carry the record described above. Its `n_global`
and `domain` are the root grid's and its `stride` acts in each patch's own
node space; a piece adds `level`, its refinement level, at which the spacing
is the root's divided by 3^`level` along every resolved dimension. A piece's
`n_sampled` is the node count of its own patch as written, the same in every
rank's piece of that patch; the `.vtm`, an index over several grids, carries
none.
"""
function save_vtk(solver::Solver, state::SimulationState,
                  prefix::AbstractString; fields=DEFAULT_VTK_FIELDS, stride=1,
                  slice=nothing)
    _multipatch(solver) ||
        return save_vtk(sole_patch(solver), sole_state(state), prefix; fields, stride,
                        slice)
    states = state.patches
    st = _normalize_stride(stride)
    if slice !== nothing
        sd, sg = Int(slice[1]), Int(slice[2])
        1 <= sd <= 3 ||
            throw(ArgumentError("save_vtk: slice dimension must be 1, 2 or 3, " *
                                "got $sd"))
        1 <= sg <= solver.n_global[sd] ||
            throw(ArgumentError("save_vtk: slice index $sg is outside " *
                                "1:$(solver.n_global[sd]) along dimension $sd"))
    end
    comm = solver.comm
    rank = MPI.Comm_rank(comm)
    levels = getfield(solver, :levels)
    patches = getfield(solver, :patches)
    # (level, tile) of each held patch; the root level's tiles are its patch
    # ids, which a slab layout numbers globally.
    tile_of = Dict{Int,Tuple{Int,Int}}()
    for (ℓ, lev) in enumerate(levels), (li, ti) in zip(lev.patches, lev.tiles)
        tile_of[li] = (ℓ - 1, ℓ == 1 ? patches[li].id : ti)
    end
    ensure_output_dir(prefix, comm)
    pieces = Int64[]
    wants_artificial = any(_wants_artificial, fields)
    return preserving_artificial(solver, wants_artificial) do
        held = wants_artificial ? _output_level_artificial!(solver, states) :
                                  Dict{Int,Any}()
        _save_patch_pieces!(pieces, solver, states, prefix, fields, st, slice,
                            tile_of, levels, patches, rank, held)
        _write_multiblock(solver, pieces, prefix, st)
        return prefix
    end
end

# One `.vtr` piece per held patch, in patch order, appending each written
# piece's `(level, tile)` to `pieces` for the index below.
function _save_patch_pieces!(pieces, solver::Solver, states, prefix, fields, st,
                             slice, tile_of, levels, patches, rank, held)
    for (li, p) in enumerate(patches)
        ps = PatchSolver(solver, p)
        ℓ, ti = tile_of[li]
        pslice = _patch_slice(ps, slice)
        # A patch the plane misses is skipped by every rank holding it, the
        # test being on the patch geometry alone, so its collectives below
        # are skipped together.
        pslice === nothing ||
            1 <= pslice[2] <= ps.decomp.n_global[pslice[1]] || continue
        frame = _field_frame(ps, states[li], fields, st, pslice; curvilinear=false,
                             sensor=get(held, li, nothing))
        ranges = frame.ranges
        _has_output(ranges) || continue
        entries, written, seams = _seamed_frame(ps, frame)
        ghost = ℓ < length(levels) - 1 ? _vtk_ghost_points(ps, ranges) : nothing
        ghost === nothing ||
            (ghost = only(_close_seams(ps.decomp, [ghost], (1,), length.(ranges), seams)))
        lo, hi = _output_piece_extent(ps, st, pslice, written)
        record = output_record(solver, st, _output_global(ps, st, pslice); level=ℓ)
        _write_vtr_piece(_patch_piece_name(prefix, ℓ, ti, rank), ps, entries, lo,
                         hi, written, ghost, record)
        push!(pieces, ℓ, ti)
    end
    return pieces
end

# The `.vtm` index: every rank's `(level, tile)` piece list gathered to rank
# 0, which lists the pieces of each level under one block, followed by the
# record as `FieldData` beside the block structure, where VTK's multiblock
# writer places a composite dataset's field data.
function _write_multiblock(solver::Solver, pieces::Vector{Int64},
                           prefix::AbstractString, stride::NTuple{3,Int})
    comm = solver.comm
    all_pieces = MPI.gather(pieces, comm; root=0)
    MPI.Comm_rank(comm) == 0 || return prefix
    open(string(prefix, ".vtm"), "w") do io
        write(io, "<?xml version=\"1.0\"?>\n")
        write(io, "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" ",
                  "byte_order=\"", VTK_BYTE_ORDER, "\" header_type=\"UInt64\">\n")
        write(io, "<vtkMultiBlockDataSet>\n")
        for ℓ in 0:nlevels(solver)-1
            write(io, "<Block index=\"", string(ℓ), "\" name=\"level ", string(ℓ),
                      "\">\n")
            k = 0
            for (r, v) in enumerate(all_pieces), m in 1:2:length(v)
                v[m] == ℓ || continue
                ti = Int(v[m+1])
                write(io, "<DataSet index=\"", string(k), "\" name=\"tile ",
                          string(ti), " rank ", string(r - 1), "\" file=\"",
                          basename(_patch_piece_name(prefix, ℓ, ti, r - 1)),
                          "\"/>\n")
                k += 1
            end
            write(io, "</Block>\n")
        end
        write(io, "</vtkMultiBlockDataSet>\n")
        _write_field_data(io, output_record(solver, stride, nothing))
        write(io, "</VTKFile>\n")
    end
    return prefix
end

# ---------------------------------------------------------------------------
# Output as a callback effect.
#
# A dump sequence requires two things a caller otherwise supplies by hand:
# uniquely named files, and a container recording the physical time of each one.
# `save_vtk` given a bare prefix provides neither, so a caller builds its own
# `lpad` and animates against the frame index, because no file records the
# time. This supplies both, and a trigger supplies the schedule.
#
# `_write_dump!` is the extension point. Naming, sequencing, and the collection
# file above it are independent of the output format. A format writing one
# shared file in place of one file per rank replaces that single call, as does
# one traversing a list of patches in place of the single block held by a rank.

"""
    FieldWriter(prefix; fields = DEFAULT_VTK_FIELDS, stride = 1, slice = nothing,
                pad = 4, collection = true, start_index = 0, format = :vtk)

Write a numbered field dump each time its trigger fires, together with a `.pvd`
collection recording the physical time of every frame. Use it as the effect of a
callback:

```julia
run!(solver, Q; tfinal = 2.5e-3,
     callback = Callback(EveryTime(5e-5),
                         FieldWriter("out/field", fields = (:rho, :velocity,
                                                            :schlieren, :sensor))))
```

The first frame is written as `out/field_0000.pvtr` with its per-rank pieces, and
each frame is recorded in `out/field.pvd`. Opening the `.pvd` in ParaView or
VisIt animates against physical time; opening the numbered containers as a file
series animates against the frame index instead. [`EveryTime`](@ref) supplies an
evenly spaced time schedule.

`fields`, `stride` and `slice` are passed through to [`save_vtk`](@ref), which
documents the available names, the cost of each, how points are selected for
subsampling, what a slice writes, and the record of the run every frame
carries. `pad` sets the width of the zero-padded frame number, and
`collection = false` suppresses the `.pvd`. On a grid with a resolved angular
dimension the container is `.pvts`, and the collection references it
accordingly.

Like the wrapped `save_vtk` call, this operation is collective and must run on
every rank. A [`Callback`](@ref) provides that guarantee. The first dump creates
`dirname(prefix)` if it does not exist. The effect returns `false` and so
never stops a run. The `wall_io` field records cumulative output time; callback
execution lies outside the interval recorded by `solver.wall_step`.

`start_index` is the number of the first frame, and defaults to 0. A writer
given the same prefix as an earlier one overwrites that one's frames unless it
starts past them, as a restart from [`load_checkpoint!`](@ref) requires:
the checkpoint carries the solver's run state and not the caller's frame
counter, so the number of the next frame has to be supplied here. The `.pvd` of
a restarted writer lists only the frames that writer wrote, since it has no
record of the times of the earlier ones.

`format = :hdf5` writes each frame with [`save_hdf5`](@ref), as one shared
`.h5` file and its own `.xmf` sidecar, and the collection as `prefix.xmf`, an
XDMF temporal collection with every frame's grid written inline. Open the
collection in ParaView or VisIt. It is replaced in one rename after each frame,
so an interrupted run leaves the collection of its last completed frame. This
format requires `using HDF5` and does not take a refined solver.
"""
mutable struct FieldWriter{F,S}
    prefix::String
    fields::F
    stride::NTuple{3,Int}
    slice::S
    pad::Int
    collection::Bool
    format::Symbol
    start_index::Int
    index::Int
    times::Vector{Float64}
    # Per frame, the grid description the HDF5 extension returns for the
    # collection; empty under `format = :vtk`.
    grids::Vector{Any}
    wall_io::Float64
end

function FieldWriter(prefix::AbstractString; fields=DEFAULT_VTK_FIELDS, stride=1,
                     slice=nothing, pad::Int=4, collection::Bool=true,
                     start_index::Int=0, format::Symbol=:vtk)
    format in (:vtk, :hdf5) ||
        throw(ArgumentError("FieldWriter: format must be :vtk or :hdf5, got :$format"))
    format === :hdf5 && !hdf5_available() &&
        _hdf5_required("FieldWriter(format = :hdf5)")
    return FieldWriter(String(prefix), fields, _normalize_stride(stride), slice, pad,
                       collection, format, start_index, start_index, Float64[], Any[],
                       0.0)
end

"Path stem of frame `m` (0-based) of a [`FieldWriter`](@ref), without extension."
frame_prefix(writer::FieldWriter, m::Integer) =
    string(writer.prefix, "_", lpad(m, writer.pad, '0'))

# Returns the frame's grid description under `format = :hdf5`, and `nothing`
# under `:vtk`, whose collection needs none.
function _write_dump!(writer::FieldWriter, solver, Q, stem)
    if writer.format === :hdf5
        return _hdf5_extension().write_field_frame(solver, Q, stem;
                                                   fields=writer.fields,
                                                   stride=writer.stride,
                                                   slice=writer.slice)
    end
    save_vtk(solver, Q, stem; fields=writer.fields, stride=writer.stride,
             slice=writer.slice)
    return nothing
end

function (writer::FieldWriter)(solver, Q)
    wall_0 = time_ns()
    comm = solver.comm
    # Once per writer, not once per frame, and keyed on the frame list because
    # `start_index` need not be zero.
    isempty(writer.times) && ensure_output_dir(writer.prefix, comm)
    grid = _write_dump!(writer, solver, Q, frame_prefix(writer, writer.index))
    push!(writer.times, Float64(solver.t))
    writer.format === :hdf5 && push!(writer.grids, grid)
    writer.index += 1
    if writer.collection && MPI.Comm_rank(comm) == 0
        if writer.format === :hdf5
            _hdf5_extension().write_xdmf_collection(writer)
        else
            _write_pvd(writer, container_extension(solver))
        end
    end
    writer.wall_io += (time_ns() - wall_0) / 1e9
    return false
end

# Rewritten in full on every dump, not appended to. The cost is O(frames) per
# frame, negligible at realistic frame counts, and in exchange a
# run terminated by the scheduler still leaves a valid collection naming every
# completed frame. An appended file would lack its closing tags and would not
# open at all.
function _write_pvd(writer::FieldWriter, ext::AbstractString)
    _replace_file(string(writer.prefix, ".pvd")) do io
        write(io, "<?xml version=\"1.0\"?>\n")
        write(io, "<VTKFile type=\"Collection\" version=\"1.0\" ",
                  "byte_order=\"", VTK_BYTE_ORDER, "\">\n<Collection>\n")
        for (m, t) in enumerate(writer.times)
            # Relative to the .pvd's own directory, which is where the pieces are.
            src = string(basename(frame_prefix(writer, writer.start_index + m - 1)),
                         ext)
            write(io, "<DataSet timestep=\"", string(t),
                  "\" group=\"\" part=\"0\" file=\"", src, "\"/>\n")
        end
        write(io, "</Collection>\n</VTKFile>\n")
    end
    return writer
end

# Write `path` through `body(io)` into a temporary file beside it, then rename
# it over `path`, so that an interruption during the write leaves the previous
# complete file. `Base.Filesystem.rename` replaces the destination in one
# call (rename(2), MoveFileEx on Windows). It falls back to a copy when that
# fails, as it does on Windows while a reader holds the old file open, and the
# copy refuses an existing destination, so the fallback is repeated here with
# `force`.
function _replace_file(body, path::AbstractString)
    tmp = string(path, ".tmp")
    open(body, tmp, "w")
    try
        Base.Filesystem.rename(tmp, path)
    catch
        cp(tmp, path; force=true)
        rm(tmp; force=true)
    end
    return path
end
