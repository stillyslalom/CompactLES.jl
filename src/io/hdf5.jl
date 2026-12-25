# Shared-file HDF5 output, and the block description it is phrased over.
#
# The implementation lives in a package extension (`ext/CompactLESHDF5Ext.jl`),
# preserving the package's dependency-free core. HDF5.jl requires a
# libhdf5 binary, and a *parallel* libhdf5 must additionally be built against
# the same MPI implementation the run uses. That is the same coupling
# `reference/CLUSTER.md` documents for MPI.jl itself. With a mismatched MPI ABI,
# failure is not confined to one HDF5 call: it may occur at shared-file open,
# collective group or dataset creation, data transfer, or close. A failure after
# file creation can leave an incomplete file. A cluster that cannot supply a
# compatible build must still be able to run the solver, so nothing here is
# loadable unless the caller writes `using HDF5`.
#
# --- Why a shared file -------------------------------------------------------
#
# The VTK path writes one file per rank per frame, which at 448 ranks and 100
# frames is 44,800 files. That is a filesystem metadata problem before it is a
# bandwidth problem. A single file per dump also makes restart independent of
# the rank count, since the state is stored as one global array, not as a set
# of per-rank blocks.
#
# --- Two write backends ------------------------------------------------------
#
# With a parallel libhdf5 every rank writes its own hyperslab collectively,
# which is the configuration this exists for. Without one, HDF5 cannot be opened
# by more than one process at a time, so the ranks take turns: rank 0 creates
# the file and writes its block, then passes a token along the communicator, and
# each rank in turn opens the file, writes its block, and closes it. The result
# is byte-identical and the cost is O(P) serialized opens. It is intended for a
# workstation and for tests, not for a production run; `hdf5_parallel()` reports
# which backend is in use.

# `BlockRegion`, `owned_region` and `region_ranges`, the block description the
# hyperslab writes are phrased over, live in decomposition.jl, since the patch
# layout is expressed in the same unit.

# --- Extension plumbing ------------------------------------------------------

_hdf5_extension() = Base.get_extension(@__MODULE__, :CompactLESHDF5Ext)

"""
    hdf5_available() -> Bool

Whether the HDF5 extension is loaded. It loads when the caller has HDF5.jl
available and writes `using HDF5`.
"""
hdf5_available() = _hdf5_extension() !== nothing

"""
    hdf5_parallel() -> Bool

Whether the loaded libhdf5 supports MPI-parallel I/O. `false` selects the
serialized write described at the top of `src/io/hdf5.jl`, which produces the same
file at O(P) cost. Errors when the extension is not loaded.
"""
function hdf5_parallel()
    ext = _hdf5_extension()
    ext === nothing && _hdf5_required("hdf5_parallel")
    return ext.has_parallel()
end

function _hdf5_required(name)
    error("$name requires the HDF5 extension. Add HDF5.jl to your environment " *
          "and write `using HDF5` alongside `using CompactLES`; the extension " *
          "loads itself. For MPI-parallel writes the libhdf5 binary must also " *
          "be built against the MPI this run uses; see the note at the top of " *
          "src/io/hdf5.jl.")
end

"""
    save_checkpoint_hdf5(solver, Q, prefix)

Write the interior of `Q` to `prefix.h5` as one global array, with the run
state a restart needs (`t`, `step`, `cfl`, `dt_prev`, `rate_prev`,
`filter_rate_prev`, and the artificial coefficient arrays when the artificial
properties are enabled, from which [`max_rate`](@ref) sizes the next step), and
return `prefix`. Collective. The file is written as `prefix.h5.tmp`, synced to
storage, and renamed over `prefix.h5` once every rank has closed and synced it,
so a job killed during the write, or a node failing after it, leaves a complete
checkpoint, the previous one or the new. A failure on one rank throws on every
rank and leaves the previous file in place.

Callback schedules and a `FieldWriter`'s frame index are not recorded and
remain the caller's to restore; give a restarted writer a `start_index`.

Unlike [`save_checkpoint`](@ref), which writes one raw file per rank and can
only be restored onto the identical decomposition, this stores the state in
global index space. [`load_checkpoint_hdf5!`](@ref) therefore restores it onto
**any** rank count and process grid, so a run may be moved between machines or
resumed at a different scale.

On a refined hierarchy, beside the root's state under `state`, the file
carries the hierarchy record under `hierarchy` (per refined level a
table of tile regions in the parent level's node space and a table of the
stored owner ranges; the regrid state: the tile edge, the interval, the
threshold and the buffer for provenance, and the last check's step, the
check count, each tile's creation check and the rebalance streak) and every
tile's state under `levels/<level>/tiles/<tile>`, each dataset spanning the
tile's own node space and written in per-rank hyperslabs. A same-level
`patch_grid` layout has no checkpoint.

The header describes the state well enough for the reader to reject a solver it
does not belong to: the format version, the global extent, the conserved count,
the species count, the level count, the coefficient field count, the conserved
component names, the element type, the metric and EOS type names, and the
global coordinate vector along each dimension. The coordinates carry the domain
extent, the origin and any [`Stretch`](@ref) mapping, none of which the extent
alone constrains. The configuration record that [`save_checkpoint`](@ref)
describes is stored under `config`, with one digest per group in
`config/digests` as a readable summary.

Requires `using HDF5`.
"""
save_checkpoint_hdf5(args...; kwargs...) = _hdf5_required("save_checkpoint_hdf5")

"""
    save_hdf5(solver, Q, prefix; fields = DEFAULT_VTK_FIELDS, stride = 1,
              slice = nothing)

Write a field dump to `prefix.h5` as one shared file, plus an XDMF3 sidecar
`prefix.xmf` written by rank 0 describing it, and return `prefix`. An existing
file of either name is truncated. Open the **`.xmf`** in ParaView or VisIt; the
`.h5` carries the data and no structure a reader can interpret on its own.
Collective.

`fields`, `stride` and `slice` mean what they do in [`save_vtk`](@ref), which
documents the available names, how points are selected for subsampling, and what
a slice writes. The grid follows the metric on the same rule: a resolved angular
dimension is written as a curvilinear mesh with explicit Cartesian positions and
rotated vectors, and every other grid as a rectilinear mesh with three
coordinate vectors.

This is the form to use at large rank counts. The VTK path writes one file per
rank per frame; this writes one file per frame regardless.

The `meta` group holds the time `t`, the step count `step`, whether the grid
is `curvilinear` (1) or rectilinear (0), and the record of the run that
`save_vtk` writes as `FieldData`, under the same names: `species_names`,
`gas_constants` (for an EOS with per-species gas constants), `metric`,
`boundary`, `domain`, `n_global` (the solver's global node count), `n_sampled`
(the node count of the grid as written, smaller under a stride or a slice)
and `stride`.

The sidecar is XDMF3, not VTKHDF: as of VTKHDF format version 2.5 that container
supports neither RectilinearGrid nor StructuredGrid, so a stretched or
curvilinear grid could only be expressed there as an unstructured mesh.

Requires `using HDF5`.
"""
save_hdf5(args...; kwargs...) = _hdf5_required("save_hdf5")

"""
    load_checkpoint_hdf5!(solver, Q, prefix; allow = ())

Restore the interior of `Q` and the run state (`t`, `step`, `cfl`, `dt_prev`,
`rate_prev`, `filter_rate_prev`, the artificial coefficient arrays when the
artificial properties are enabled, and the bounds, limits and held-back
corrections that [`save_checkpoint`](@ref) lists) from the file written by
[`save_checkpoint_hdf5`](@ref), onto whatever decomposition `solver` has, and
return `Q`. Halos are left untouched, and the primitive fields are refreshed
from the restored state. Collective: each rank opens the file and reads its own
block, and a file that is missing, truncated or damaged for any rank throws on
every rank with the file's name and the cause, as in
[`load_checkpoint!`](@ref). Callback schedules and a
`FieldWriter`'s frame index are the caller's to restore.

The rank count and process grid need not match the ones that wrote the file, and
nothing else may differ. Every field of the header
[`save_checkpoint_hdf5`](@ref) records is compared against `solver` and any
mismatch throws: format version, global extent, conserved count, species count,
level count, coefficient field count, conserved component names, element type,
metric and EOS type names, and the coordinates along each dimension.
Coordinates are compared to a relative tolerance of 1e-10, which separates a
rebuilt identical grid from any different one.

The configuration record is then compared, and `allow` accepts a
`:numerics`, `:transport`, `:boundaries` or `:sources` difference, as
[`load_checkpoint!`](@ref) describes.

For a file written from a refined hierarchy, after the header checks and the
root's block, the hierarchy is brought to the recorded one: level 1 is
rebuilt from the recorded tile layout when it differs from the solver's, so
the solver may be built with any initial `refine` region, and `Q.patches` is
resized in place to match `solver.patches`
(build a [`Workspace`](@ref) after this call, not before). On the rank count
that wrote the file the stored ownership is restored as well, and the run
continues bit for bit, with the exceptions [`save_checkpoint`](@ref) lists; on
another rank count the level is partitioned afresh
and the continuation agrees to round-off. The `RegridSpec` takes the recorded
regrid state, every tile this rank then holds reads its block, and the
primitives of every patch are refreshed. The tile edge must be the recorded
one. A regridded hierarchy of more than two levels rebuilds every level from
the record; a static one must have been built with the recorded regions.
Collective.

Requires `using HDF5`.
"""
load_checkpoint_hdf5!(args...; kwargs...) = _hdf5_required("load_checkpoint_hdf5!")
