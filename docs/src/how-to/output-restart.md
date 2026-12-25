# Write output and restart

```@meta
CurrentModule = CompactLES
```

## Write a visualization frame

```julia
save_vtk(
    solver,
    Q,
    "output/flow";
    fields = (:rho, :velocity, :p, :schlieren),
    stride = 2,
)
```

Open the resulting `.pvtr` or `.pvts` container in ParaView or VisIt. Each MPI
rank writes one piece. Resolved cylindrical and spherical angles produce a
curvilinear grid with positions and velocity vectors rotated into Cartesian
components.

Useful derived fields include `:vorticity`, `:qcriterion`, `:divergence`,
`:mach`, `:schlieren`, `:sensor`, and the artificial-property fields. See
[`DEFAULT_VTK_FIELDS`](@ref) and [`save_vtk`](@ref) for the full list.

## Reduce output volume

`stride` selects points on a common global lattice:

```julia
save_vtk(solver, Q, "coarse"; stride = (4, 2, 1))
```

Write one global-index plane with `slice`:

```julia
save_vtk(solver, Q, "midplane"; slice = (3, 128), stride = 2)
```

Slicing usually saves more space than striding for a three-dimensional time
series. Field construction still occurs on the local block before sampling, so
these options reduce I/O volume and leave RHS cost unchanged.

## Write a time series

[`FieldWriter`](@ref) numbers frames and maintains a `.pvd` collection with
their physical times:

```julia
writer = FieldWriter(
    "output/frame";
    fields = (:rho, :p, :velocity),
    slice = (3, 128),
)

output = Callback(EveryTime(0.01), writer)
run!(solver, Q; tfinal = 1.0, callback = output)
```

Because `EveryTime` lands steps exactly, the collection has a uniform physical
time axis.

## Write a refined run

The state of a refined (or patch-partitioned) solver holds one array per
patch, `states.patches`. `save_vtk` and [`FieldWriter`](@ref) take the state
and write one `.vtr` piece per patch under a `.vtm` multiblock index; open
the `.vtm`. Coarse nodes a finer level covers are blanked, so
the composite shows the finest data everywhere. `slice` names a plane of the
root lattice, which each patch maps to its own coincident node:

```julia
save_vtk(solver, states, "output/amr"; fields = (:rho, :schlieren), slice = (3, 64))
```

## Read the record of an output file

Every piece and container `save_vtk` writes, the `.vtm` index of a refined run
included, carries a record of the run as VTK `FieldData`:

| array | content |
|---|---|
| `species_names` | the species of `Y1`, `Y2`, ... in that order |
| `gas_constants` | per-species gas constant R, for `IdealMixture` and `Nasa9Mixture` |
| `metric` | `cartesian`, `cylindrical` or `spherical` |
| `boundary` | low and high face per dimension: `open`, `periodic`, `mirror` or `axis` |
| `domain` | low and high bound per dimension |
| `TIME` | solver time |
| `n_global` | global node count of the solver's grid |
| `n_sampled` | node count of the grid as written, smaller under a stride or a slice |
| `stride` | stride of the file |

A face carrying a [`SymmetryPlaneBC`](@ref) is a `mirror`; an
[`AxisBC`](@ref), [`OriginBC`](@ref) or [`PoleBC`](@ref) face is an `axis`;
every wall, inflow and outflow is `open`. The bounds are the domain's faces,
so a periodic dimension's period is `domain` high less low, and a mirror plane
or a fold lies on its bound, half a spacing outside the nearest node. The
coordinates of a strided or sliced file fix neither of these. The pieces of a
refined run add `level`; their `stride` is in the patch's own node space and
their `n_sampled` is the node count of their own patch as written, which the
`.vtm` index, holding no single grid, leaves out.
A solver answers the same questions through [`boundary_conditions`](@ref),
[`domain_bounds`](@ref) and [`profile_coordinate`](@ref).

A [`save_hdf5`](@ref) frame carries the same record in its `meta` group under
the same names, beside its `step` and `curvilinear` entries; there the time
is `t`.

## Restart with the same decomposition

The dependency-free checkpoint path writes one file per rank:

```julia
save_checkpoint(solver, Q, "restart/state")
load_checkpoint!(solver, Q, "restart/state")
```

The restarting solver must have the same global grid and process grid. The
checkpoint carries the artificial coefficient arrays beside the state, so
the restarted run takes the same first step as the uninterrupted one and
continues it bit for bit. It also carries what single options keep from step to
step: the bounds of `positivity_limiter = true`, the limits
[`ImplicitConduction`](@ref) sets on the next steps, and the part of a flux
correction that a refined run holds back at a coarse–fine face when a strong
shock crosses it. Two kinds of run continue close to the uninterrupted one but not
identically:

- `StepControl(floor_ratio = ...)` takes its floors from the state each call of
  [`run!`](@ref) starts from, so a restart takes them again, as a second call of
  `run!` does. The savepoint a retry returns to is taken again too, so a run that
  fails shortly after the restart goes back to the loaded state.
- On several ranks, a tiled level under `subdivide_lattice = true` (the default)
  or `rebalance > 0` chooses its layout by measured wall-clock times, which no
  two runs share.

Each rank writes its file as `.tmp`, and the new set replaces the old one only
after every rank has finished, through a commit marker that the next save or
load completes if the job was killed partway. A job killed while writing a
checkpoint therefore leaves the previous set loadable. Only a run on as many
ranks as wrote the set can complete it; a save or load on another rank count
throws, names the count required, and changes nothing.

A load that cannot be completed throws on every rank, with the name of the file
at fault and the cause: a missing, truncated or damaged file, or files that were
not all written by one call of [`save_checkpoint`](@ref). The state may then be partly
overwritten, so load a complete set before continuing. To write one before the
scheduler's time limit, see
[Checkpoint before the job's time limit](@ref).

Checkpointing does not support a same-level `patch_grid` layout. Use an
unpatched solver or a refined hierarchy; `save_vtk` remains available for both.

## Restart under a changed configuration

Every checkpoint records the configuration it was written under: the EOS
constants and model assumptions, the species order, the derivative and filter
schemes, the artificial-property parameters, the refinement options, the
transport model, the boundary conditions and the sources. The load compares
that record with the restarting solver. A thermodynamic or layout difference
always throws. A difference in the numerics, the transport, the boundary
conditions or the sources throws unless the load names the group:

```julia
load_checkpoint!(solver, Q, "restart/state"; allow = (:numerics, :transport))
```

The load then proceeds and logs the differences. Functions, such as a boundary
target or a stretch mapping, are recorded as `function` and are not compared.
A file written under another version of the checkpoint format is refused with a
message that names both versions, and no option of the load accepts it: finish
such a run with the version of the package that wrote the file.
Callback schedules, `StepControl` settings and a `FieldWriter`'s frame index
are not recorded; restore them in the restarting script, and give the writer a
`start_index`.

## Restart a refined run

Both checkpoint forms record the hierarchy of a refined solver: the
tile layout and stored ownership of every level, the tag history a
regridding run needs, the part of a flux correction held back at a coarse–fine
face, and every tile's state.

```julia
save_checkpoint_hdf5(solver, states, "restart/amr")

# Later, in a fresh process at any rank count: build the solver as before
# (any `initial` regions, the same `tile`), then load.
solver, states = setup(problem, numerics)
load_checkpoint_hdf5!(solver, states, "restart/amr")
run!(solver, states; tfinal = 2.0)
```

The load rebuilds the recorded tile layout in place of the initial one and
resizes `states.patches` with it, so build any [`Workspace`](@ref) after the load.
On the rank count that wrote the file the stored ownership is restored and
the run continues bit for bit, later regrids included, apart from the
exceptions listed under
[Restart with the same decomposition](@ref); on another rank
count the level is partitioned afresh and the continuation agrees to
round-off. A tiled, regridded hierarchy deeper than two levels is rebuilt
level by level in the same way. A static hierarchy deeper than two levels
must be built with the recorded `refine` regions. The per-rank
`save_checkpoint` form restores onto the rank count that wrote it only.

## Restart on another rank count

Load HDF5 before CompactLES uses the extension:

```julia
using HDF5
using CompactLES

save_checkpoint_hdf5(solver, Q, "restart/global")
load_checkpoint_hdf5!(solver, Q, "restart/global")
```

The shared checkpoint stores one global state and can be restored onto a
different decomposition. [`hdf5_parallel`](@ref) reports whether the loaded
HDF5 library writes through the run's MPI implementation; otherwise the ranks
open the file one after another and each writes its own block.

For shared visualization output, [`save_hdf5`](@ref) writes one `.h5` frame and
an XDMF sidecar. This avoids one file per rank per frame at large process
counts.
