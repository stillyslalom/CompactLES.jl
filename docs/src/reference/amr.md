# Adaptive mesh refinement

```@meta
CurrentModule = CompactLES
```

[`AMR`](@ref) groups the refinement choices in `Numerics(amr=...)`. Refinement
uses a fixed ratio of three between levels on an unstretched Cartesian grid
or an axisymmetric (θ-collapsed) cylindrical one. A refined level may reach a
symmetry plane or the axis; its patch then starts half its own spacing from
it and folds there as the root does.
The coarse grid spans the full domain; fine patches replace its resolution
inside nested regions. Initial refinement and later movement are separate
decisions: `initial` chooses the first region, while `regrid_interval` controls
whether the solver retags after completed steps.

```julia
using CompactLES.Regions                                  # Sphere, Box

AMR(initial = :sensor)                                    # follow the features
AMR(initial = (x, y, z, t) -> abs(x - 0.5 - 0.2t) < 0.1)  # a prescribed path
AMR(initial = Sphere((0.5, 0.5, 0.5), 0.1))               # a fixed region
AMR(initial = [Box((0.2, 0, 0), (0.8, 1, 1)),             # fixed nested levels,
               Box((0.4, 0, 0), (0.6, 1, 1))])            # finest last
```

Every region is given in physical coordinates. A
[`Shape`](@ref CompactLES.Regions.Shape), or a vector of nested shapes with the
finest last, is covered by the nodes of each level's parent, with no counting of
nodes. A predicate `(x, y, z, t) -> Bool` sees the
node's coordinates and the solver time and is evaluated again at each regrid
check, so it can move the region on a prescribed path; `(x, y, z) -> Bool`
describes a fixed one. A predicate alone selects the region: the density
criterion defaults to off under a predicate, and giving `tag_threshold`
explicitly unites the two. `initial=:sensor` uses the enabled criteria on the
initialized coarse state. Where they tag nothing, as the artificial-diffusivity
criterion does not at a jump at rest, the density criterion at its default
threshold of 0.02 selects the initial region, and the enabled criteria apply
from the first regrid check. The selected nodes are buffered and covered by a
coarse-grid box or lattice tiles. If no node tags at setup, `setup` throws an
`ArgumentError`: give a shape for a uniform state.

A refined level stays at least `max(n_halo, 4)` of its parent's nodes inside
its parent. At the root's boundaries shapes and tags place a level on a face
carrying `SlipWallBC`, `NoSlipWallBC`, `NSCBCOutflowBC` or `NSCBCInflowBC`,
which the level then carries at its own spacing, so a feature at a wall or an
open face is refined up to it, and place a level across a periodic seam, so a
feature there is refined on both sides of it. They also place a level, at any
depth, on a `SymmetryPlaneBC` or the `AxisBC` of an r-z run. Any other face
keeps the band. A tiled level reaches a face only when the tile next to the
face's tile stays the margin inside the domain: the edge is at least
`max(n_halo, 4)`, and a partial last lattice cell at the high face spans at
least that many parent cells. Otherwise that face keeps the band. A
shape or a tagged feature reaching into the band of a face that keeps it is
refined only up to the band, with one warning. `level_boundaries = false`
keeps the band at every face.

`regrid_interval` defaults to zero, a fixed layout, for a shape, a region or a
predicate of position alone. For `:sensor` and a time-dependent predicate it
defaults to `tag_buffer / (2 cfl)` steps, the time a feature moving at the
CFL limit takes to cross half the buffer, so the feature cannot leave its
region between checks. `tile = 0`, the default, covers the tags with one box,
the cheaper cover of a single compact feature, decomposed over as many ranks
as its extent admits. A positive edge covers them with lattice tiles so that
separated features refine separately rather than as one bounding box; each
tile carries its own halo and transfer, so a small edge in three dimensions
costs more than the cells it saves. `tile` takes one edge for every dimension
or a tuple of one per dimension, x first: `tile = (4, 12, 12)` covers a planar
front normal to x with tiles four parent nodes thick and twelve across, a
tighter cover than cubes of twelve at the same tile count per front. Each
tile is held whole by one rank, so its line solves exchange nothing. In a
decomposed run a regridded level may be tiled on a finer lattice, its
largest edge halved in turn down to four parent nodes, which spreads the
level over more ranks at the price of more tile faces, more exchanges and
more tiles to rebuild at each regrid. At each regrid check every level is
tiled on the lattice with the shortest predicted step, from a cost model
fitted to the run's own timings of its tiles, its exchanges and its regrids,
with each level weighted by its share of the step; a level changes lattice
only for a step predicted at least a tenth shorter at three consecutive
checks, so the load of the machine during one interval does not set the
layout. On a run over several
nodes, a level with more tiles than ranks keeps neighboring tiles on one
node where it can, and the model prices an exchange leaving a node apart
from one within it; a lattice of the chain holding more than a million
cells and more than 256 per rank is left out. The tile layout of a
decomposed run, and with it the solution at the level of the truncation
error, therefore depends on the rank count and on the measured timings, and
two runs of one configuration can differ. A run over many ranks should give
an edge: the interpolation over a single box does not divide beyond one
rank per conserved variable. [`BlockRegion`](@ref)s remain available for an
exact layout; a single region may move when regridding is enabled, and a
multi-level vector moves only with a positive `tile`. Regions given to a
run that regrids are its first layout, and setup widens them, with a
warning, to hold the cells the tag criteria select on the initial state
and their buffer, so that no face of the level starts beside a feature the
first regrid check would refine. A vector of shapes stays fixed.

| Keyword | Default | Meaning |
|:--|:--|:--|
| `initial` | `:sensor` | Sensor selection, a predicate `(x,y,z,t)->Bool` or `(x,y,z)->Bool`, a `Shape` or nested vector of shapes, or `BlockRegion`s |
| `regrid_interval` | `nothing` | Completed root steps between retagging; zero keeps the layout fixed; by default fixed for a shape or static predicate and `tag_buffer / (2 cfl)` for a followed feature |
| `tag_threshold` | `nothing` | Relative undivided fourth difference of mixture density; `0.02` by default, `Inf` (off) under a predicate |
| `tag_sensor_threshold` | `0` | Artificial diffusivity divided by acoustic cell diffusivity; zero disables |
| `tag_gradient_threshold` | `0` | Mass-fraction change per coarse cell; zero disables |
| `tag_vorticity_threshold` | `0` | Vorticity magnitude, in inverse-time units; zero disables |
| `tag_buffer` | `4` | Coarse nodes grown around marked nodes before boxing or tiling |
| `untag_ratio` | `2` | Hold threshold denominator for an existing tile; one removes hysteresis |
| `tile_lifetime` | `1` | Minimum number of regrid checks before a tile may be removed |
| `tile` | `0` | Zero makes one refined box; an edge of at least three parent nodes, or a tuple of one per dimension, x first, gives the lattice tile edges |
| `level_boundaries` | `true` | Shapes and tags place a level on a wall or NSCBC face and across a periodic seam, and on a symmetry plane or the r-z axis; at `false` every level keeps the margin at every face |
| `subdivide_lattice` | `true` | A regridded level of a decomposed run may take a finer lattice than `tile`; at `false` every level keeps the configured lattice, so the layout does not depend on the rank count |
| `rebalance` | `0` | Off at zero; otherwise minimum measured maximum/mean rank-busy-time ratio for tile repartitioning |
| `rebalance_persist` | `2` | Consecutive imbalanced checks required before repartitioning |
| `level_restriction` | `:inject` | Coincident fine-node injection; `:filter` anti-aliases before restriction and is serial-only |
| `level_interpolation_order` | `nothing` | Lagrange order, 2, 4, 6, 8 or 10, of the interpolation that fills fine ghost data and newly refined regions from the parent; `nothing` takes the derivative operator's interior order plus two, at most 10, under the default `PatchInterfaces(flux = :ghost)`, and the interior order under `:closure` |
| `subcycle` | `false` | At `true`, each fine level takes three steps per parent step with time-interpolated boundary data |

The density criterion is enabled by default except under a predicate. The
artificial-diffusivity criterion requires artificial transport to be enabled,
and `setup` rejects it otherwise. Sensor and gradient thresholds are dimensionless; the
vorticity threshold uses the run's units of inverse time. The fourth
difference detects unresolved density changes, while the gradient criterion
can target a mixing layer with little density contrast. Thresholds determine
*where* to spend grid points, not a new physical transport model.
The predicate must return `Bool` at every sampled node.

After selecting the layout, setup evaluates the initial-condition function
directly at each fine node. During a run, a newly refined region is filled
from the current coarse solution and preserves fine data where regions
overlap.

The same interpolation fills each fine level's ghost data at every stage,
and `level_interpolation_order` sets its order. An interpolated value of
order p gives a first derivative of order p − 1 and a second derivative of
order p − 2. Under the default `PatchInterfaces(flux = :ghost)` the interface
divergence reads the interpolated values themselves, so the default order is
two above the derivative operator's, at most 10: 8 for [`lele_d1_6`](@ref)
and any scheme other than the built-in three, and 10 for [`lele_d1_8`](@ref)
and [`lele_d1_10`](@ref). Under `flux = :closure` the interface
divergence limits accuracy first, and the default matches the operator: 6, 8
and 10, and 6 for any other scheme. With C6 and the closure rows, an explicit
order 8 reduces the error in viscous, filtered or multidimensional runs and
with an interface `divergence` scheme, at no measurable cost in conservation or regrid
drift. For when to choose the closure rows, see
[Choose numerics](@ref). Orders above 2 are not
monotone: refilling a step narrower than one parent cell undershoots by 2.3%,
2.9% and 3.2% of the jump at orders 6, 8 and 10. Order 4 has no measured advantage.
`regrid_interval=0` keeps the initial layout fixed. A positive interval
regrids one refined level, or with `tile` every level up to `max_levels`,
each tagged on the level above it; without `tile` a vector of multiple
nested regions is static.
The solver retains all levels and restriction updates covered parent nodes.
Composite integrals and profiles avoid counting both parent and fine values
over the same physical region.

`BlockRegion(offset, extent)` uses zero-based offsets and node counts in its
parent level's lattice over the whole domain, not relative to the parent
patch; a nesting error prints the admissible offsets. A level's fine index corresponding to parent index `g` is
`3(g-1)+1`. The solver enforces a coarse-node nesting margin around each
fine region and a minimum fine patch extent. An explicit region may instead
reach a domain face carrying `SlipWallBC`, `NoSlipWallBC`, `NSCBCOutflowBC`,
`NSCBCInflowBC`, `SymmetryPlaneBC` or the `AxisBC` of an r-z run; its face
there then carries that condition at the fine spacing, and the margin applies
to its other faces. A level's node nearest a symmetry plane or the axis lies
half its spacing from it, outside the lattice of nodes coincident with the
root's, so a region below the first level reaching the low face starts at a
negative offset: its parent's first node, offset `-1` for the second level
and `-4` for the third (in general `(1 - 3^(ℓ-1))/2` for level ℓ), and a
region reaching the high face ends that many nodes past the parent's last
coincident node. An explicit region may also cross a periodic seam: its
offset may lie anywhere, its nodes past the last node of the period are the
first nodes again, and one box spans at most the period less the margin at
either end. Explicit regions provide
exact placement; sensor and predicate placement reaches those faces and
crosses a seam as well, and is clamped to the margin at every face under
`level_boundaries = false`.
Tiling uses a global lattice, so surviving tiles keep their locations as tags
move. A positive `regrid_interval` allows tiled regions to enter and leave.
A surviving tile keeps its rank and a new one goes to the least loaded
rank; each level is repartitioned by fine-node count when that lowers its
most loaded rank's share by more than a tenth, and `rebalance` may instead
move ownership after persistent measured imbalance in a two-level hierarchy.
A moved tile continues bit for bit. A change of lattice replaces every tile
of the level: each new tile takes the old tiles' solution wherever they held
it and the parent's interpolation elsewhere. A multi-level nested vector
regrids only with a positive `tile`.

Refinement uses interpolation to fill new fine nodes and restriction to
update covered parent nodes. Where a feature the parent spacing does not
resolve, a shock or a contact, lies within a few parent nodes of a
coarse-fine face, the fluxes the two grids computed through the face over a
step are reconciled on the parent node beside it. Smooth flow is left
uncorrected, with a drift that falls with the spacing, and device storage and
the positivity limiter take no correction. Checkpoint files record the
hierarchy, its refinement controls and the part of a correction held back for a
later step; resume with a compatible solver configuration so the recorded layout
can be restored. Subcycling can reduce
work on coarse levels relative to advancing every level at the fine-limited
step, but the refreshed fine-step stability rate still matters;
[`StepControl`](@ref) controls its failure policy.

```@docs
AMR
```

For transfer, subcycling, tiling, and the available tag thresholds, see
[Choose numerics](@ref) and
[Operators and decomposition](@ref).

## Conservation and strong shocks at a level face

The reconciliation makes the composite mass, momentum and energy nearly
constant while a shock or a contact crosses a coarse–fine face, not exactly
constant. A line of nodes is corrected only in the steps in which the coarse
density just outside the face holds an unresolved feature; the mismatch of the
steps before and after is discarded. For a shock the remainder is far below
the uncorrected change. For a contact resolved over few coarse cells, the mass
of each species can change by a small fraction as it crosses, in some cases
by more than without the correction. Monitor the hierarchy-aware mass and energy
integrals for the quantity of interest, especially as the layout changes, and
compare against `PatchInterfaces(conservative = false)` where a species mass
matters.

The correction of a strong shock is shared evenly among the lines of the face it
crosses. Where composition, shear or temperature vary along the face, the
sharing moves species mass, tangential momentum and energy between those lines
and mixes the layer along the face as the shock passes, by up to a few per cent
in the mass fractions measured. Smooth flow takes no correction and is not
affected. Two remedies are available:

- Let the level follow the shock, as below, so that the shock does not cross a
  face.
- Repeat the run with `PatchInterfaces(conservative = false)` and compare. The
  layer then stays on its lines, but the total mass drifts by about a thousandth
  as a shock crosses, and that of a species carried across the face by one or two per cent
  ([measurements](https://github.com/stillyslalom/CompactLES.jl/blob/main/reference/appendix/amr.md#bencharchivereflux_formsjl-the-form-of-the-coarse-fine-correction)).

Do not let a strong shock leave a level that stays behind. As the shock
crosses the face, the gas ahead of it on the coarse side is over-cooled, the
more so the higher the pressure ratio, and at a ratio near a hundred its
internal energy turns negative. The coupling has this limit without the
correction too, and the correction deepens the cooling. Where a correction
would take the density or internal energy of the coarse node beside the face
below half its value, [`run!`](@ref) applies part of it and holds the rest back
for later steps. It warns the first time, naming the face, and reports the
number of such corrections when it ends. The absence of the warning does not
show that the gas was not cooled: a weaker crossing cools it without reaching
the guard, and a run that takes no correction gives no warning. The guard does
not test the refined nodes either: an oblique shock that leaves through a corner
of the level over-cools the nodes inside the corner most, and a strong one turns
their internal energy negative without a warning, with the correction or without
it. Three remedies avoid the crossing or its consequence:

- Let the level follow the shock: `AMR(initial = :sensor)`, or a predicate
  that moves with it, with a positive `regrid_interval`.
- Extend a fixed region past the farthest point the shock reaches in the run.
- `Numerics(positivity_limiter = true)` keeps the density and internal energy
  positive, within the limits its documentation gives, and turns the
  conservative correction off.
