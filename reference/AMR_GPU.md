# CompactLES — Patch AMR and the GPU backend

The design of the patch-based adaptive mesh refinement (AMR) and the device
backend: the constraints that bound it, the mechanisms, and the lessons the
measurements left. The measurements themselves are in the appendix's AMR
section ([measurements](appendix/amr.md#amr)); the open work is in
[ROADMAP.md](ROADMAP.md) and the delivery history in the git log.
Prerequisite reading: `DESIGN.md` for the compact operators, the distributed
line solve, and the coordinate folds.

## Contents

1. [Status](#status)
2. [Target problems](#target-problems)
3. [Constraints](#constraints)
4. [Transfer operators](#transfer-operators)
5. [Patches and same-level interfaces](#patches-and-same-level-interfaces)
6. [Refinement](#refinement)
7. [Ownership and load balance](#ownership-and-load-balance)
8. [I/O and restart](#io-and-restart)
9. [The device backend](#the-device-backend)
10. [Verification](#verification)
11. [Performance](#performance)
12. [Lessons](#lessons)
13. [Scope boundaries today](#scope-boundaries-today)
14. [Open work](#open-work)
    - [Long-term target: dendritic meshes](#long-term-target-dendritic-meshes)

---

## Status

One solver runs on four axes of configuration, combinable except where
[Scope boundaries today](#scope-boundaries-today) records an exclusion:

- **Same-level patches**: the domain tiles into conforming slab patches
  along one dimension, the rank set partitioned over them, coupled by ghost
  exchange, interface closure rows, and shared-plane averaging
  (`src/amr/patches.jl`).
- **Nested refinement**: a chain of levels, each covering a region of its
  parent at ratio 3 with one patch or with the tiles of a global lattice,
  at a global timestep or Berger–Oliger subcycled recursively; the
  hierarchy can move under sensor-driven tagging and regridding, one box on
  a two-level hierarchy or tiles entering and leaving the set on every
  level of a tiled one up to `max_levels` ("Regridding several levels"), on
  the Cartesian metric and on the axisymmetric (θ-collapsed) cylindrical one
  (the `src/levels_*.jl` and `src/regrid_*.jl` files).
- **Distribution**: each level is owned by its own rank subset, a prefix
  of its parent's, and within it each tile of a tiled level is held whole
  by one rank, the tiles dealt out along a Morton curve, while a box level's
  one patch is decomposed over as many ranks as it admits; a rank holds the
  root and its own tiles only. A regridded level with fewer tiles than ranks
  is tiled on a subdivided lattice. Ownership is stored across regrids,
  a survivor keeping its rank and a fresh tile going to the least loaded
  one; each level is repartitioned by volume when that lowers its peak
  rank load by more than `PLACEMENT_GAIN`, or, with one regridded level, on
  the per-rank busy time the run measures when that stays imbalanced past a
  threshold for a set number of checks, and a tile whose range moves
  migrates block to block. The level coupling moves point to point between the parent
  ranks holding a tile's box and covered nodes and the tile's own ranks,
  which divide its interpolation chains by conserved component, so a rank's
  coupling memory and traffic follow the tiles it holds.
- **Checkpoint and output**: a checkpoint carries the hierarchy (the tile
  layout and stored ownership of every level, the tag history) and every
  tile's state, in the shared HDF5 file or in per-rank files, and a restart
  rebuilds the level, from the shared file on whatever rank count it is
  given, continuing bit for bit on the writing one
  ([I/O and restart](#io-and-restart) names the exceptions); field output is one piece per patch under a
  multiblock index with the covered coarse nodes blanked
  (`src/io/io_levels.jl`, `src/io/io.jl`).
- **Storage backend**: `CPUBackend` (`Array`s, `@threaded` loops) or
  `DeviceBackend(ka)` wrapping any KernelAbstractions backend. A
  device-resident solver (decomposed, refined, regridding, Float64 or
  Float32) reproduces the CPU solver bitwise over full runs; a tiled
  level's tiles take stacked storage there, so its phases launch once per
  level rather than once per tile.

The pointwise physics is written once as per-point bodies launched through
`pointwise!` (`src/core/pointwise.jl`); the compact line solves run through host
plans or their device mirrors (`src/core/lines_device.jl`) behind one
`apply_along!` entry point. There is no second code path for the device
beyond the launchers.

This is not yet a production AMR. [Open work](#open-work) lists the
structural assumptions that separate it from one.

## Target problems

Two problem classes set the requirements. They pull in different directions
and the design has to serve both.

**An ICF implosion on a Cartesian grid.** The feature to resolve is a
spherical shell of radius r and thickness δ that shrinks over the run and
ends as a small hot spot. Fine volume for the three ways of covering it:

- one bounding box: (2r)³
- slabs along one axis, spanning the domain in the other two: never smaller
  than the box
- tiles of edge a intersecting the shell: ≈ 4πr²(δ + 2a)

At δ/r = 0.1 and a ≪ r the tiles refine about a third of what the box does,
and the ratio improves as the shell thins. Slab tiling buys nothing over the
one box that exists, so this problem requires full 3-D tile adjacency. It also
requires the layout to change topology, not just position: a shell of tiles
at level 1 during convergence, then one small box (with a level-2 nest
inside it) once the shell is gone. Cartesian avoids the folds, so the
fold-adjacent refinement prohibition (constraint 4) and the symmetry-cell
CFL squeeze of `CALIBRATION.md` do not apply; the price is resolving the
shell isotropically, which is what the tiles pay for.

**A shock tube with a mixing layer.** Only the mixing region, a slab or a
thin distorted sheet, needs resolution; the rest of the domain carries
smooth waves and a coarse level suffices. One or a few boxes serve, the
refined fraction is small, and the run is long. The binding quantities are
the conservation drift across level boundaries, the artificial-property
sensor behavior where a shock crosses a coarse–fine boundary, and the cost
of the level coupling per step rather than the tile geometry. The delivered
two-level solver is closest to this class, and the mixing cost case of
`bench/archive/amr_cost.jl` is of this shape.

Both classes share the general demands: several levels, restart, diagnostics
that exclude covered coarse nodes, and a rank assignment that does not put
every rank on every level.

## Constraints

Each of these is structural or measured. They bound the delivered design and
still bind its extensions. Other files cite them by number; keep the
numbering.

1. **No line cut mid-solve.** A compact operator couples an entire grid line
   through a banded LHS. A patch is therefore a logically rectangular block
   of uniform resolution; the compact solve runs over the patch with ghost
   layers filled by same-level copy or coarse-level interpolation. Oct-tree
   cell-by-cell refinement is excluded (Non-goals in `ROADMAP.md`).
2. **Minimum extent 9 per resolved dimension.** The C8 filter closure is the
   binding scheme (`plan_direction` enforces it). This bounds the minimum
   patch size, the tagging granularity, and the rank count a small region
   can absorb (a 1-D fine patch needs ≥ 9·np nodes along its only active
   dimension; `_amr_dims` errors with the numbers before a regrid can die
   mid-run). Compact-scheme AMR is therefore coarse-grained by nature: a
   tile is at least 3 coarse nodes per side and realistically 6, so that
   the closure rows do not dominate it. This is permanent and should be
   expected, not worked around.
3. **Refinement ratio 3.** The transfer filter has width 3Δx, and the odd
   ratio keeps a coarse node coincident with the middle node of each fine
   triple, so both transfer operators stay centered, symmetric, and
   invertible on a node-centered grid. Do not attempt ratio 2.
4. **Folds require uniform structure in their paired dimension** (partner at
   +P/2 for P ranks along that dimension, reflected partner for the reversed
   one). Refinement across a fold's singular region or its antipodal partner
   is forbidden and rejected at setup. The singular region keeps uniform
   resolution. The θ-collapsed axis and a symmetry plane are self-paired
   mirrors with no partner, which every refined level may reach (see
   "Levels on the domain boundary" and "Levels on the axisymmetric metric").
5. **The bit-exact oracle survives only within a patch.** The
   spike/reduced-interface solve reproduces the single-domain answer at any
   rank count *within* one patch; patch interfaces are approximate by
   construction. Every interface therefore carries a replacement oracle: a
   manufactured smooth solution across it with a measured order, in the
   style of `test/convergence.jl`.
6. **The grid stays node-centered**, half-offset only where a fold requires
   it. The SBP–SAT multiblock literature is node-coincident too, so a
   cell-centered migration was never a prerequisite.
7. **Error localization is favorable.** The inverse of a compact LHS decays
   geometrically off the diagonal, as α^|i−j| with α = 1/3 for C6. Pollution
   injected at an inexact interface therefore decays about 3× per point into
   the patch, and the default tagging buffer of 4 coarse cells is sized from
   the measured rate. The `closure_localization` study of
   `bench/archive/amr_transfer.jl` measures the decay of the derivative's response
   to a unit error in the first ghost layer, through the interface closure
   rows and the interior solve, and finds it at exactly the root of the LHS
   symbol. The root grows with the band, so a C10 interface pollutes
   further than a C6 one and the same buffer holds two orders where it held
   five; the level buffers were remeasured at C10 with the same outcome
   ([measurements](appendix/amr.md#amr)).

## Transfer operators

`src/amr/transfer.jl`; measurements in `bench/archive/amr_transfer.jl`, guarded by
serial testsets and a multi-rank section.

**Source.** Pyranda's
[public level-transfer implementation](https://github.com/LLNL/pyranda/tree/b4e0afc),
in `pyranda/parcop/stencils.f90` (`cfamrcf`/`cfamrfc`, inside an `#if 0`
block), is an invertible compact filter pair whose transfer function is a
Gaussian of width 3Δx:

```
alpha*fbar(i-1) + fbar(i) + alpha*fbar(i+1) = c*f(i-2) + b*f(i-1) + a*f(i) + b*f(i+1) + c*f(i+2)
alpha = -0.0321826755129339
    a =  0.4451523642186118
    b =  0.2207614172195584
    c =  0.0244797251582018
```

Restriction applies the filter; prolongation deconvolves it, using the same
coefficients with LHS and RHS roles swapped. The coefficients satisfy the
unit DC gain condition to the last bit,

```
a + 2b + 2c = 1 + 2α
```

so the pair preserves constants, and the tabulated boundary closures
preserve that gain. This does not establish
conservation under the composite quadrature or during coupled evolution.
The extended-data closure
variant is tabulated identically to the one-sided one, "to maintain
invertibility" per the source comments, which set the precedent for every
interface closure in this code: the LHS couples no ghost unknown even where
ghost data is available.

**Mapping onto this code.** Restriction is a `CompactScheme` (tridiagonal
LHS, Gaussian RHS); prolongation a `BandedCompactScheme` with q = 2,
interior rows normalized to a unit diagonal. Both bind to a dimension with
the existing `plan_direction`, which supplies the distributed spike solve
and the fold parity variants without further code, and reproduces
parity-extended full lines for both schemes and both signs.

**The 3:1 sampling convention** is pinned numerically, because the public
kernels do not fully specify it. Restriction filters the fine line and takes
the coincident nodes, fine node 3m − 2 for coarse node m. Prolongation
injects coarse values onto coincident fine nodes, fills the intermediate
nodes by Lagrange interpolation, then deconvolves. The interpolation order
is 6 by default (`interp_order` of `plan_transfer`). Orders 4 and 8 were
measured as well. The pair round-trips to round-off, restriction is a left
inverse of prolongation for arbitrary data, fine → coarse → fine converges at the
interpolation order, and a constant survives both directions; within 6
points of a closed end the round-trip converges at the closure order
([measurements](appendix/amr.md#amr)).

**Conditioning.** Prolongation is deconvolution of a Gaussian, benign while
the coarse field carries no content above its Nyquist, and the measured gain
at the fine Nyquist and the closure condition number are both modest. In
situ on a 2h captured shock the smoothed δ⁴ sensor round-trips near unity,
the state undershoots a few percent of ambient at the shock, and pollution
decays quickly outside it. An explicit Gaussian pass ahead of restriction
(the `c4ff3` role in Pyranda) cuts the undershoot but raises the total
round-trip error; it is the tool if regridding onto captured shocks proves
positivity-limited, not a default.

**SBP–SAT is the fallback of last resort** and the theory guiding interface
placement (Carpenter, Gottlieb & Abarbanel 1993; Mattsson & Rydin 2022 on
implicit SBP; Nissen et al. 2015 on block-adaptive grids; Almquist & Dunham
2018 on non-conforming interfaces). Its costs (interface-order loss, penalty
terms above 4th order, a rewrite of the closure cascade and every
convergence guard) have not been justified by any measurement.

### Composite conservation budgets

The coupling is measured, not proved, conservative. `bench/interfaceconservation.jl`
integrates the conserved variables over the composite quadrature (covered-cell
node weights, shared planes counted once, one reduction over the solver
communicator that every rank enters, including ranks holding only the root)
on periodic passive-species shear through uniform, same-level, two-level,
three-level and regridded layouts, global-step and subcycled, and compares
each layout's drift from its own initial integral against budgets declared
before the measurement
([measurements](appendix/amr.md#benchinterfaceconservationjl-composite-conservation-budgets)).
The drift over time is the budgeted quantity: a difference between two layouts
at one instant mixes solution error with quadrature error, since the node
quadrature of a moving smooth field changes on a nonuniform composite grid
without any time-integration error. Regrid samples record the jump across
each transfer separately from the evolution between transfers. Mixing width
and molecular mixing are physical diagnostics, not conserved variables.

Every measured configuration is inside its budget, the fixed layouts by an
order of magnitude. A strong shock crossing a static coarse-fine face was
outside these smooth budgets: Noh's shock leaving a tile lost mass at the
crossing, planar or on the axis, far above the drift of the uniform runs at
either spacing.

**The conservative coupling** (`src/amr/reflux.jl`). The composite quadrature
is the one the coupling conserves: a parent node takes its whole cell unless a
child covers all of it, a child's nodes count from the third in from a
parent-fed face, so the cells meet at the half node beyond the parent's face
node, and the child's nodes beside each face carry a correction Ω of the box
rule. The shell and the restriction write only nodes it does not count. A
compact divergence is a difference of face fluxes satisfying the interior face
relation, whose constant is zero on every closure set, so each grid's flux at
the junction is local: the derivative at two nodes beside it and the explicit
stencil. Each right-hand side's junction fluxes, and each filter pass's, go
through the low-storage recurrence into a register, and after the child's steps
and the restriction the difference of the two grids', less the change of Ω, is
added to the parent's next node out from the face. With Ω subtracted, that
correction vanishes to high order for smooth data on a line in one dimension,
but across a face in two or three dimensions the two grids' tangential
quadratures differ at order H³ per line, so a line is corrected only in a step
where the parent's density within a few nodes of the face, on the uncovered
side, holds a feature its spacing does not resolve, the masks'
fourth-difference test. Smooth flow is then bit for bit the uncorrected
coupling's. A connected run of such lines takes its correction as one change,
which mixes composition and tangential velocity along the face when a strong
shock crosses a layer there. The forms tried in its place keep a layer on its
lines and lose strong shocks that the average completes, so it is kept,
although it loses some that the uncorrected coupling completes
([measurements](appendix/amr.md#bencharchivereflux_formsjl-the-form-of-the-coarse-fine-correction);
roadmap item A20). The correction's node is one out from the face node because
a correction on the node the shell copies to the child fed back on itself, and
a positivity guard holds back the part of a correction that would take a node
below half its density or internal energy, for a later step. `run!` warns of
the first such step and counts them, since a strong shock leaving a level that
stays behind causes them. The held part is state of the `Solver`
(`RefluxState`), a line named by the dimension and side of its face and by its
correction node in the parent level's node space. The savepoint banks a copy and a
rollback restores it; a checkpoint and a phase change take it to the solver
that continues the run, on any rank count. A regrid keeps the lines whose
correction node the new layout still has, sends them to a rank that enters the
level, and drops the others into a tally that `_conserved_budget` and the
budget ledger report beside the part still held. A
step the gate leaves uncorrected discards its mismatch as well, so the coupling
is conservative only approximately
([measurements](appendix/amr.md#bencharchiverefluxjl-the-conservative-coarse-fine-coupling)).
It runs on host storage and not under the positivity limiter.

## Patches and same-level interfaces

`src/amr/patches.jl`. A `Patch` carries a block's place in the global grid
(`region`), its communicator and `Decomp`, its operator plans and folds, and
every persistent field array, typed `A <: AbstractArray{T,3}` by the storage
backend; the scratch of one right-hand-side evaluation sits on an
`RHSWorkspace` the rank's patches share (see
[Tiles and adjacency](#tiles-and-adjacency)).
`Solver` holds the physics configuration plus this rank's patches; a
single-patch solver forwards patch-owned property names to its sole patch
for callers outside the step path. Routines between the step drivers and
the arrays take a `PatchSolver`, which the entry points build from a
single-patch solver with `sole_patch`, so one compiled body serves both.

Rank assignment partitions the rank set over patches proportionally to
volume (one `MPI.Comm_split`); a serial run advances every patch in
sequence. Coupling is three mechanisms between RK stages
(`sync_patches!`): shared-plane averaging, ghost refill, then each patch's
own halo exchange. Because a rank advances several patches sequentially, no
cross-patch communication may sit inside `compute_rhs!`.

The interface closure rows follow the public Pyranda precedent: gradient and filter
plans take `interface_closures` rows whose LHS couples no ghost unknown
while the RHS reads exchanged ghost layers (`interface_rhs = :extended`, the
default) or stays one-sided (`:onesided`). At a node two same-level patches
share the state filter takes two rows under which the composite pass conserves
(`_filter_interface_rows`); a stacked device level's batched filter plan
holds each set of end rows its tiles take and closes each tile's lines with
its own (`DeviceRowVariants`). The flux divergence follows
`interface_flux`. Under `:ghost`, the default, the flux is differenced
through the face with the gradient plans' interface rows, its inviscid part
from the exchanged ghost state; the ghost values of the rest move in a second
phase after every patch of the level has evaluated its right-hand side
(`_level_ghost_fluxes!`), so no cross-patch communication sits inside one
patch's `compute_rhs!` (`src/solver/rhs.jl`, "The flux divergence through interface
ends"). `:closure` keeps the scheme's own one-sided closures
(`Patch.div_plans`) for the whole flux. A banded scheme takes `q` such rows
per end
([Banded schemes at interfaces](#banded-schemes-at-interfaces)).

The two-conforming-patch gates measure the entropy wave across the
interface, the reflected amplitude of an acoustic pulse, the conservation
drift over a long periodic run, and a viscous wave. Under the default ghost
fluxes, which take `:extended` only, the inviscid and viscous rows converge
at the interior's order through the interface
([ghost fluxes](appendix/amr.md#benchboundaryorderjl-gflux-the-divergence-through-interface-ends-from-ghost-fluxes)).
Under `:closure` the divergence's one-sided rows bind the inviscid orders, so
the inviscid gates cannot tell `:extended` from `:onesided`; the viscous
gate, run under the closure rows, reaches the interface rows through the
gradients, and there the extended-data rows are worth about two orders over
the one-sided ones. Rank partitioning reproduces the serial
two-patch answer bitwise at one rank per patch, and to round-off with
identical step counts once a patch itself decomposes
([measurements](appendix/amr.md#amr)).

### Banded schemes at interfaces

The pentadiagonal C10 (`lele_d1_10`) closes a patch interface with two
rows per end, one per left-hand-side band that would couple a ghost
unknown (`interface_closures(::BandedCompactScheme)`,
`src/core/kernels_banded.jl`). Each is a compact row whose left-hand side
couples interior unknowns only, Taylor-matched at construction in exact
rationals to the interior formal order, on a right-hand side centered on
its own node. Row 1 reads four ghost layers, the default halo.

```
formal order            2(M + q) = 10
right-hand side         half-width M + q − 1 = 4, 9 points
row 1 left-hand side    nodes 1, 2, 3 with weights 1, 8/5, 2/5
row 2 left-hand side    centered tridiagonal, 2/5 on both neighbors
```

An explicit central row of the same order would
read five layers and force a wider halo, which is why the rows are
compact. Rows 3 onward keep the interior stencil, reading the exchanged
ghosts. `plan_direction` for a `BandPlan`
takes the `lo_closures` / `hi_closures` hook of the tridiagonal plan with
the same reach checks, and the device mirror carries each row's first-point
offset as it does for a `DirPlan`, so the device line solve stays bitwise
against the host under decomposition. The flux divergence keeps the
scheme's own closure cascade (the C6 rows) as at every interface, and the
filter stays C8, so the minimum extent does not move. The `:d8` ring
detector, the other banded scheme, reads the ghost layers at a coarse-fine
or tile face through two rows of its own (`_ring_interface_rows`); patched
runs still reject it.

C10 tracks C6 at every gate: the same entropy-wave orders across a patch
interface and across a coarse-fine boundary, the divergence's one-sided rows
still binding, and a somewhat larger pulse reflection from the larger
mismatch between the interior rows and the closure cascade. The
rows themselves are exact where the ghosts carry the data: a degree-9
polynomial differentiates through both ends of a closed line to round-off,
where the scheme's own cascade leaves a fourth-decimal error.
Rank-partitioned, the viscous two-patch C10 run reproduces the serial answer
bitwise at one rank per patch and to round-off once a patch decomposes, as
C6 does.

The level buffers were remeasured at C10 with the two-level entropy wave and
the subcycled Sod crossing, the two testsets run with the constants edited
over these values:

```
RESTRICT_MARGIN    0–3
LEVEL_BUFFER       4, 6
```

C10 tracks C6 at every setting, nothing calls
for wider buffers, and the constants stay where they are
([measurements](appendix/amr.md#amr)). The amplifying loop that
`RESTRICT_MARGIN` breaks belongs to `level_restriction = :filter`: restricting
up to the face, the filtered coupling fails within twenty steps at either
scheme, while under injection no margin shows a loop.

## Refinement

The `src/levels_*.jl` and `src/regrid_*.jl` files. The hierarchy is a chain of levels, root
first in `solver.levels`, each level a set of patches covering regions of
its parent at ratio 3. The levels are node-centered: m parent nodes span
3m − 2 fine nodes.
A `Level` holds its depth, the indices into `solver.patches` of the patches
this rank holds, one `LevelTransfer` per patch coupling it to its parents
(the buffered box, the shell ring, the Hermite storage `box_Q0` .. `box_dQ1`,
and the parent patches under the box), and the level's same-level interface
records. The flat `solver.patches` stays the drivers' iteration space, so
the property forwarding that serves a single-patch `Solver` is unchanged,
and the shared `max_rate` reduction supplies the timestep. A refined region
is specified in its parent's node space (`refine` as one `BlockRegion` or a
vector of them for a nested chain), so a level-ℓ patch's region offset is
`3 · (parent offset + region offset)`, and nesting requires
`max(n_halo, LEVEL_BUFFER)` parent nodes of margin at every depth on every
parent-fed face ([Levels on the domain boundary](#levels-on-the-domain-boundary)
covers the faces that need none). A level
is one patch over its region or, with `tile > 0`, the tiles of a global
lattice ([Tiles and adjacency](#tiles-and-adjacency)); every mechanism
below applies between a patch and its parents, and the measurements quoted
are two-level, one-patch ones unless stated.

### The coupling

**Interpolation and injection, not the invertible pair.** The pair's
contract is that prolongation input is samples of the *filtered* field,
which restricted data is and the live coarse solution is not. Deconvolving
point samples sharpens data that was never smoothed; filtering on the way
down writes an attenuated representation into a field of point samples;
both are O(h²) against the solution, and the manufactured-solution gate
confirms it. The default coupling is therefore Lagrange interpolation up
(`interpolate!`), two orders above the derivative operator's under the ghost
fluxes and at its order under the closure rows, and coincident-node injection
down (a sampled `gather_region!`), which converges at better than third order
with errors three decades lower ([measurements](appendix/amr.md#amr)).
`level_restriction = :filter` keeps the
anti-aliasing pair selectable, and regridding initializes *new* fine cells
by interpolation for the same reason.

**Schedule.** After every RK stage, the fine patch's ghost ring *and*
boundary-plane nodes are overwritten from the coarse state interpolated
over a box extending `LEVEL_BUFFER = 4` coarse nodes beyond the region.
This is Dirichlet forcing by the coarse solution, and it removes the
inter-level drift mode without an averaging step. After every completed
step the fine state writes back onto the covered coarse region, holding
`RESTRICT_MARGIN = 2` coarse nodes off the boundary. Under
`level_restriction = :filter` the margin is required: restricting all the way
to the boundary closes an amplifying loop through the fine solution's imposed
shell into the filter's closure rows, whose output feeds the next shell, and
the run fails within twenty steps. Under injection no margin shows a loop,
and the margin of 2 is kept for the Sod crossing's mass drift, which a
smaller margin raises ([measurements](appendix/amr.md#amr)). Restricting before
every stage of the global step removes a coupling term first order in the step but not a
measurable error, so the write-back stays once per step
([measurements](appendix/amr.md#bencharchiverestrictcostjl-restriction-before-every-stage)).

**The parent's operators on restricted data.** A feature the child resolves
is a jump on the parent's spacing, and the parent's compact solves spread its
response along the line to the margin the shell is interpolated from. The
filter pass therefore drops its residual at the covered nodes where the
density is unresolved. The same treatment of the gradients and divergences
removes a converging shock's precursor and is the default
(`MASK_CHILD_DERIVATIVE`); without the conservative coupling it worsened
composite conservation, and the coupling's gate tests only the parent's
uncovered nodes, since a correction for the restricted shock at the covered
ones put the parent's error ahead of the front
([measurements](appendix/amr.md#bencharchivemovingleveljl-disturbances-a-moving-level-carries)).
The parent's artificial coefficients read the same jump at full strength, so
its sensors are set to zero before smoothing at the nodes the restriction
overwrites (`MASK_CHILD_SENSORS`). The coefficients sensed there had bounded
the parent's step and reached the nodes beside the face that the parent
keeps; a regrid check's sensor criterion tags from coefficients that keep
every sensor
([measurements](appendix/amr.md#benchamrwinjl-time-to-solution-against-the-uniform-fine-grid)).

**Distribution of the coupling.** Data moves point to point and work
divides over a tile's own ranks (`LevelCoupling`, `src/amr/levels_coupling.jl`). A
tile's buffered box goes from the parent ranks holding its nodes to the
tile's owners, each receiving the components it interpolates, and the
coincident samples of `:inject` restriction go from the tile's owners to
the parent ranks owning the covered nodes; the pieces a rank sends one peer
travel as one message per exchange, and both sides derive them from two
block tables Allgathered once per level build. The chains, the boxes and the
Hermite storage exist on the tile's owners only. A collective per tile over
the parent's subset, with every tile's chain held on every rank, makes the
per-rank level memory and the coupling wall grow with the rank count on a
weak-scaled slab of tiles; point to point, both follow the tiles a rank
holds
([measurements](appendix/amr.md#bencharchiveamr_scalingjl-weak-scaling-of-the-level-coupling)).
The data moved are copies applied in tile order, so the result does not
depend on the rank count beyond the decomposition's own round-off. Work
divides over a tile's ranks: a
subcycled step imposes the shell ~20 times, each a K-stage tensor-product
interpolation per component; under `_impose_shell!` rank r of a tile runs
the chain only for components c ≡ r (mod np) and shares the thin shell ring
through one Allgatherv over the tile's ranks, which moves the same values
instead of recomputing them, serial results bit-identical, and brought the
composite back to about half the uniform-fine wall
([measurements](appendix/amr.md#amr)).
Every rank writes only the nodes it owns; tagging reduces its
bounds globally; a fine patch picks its process grid through `_amr_dims`
over the rank range it is assigned
([Ownership and load balance](#ownership-and-load-balance)). A patch's
buffered box may cross the boundaries of several parent patches once a
level holds more than one; its pieces are then per parent patch, and a
receive applies them in parent order. `gather_region!`, the replicated
gather, remains for the regrid carries: the box regrid's surviving state,
the deep regrid's moved tile and the migration audit's reference.

### Levels on the domain boundary

A region may reach a non-periodic domain face whose root condition a tile
can carry (`_level_boundary_condition`: `SlipWallBC`, `NoSlipWallBC`, the
two NSCBC conditions, and `SymmetryPlaneBC` and the r-z `AxisBC` on every
refined level, below and in "Levels on the axisymmetric metric").
The tile's face there is not parent-fed: it carries the root's condition
object itself (`_fine_bcs`), so the wall's `enforce!` and `correct_flux!`
act on the fine wall plane and a switch of the root's face switches the
tile's, and its line solves close with the rows the root takes there (the
scheme's own derivative, divergence and filter rows, the node-centred wall
rows of the `:gaussian` smoother and of the `:d8` detector, the latter a
pair per wall sign in `InterfaceRingPlans`); a dimension closed at both
faces has no interface end and aliases its divergence plans to its
gradient plans. `LevelTransfer.boundary` marks the face: the buffered box
takes no buffer beyond it (`_box_buffer`), so the Lagrange chain uses its
one-sided stencils there and the box extent must reach the interpolation
order; the shell (`_in_shell`) and the ring (`_ring_slabs`) leave out the
face and every slot beyond its plane, which are the tile's own ghosts as at
the root; the face is not `imposed`, so the restriction writes up to the
wall node and the next level reads the wall plane as the tile's own
solution; the nesting margin applies to the other faces only (`_buffered`).
The covered mask sets the outer orthants of a covered node on a closed
face of its patch, which has no cell beyond the face, so the composite
quadrature counts the wall node once. Setup accepts an explicit region, box
or tiled `refine`, that reaches such a face; the regrid, the restart and
the deep regrid carry the faces of whatever regions they are given
(`_region_boundaries`).

**Placement on a face.** Under `level_boundaries`, on by default (the
`RegridSpec.boundaries` flag, and `AMR`'s keyword for the shapes), the tag
clamp of the box regrid, the lattice clip of the tiled and the deep regrid
and the frontend's shapes stop at a face `_placement_faces` names (the
eligible faces of `_region_boundaries`, a symmetry plane and the r-z axis
included) instead of the margin. A box on a face
that takes no box buffer widens until its box spans the interpolation order
(`_placement_extent`); a fold keeps its buffer (`_unbuffered_faces`). A lattice
reaches a face only where the tile next to the face's tile stays the margin
inside the domain: an edge of at least the margin, and at the high face a
last cell that ends on it or holds at least the margin's nodes
(`_lattice_reach`); elsewhere the face keeps the margin. A region on the
same face before and after a regrid carries its plane there, the level's
own solution, through `_carry_over!` and `_migrate_tile!`, and at a fold the
node beyond the plane with it. A tile's tag
sweep clamps its taps at its faces on the domain boundary, where its ghost
layers hold nothing of its own. A tag in the margin band of a face no level
reaches is reported by one warning, on the box, the tiled and the deep path
alike. The same keyword lets them cross a periodic seam ("Levels across a periodic
seam"). With it off every face keeps the margin.

**A level at a symmetry plane.** The root's node nearest a plane lies half
a root cell h from it, so the lattice of fine nodes coincident with the
parent's starts at h/2. The tile takes one fine node outside that
lattice, at h/6, half a fine cell from the plane: its nodes are then those of
a uniform folded run at h/3, and the plane is a face-centred fold at the fine
spacing. `LevelTransfer.folded` marks the face and `_fold_lead` counts the
extra node. The tile's region in the level's node space (`_fine_region`)
starts that node early at a low plane and takes one more node at each folded
face; the box shift, the shell and ring extents and the restriction's
coincident samples (`_coincident`) carry the lead. The index relations at a
low plane:

```
coincident lattice     parent node g  ->  fine node 3(g − 1) + 1
fine region offset     3·offset − 1, placing node 1 at h/6 through the root's coord_shift
coincident sample      region node m  ->  patch node 3(m − 1) + 2
```

The tile holds a self-paired `FoldSpec` on its own decomposition with the
root fold's parities. Each operator pair folds the plane end onto the
diagonal and closes the far end with the rows it takes without a fold, so
that end may be a coarse-fine or same-level interface, a wall or a second
plane. At an interface end the divergence takes the one-sided
`interface_divergence_rows`, so `FoldSpec.div_plans` holds a pair of its own
there and `nothing` elsewhere, as on the root, where the absence of an
interface stays a property of the type; the `:d8` detector holds a
`FoldRingPlans` of the ghost-reading and the closed sets. Under
`interface_flux = :ghost` both halves of the split divergence go through the
fold with the component's flux parity, and a plane adds no flux remainder.
The box keeps `LEVEL_BUFFER` parent nodes across the plane, filled after
every box exchange, the Hermite boxes included, with the parity mirror of the
nodes inside (`_mirror_folded_box!`), so the Lagrange chain stays centred at
the plane and interpolates the extra node from each component's even or odd
continuation; the wall's box takes one-sided stencils instead. The face is
not imposed: the restriction writes up to the region's node at h/2, and the
shell and ring leave out the face and the slots beyond the plane, which hold
the fold's mirror. The covered mask treats the face as closed, so the root's
node at h/2, whose cell runs from the plane to h, is covered on both halves,
and the tile's node at h/6 carries the full weight of a folded edge in `quad_weight`.
Setup accepts an explicit region, box or tiled `refine` reaching a plane, of
a Cartesian run or at z of an r-z run, and the regrid places one there under
`level_boundaries`. A tile built by a regrid or a
restart takes its folded faces from its region (`_region_folds`), and the
carries count the extra
node: `_carry_over!` maps parent node g to fine node 3(g − offset) − 2 +
lead on either tile and copies the node beyond a kept plane, and the
migration, the replicated gather (`_gather_replicated`) and the HDF5
checkpoint's tile datasets (`_tile_fine_extent`) take the folded extent.
Under `:filter` the restriction chain runs over the tile's folded extent,
and each stage along a folded dimension folds its filter at the plane with
the component's parity (`plan_transfer`'s `lo_fold` / `hi_fold`), then
subsamples one node past the lead: the filter there is the interior
stencil on the even or odd continuation, so a corner tile between two
planes reproduces its periodic image, a level across both seams of the
doubled domain, to round-off (`test/level_boundary_tests.jl`).

On the device backend the box mirror fills the host box before its upload
(`_fill_stage0_dev!`, `_upload_hermite!`), so the device chain and the
Hermite blend read the mirrored nodes as the host chain does; the scratch's
box, gradient plans and ring take the folded buffer and extent
(`_level_scratch`). A tiled level's stack holds the fold on its spanning
patch with batched plans, every member sharing the boundary faces and so
the fold, and `fold_fill!` fills each tile's block over one tile's padded
extent; along the stacking dimension the halo layer rides the launch's
third index, which a stacked launch offsets by whole tiles, so the body
reduces it modulo the tile's extent. Both are bitwise against the host on
the KernelAbstractions CPU backend (`test/device_tests.jl`).

**A nested level at a fold.** Level ℓ's node n lies n − 1 level spacings
h/3^ℓ from the root's first node. The nodes coincident with the root's run
from the first to E_ℓ, and the map from a parent node to its coincident child
node is the same at every depth. The node of level ℓ nearest a fold lies
half a level spacing from it, outside that lattice, and `_level_span`
extends the node space there. A region reaching a fold starts on its
parent's first node, and its tile takes one node beyond the parent's lattice
as the first level's does (`_fold_lead` is one at every depth), so
`_fine_region`'s offset rule, the box shift, the ring, the coincident
samples and the per-tile geometry serve every level unchanged.

```
last coincident node         E_ℓ = 3^ℓ(N − 1) + 1
coincident map               parent node g  ->  child node 3(g − 1) + 1
nodes outside the lattice    (3^ℓ − 1)/2 at a fold
level span, low fold         (3 − 3^ℓ)/2 .. E_ℓ, so 0 at the first level and −3 at the second
level span, high fold        up to E_ℓ + (3^ℓ − 1)/2
region offset at a fold      (1 − 3^(ℓ−1))/2 in the parent's node space (0, −1, −4 for ℓ = 1, 2, 3)
second level                 first node at h/18; the level-1 node at h/6 is its coincident node −2
```

`_boundary_faces` reads
a face from the span's ends, `_mirror_folded_box!` mirrors about the
parent's span, and the lattice of a level below the first extends its first
and last cells to the span's ends rather than adding a cell of the
extension nodes alone (`_lattice_tile`, `_cell_of` clamping a negative
offset). The alternative convention, a node space shifted per level so a
fold always starts at node 1, was rejected. Under it the coincident map
would carry a per-level shift into every transfer, the tile lattice, the
record and the outputs, while negative offsets are what the first level's
fine region already holds. The frontend's shapes follow the same spans.

**A level at an NSCBC face.** An `NSCBCOutflowBC` or `NSCBCInflowBC`
face is carried as a wall face is, and its characteristic correction runs
on the tile at the fine spacing. Neither
condition holds state beyond its constructor arguments (targets, relaxation
rates, `Lref`, `beta_t`, the `target` closure), so the tile shares the
root's object rather than a copy, and nothing is kept in step between the
two. The quantities the correction reads from the solver resolve per patch
through `PatchSolver`: the one-sided derivatives, the spacing and the
velocity gradients are the tile's, while `L_domain`, from which `Lref ≤ 0`
takes the relaxation length, is the solver's, so the relaxation rate is the
uniform run's and not one set by the tile's extent. A pointwise inflow
`target` is evaluated at the tile's node coordinates, at the level's stage
time under subcycling, with the fine spacing as its `h`. The face keeps the
scheme's one-sided closure rows, as the root's does, and no sensor wall
rows. The correction's distributed solves run inside the tile's
`compute_rhs!`, which only the tile's owners enter, over the tile's `Decomp`
sub-communicators; the hoisting of those solves above the plane-ownership
return that makes a root split along the face normal safe does the same for
a tile split along it, so the collective scoping below gains no row. The
root still corrects its own face nodes under the level, and the restriction
replaces them. `DirichletBC`, `ExtrapolationBC` and `CompositeBC` are refused
at such a face.

### Levels across a periodic seam

Along a periodic dimension of N root nodes, node N + 1 is node 1. Level ℓ's
node space repeats every P = 3^ℓ N nodes (`_level_period`). A region
there may start anywhere in the period and run past its end: the level
stores it with its offset in [0, P) (`_canonical`), so a region across the
seam is one contiguous block whose nodes past P are the nodes a period
lower. The patch keeps that contiguous node space, its coordinates running
on past the domain's face, and the seam is nothing but where its parent's
data come from. Every relation between a level and its parent is taken over
the parent's periodic images, the parent region shifted by −P, 0 and +P
(`_images`): the pieces of the box exchange and of the covered samples
(`build_level_coupling`, where `CouplingPiece.image` orders a message's
pieces identically on both sides), the parents under a box (`_parents_of`),
the nesting test (`_covered_by`), the covered mask (`_fill_covered!`), the
`:filter` write-back and the ledger's covered faces. A region clear of the
seam meets only the unshifted image, so nothing moves for it; the MPI suite's
seam phase and a translated run in the serial suite, the same problem shifted
by a whole number of root nodes so that one level lies across the seam and
the other clear of it, hold the mechanism to the translation-invariant
answer to round-off.

The alternative considered was to cut a region at the seam into two patches
joined by a same-level interface. That adds an interface where the physics
has none, with its closure rows and its shared-plane averaging, and splits a
line solve the region would otherwise hold whole (constraint 1); the image
relations leave both the patch and the solve intact. A lattice anchored at
node 0 is periodic only if its last cell ends on the seam. The lattice over
a periodic dimension therefore runs over [1, P + 1], and its last cell is
clipped there (`_wrapped_parts`, `_level_tiles`): the seam is always a lattice
plane, no tile straddles it, and the two tiles on either side of it abut as
same-level neighbours through the ordinary records, their planes compared
modulo the period (`_tile_faces`). A last cell below four nodes is dropped,
which leaves a gap of under three cells between the two tiles, each face
then parent-fed. One box may not close on itself: along a periodic
dimension its extent is at most P less the margin at either end, while a
tiled level may close the ring.

An explicit region across the seam, which setup refused before, needs no
keyword. The regrid and the frontend's shapes cross the seam under
`level_boundaries`, and with it off clamp a tag in the margin band of a
periodic face: the box regrid bounds the
tagged set by the shortest arc of the period holding it (`_seam_arc`, one
more Allreduce of the tag occupancy along the dimension) and caps the
buffered arc at the period less the margins; the tiled and the deep regrid
open the lattice clip there (`_wrap_feasible`, `_wrapped_cells`); and a
static shape's first level takes the arc of its sampled nodes. A box that
moves across the seam carries its surviving nodes against the image of its
old region nearest the new one (`_nearest_image`); a tile keeps its
canonical region, so survival, migration and the restart need nothing more.
A user function of position, an initial condition, an AMR predicate, an
NSCBC inflow target or a shape, is evaluated at a node past the domain's
face a period back (`_domain_coordinate`), where it is defined; a node
inside the domain keeps its coordinate bit for bit.

### Levels on the axisymmetric metric

An r-z run (`CylindricalMetric`, θ collapsed) refines as a Cartesian one
does. Each tile evaluates its geometry at its own nodes (`init_geometry!`
reads the patch's region offset and spacing), so its `inv_J`, face areas and
`inv_r` are the uniform run's at the level spacing node for node, halo
layers included, and the composite quadrature, which weights every node by
1/`inv_J`, weights it by r. The transfers move the conserved variables:
interpolating r·Q and dividing by r at the fine nodes moved neither the
coarse-fine error nor the composite mass drift
([measurements](appendix/amr.md#testlevel_testsjl-the-level-hierarchy)),
and the plain form stays valid where r vanishes. The ghost fluxes carry the
area factor and the Jacobian (`_ghost_geometry`), and the molecular flux
evaluated from the gradient ring adds the curvature terms of the velocity
gradient that the interior takes from `metric_correct_gradients!`; without
those terms the viscous coupling does not converge. The spherical metric and
a resolved θ carry angular scale factors into the transfers and stay
rejected.

**A level on the axis.** With θ collapsed, `AxisBC` is a self-paired parity
mirror in r: each radial line continues into itself through r = 0, with no
antipodal partner, so the prohibition of constraint 4 does not apply to it.
A refined level, at any depth, reaches the axis as it reaches a symmetry
plane (`_level_fold_condition`). The root's node nearest the axis lies at
h/2. A first-level tile therefore takes the extra node at h/6, and its nodes
are those of a uniform axis run at h/3; `_fine_region`, the box shift, the
shell, the ring and the restriction's coincident samples are the plane's.
The tile's fold, the box mirror and the ghost-flux divergence read the root
fold's parities, which at the axis make the radial velocity, the swirl and
the area factor A₁ = r odd. The metric takes nothing beyond the per-tile
geometry: r, 1/r and the face areas at h/6 are the uniform run's. The
radial momentum takes its pressure term as ∂p/∂r, on the tile as on the
root: through the divergence plans under `:closure` and through the gradient
plans, from the pressure's ghosts, under `:ghost`, with p even across the
fold, so a uniform state
stays uniform without a cancellation between the divergence and the
metric source. The curvature terms
of the gradient ring are evaluated only at ring slots inside the domain,
since the ring leaves out the slots beyond the fold. The covered mask treats
the axis face as closed, so the root's node at h/2 is covered on both
halves of its cell, which reaches the axis. The tile's node at h/6 carries
the exact r-weighted measure of its cell:

```
weight of the tile's node at h/6    (h/6)(h/3), the measure ∫ r dr of [0, h/3]
```

A corner tile at the
axis and a symmetry plane at z = 0, the capsule's layout, folds on both
dimensions; the box mirror takes them in turn. A regridded level, a nested
one and a device tile reach the axis as they reach a plane, and the
`:filter` restriction folds there with the axis parities. The resolved-θ axis, an antipodal
butterfly, stays forbidden.
Unfiltered, the grid-scale waves a coarse-fine face emits reach the axis,
where the cylindrical divergence does not hold the π mode of the radial
momentum in its null space and the tile departs from the uniform run; the
axis rows are filtered, as a production run is
([measurements](appendix/amr.md#testlevel_testsjl-the-level-hierarchy)).
Cylindrical Noh with a static tile on the axis is a `test/validation.jl`
row: while the tile holds the shock, the axis layer, plateau, front and mass
are the uniform run's at the level's spacing, in the same number of steps. A
shock that leaves the tile through its coarse-fine face loses mass there,
and the post-shock state inside the tile falls towards the uniform coarse
run's; a planar Noh leaving a tile at a symmetry plane does the same, so the
loss belongs to the coupling at a shock, not to the axis.

### Subcycling

`subcycle = true` is Berger–Oliger: one coarse step with the fine level
frozen, then three fine steps of dt/3, the fine shell imposed at every fine
stage time from a cubic Hermite reconstruction of the coarse trajectory on
the buffered box (values and RHS at both step ends; O(dt⁴), matching
LSRK54, which has no free dense output). The t^{n+1} endpoint RHS costs one
extra coarse RHS per step, since the next step's stage-1 RHS arrives too
late and restriction invalidates a cached one. Each patch's rate is divided
by 3^level, so the step is coarse-limited. Each level filters its own state
at its own step cadence, which is dt-consistent whenever `filter_cfl > 0`.
Subcycling leaves the entropy-wave orders unchanged at a third of the steps,
and the subcycled Sod gate improves on the global-dt one in both
ahead-of-shock noise and mass drift
([measurements](appendix/amr.md#amr)).

The step driver is recursive (`_advance_level!`): one step of level ℓ, the
extra RHS that saves the Hermite endpoint for its children, three substeps
of its child level at dt/3, then restriction of the child onto ℓ for every
level above the root (the root's restriction stays in `run!`, after its filter pass). Each
level below the root filters itself at its own cadence, substep index
`3 · parent index + m`. The extra parent RHS recurs on every level that has
children, about 1/15 of the RHS work at similarly weighted levels, not a
fraction that compounds with depth. A three-level static nest on the
entropy wave converges at the two-level orders in both stepping modes.
An optional `StepControl.substep_cfl` ceiling checks refreshed rates before
each refined RK update and returns violations collectively to root-step
rollback; every regrid check refreshes coefficients before the next root CFL
estimate, independently of timing-based ownership changes.

### Tiles and adjacency

The fine level of an implosion is a shell of tiles, so a level can be a
set of fixed-size tiles on a lattice, not one box and not slabs. `tile` is
the lattice edge in parent nodes. The default, 0, keeps one patch per level.
The floor is 3, from constraint 2. Adjacent lattice cells share their end
node, so abutting tiles share their interface plane as root slabs do, and
every tile face is either fully shared with one neighbor or fully
parent-fed:

```
lattice cell k    parent nodes k·tile + 1 .. (k+1)·tile + 1
```

A static `refine` box expands to the lattice
cells that reach past its planes; cells at the domain edge are clipped to
the nesting margin, or to the face under `level_boundaries`, and dropped
below four nodes. Along a periodic dimension a region reaching the seam's
margin band wraps the lattice instead, its last cell ending on the seam
("Levels across a periodic seam"). The lattice is global so
that a regrid never changes a surviving tile's region.

Fixed tiles were chosen over Berger–Rigoutsos clustering for three reasons:
equal extents let the device batch line solves across a level's tiles
([Launch policy](#launch-policy)); the lattice makes the face-closure
decision binary;
and the measured waste on the target problems is the only thing that would
justify the clustering algorithm.

Same-level coupling reuses the root machinery: `build_interface_records`
over the level's tiles (each rank contributes a block of each tile it holds
to one Allgatherv, and a message's tag is its index among the messages
between its two ranks, `_pair_tags`, since a tag computed from the pair of
patches grows with the square of the tile count and passes the 32767 the
MPI standard guarantees at 52 tiles),
records held on the `Level`, addressed in the level's own communicator,
point-to-point, and run by `sync_patches!` and, inside the subcycled
driver, after every stage of a level. Each face's treatment follows the
tile's neighbors: the shell imposition writes only parent-fed faces
(`LevelTransfer.imposed`, applied by `_in_shell`), the restriction margin
stands off parent-fed faces only, and the closure rows are the same
interface rows on every face, since both kinds read ghosts. Ordering on
every stage: same-level records after the update, then the parent
imposition at the head of the next stage, so a same-level neighbor's data
wins wherever both exist; and after a level receives its children's
restriction, its records run again before it is read (the restricted nodes
can sit beside a tile interface).

The records are dimension-phased (`_sync_level_records!`): the records of
dimension d span the transverse dimensions before d over their padded
ranges, with the per-patch halo exchange between phases. Two things depend
on that. A node shared by four tiles (eight in 3-D) reaches the mean of all
its copies only that way, since one flat pairwise pass reads values an
earlier pair has changed and ends away from the mean
([measurements](appendix/amr.md#amr)); and the edge and corner
ghosts of an interior tile,
which no shell writes and no face strip covers, are reached by the later
phases' strips through the earlier phases' ghosts, the argument `halo.jl`
makes for rank halos. A tile's buffered box may span several parent
patches (`coarse_indices`); the box and restriction pieces are per
parent, and a child's buffered box must lie in the parents' own nodes,
their parent-fed planes eroded (imposed data is the class `RESTRICT_MARGIN`
exists to keep out of the closure rows). After a regrid a fresh tile takes
the planes it shares with surviving tiles from the survivors one-way
(`_seed_planes!`), and a tile about to leave restricts once more first.
Corner-coupled adjacency at level 0 does not arise; the root level stays a
slab layout or a single patch.

**Artificial properties across a shared face.** Within one tile the strain
magnitude and the dilatation have no ghosts at a shared face, so the δ⁴
detector clamps there and every sensor is smoothed with closure rows; on a
converging shock that put μ\* and β\* up to half their peak off within three
nodes of the face and left a checkerboard along the lattice. Exact
coefficients need the strain magnitude six nodes into the neighbor, past the
halo of four, so a level with a shared face computes them over the whole level
before its right-hand sides (`_level_artificial!`, `src/amr/level_sensors.jl`):
gradients and the sensed fields per tile into `Patch.sensed_fields`, an
exchange of those over the level's records, the detectors reading the
ghosts, then an exchange of every sensor before each directional smoothing
pass, which reads them through the smoother's interface rows
(`InterfaceSmoothPlans`). A coarse-fine face keeps its single-patch treatment
through a fill of the ghost layers (the edge value for the δ⁴ clamp, the
half-offset mirror for the smoother's rows). Each tile's right-hand side then
recomputes its gradients, since the workspace holds one tile's, which is the
cost of the scheme: one gradient pass per tile per evaluation and a few planes
of messages per sensor. A stacked device level runs the stages per stack and
the exchanges and fills per tile; a level of one patch, or of tiles that share
no face, keeps the per-tile path.

**Shared RHS scratch.** A rank advances its tiles in sequence and nothing
in the right-hand side's scratch outlives the evaluation that filled it, so
the gradients, the sensor fields and their scratch, and the assembled fluxes
live on an `RHSWorkspace` (`src/amr/patches.jl`) shared by every patch of equal
padded extent; the conserved state, the artificial coefficients, the
primitives and the geometry remain per tile, each for a reason recorded on
that type (`mu_art`/`beta_art`/`kappa_art`/`D_art` survive into the next
`max_rate`, the primitives must be current on every tile for the prepared
first stage, `du` persists across stages, and geometry is persistent).
Sharing is keyed on the padded extent rather than served as views of one
largest allocation, so every array a patch holds is the one it would have
allocated alone, with its own storage type and strides, and the host and
device routing is untouched; a lattice level's tiles carry equal extents by
construction, so the key costs nothing. Two sensor fields are pooled
despite a reader outside the RHS: `scalar_field(solver, :strain_mag)` and
`:sensor` take a `Solver` and read through the single-patch property
forwarding, so they are reachable only where the pool is one patch's own
set, and a multi-patch output path will have to take storage of its own.
The sharing is guarded directly in `test/level_coupling_tests.jl`, since no other
figure in the gate moves if the pooling silently stops. On a device
backend the pool does not reach a tiled level: its tiles' workspaces are
views of the spanning patch's stacked set ([Launch policy](#launch-policy)),
one set per stack, since the batched evaluation writes every tile's
scratch in one launch.

A tiled level costs nothing visible in accuracy against the one-patch level
on the one-dimensional entropy wave or a 2×2 nest in two dimensions with its
corner, decomposed
runs reproduce serial to round-off, and the tiled regrid tracks the Sod
shock through lattice cells that stay contiguous. On an annular tag set in
2-D (`bench/archive/amr_tiles.jl`) the lattice covers well under half the bounding
box, which is the implosion argument for tiles
([measurements](appendix/amr.md#amr)).

### Tagging and regridding

`regrid_interval = K` retags the parent level every K steps at the head of
the step loop. The tag is a union of criteria, each a per-point body over
the parent level's state run through `pointwise!` on the host
(`_tag_sweep!`, `src/amr/regrid_tagging.jl`), writing into a host scratch on the
`RegridSpec`:

- the relative undivided fourth difference of the mixture density,
  Σ_d |δ⁴_d ρ|/ρ > `tag_threshold`, read from Q directly so that tagging
  needs no primitives pass; always on;
- the artificial diffusivity number
  ((μ\* + β\*)/ρ + κ\*/(ρ c_p) + max_k D\*_k)/(c h) > `tag_sensor_threshold`,
  the scheme's own statement that a feature is under-resolved. It is read
  from the per-patch coefficient arrays, which are C·ρ·max(sensor, 0) of
  the evaluation that wrote them and outlive it, never from the pooled
  workspace's `sensor`, which at the head of the step holds whichever
  patch of that padded extent evaluated last. A captured Sod shock reads
  two orders above the threshold the cost case tags on;
- the mass-fraction change per cell, max_k |δY_k| over the centered
  difference of one cell, > `tag_gradient_threshold`, for mixing layers;
- the vorticity magnitude from centered differences > `tag_vorticity_threshold`;
- a user closure `tag_predicate(patch, I) -> Bool` over the parent
  `PatchSolver` and a padded index, run serially on the host.

Every criterion but the first is off by default. The tagged set is buffered
by `tag_buffer` (default 4, the pollution-decay figure of constraint 7) and
clamped to the nesting margin ([placement on a face](#levels-on-the-domain-boundary)
lifts the clamp at a wall, an NSCBC face or a fold, and across a periodic seam), and its bounds (or its lattice flags) are
reduced globally so every rank derives the same region; a rank-local
decision here would be a deadlock, since the ranks would then split
different communicators.

Derefinement carries hysteresis. A body writes one of two levels: the node
tags above its criterion's threshold and holds above the threshold over
`untag_ratio` (default 2). A held node keeps an existing tile and calls
for no new one, so a tile at the edge of a feature does not flicker as the
feature crosses the threshold; `untag_ratio = 1` reproduces the rule
without the band bit for bit. For the box, held nodes inside the current
box extend a box that some tagged node is rebuilding to reach them, and a
signal with no tagged node anywhere keeps the box whole, so the band
never shrinks the box onto its held nodes. A tile is not dropped
before `tile_lifetime` regrid checks (default 1) since its creation. The
history the two rules need is on the `RegridSpec`: `checks` counts the
regrid checks and `created` records, per current tile region, the check it
was created at. Both are derived from the reduced flags, so every rank
holds the same record, and both are state the checkpoint carries
([I/O and restart](#io-and-restart)). On
the Sod cases the band holds the marginal tile ahead of the shock one check
longer and stops its re-creation, and it keeps the rarefaction head's tiles,
a marginal feature that the threshold alone admits and drops.

The retry savepoint is replaced at every regrid that changes the layout, since
restoring across such a change is not meaningful. In a run with retries a check
that falls due first applies the tests of the step check: a finite rate, a
positive density and the floors on the timestep. A state that fails is not
regridded: the step check names the failure and the rollback restores a
savepoint of the layout the solver still has. The check then falls due again. A
rejection by the `validity_interval` sweep after a regrid still raises without a
rollback. The box and tiled regrids below move the refined level of a two-level
hierarchy; a deeper tiled hierarchy regrids level by level
([Regridding several levels](#regridding-several-levels)).

**The box regrid** (`tile = 0`) rebuilds the level's one patch over the
bounding box of the tagged set when that box moved. The new patch and
`LevelTransfer` are built from the schemes retained on the `RegridSpec`,
the new state is initialized by interpolation of the parent, and surviving
fine data is copied across the region overlap on the coincident lattice,
one node off both patches' boundary planes (the old plane was imposed data;
the new one is re-imposed by the next shell fill). The surviving state is
gathered replicated over the old region on every rank while the old
decomposition is live (`_gather_tile`), because the new region differs in
offset as well as in rank set and the overlap window is shifted
(`_carry_over!`). When no cell tags, or the box did not move, the current
region is kept: a feature fading below threshold leaves refinement where it
last was instead of collapsing it.

**The tiled regrid** is a set difference over the lattice (`_tag_tiles`,
one flag per lattice cell reduced over the communicator, then
`_regrid_tiles!`): a cell is wanted when any buffered node at the tag level
meets it, and an existing cell also when a held node meets it or its tile
is younger than the lifetime;
a wanted tile that exists keeps its region, and when its owner range
survives too it keeps its arrays and its state, taking only a new id,
faces and transfer; a newly wanted tile is built and initialized by
interpolation of the parent; an unwanted one is dropped, its last
restriction already on the parent. Between distinct lattice cells no
carry-over arises: they overlap in a shared plane at most, and that plane
takes the neighbor's values at the first averaging after the regrid, a
one-node perturbation of interpolation order. A tiled level may hold no
tiles: a check at which no cell reaches the hold level drops every tile past
its lifetime, and the level stays in `solver.levels` with no transfers, an
absent `LevelComm` on every rank and a zero covered mask, so the solver type
and the state survive the change. The subcycled driver takes a child
with no tiles as no child, so the root step is the unrefined one, and the
next tag places the first tiles as fresh ones (`_place_tiles` with no
survivor). The AMR frontend starts a tiled, regridded run this way when its
initial state tags nothing. The box has no empty form and keeps its region
when nothing tags. A surviving tile whose owner
range moved is rebuilt on its new owners and takes its evolved interior back
by point-to-point migration
([Ownership and load balance](#ownership-and-load-balance)).

The moving-region gates are Sod and Shu–Osher against uniform-fine
references: the composite is an order of magnitude or more closer to the
fine answer than the uniform-coarse run, at a fraction of the fine run's
step count, and the tiled regrid reproduces the Sod gate
([measurements](appendix/amr.md#amr)).

### Regridding several levels

`max_levels` fixes the depth of a tiled, regridded hierarchy, the root
included; the constructor builds every level, those `refine` does not give
with no tiles, so the solver type and the level vector never change
(`_regrid_hierarchy!`, `src/amr/regrid_swap.jl`). Each check first restricts the whole
hierarchy, finest first, which is the last restriction of every tile about
to leave, taken while every old communicator is live. The levels are then
regridded top-down: level ℓ is tagged on level ℓ − 1 after that level has
taken its new tiles, by the same criteria swept over each held tile with its
ghost layers read rather than clamped (the imposed shell at a parent-fed
face, the neighbor's nodes at a shared one; a face on the domain boundary
clamps as the root's edge does), on the lattice of level ℓ − 1's
global node space. The level-1 rules of the tiled regrid apply, and a cell
is also wanted only if its buffered extent lies in level ℓ − 1's own nodes
by the nesting margin; a cell that does not is left out, not clipped. A
level that may have children buffers its tags by a wider count of its
parent's nodes, which lets a child tagged at the same place nest:

```
tag buffer of a level with children    max(b, ⌈(b + tile + margin + 1)/3⌉ + 1) parent nodes
```

A level whose parent was rebuilt is
rebuilt with it (`_swap_level!`): its transfers, patch indices and subset
follow the parent's tiles, and a kept tile keeps its arrays and state.

The flagged cells of every rank gather on rank 0, which decides the level
and broadcasts the wanted set, the owner ranges and the creation record.
Rank 0 belongs to every level that holds a tile, since the subsets are
prefixes of the rank list, while a rank outside a level's parent holds none
of its layout; the broadcast keeps every split and free collective and
every rank's tag history equal. A survivor whose owner range leaves its
parent's shrunken subset moves, as does one the partition by volume moves:
its state migrates block to block over the run's communicator, which every
rank enters because its old owners may lie outside the parent's new subset.
Rebalancing is refused with more than one regridded level, and the device
backend is refused too, since the tile sweep and the carry run on the host.
A restart rebuilds each level from the record the same way
(`_restore_levels!`), on the writing rank count with the stored ownership.

The gate is a shock driven through a contact into heavy gas in one
dimension, with three levels built from the initial state's tags. The
finest level holds the leading shock at every sampled time, and the
composite is an order of magnitude closer than the root alone to a uniform
run at the finest spacing ([measurements](appendix/amr.md#amr)).
Decomposed runs on two, four and eight ranks reproduce the serial tile sets
and density to round-off, and a checkpoint taken with the second level
present continues bit for bit.

### Diagnostics on the composite grid

Every reduction that reports a physical quantity over a refined run must
exclude the coarse nodes a child level covers, and exclude them exactly
once; a double-counted covered node is the single most likely source of a
silently wrong number in a multi-level run. The data model is a per-patch
mask, `Patch.covered`: one host byte per node of the padded extent, each
bit an orthant of the node's quadrature cell that a child tile covers. With
s_d the orthant's sign along dimension d, the bit is

```
(s1 > 0) + 2(s2 > 0) + 4(s3 > 0)
```

With node-centered quadrature a tile spanning parent nodes lo .. hi covers
the + side of a node for lo ≤ g ≤ hi − 1 and the − side for lo + 1 ≤ g ≤ hi,
so a node on a child's face keeps half its cell, an edge node three
quarters, a corner seven eighths, and a node shared by two abutting tiles
is covered by both halves; a union of lattice tiles is the union of their
bits, which is why the mask is per orthant and not a per-dimension factor.
`_fill_covered!` writes it at setup and at every regrid from the child
regions, which every rank of the parent's level holds (`Level.transfers`),
so it follows the tiles a rank holds and is readable on the parent's ranks
alone, where the covered nodes lie; it is rank-local and runs no
collective.

The diagnostics route through it in their `Vector` forms, one full padded
array (or one state) per held patch aligned with `solver.patches`:
`volume_integral`, `domain_volume`, `volume_average`, `plane_profile`,
`species_pdf`, `mix_width`, `molecular_mixing`, `tke_profile`,
`turbulent_kinetic_energy` and `dissipation_rate`. An integral takes the
conserved quadrature of the coupling (whole cells at a parent's face nodes,
the child's nodes from the third in, and Ω beside each junction); the PDF
weights a coarse node by the fraction of its cell no child covers
(`uncovered_fraction`); a plane average uses the in-plane fraction
(`uncovered_plane_fraction`, the orthant pairs across the profile
direction), samples the root's stations only, and takes each finer patch's
coincident planes with that patch's own transverse cell measure, a plane
two abutting tiles share counting half from each; there the fine patch's
boundary planes take half weights, so the two sides of a coarse-fine face sum
to one, the rule the same-level interface plane follows. Every composite form accumulates the rank's patches and reduces
once over the root communicator, so a rank holding no piece of a refined
level enters the reduction with its root block and returns the same
number. The single-array forms are the one-patch quadrature as it always
was and apply no mask.

The composite quadrature is exact for a linear field on a wall-bounded
box that a level does not reach, which pins it to round-off on one refined
patch, a cubic nest of three tiles per edge and a three-level nest, where
the same sums without the masks carry the covered volume twice (serial and
MPI suites). A level on a wall leaves the two walls' half cells at different
spacings, an error of f'(H² − h²)/8. On a refined Taylor–Green the
masked composite energy history tracks the single-level history to the fine
sampling's own quadrature difference, where the unmasked sum sits nearly two
orders above it ([measurements](appendix/amr.md#amr)); the same check
runs in `bench/tgv_energy.jl` with `refine=`. The mixing-layer cost case's
∫Y(1−Y)dV (`bench/archive/amr_cost.jl`) is this quadrature.

### Startup and rollback traps

Subcycling widens `compute_dt`'s one-step lag to three fine substeps on one
rate measurement, so a discontinuity inside the refined region at t = 0
needs cfl ≤ 0.2 or `StepControl(retries)`. Depth widens the number of fine
substeps one root rate measurement covers, so a startup or regrid transient
at three or more levels is an unguarded case; the three-level Sod gate runs
at cfl 0.4 without a per-substep rate check, so it is not yet a compounding
ceiling. A non-finite trajectory leaves NaN in the low-storage `du`
accumulator, which a state restore does not touch (0.0·NaN = NaN, so
`RKA[1] = 0` cannot forget it), so every rollback clears it, whatever the
failure was reported as. The artificial coefficient arrays, which
`max_rate` reads before the retry's first RHS, are banked with the
savepoint and restored beside the state, since a finite failure can leave
them large enough to size the retry's first step at zero.

### Cost structure

**The cost case** (`bench/archive/amr_cost.jl`) is a heavy-gas blob mixing case
with a subcycled, regridding region covering a sixth of the volume,
compared against a uniform run on the root grid and a uniform run at the
level's spacing:

```
ranks          np = 8
root grid      48³
references     uniform 48³ and 142³
end time       t = 1
```

On
∫Y(1−Y)dV the composite lands several times closer to the fine answer than
the coarse run, at a third to a half of the fine wall and a quarter of its
memory, under the δ⁴ρ tag and under the sensor tag alone
([measurements](appendix/amr.md#amr)). Pointwise in-region error is
the wrong metric: coarse and composite sit at the same maximum against fine
there, the sub-cell displacement of a near-discontinuous interface.

**Per-tile costs.** Plan construction costs about a tenth of a second per
tile, which argues for tile edges of 12 or more in 3-D. The other setup
cost is compilation, which is why every tile of a level carries one `Patch`
type: the boundary-condition tuple is a type parameter, the right-hand side
and the stage drivers compile once per distinct patch type (native code,
not inference, and several times more expensive on the device backend than
on the CPU), and a 3-D nest with corners has up to 64 face patterns. Every
refined face therefore carries `InterfaceBC`, a parent-fed face with
neighbor 0 (`CoarseFineBC()` constructs that), and `solver.patches` is a
typed `Vector{Patch}` rather than a splat, whose `promote_typeof`
specialization cost seconds per distinct patch count. The shared RHS
scratch cuts the patch set's footprint by a factor near two on the annular
case, about half of each tile's arrays being shared, and leaves the warm
per-step wall inside the run-to-run spread; `bench/archive/amr_tiles.jl` times
steps after a warm-up and is the instrument. Under MPI each tile is
decomposed over its own rank range, so a tile pays its owners' collective
latency per imposition, and on a many-tile run that is one rank; the box and
restriction exchanges that feed it are point to point, one message per
pair of ranks exchanging data.

**Workstation pathology.** Any two-dimensional case at np = 8 on the
workstation runs an
order of magnitude slower per step than at np = 4, one patch or four tiles
alike: a machine pathology of the kind `CLUSTER.md` records for hybrid
cores, not a tile cost, and the reason the MPI suite's tiled check is
bounded to ten steps.

## Ownership and load balance

Every rank holding every level does not survive a shell of a few hundred
tiles or a small hot spot on many ranks (constraint 2 via `_amr_dims`), so
each level is owned by a rank subset and each tile by a range within it.

### Subsets, ranges and groups

A level is owned by a rank subset of its parent's, a contiguous prefix of
the parent level's communicator, so that the subsets nest and a rank
outside level ℓ is outside every level below it (`_level_ranks` sizes the
subset, `split_level_comm` and `free_level_comm!` create and release its
communicator; a level that fits every rank holds its parent's communicator
and no split exists). Within the subset each tile is owned by a contiguous
rank range, and the subset's size is the union of the ranges
(`_tile_owners`):

- On a tiled level each tile is held whole by one rank. With at least as
  many ranks as tiles the k-th tile along the curve takes rank k − 1 and
  the ranks past the last tile hold nothing on the level; with more tiles
  than ranks the curve is cut into `np` runs of about equal weight, by the
  position of each tile's weight midpoint. A tile split over several ranks
  pays a reduced-system `Allgather` in every line solve along a split
  dimension and an `Allgatherv` per shell fill, and the rmicost 3-D amr2
  profile, four 37-node tiles over eight ranks, spent about half of every
  phase in MPI, the right-hand side included.
- The one patch of a box level (`tile = 0`) takes as many ranks as it
  admits under the 9-point scheme minimum (`_rank_counts`, `_level_ranks`).
  A box is one compact feature that a regrid moves as a whole, so chopping
  it would add closure faces and break the one-patch layout `refined_region`
  and the box regrid's carry rest on, for a split that a box of root-like
  size amortizes as the root does.

The ranges are laid along a Morton curve over the tile offsets
(`_sfc_order`), so a contiguous run of ranks holds a compact set of tiles and
most same-level exchange stays local; the tiles keep their raster order for
their ids, records and transfers. The weight at setup is the fine volume
alone; a rebalance replaces it with measured cost (below).

A rank belongs to one group, the ranks sharing its range, and holds exactly
the tiles of that group (`TileGroup`, one communicator per group split off
the level's by `split_tile_comm`, and none when every tile spans the whole
level, which is every one-tile level and every serial run).
`Solver.patches` is the root followed by the rank's tiles of each level;
`Level.tiles` records which tile each entry is, and a `LevelTransfer`
carries the rank's local index of its fine patch and of each parent patch
under its box, zero where the rank holds no piece. The alternative
considered was placeholder `Patch` entries on non-owning ranks, keeping the
vector globally complete at the price of a guard at every driver, every
interface record and every transfer table, and of a `Patch` with no
communicator to decompose over; the local-index tables make the
placeholders unnecessary, and the same-level slab layout has always had a
rank-dependent patch vector.

### Collective scoping

Each collective is scoped to the rank set that owns the data it moves:

| collective | communicator | ranks entering |
|---|---|---|
| line solves and halo exchange | the tile's `Decomp` | the tile's owners |
| `_impose_shell!` ring Allgatherv | the tile's `Decomp` | the tile's owners |
| `_sync_level_records!`, `_seed_planes!` | the level's own, point-to-point | the level's owners |
| `_exchange_boxes!` (the shells, `save_level_boxes!`, a fresh tile's fill) | the parent level's own, point-to-point | the parent's owners, posting only their own pieces |
| `_exchange_restriction!` | the parent level's own, point-to-point | the parent's owners, posting only their own pieces |
| `build_level_coupling`'s two block-table Allgathervs, at a level build | the parent level's own | the parent's owners |
| `_tag_tiles`, the box regrid's carry-over | the root communicator | every rank |
| `_rebalance_due!` busy-time Allgather | the root communicator | every rank, when `rebalance > 0` |
| `_migrate_tile!` (point-to-point, no collective) | the root communicator | the moved tile's old and new owners |
| `_carry_tiles!` at a change of lattice (point-to-point, no collective) | the root communicator | the owners of each overlapping old and new tile |
| `max_rate`, `positivity_floors`, `WhenState` | the root communicator | every rank |
| the composite diagnostics (the `Vector` forms of `volume_integral` and the rest) | the root communicator | every rank, its own patches accumulated first |

The first two rows follow from the construction rather than from a separate
scoping decision. The records are built on the level's communicator, over a
block table each rank fills with the tiles it holds, and a record's partner
is a rank number in it; the exchanges themselves are `Isend`/`Irecv`, so a
rank holding one tile or none enters them with whatever records it has. The
cross-level exchanges run on the parent level's communicator, whose rank
numbers the block tables use: a child's owner need not hold the parent tiles
under its box, and the covered nodes of the restriction lie on parent ranks
outside the child's subset. Every owner of the parent enters them, and each
posts the messages of its own pieces, one per peer; a rank with none posts
nothing. The message lists follow from the two Allgathered tables, which
every rank of the parent holds whole, so a sender and its receiver always
agree. The rank set of every collective follows from the level index and
the tile geometry alone, never from rank-local data, so no participation
decision can turn into a deadlock.

The rate reduction stays one `Allreduce` over the whole run at the step
boundary rather than one per level plus a combine: a rank reduces the maximum
over the patches it holds, and the maximum is exact and order-independent, so
the per-level and per-rank groupings give the same number. `dt`, `t`, `step`
and every trigger therefore agree on ranks that hold no part of a level, and
the retry decision, which reads only the reduced rate and density, remains
global.

`_advance_level!` is entered by exactly the ranks owning the level it
advances. Its stages, shell impositions and halo exchanges run on the tile
communicators, one tile after another in level order, and no group waits on
another; its records, and its children's box and restriction exchanges, run
on the level's communicator. The recursion into a child is guarded on child
ownership, and the substep count is fixed, so the rank sets do not diverge.

### Stored ownership

`Level.owners` is the authority across regrids. At a regrid a surviving
tile keeps its range, and a fresh tile is placed by the rule above
restricted to the ranks the survivors leave free (`_place_tiles`): the free
ranks are dealt to the fresh tiles as if contiguous, a range that would
straddle a gap between them is cut at the gap so that every group stays a
contiguous rank range, and when the fresh tiles outnumber the free ranks
each joins the group, or takes the free rank, left with the least fine
volume per rank, largest tile first and the nearest on the curve among
equals, among the groups whose rank count admits the tile (a tile clipped
at the margin admits fewer), the level being partitioned afresh when none
does (`_join_groups!`). The level's rank count is
one past the highest rank in use, so a departure can leave a rank inside
the level holding no tile; such a rank enters the level's point-to-point
records with none of its own and the cross-level exchanges with no piece to
post. A recomputed partition at every
regrid would move a survivor whenever a tile entered ahead of it on the
curve; stored ownership moves state only when the partition has drifted.

A regridded level with fewer tiles than its parent has ranks leaves ranks
idle, and a finer lattice spreads it wider at the price of more tile faces
(each interface dimension adds a ghost-flux pass over the tile), more
exchange messages and more tiles to rebuild at every check. The regrid
therefore tiles each level on the lattice of a chain (`_edge_chain`: the
configured edges first, then each lattice halving the largest edge that
stays at least `MIN_TILE_EDGE` = 4 parent nodes and keeps the domain faces
the configured lattice reaches) with the shortest step a cost model
predicts (`_choose_lattice`, `LatticeCosts`). A tile of V fine nodes with
interface ends along g dimensions costs s(aV + bVg + k) per root step at s
steps per root step, each message of the level's exchanges (an off-rank
shared face, or a tile's coupling with its parent) m s, and each tile of
the busiest rank c per regrid check, since the ranks rebuild their own
tiles at once (`_most_held`); a level's price is that of its most loaded
rank under the
placement the regrid would make (`_knapsack_owners`). The levels below are
priced with it on the ranks the lattice gives the level, which spans one
rank per tile and confines its children to those ranks (`_level_rank_count`).
On the three-dimensional amr3 case the configured first-level lattice holds
4 tiles and would leave the second level, nine tenths of the work, on half
of the 8 ranks. The root and the levels
above enter as laid out, so a level taking a small share of the step never
gains enough to change. A level changes lattice only for a step
`PLACEMENT_GAIN` times shorter, its own rebuild of every tile amortized over
`LATTICE_HORIZON` checks, and under measured coefficients only once the
model has preferred the same lattice at `LATTICE_PERSIST` consecutive checks
(`_persistent_lattice!`): on the eight-rank blobs of `bench/amrwin.jl` the
predicted gain sat within a few percent of the threshold, and identical
processes took different lattices. The coefficients are measured on the
run itself: per-tile timers around the tile phases (`_charge_tile!`, the
ghost-flux solves apart), timers on the level exchange windows
(`_charge_exchange!`) and the wall of each check, gathered on rank 0 at the
check, folded into exponentially weighted sums (`LATTICE_MEMORY`), fitted
(`_nonnegative_fit`; the per-tile constant only where tile volumes spread)
and broadcast, so every rank takes the same lattice
(`_harvest_lattice_costs!`). Julia's compile-time counter, on while the
model measures, keeps compilation out of the fit: a rank that compiled in
an interval (the first steps, a tile of a new face combination, the first
change of lattice) gives no observation for it, and a check's wall is taken
less its compilation; compilation landing in the steady steps had made the
rebuild cost and the per-tile constant jump and the lattice flip. Until a
measured interval exists the configured lattice holds. A device level cannot read a tile's
time without synchronizing per tile, so it prices lattices by the fine
nodes of the most loaded rank (`DEVICE_LATTICE_COSTS`), and
`FIXED_LATTICE_COSTS` fixes the coefficients for a reproducible layout, as
the MPI suite does. Every lattice is tagged in one sweep and one reduction.
A change of lattice replaces every tile: the new
tiles are filled from the parent, then take the old tiles' solution at
every node an old tile held as its own, its parent-fed planes excluded, one
point-to-point message per overlapping pair of whole tiles
(`_carry_tiles!`); a re-chopped tile inherits the latest creation check of
the old tiles it overlaps. `RegridSpec.edges` holds each level's lattice and
the checkpoint carries it. On one rank the chain is the configured lattice
alone, so a serial run never subdivides, and `subdivide_lattice = false`
turns the subdivision off, which is how the MPI suite compares a decomposed
run with the serial one.

After placement the level's most loaded rank is compared with a fresh
partition by fine volume (`_balanced_owners`): whole tiles by largest-first
assignment with swaps when the tiles outnumber the ranks
(`_knapsack_owners`), rank ranges by `_tile_owners` otherwise. The fresh
partition is adopted when it lowers the peak by more than `PLACEMENT_GAIN`
(1.1, WarpX's threshold for the same decision). Comparing with the
achievable peak rather than the mean keeps a level of a few tiles per rank
from repartitioning at every regrid for an imbalance no partition removes.
The decision reads only the reduced tile set and the stored owners, so it
needs no measurement and applies to every regridded level, each on its own,
since under subcycling the levels advance in turn. A moved survivor carries
its whole tile, shared and imposed planes included (`_EVERY_FACE`), and
seeds its shared planes as a survivor, so it continues bit for bit; the
conservative coupling continues at round-off, its junction registers summed
by an `Allreduce` whose order follows the ranks contributing.

The decision is sized for runs of 112 ranks per node on up to 100 nodes,
where a level holds tens of thousands of tiles and every rank decides at
every check. The tests of a lattice's cells against the old tiles, the
inherited creation checks and the nesting test of a deeper level go through
an index of the regions binned by node (`_RegionIndex`), the face table
through a lookup (`_tile_faces`), the knapsack scans only the least loaded
ranks, and the chain stops at `_lattice_budget` cells, which bounds the
flag reduction and the pricing; the timings gather by `Gatherv` rather than
object serialization.

```
_lattice_budget    max(2^20, 256 per rank) cells
```

Over several nodes a
level of more tiles than ranks is placed by node first: the space-filling
curve is cut into one run per node, of weight in proportion to its ranks,
and the knapsack places each run on its own node's ranks
(`_knapsack_owners`, with `_keep_survivors` renumbering within a node), and
the model prices a message leaving the node at `m_x`, fitted apart from `m`
where the busiest ranks' message mixes vary apart (`_message_fit`), one
coefficient for both otherwise. The nodes come from
`MPI.COMM_TYPE_SHARED` (`_node_map`), or from `NODE_SIZE`, the toggle the
MPI suite's "lattice over nodes" phase uses to group a workstation's ranks.
A level of fewer tiles than ranks takes a prefix of the ranks, which under
block rank numbering lies on the fewest nodes. `bench/archive/latticescale.jl` times
the decision and prices the rules from one node to 100 nodes of 112 ranks
(`reference/CALIBRATION_APPENDIX.md`), and
`bench/archive/slurm/rmicost_lattice.sbatch` is the A/B on rzhound.

Each regrid frees the tile groups and splits them afresh; a surviving
tile's Cartesian communicator is independent of the group it was split from
and of the level communicator a resize replaces, so it survives both. The
communicators a regrid discards are freed at the regrid, for the reason
`free_communicators!` records (left to garbage collection they exhaust
MPI's context-id budget at the regrid cadence). A transfer's refinement
chains, up to eight decompositions per tile held on the tile's own ranks,
are built on `COMM_SELF` and own no communicators, so the budget is spent
on the tiles' own decompositions alone.

### Rebalancing on measured load

With rebalancing on, the partition by volume is not applied, since it
would undo the measured weights. Every rank measures its own
busy time per step, the step wall less the time it spent inside the
collectives every rank enters (the rate and floor reductions, the level box
and restriction exchanges) and in the refined level's record exchange
(`Solver.wall_wait`); the step wall alone is nearly uniform under any load,
since a lightly loaded rank simply waits longer at the same reductions. At
each regrid check the busy time over the interval, the check's own regrid
work excluded, is Allgathered over the root communicator, and the level is
repartitioned when the ratio of the largest to the mean exceeds
`RegridSpec.rebalance` at `RegridSpec.persist` consecutive checks
(`_rebalance_due!`); the streak resets at a balanced check, so tile flicker
at the tag boundary does not move state every interval. The weights are
then measured rather than assumed (`_measured_weights`): a tile costs the
busy time of its owner ranks, a group's shared among its tiles by fine
volume, and a fresh tile takes its volume at the mean measured cost per
node. The interface factor, which the per-apply reduced-solve fence makes
larger for small tiles than their volume, is therefore taken by the run
that it balances, which is the only place it can be taken: per-rank costs
on the clusters differ from the workstation's by more than an order of
magnitude and move with rank placement (`CLUSTER.md`).
The default is off (`rebalance = 0`),
and a threshold of one repartitions whenever the streak reaches `persist`,
since any measured spread exceeds it. `bench/archive/amr_balance.jl` prints the
per-check max/mean, the owner ranges, and the transient memory of each
moved tile of a tiled Sod run with rebalancing off and on, as a check of
the mechanics only; on that case the stored groups drift apart in tile
count with rebalancing off, and with it on at threshold one every check
repartitions and the partition then follows the timing noise from check to
check, which is what the threshold and `persist` exist to damp.

### Migration of a moved tile

A surviving tile whose range a rebalance moved is rebuilt on its new owners
and takes its solution from its old owners' blocks directly
(`_migrate_tile!`). Both block tables are already held by every rank, the
old one on the old level's `LevelCoupling` and the new one on the new
level's, naming ranks of the root communicator, so every rank derives the
identical message list, one message per rank pair whose old and new blocks
meet inside the tile's interior, and posts `Isend`/`Irecv` on the root
communicator for its own entries only; a rank with nothing to send or
receive posts nothing, no collective runs, and a rank keeping a node
between its own two blocks copies it locally. The interior is one node off
both boundary planes along every active dimension, the same rule as the box
regrid's carry-over, since the old planes were imposed data and the new
ones are re-imposed at the next shell fill. The tiles migrate one at a
time, after the one exchange that initializes every fresh tile by
interpolation, so one tag suffices and the `Waitall` of each precedes the
next tile's posts; the old decompositions are freed after the last, in the
same order on every rank. Transient memory per rank is the rank's received blocks
rather than a replica of the tile's whole state per moved tile. In a deeper
regridded hierarchy the moved tile also takes the ghost layers beyond its
faces, which the next level's tag sweep reads before any exchange, as a tile
left in place holds them; the tags then do not depend on the ranks holding
the tile.

The replicated gather of the box regrid doubles as the migration's
reference: under the `MIGRATION_AUDIT` test hook a tiled regrid gathers
each moved tile as well, applies the carry-over to a copy of the rebuilt
state, and counts the slots at which the migrated state differs. The MPI
suite runs the rebalancing Sod track with the hook on and holds the count
at zero, so the two paths agree bitwise where both apply.

### Reproducibility tier

A box level's patch owned by a proper subset is a different decomposition
of it, so it reproduces the every-rank answer to round-off rather than
bitwise, the tier the MPI suite applies to decomposed patches; a whole tile
is the serial tile, and the tiled wave and Sod regrid cases hold the serial
answer on two, four and eight ranks with the subdivision off
([measurements](appendix/amr.md#amr)). With it on, the layout and
the solution to within the truncation error follow the rank count. A rank
outside a subset
follows the same step sequence and trigger firing as one inside it, which
the suite pins; the smallest such case refines a region of four coarse
nodes, which `_amr_dims` cannot split over two ranks and which runs with
the level owned by one.

## I/O and restart

A checkpoint of a refined run carries, beside the root's state, a record of
the hierarchy and every tile's state, and a restart rebuilds the level from
the record (`src/io/io_levels.jl`), from the shared HDF5 file on whatever rank
count it is given and from per-rank files on the one that wrote them.

### What the checkpoint carries

Per refined level, the tile layout as the regrid derives it, the tile
regions in the parent level's node space, and the stored owner ranges
(`Level.owners`, the authority across regrids); then the regrid state: the
step of the last check, the check count and the per-tile creation record
the lifetime and the hold band read, and the rebalance streak; then the part of
the coarse-fine corrections held back for a later step. The tag thresholds, the
buffer and the interval are constructor configuration, recorded for provenance
and not restored; the tile edge is recorded and checked, since a layout on one
lattice cannot be placed on another. Rank 0 assembles the record, the level
subsets being prefixes so that it holds
every level's layout, and broadcasts it.

Every patch's state is its interior block of Q and, when the artificial
properties are enabled, its μ*, β*, κ* and D* arrays. The coefficients are
state because `max_rate` sizes the next step from the ones the last
right-hand side left behind: a restart from Q alone measures its first rate
with zero coefficients and takes a first step the uninterrupted run would
not have, after which the nonlinear sensors amplify the difference. With
them a restart continues bit for bit, apart from the exceptions that
the `save_checkpoint` docstring lists. No tag criterion needs more: the sensor
criterion reads coefficients and primitives that each check computes from the
state (`_tag_coefficients!`), and every other criterion reads Q.

Both formats carry the same record. The shared HDF5 file
(`save_checkpoint_hdf5` on a refined solver) holds it as readable tables
(`hierarchy/level<ℓ>/regions`, `.../owners`, `hierarchy/regrid/...`,
`hierarchy/held/...`) and each tile's state as a dataset over the tile's node
space written in per-rank hyperslabs (`levels/<ℓ>/tiles/<t>/Q`, `.../art`); the
per-rank file (`save_checkpoint`) holds the record as a flat image and this
rank's blocks of the tiles it holds, and restores onto the rank count that
wrote it only.
The single-patch checkpoint carries the coefficient arrays and the level
count as well, so an unrefined restart continues bit for bit too. Every file
also carries a number drawn once per save, which the load compares across the
ranks: the files of two saves of the same step are otherwise alike in every field
a load can check.

### Restart on any rank count

`restore_hierarchy!` compares the recorded level-1 layout with the
solver's, which the constructor built from whatever `refine` region it was
given. When the regions differ, or the rank count is the writing one and
the ownership differs, `_replace_level!` rebuilds the level: the shape of
`_regrid_tiles!` without the tag decision, the carry and the migration,
every tile fresh (its state comes from the file afterwards), the level and
tile communicators split afresh, the covered mask and the geometry
following. On the writing rank count the stored ownership is restored, and
the same tiles on the same rank ranges are the same decompositions, so the
run continues bit for bit, later regrids included. The exception is a decomposed
run whose lattice decision or rebalancing reads measured wall-clock times, which
may choose another layout at a later check. On another rank count
`_tile_owners` partitions the level afresh, a different decomposition of
the same tiles, and the continuation agrees to round-off, the tier a
subset-owned tile already holds ([Reproducibility tier](#reproducibility-tier)).
In a static hierarchy a level below the first cannot be rebuilt, so its
layout must be the solver's own and the constructor's `refine` supplies it;
a regridded hierarchy of more than two levels rebuilds every level from the
record, top-down. Rebuilding needs a `RegridSpec`, where the schemes a fresh
tile is planned with live. Every decision derives from the record, identical on every rank,
so the communicator splits are reached together.

The tiled and box Sod regrid cases checkpointed mid-run and continued
through the regrids in between agree with the uninterrupted run at every
slot, tag history included, serially and on two, four and eight ranks; a
twelve-tile
wave written on half the ranks and restored on all of them, rebuilt from a
six-tile initial region, continues to the round-off tier
([measurements](appendix/amr.md#amr)).

### Phase change

`setup(solver, Q; bcs, sources, transport, numerics)` (`src/solver/phases.jl`)
continues a run under other conditions or numerics: it builds the next
phase's solver through `setup(problem, numerics)` from the `Problem` and
`Numerics` the first solver recorded, then writes this rank's per-rank
checkpoint image to memory and reads it back into the new solver, so the
hierarchy is rebuilt on its stored owners as the restart above rebuilds it,
and the continuation is the per-rank restart's, bit for bit. What the next phase
does not use it passes over, and a held-back correction without the conservative
coupling is counted as dropped. A face a phase
supplies is a plain condition the placement rules treat as any other. A
phase may switch the artificial properties on or off; switched on, the
coefficients are computed from the carried state before the next phase's
first step, as `run!` computes them at step 0.

### Field output

`save_vtk` on a refined solver writes one `.vtr` piece per patch per rank, in
the patch's own node space with physical coordinates, and rank 0 lists them
under a `.vtm` multiblock index, one block per level, from a gather of the
piece lists. A coarse node a child level covers entirely (`Patch.covered`
at every orthant bit) carries the `vtkGhostType` hidden-point flag, so the
composite renders the finest data at every point and the coarse-fine face,
whose coarse nodes are half covered, once. `stride` acts in each patch's
node space; `slice` names a root plane, mapped to each patch's coincident
node, and a patch the plane misses writes no piece. `FieldWriter` on a
refined solver numbers `.vtm` frames into its `.pvd`. Not covered: a
shared-file (`save_hdf5`) dump of a hierarchy, which needs an XDMF tree of
grids, and the checkpoint of a same-level slab layout.

## The device backend

Architecture: KernelAbstractions.jl, one codebase, CPU and GPU backends. KA
is the one hard dependency; device packages (AMDGPU.jl, CUDA.jl) arrive
through the user's environment. `DeviceBackend(ka)` selects device storage
through the same `field(backend, decomp)` / `allocate_state` interface
`CPUBackend` uses.

### Pointwise kernels

Every pointwise phase is one shared `@inline` per-point `_point!` body
launched through `pointwise!`: `Array` storage takes the `@threaded` loop,
any other storage a KernelAbstractions kernel. The CPU keeps `@threaded`
because KA-CPU is several times to tens of times slower on it, a per-launch
task-spawn cost with no work threshold
([measurements](appendix/amr.md#amr)).

Kernel-argument adaptation is the central design concern. A `Vector{A}` or
`Matrix{A}` kernel argument **hangs** in adaptation rather than erroring,
so field collections reach bodies as `FieldVector`/`FieldMatrix`: host
wrappers that adapt to isbits `NTuple` mirrors only at launch, holding the
tuple form on the host being measurably slower. The gas-model EOS objects
adapt to coefficient mirrors the same way, a `Nasa9Mixture` with its interval
table flattened into one tuple at the host table's padded width. Bodies take no `::Type` argument,
which costs an order of magnitude in silent per-point dispatch on both
paths, and a splatted kernel-argument tuple longer than 32 elements is an
`InvalidIRError` on device; `test/device_tests.jl` asserts the budget for
every body ([measurements](appendix/amr.md#amr)).

### Line solves

`device_plan` mirrors a host `DirPlan`/`BandPlan` onto a KA backend as a
`DevicePlan`: fill, elimination sweeps (one thread per line), spike
correction, and scatter as kernels in a (lines × n) layout for every
dimension. The reduced interface stage, a 2qP × 2qP system, stays
host-side. A pack kernel writes the 2q interface values per line, one
device-to-host copy
feeds the same `_reduced_solve!` the host layouts share, and one copy
returns the corrections, so collective ordering is identical to the host
path. The kernels carry a `colwise` switch because the two host layouts
disagree in the banded solve (the x sweep divides by the diagonal where the
transposed sweeps multiply by its inverse); mirroring each dimension's own
convention keeps the device output bitwise per dimension.

### Residency

`Solver(backend = DeviceBackend(ka))` builds a fully device-resident solver:
every plan converts through `backend_plan`, every field and state allocates
on the backend, and every phase between the step drivers and the arrays is
a launchable body, a `DevicePlan` solve, or an exact storage-level
reduction, on a single patch, a slab layout, a refined box or a tiled
level. Three operations are host-staged: geometry (setup-time upload),
`initialize!` and `DirichletBC` host closures (staging blocks), and a tag
sweep with a `tag_predicate` (a user closure over the patch, so the coarse
block downloads at the regrid cadence); without a predicate the criteria
evaluate on the device and only the tag bytes download.

A refined patch builds its shell on the device (`LevelScratch`, held on the
fine `Patch` and typed by its array type, so `LevelTransfer`, `Level` and
`Solver` keep their types; empty on the host backend). The received coarse
box uploads once per imposition, this rank's components of it under the
component-distributed chain; under subcycling the four Hermite boxes upload
once per parent step in `save_level_boxes!` and the blend runs as a kernel
per fine stage; each stage of the tensor-product Lagrange chain is one
kernel over the rank's components, the same arithmetic as the host chain
per fine node; and the shell ring packs on the device before its
Allgatherv, so a subcycled step's impositions cost no host arithmetic. A
fresh tile's whole-patch fill at a regrid runs the same chain in slices of
the scratch's component width. On a one-rank tile the packed ring stays on
the device and the shell writes from it directly. Under `interface_flux =
:ghost` with molecular transport the scratch also holds device plans on the
chain's fine box and the gradient ring, which the chain fills beside the
shell ring and the coarse-fine ghost fluxes read in place, on a tile whose
coarse-fine faces read it (the artificial properties off,
`_reads_gradient_ring` in `src/solver/rhs.jl`); only a decomposed tile's
Allgatherv stages the rings through the host.

### Communication

A distributed device patch stages every message through the backend: a pack
kernel, one contiguous device↔host copy per message, then the unchanged MPI
path over the host halo buffers; the fold-pair Sendrecv, the interface
records of a patch layout and of a tiled level (ghost strips and
shared-plane means, a local pairing being a broadcast between the two
patches' views), the level coupling's box and restriction pieces, and the
regrid gathers and migration stage the same way.
`device_mpi_direct(backend)` is
the hook for direct device-pointer MPI and defaults to host staging. Staging
buffers allocate per exchange through `similar` (device allocators pool); a
keyed cache was reverted after its `Any`-typed lookup put 33 dispatch sites
into `compute_rhs!`'s jetcheck report. `TRACK_DEVICE_TRANSFERS` tallies the
staged copies.

### Launch policy

Kernels queue on the backend's one in-order stream without a host
synchronize per launch. The only unconditional fence is the one the
algorithm requires, before the host reads the packed interface values of
the reduced solve, once per `apply_along!`. `DEVICE_SYNC[] = true` restores
synchronize-per-launch and is the correctness fallback. Removing the
per-launch synchronize took roughly a third off the device step
([measurements](appendix/amr.md#amr)). Per-patch streams
are not implemented: a rank's patches advance in sequence, and the
remaining gap to CPU is bound by the per-apply reduced-solve fence, which
a second stream cannot remove. A tiled level of small tiles instead
batches its launches across the tiles through stacked storage.

**Stacked storage.** On a device backend a tiled level's tiles of equal
padded extent share one allocation per field, the tiles' padded blocks
laid along the third array dimension at a fixed stride, the padded extent
of one tile (`StackedArray`, `src/core/pointwise.jl`; `TileStack` on the
`Level`, `src/amr/levels_coupling.jl`; the construction in `src/solver/construction.jl`). A spanning
`Patch` holds the stacked arrays, the first tile's decomposition and
communicator, a stacked `RHSWorkspace`, and batched device plans; each
tile's `Patch` holds plain views of the same arrays, workspace included,
and its own unbatched plans, so every per-tile path (the shell
impositions, the interface records, the box and restriction exchanges,
`max_rate`, the diagnostics) sees ordinary storage and is unchanged. The
step drivers evaluate the right-hand side, the stage update and the state
filter once per stack, on the spanning patch and the stacked state the
tiles' state views share (`_stack_state`; `allocate_state` and
`Workspace` hand out the views). A `pointwise!` launch routed on a stacked
array runs its per-tile box once per tile as one index space with a fourth
dimension over the tiles, handing the body `k + (t − 1)·stride`, so the
body's own padded arithmetic lands in tile `t`; the one body that reads
`k` as a coordinate rather than an offset, the δ⁴ sensor's edge clamp,
reduces it modulo the stride. Full-array launches iterate the tile's
padded extent (`padded_extent`), never `size` of the array. A batched
`DevicePlan` gives its fill and scatter kernels the same tile dimension,
its line buffer every tile's lines (`plan_direction(...; lines_factor)`),
and its reduced stage solves all of them behind one fence; the halo
exchange of a stacked array moves every tile's slabs in one message along
the two unstacked dimensions and runs per tile along the stacking one.
The per-point arithmetic and the per-line solve are the per-tile ones,
so a stacked level reproduces its tiles' separate evaluation bitwise, which
the serial and MPI suites pin against the CPU hierarchy in one, two and
three dimensions (`test/device_tests.jl`, twelve three-dimensional tiles
stacked along an active dimension included). A regrid rebuilds the stacks
with the tiles: a kept tile copies its state and persistent fields into its new slots, since the
new stack is a new allocation. Tiles clipped at the domain edge, whose
extent differs from the lattice cell's, form stacks of their own.

The measurements on the workstation GPU (`bench/device_solver.jl`, an
RX 6800 XT, an indicator of structure and not a target number) are in the
appendix ([measurements](appendix/amr.md#amr)).

### Precision

Uniform Float32 is a supported opt-in end to end, with literals typed
against the state's eltype and `positive_floor` replacing raw 1e-300
guards. `precision = Float32` on `Numerics` or `Solver` converts the EOS,
transport, artificial coefficients and schemes to it; without the keyword,
components of different types are rejected at setup. On the CPU it halves
the footprint at nearly the Float64 wall and
reproduces the dissipation history, but carries a mean-density drift orders
of magnitude above the Float64 one, which is why it is not the default. On
device Float32 runs only a little faster than Float64, because the step is
bounded
by launch submission and fences rather than arithmetic
([measurements](appendix/amr.md#amr)). A mixed-precision policy
waits for a memory-capacity-bound case on the target machine, where FP64
runs at full rate and the question is traffic, not FLOPs.

## Verification

The oracle hierarchy, strongest first:

1. **Bitwise equality against the CPU solver over full runs.** Every phase
   is per-point independent, a line sweep mirrored operation-for-operation,
   an element copy, or an exact max/min reduction, so the whole composition
   is bitwise. Every device stage was accepted on `max |device − cpu| = 0`
   over full runs: smooth periodic and closed cases, NSCBC, folds,
   freestream/GCL, a Sod run of 578 steps, refined static and regridding
   runs, 64³ TGV histories in both precisions, and distributed runs on two,
   four and eight ranks, in both launch-policy modes. `Nasa9Mixture` is the
   exception on hardware: the device's logarithm and integer powers are its own, so its runs agree
   with the CPU to round-off and are bitwise only on the KA CPU backend.
2. **Bitwise equality within a patch across configurations.** The
   single-patch and level paths are held bit-identical where the
   configuration admits it (`test/convergence.jl`, `test/level_tests.jl`),
   and the migration is held bitwise against the replicated carry it
   replaced; a restart on the writing rank count continues the run bitwise
   through its later regrids where no layout decision reads the wall clock.
   A decomposed patch reproduces the serial
   answer to round-off, which is the tier for anything a subset owns, a
   restart on another rank count included.
3. **CPU-side pins without a GPU.** `FORCE_KA`, `FORCE_DEVICE_EXCHANGE`, and
   `DEVICE_SYNC` route ordinary arrays through the device paths, held
   bitwise by the serial and MPI suites. They cannot catch what only actual
   device storage exercises (lesson 3), so the real-GPU bench battery is
   part of the gate for every change to the device path.
4. **Manufactured-solution orders and physical-metric gates** where
   interfaces make bit-exactness unavailable by construction: the
   two-conforming-patch and level-boundary orders, the moving-region Sod
   and Shu–Osher gates, the cost case's ∫Y(1−Y)dV.

Bench scripts: `bench/archive/amr_transfer.jl` (operator conditioning),
`bench/archive/amr_tiles.jl` (tiled cover and per-step wall), `bench/archive/amr_cost.jl`
(the cost case), `bench/archive/amr_balance.jl` (rebalance and migration
mechanics), `bench/archive/pointwise_ka.jl` (launcher acceptance),
`probes/device_bringup.jl` (kernel-level bring-up), `bench/device_solver.jl`
(whole-solver device battery), `bench/device_mpi.jl` (distributed device
runs with transfer accounting), `probes/device_floors.jl` (the cross-machine
instrument: launch floors, stall watch, line-solve matrix, TGV step table).
The device scripts need an environment carrying the device package; the
workstation keeps one at `~/.julia/dev/CompactLES_gpu_env`.

## Performance

The performance target is an LLNL rzadams / El Capitan-class machine
(MI300A APUs, GPU-aware Cray MPICH). Workstation numbers (RX 6800 XT,
AMDGPU.jl on Windows/HIP) are evidence that the structural pitfalls are
gone, never a performance claim about the target: RDNA2 runs vector FP64 at
1/16 the FP32 rate where MI300A runs it at full rate, the APU's unified
memory removes the staging economics every device↔host number is priced
in, and GPU-aware MPI flips `device_mpi_direct`. Run-to-run spread on the
workstation is 10–20%; read ratios, not third digits.

On the workstation a full 64³ TGV step runs at about the 8-thread CPU's
rate, the floor being launch submission plus one reduced-solve fence per
apply, while isolated kernels clear the CPU by an order of magnitude where
launches amortize. Staged halo and reduced-interface copies are a few
percent of the device wall. Before stacked storage a tiled level of small
tiles ran two orders slower than the CPU, a per-launch floor paid once per
tiny patch per phase; with the tiles stacked a three-dimensional level of
twelve tiles is the first tiled configuration on which the device leads.
The residual floor is the work that stays per tile: the shell impositions
(the box upload, the chain and the ring per tile), the interface records, and
`max_rate`'s two reductions per tile
([measurements](appendix/amr.md#amr)).

On rzadams the device floors, the line solves and the 64³ and 256³ TGV
rates are recorded with the same instrument. The open issue there is an
intermittent stall mode in which every device wait costs an integer number
of milliseconds for seconds at a time; it sits below the Julia layer and
inflates a whole run's average.
`reference/rocm_wait_stall_report.md` has the characterization. Until it is
resolved, run device-resident rzadams jobs at `-t 1` per rank, and treat
any wall number from a multithreaded process as untrustworthy without a
stall watch beside it.

## Lessons

Ordered roughly by how expensive they were to learn. Each is enforced or
guarded somewhere; none should be re-derived.

1. **The live inter-level coupling must match the data's provenance.**
   Deconvolution belongs only where the matching convolution has been
   applied; on live point samples the invertible pair is O(h²) where
   interpolation/injection reaches third order.
2. **Replicated coupling work scales as rank count × imposition count, and
   subcycling multiplies impositions.** Redistribute work, never re-derive
   values: distributing the chains by component recovered the cost
   advantage while keeping serial results bit-identical.
3. **KA-CPU equality cannot certify the device path.** Four defects passed
   every KA-CPU test and failed only on real device storage (an un-adapted
   kernel argument, the >32-element splat, host-typed placeholders in
   `_build_fine_patch`, and a parameter named `parent` shadowing
   `Base.parent` in the covered-region write, whose host branch never calls
   it). On the KA CPU backend device arrays *are* host arrays, and the last
   of those shows the branch need not be a kernel to be device-only.
4. **A `Vector` of arrays as a kernel argument hangs; adaptation is a
   design surface.** Every new collection that reaches a kernel needs its
   adapt story decided first.
5. **Specialization heuristics are part of the interface.** A `::Type`
   through the launcher cost an order of magnitude in silent per-point
   dispatch; an `Any`-typed cache lookup behind a runtime branch put dozens
   of dispatch sites into the RHS report without ever executing. Jetcheck
   deltas are the tripwire.
6. **Bitwise device equality is achievable and pays for itself as a test
   oracle.** A tolerance-based gate loose enough to pass accumulated
   round-off also passes a defect of that size; a last-bit difference
   localizes to one operation.
7. **The launch floor was host round trips, not kernels.** Deleting
   synchronization is the first tool against launch overhead; a fence the
   algorithm requires bounds what any stream topology can recover.
8. **Pointwise metrics misread interface-dominated fields.** Judge a cost
   case on the quantity the refinement exists to predict.
9. **Filtered restriction must stand off the imposed boundary**
   (`RESTRICT_MARGIN`); without the margin the `:filter` coupling amplifies
   from step to step, while injection does not.
10. **NaN survives a restore of the state alone.** The savepoint carries the
    artificial coefficient arrays, every rollback clears the low-storage
    accumulator, and the conservative coupling holds back no non-finite
    correction.
11. **A device package loaded inside `main` is a world-age trap.** Bench
    scripts load the backend at top level before `mpi_main`.
12. **`MPI.Dims_create` takes no account of scheme minima.** `_amr_dims`
    searches factorizations under the 9-point constraint and errors at
    setup or at the regrid that shrank the region.
13. **Every ownership decision derives from reduced data.** The rank set
    of a collective follows from the level index and the tile geometry, a
    rebalance from an Allgathered measurement, a migration from two
    Allgathered block tables; a rank-local decision at any of those points
    is a deadlock with no symptom but zero CPU on every rank.
14. **A partition recomputed at every regrid moves state that did not
    need to move.** Ownership is stored and moves only on a measured
    imbalance held over several checks; the workstation's timing noise
    alone repartitions a threshold-one run at every check.
15. **Batching across tiles is a storage layout, not a launch API.**
    Stacking equal tiles along one array dimension let every body, every
    plan kernel and the exchange run unchanged over the stack, with the
    tile index folded into the index space; the two things a body may not
    do are read `k` as a coordinate (one body did; it reduces modulo the
    stride) and size a launch from an array that may be a stack. The
    information a launch needs rides on the array (`StackedArray`), never
    on a global or a per-call argument, so a tile's view launches flat and
    the spanning patch's arrays launch batched with no site knowing which.
16. **Anything held or moved per tile on every rank grows with the tile
    count, and a weak-scaled run grows the tile count with the ranks.** A
    collective per tile over the parent's subset, a transfer's chain on
    every rank, a tag computed from the pair of patches and a scan from the
    rank count each passed every workstation test and would each have
    stopped a many-node run. A rank's coupling state and traffic must follow
    the tiles it holds; the MPI suite's partitioned-coupling phase pins the
    pieces, and `bench/archive/amr_scaling.jl` measures the growth. Both sides of a
    point-to-point exchange must drop the same empty pieces: a tile over more
    ranks than conserved components leaves some of them no share, and a
    receive posted for a message its sender skips waits forever.

## Scope boundaries today

Configurations rejected at setup, and the reason:

- **Patched runs** (same-level `patch_grid`) reject every fold, the paired
  ones under constraint 4 and the self-paired θ-collapsed axis and symmetry
  plane as unsupported (the setup error names `SlipWallBC` for a plane's
  face), and they reject the `:d8` detector on every sensor, stretching
  along the patched dimension, and an explicit `dims`. The layout tiles
  slabs along one dimension, so corner-coupled adjacency does not arise.
  Field output takes the multiblock form; a slab layout has no checkpoint.
- **Refined runs** require the Cartesian or the θ-collapsed cylindrical
  metric, no stretching, no fold on a refined level but a symmetry plane or
  the r-z axis, one region per level, and no same-level
  `patch_grid` alongside. `level_restriction = :filter` is serial-only.
  Each region must nest by `max(n_halo, LEVEL_BUFFER)` parent nodes inside
  the patches of the level above at every parent-fed face and span ≥ 4
  parent nodes per active dimension; it may reach a slip, no-slip or NSCBC
  face of the domain instead, or a symmetry plane or the r-z axis, and no
  other domain face, and it may cross a periodic
  seam, one box spanning at most the period less the margin at either end. A tiled
  level's tiles are clipped to the margin at the domain edge unless `refine`
  reaches that wall or `level_boundaries` places them there, and must still
  lie inside the parent tiles. Regridding more
  than one refined level requires tiles and the host backend and excludes
  rebalancing. Rebalancing requires a tiled, regridding level. Converging-shock
  problems on folded grids use a globally fine level 0 in r near the fold;
  on a Cartesian grid the question does not arise.
- **Device runs** reject a pointwise NSCBC inflow `target` (host closure),
  `StepControl.floor_ratio > 0` and `dt_report` (host sweeps), and `:filter`
  restriction; a `tag_predicate` downloads the coarse block at each check.
  The state validation is a host sweep that reports nothing on device
  storage, of which `run!` warns once, so a `Nasa9Mixture` run there does
  not surface its recovery and extrapolation flags, although the device
  mirror computes them.
- The artificial-property sensors are built per patch. The δ⁴ detector
  reads the exchanged or imposed ghost layers at an interface face for the
  fields recovered over the padded extent and clamps the strain and
  dilatation there; the `:d8` detector of the species fields reads four
  ghost layers through `_ring_interface_rows` at a same-level face as at a
  coarse-fine one. The smoother keeps closed-edge rows at every interface
  face, since its input has no ghosts. The measured cost of each, and of
  the filter's interface rows, is in the appendix
  ([interface sensors](appendix/amr.md#bencharchiveinterfacesensorjl-the-sensors-and-the-filter-at-an-interface)).

## Open work

The open items are in [ROADMAP.md](ROADMAP.md): A10 for a level reaching
every domain boundary, A13 for the remaining metrics and layouts, S15 for a
refined run across many nodes, S8 for the measured rebalance and the device
backend below level 1 and for multiblock geometry beyond the slab layout, and
S1–S4 for the target-machine device campaign, the compact-solve and transfer
scaling limits, the production tile and ownership cost studies and the
mixed-precision policy.

Additional open items and long-term targets are recorded here.

**The structural assumptions that remain.** A tiled level of small tiles is
launch-bound on a device unless its tiles stack. Depth widens the number of
fine substeps one root rate measurement covers; the refreshed-rate guard is
opt-in because its absolute ceiling requires case-specific qualification.
The measured rebalance weights include each rank's root-level work,
which overstates the cost of a tile on a rank holding few. A deeper
regridded hierarchy migrates a moved survivor point to point, as the first
refined level does, but it cannot rebalance on measured load and its regrid
is refused on the device backend. The box regrid's replicated carry
(`tile = 0`) is not on that list: the tiled level is the production path,
and the box path serves the one-patch configurations that need no
rank-partitioned carry. A tile's chain runs over its whole buffered box on
each of up to `n_cons` of its ranks, and its shell ring is replicated over
all of them, so one tile's coupling does not divide beyond `n_cons` ranks: a
large one-box level (`tile = 0`) over many ranks carries a box-sized chain
per rank. A level that must spread over many nodes is tiled, at an edge that
leaves each tile on a few ranks.

**Dense output.** Retain cubic Hermite reconstruction: the measured parent
endpoint RHS share does not justify replacing it on the tested three- and
four-level nests ([substep study](appendix/amr.md#bencharchivesubstepratesjl-refreshed-refined-level-rates)).
The estimate excludes the box exchanges and does not qualify distributed or
device layouts, whose endpoint costs should be measured if they become
limiting.

### Long-term target: dendritic meshes

Deferred, with no immediate implementation commitment: static cylindrical
and spherical block layouts that coarsen angular resolution toward the axis,
origin, and poles while retaining radial resolution. The motivation is the
geometric timestep penalty in resolved-angle converging or swirling flows.
The physical spacings are `(Δr, rΔθ, Δz)` in cylindrical coordinates and
`(Δr, rΔθ, r sinθ Δφ)` in spherical coordinates. Choose angular counts to
keep those spacings comparable, subject to the compact schemes' minimum
extents. Cylindrical annuli could use azimuthal counts such as
`324 → 108 → 36 → 12` inward, transitioning as radius decreases by roughly
three. Spherical shells also need latitude-dependent azimuthal coarsening
to address the polar restriction. Fornax provides a finite-volume precedent
for the geometry, using ratio 2 rather than this code's ratio 3
([Skinner et al. 2019, §VII](https://arxiv.org/html/1806.07390v2#S7)).

The fine angular degrees of freedom must actually be absent from the inner
blocks; filtering a fully resolved grid after a step does not by itself
justify a larger explicit timestep. The target removes excess geometric
stiffness, not the physical timescales of compression, diffusion, or swirl.
Start with a common timestep: balanced physical spacing does not call for
the fixed 3:1 stepping ratio used by the current hierarchy's optional
subcycling.

**Reusable pieces and new structure.** `Patch`, per-block geometry and
operator plans, interface closures, and the directional 3:1 transfer plans
are building blocks. The delivered level driver instead refines every
active dimension and requires Cartesian geometry without folds. A dendritic
layout needs separate refinement ratios per direction and interfaces
between abutting blocks with different angular counts. The shared-plane
copy/average rules do not apply unchanged. Constraint 4 remains enforced
today; this target would require a designed extension preserving uniform
antipodal pairing within each folded block. Even azimuthal counts can
survive division by three, but half-offset polar sampling needs its own
coincident-node map. The axis/origin/pole folds remain necessary.

**Compatibility with compact derivatives.** Each rectangular block can
retain its compact line solves. Angular derivatives on a uniform annulus
are straightforward; radial lines branch at angular-coarsening interfaces.
The natural first approach is separate banded solves closed locally, with
restriction/interpolation supplying neighboring solution data. Coupling the
derivative unknowns across the interface is another possible design, but
generally introduces a coupled interface system beyond independent scalar
tridiagonal solves. Compact schemes with high-order interpolation on
nonmatching grids have precedent
([Sherer & Scott 2005](https://doi.org/10.1016/j.jcp.2005.04.017)); that is
evidence of compatibility, not validation of a dendritic discretization.

Preserving the interior order globally is a separate interface-numerics
target. Current one-sided divergence closures already limit cross-interface
convergence, including at C10. An `O(h^q)` ghost interpolation error can
enter a first derivative as `O(h^(q-1))` absent cancellation, so matching
advertised interpolation and derivative orders is insufficient. Modes above
the coarse angular Nyquist cannot pass unchanged: measure aliasing,
reflection, and dissipation as well as smooth-solution convergence. Retain
the lesson that deconvolution requires samples of the matching filtered
field; the pair's exact round trip does not make it the default transfer
for live point samples or prove evolution stability. Energy-compatible projections and
penalty coupling are a possible route if measurements justify redesigning
the operators ([Kozdon & Wilcox](https://arxiv.org/abs/1410.5746)).

Metric-weighted interface conservation, angular-momentum balance, and
momentum transfer between rotating coordinate bases need explicit design.
Constant preservation alone establishes neither global conservation nor
freestream preservation. Keep sufficient points for the existing closures
and folds instead of collapsing the innermost ring to evade those limits.

**Evaluation sequence when prioritized.** Begin with one static cylindrical
3:1 angular transition away from the axis. Measure a smooth wave crossing
it for convergence, reflected amplitude, long-time stability, conservation
drift, and timestep/cost gains. Then add the folded inner annulus and check
Cartesian freestream preservation, solid-body rotation, vortex transport,
and a converging shock. Extend to spherical origin and polar transitions
only after those gates establish the coupling. This separates the mesh's
CFL benefit from any claim of globally sixth- or eighth-order accuracy.
