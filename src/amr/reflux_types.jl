# The record a `Patch` holds of each coarse-fine junction it takes part in.
# It is defined ahead of patches.jl, whose `Patch` stores it; the coupling
# that fills and reads it is in reflux.jl. With it, what the coupling carries
# from step to step, which `Solver` holds and a `Savepoint` banks.

"""
    RefluxCapture

One side of a coarse-fine junction as one patch holds it: the parent's lines
through the face node beside a child tile, or the child's lines through its
first counted nodes (src/amr/reflux.jl). `nodes` are the padded indices along `d`
whose increments enter the junction's face flux, with the coefficients of the
derivative (`dcoef`) and of the filter (`fcoef`); `dr` and `fr` are the
padded index `j` of the anchor face `j + ½` whose explicit stencil this rank
evaluates, 0 where another rank holds it. Every per-line array is indexed by
the line's position in `lines`, the padded ranges of the two transverse
dimensions in ascending order. `stage` collects one right-hand side, `du` and
`reg` follow it through the low-storage recurrence, and `reg` takes each
filter pass directly; `om0` is scratch for the child's correction of the
quadrature. `window` lists the parent's padded indices along `d` of the
gate's nodes this rank holds, `wslots` their places among the junction's
`GATE_WIDTH`, and `rho0` the density there at the step's start.
"""
struct RefluxCapture{T,M<:AbstractMatrix{T},V<:AbstractVector{T}}
    level::Int                  # index in `solver.levels` of the parent level
    junction::Int               # the junction's index under that level
    child::Bool
    d::Int
    sgn::T
    nodes::NTuple{6,Int}
    dcoef::NTuple{6,T}
    dr::Int
    drs::NTuple{8,T}            # derivative face stencil, l = 1 - dM .. dM
    dM::Int
    drscale::T
    fcoef::NTuple{6,T}
    fr::Int
    frs::NTuple{8,T}            # filter face stencil, l = 1 - fM .. fM
    fM::Int
    frscale::T
    hd::T
    lines::NTuple{2,UnitRange{Int}}
    kap::V                      # per line: the measure of a derivative's flux
    kapf::V                     # per line: that of a filter pass, 0 if not taken
    bnode::Int                  # parent: padded index of the correction's node, or 0
    wb::V                       # parent: that node's composite weight
    band::NTuple{6,Int}         # child: the quadrature correction's nodes
    omega::NTuple{6,T}
    entry::Vector{Int}          # per line, its line of the junction
    window::Vector{Int}         # parent: the gate's nodes along d held here
    wslots::Vector{Int}         # parent: their places among the gate's slots
    rho0::Matrix{Float64}       # parent: the density there at the step's start
    snap::M
    stage::M
    du::M
    reg::M
    om0::M
end

"""
The identity of a junction line: the dimension `d` normal to the face, the
side of the child it is on (1 low, 2 high), the three indices of its
correction node in the parent level's node space, brought into the first
period of a periodic dimension, and its place among the lines of the level
with the same five numbers, in junction order. Two tiles that share a plane
each hold half of the line in it, hence the last.
"""
const HeldLine = NTuple{6,Int}

"""
    HeldCorrections(n_cons)

What the positivity guard has held back of the corrections at the faces under
one parent level: per line its identity (`HeldLine`) and, in `values`, the
`n_cons` conserved components of the part still to be added at the line's
correction node, volume times density as the budget counts them. Only a line that
holds something is listed. The identity names nodes of the grid and not places
in the layout, so a record outlives a regrid, a rollback and the rebuilding of
the captures.
"""
struct HeldCorrections
    n_cons::Int
    lines::Vector{HeldLine}
    values::Vector{Float64}
end
HeldCorrections(n_cons::Int) = HeldCorrections(n_cons, HeldLine[], Float64[])

Base.isempty(h::HeldCorrections) = isempty(h.lines)
Base.empty!(h::HeldCorrections) = (empty!(h.lines); empty!(h.values); h)
Base.copy(h::HeldCorrections) = HeldCorrections(h.n_cons, copy(h.lines), copy(h.values))

"""
    RefluxState(n_parents, n_cons)

The state of the coarse-fine coupling a `Solver` carries between steps
(src/amr/reflux.jl), for `n_parents` parent levels. `held` is the part of the
corrections still to be applied, one record per parent level. It belongs to
the conserved state: the run's savepoint banks a copy, a rollback restores it, and
a regrid keeps the lines whose correction node is still one. The ranks of a
parent level hold its record alike; a rank outside the level may hold an older
one, and rank 0, which every level with tiles has, holds each of them.

The rest is bookkeeping. `key` is the layout the captures were built for and
`step` the root step in progress. `dropped` sums, per conserved component,
what was held on lines a change of layout removed, and `dropped_lines` counts
them. `deferred_steps` and `deferred_lines` count the steps in which the guard
held something back and the line corrections it did so for, `deferred_last`
is the step last counted, and `warned` says whether the current call of
`run!` has warned. The tallies accumulate over calls of `run!`, as
`FloorTally` does.
"""
mutable struct RefluxState
    key::UInt
    step::Int
    held::Vector{HeldCorrections}
    dropped::Vector{Float64}
    dropped_lines::Int
    deferred_last::Int
    deferred_steps::Int
    deferred_lines::Int
    warned::Bool
end
RefluxState(n_parents::Int, n_cons::Int) =
    RefluxState(UInt(0), 0, [HeldCorrections(n_cons) for _ in 1:n_parents],
                zeros(Float64, n_cons), 0, -1, 0, 0, false)
