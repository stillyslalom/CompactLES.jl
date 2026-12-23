# The Phase 1 shock-capturing cases, as plain functions with no measurements
# and no assertions.
#
# `test/validation.jl` includes this and adds the references and regression
# guards; `bench/artcal.jl` includes it and sweeps the artificial-property
# constants over the same configurations. Keeping the setups here means the
# calibration study and the validation battery cannot drift apart — a swept
# constant is measured against exactly the run the guard is set from.
#
# Every case is one-dimensional along dimension 1 with the transverse
# dimensions collapsed, so each costs N points rather than N³, and every one
# returns the same `(x, rho, u, p)` tuple.
#
# Include after CompactLES and Printf; `references.jl` supplies noh_exact.

@isdefined(build_solver) || include(joinpath(@__DIR__, "build_solver.jl"))
using CompactLES: padded_index, xcoord

const per3 = ntuple(_ -> (PeriodicBC(), PeriodicBC()), 3)

# Step ceiling. A healthy run of the largest case here takes a few thousand
# steps; a configuration that loses positivity does not diverge, it drives the
# diffusive rate in compute_dt up until dt collapses and then grinds forever.
# Every case therefore takes an nmax, and a sweep over configurations that are
# expected to include bad ones should pass a much lower one — otherwise a
# single stalled point costs more wall time than the whole sweep.
const NMAX = 2_000_000

# --- profile extraction -----------------------------------------------------

"""
    case_line_profile(solver, Q) -> (x, rho, u, p)

Interior (x, ρ, u, p) along dimension 1 at j = k = 1, gathered across the
dimension-1 sub-communicator so the cases read the same under `mpiexec`.

Named apart from the exported `line_profile`, which these files bring into
scope through `using CompactLES` and which returns one named field, not the four
the cases compare against.
"""
function case_line_profile(solver, Q)
    CL.exchange_state!(Q, solver.decomp)
    CL.primitives!(solver, Q)
    nx = solver.decomp.n_local[1]
    loc = (Float64[xcoord(solver, 1, i) for i in 1:nx],
           [solver.rho[padded_index(solver, i, 1, 1)] for i in 1:nx],
           [solver.u[padded_index(solver, i, 1, 1)]   for i in 1:nx],
           [solver.p[padded_index(solver, i, 1, 1)]   for i in 1:nx])
    comm = solver.decomp.sub[1]
    MPI.Comm_size(comm) == 1 && return loc
    counts = MPI.Allgather(Int32(nx), comm)
    map(loc) do v
        out = Vector{Float64}(undef, sum(counts))
        MPI.Allgatherv!(v, MPI.VBuffer(out, counts), comm)
        out
    end
end

"Linear interpolation of (xs, ys) onto `xq`; clamped outside the range."
function interp1(xs, ys, xq)
    xq <= xs[1] && return ys[1]
    xq >= xs[end] && return ys[end]
    i = searchsortedfirst(xs, xq)
    t = (xq - xs[i-1]) / (xs[i] - xs[i-1])
    return (1 - t) * ys[i-1] + t * ys[i]
end

"True when the run reached `tfin` rather than stalling or going non-finite."
completed(solver, tfin) = isfinite(solver.t) && solver.t >= tfin * (1 - 1e-9)

# --- shock tubes ------------------------------------------------------------

"""
    tube(left, right; N, L, x0, tfin, ...) -> (x, rho, u, p)

One-dimensional Riemann-problem run along x. Both ends hold their initial state
through a `DirichletBC`, which is exact here because no wave reaches either end
within `tfin` — a slip wall would be wrong the moment a state carries velocity,
since it zeroes the normal momentum on the wall plane and launches a spurious
wave inward.

The diaphragm is smeared over `delta`, two cells by default as in the Sod test
in runtests.jl. It is a keyword rather than always 2h because a resolution study
that scales the smearing with the grid is refining a *different continuous
problem* at every N, which quietly conflates discretization error with a changed
initial condition — the high-resolution reference profiles in test/refs are
therefore generated at the test resolution's delta, not their own.
"""
function tube(left, right; N, L=1.0, x0=0.5, tfin, γ=1.4,
              art=ArtificialProperties(enabled=true), cfl=0.4, xlo=0.0, rhofun=nothing,
              nmax=NMAX, delta=nothing, filt=compact_filter(),
              filter_cfl=0.35)
    h = L / (N - 1)
    δ = delta === nothing ? 2h : delta
    ρL, uL, pL = left
    ρR, uR, pR = right
    ρat(x) = rhofun === nothing ? ρR : rhofun(x)
    bcs = (DirichletBC((x, y, z, t) -> Prim(rho=ρL, u=(uL, 0.0, 0.0), p=pL)),
           DirichletBC((x, y, z, t) -> Prim(rho=ρat(x), u=(uR, 0.0, 0.0), p=pR)))
    prob = Problem(eos=IdealSpecies("gas"; gamma=γ, R=1.0),
                   transport=ConstantTransport(mu0=0.0),
                   domain=((xlo, xlo + L), (0.0, h), (0.0, h)),
                   bcs=(bcs, per3[2], per3[3]),
                   ic=(x, y, z) -> begin
                       θ = tanh_blend(x, x0, δ)
                       Prim(rho=(1 - θ) * ρL + θ * ρat(x),
                            u=((1 - θ) * uL + θ * uR, 0.0, 0.0),
                            p=(1 - θ) * pL + θ * pR)
                   end)
    solver, Q = setup(prob, Numerics(n_global=(N, 1, 1), art=art, cfl=cfl,
                                     filter=StateFilter(filt; cfl=filter_cfl)))
    run!(solver, Q; tfinal=tfin, nmax=nmax)
    return case_line_profile(solver, Q)..., completed(solver, tfin)
end

# Lax: Sod's harder sibling. The left state carries momentum, so the star
# region sits far from both initial states and a wrong wave speed cannot hide
# behind a nearly-symmetric answer.
const LAX_L = (0.445, 0.698, 3.528)
const LAX_R = (0.5, 0.0, 0.571)
const LAX_T = 0.14
const LAX_N = 400

lax(; N=LAX_N, kw...) = tube(LAX_L, LAX_R; N=N, tfin=LAX_T, kw...)

# Shu–Osher: Mach 3 shock into a sinusoidal density field. The post-shock wave
# train is the diagnostic — a scheme that smears it loses amplitude, as does an
# over-eager artificial viscosity.
const SO_L = (3.857143, 2.629369, 10.333333333333333)
const SO_T = 1.8
const SO_N = 800

shu_osher(; N=SO_N, kw...) =
    tube(SO_L, (1.0, 0.0, 1.0); N=N, L=10.0, xlo=-5.0, x0=-4.0, tfin=SO_T,
         rhofun=x -> 1 + 0.2sin(5x), kw...)

# Woodward–Colella: two blast waves colliding between reflecting walls at a
# 10^5 pressure ratio. The test is whether the code survives it at all, and
# whether the collided contact ends up in the right place.
const WC_T = 0.038
const WC_N = 800

function woodward(; N=WC_N, art=ArtificialProperties(enabled=true), cfl=0.3, nmax=NMAX,
                  delta=nothing, deriv=lele_d1_6(), filt=compact_filter(),
                  filter_cfl=0.35, folded=false)
    # Both walls move half a cell outside the line when they are folded, so the
    # unit interval carries N cells rather than N − 1 and the blend width and
    # the collapsed transverse extents follow the spacing the solver will build.
    h = folded ? 1.0 / N : 1.0 / (N - 1)
    δ = delta === nothing ? 2h : delta
    wall = folded ? SymmetryPlaneBC() : SlipWallBC()
    prob = Problem(eos=IdealSpecies("gas"; gamma=1.4, R=1.0),
                   transport=ConstantTransport(mu0=0.0),
                   domain=((0.0, 1.0), (0.0, h), (0.0, h)),
                   bcs=((wall, wall), per3[2], per3[3]),
                   ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                        p = 1000 * (1 - tanh_blend(x, 0.1, δ)) +
                            0.01 * (tanh_blend(x, 0.1, δ) - tanh_blend(x, 0.9, δ)) +
                            100 * tanh_blend(x, 0.9, δ)))
    solver, Q = setup(prob, Numerics(n_global=(N, 1, 1), art=art, cfl=cfl,
                                     deriv=deriv, filter=StateFilter(filt; cfl=filter_cfl)))
    run!(solver, Q; tfinal=WC_T, nmax=nmax)
    return case_line_profile(solver, Q)..., completed(solver, WC_T)
end

# --- Sedov–Taylor -----------------------------------------------------------
#
# θ and φ are collapsed, so this costs N points; θ sits at π/2 so the collapsed
# scale factor r·sinθ is exactly r and the divergence is the true
# (1/r²)∂_r(r² F). The deposit is a Gaussian rather than a top hat, the standard
# practice for Sedov: a top hat at the origin completes at the default CFL
# number where it is resolved, and one with a sharp edge and a radius below
# about nine spacings can fail at any
# (reference/appendix/shocks.md, "The ladder at the origin"). `origin_blast`
# below is that case.

const SEDOV_E = 0.851 * 0.8^5      # chosen for R_s(t = 1) ≈ 0.8
const SEDOV_T = 1.0
const SEDOV_S = 0.06               # deposit width, ≈ 13 cells at N = 256
const SEDOV_N = 256

"""
    sedov_problem(; R, σ) -> Problem

The [`sedov`](@ref) configuration without its numerics: the deposit, the
spherical domain through the origin fold and the outer slip wall.
"""
function sedov_problem(; R=1.2, σ=SEDOV_S)
    γ = 1.4
    # E = ∫ p/(γ−1) dV over the full sphere for p = p_in exp(−r²/σ²), using
    # ∫₀^∞ r² e^{−r²/σ²} dr = σ³√π/4, so E = π^{3/2} p_in σ³ / (γ−1).
    pin = SEDOV_E * (γ - 1) / (π^1.5 * σ^3)
    prob = Problem(eos=IdealSpecies("gas"; gamma=γ, R=1.0),
                   transport=ConstantTransport(mu0=0.0),
                   metric=SphericalMetric(),
                   domain=((0.0, R), (π / 2, π / 2 + 1), (0.0, 1.0)),
                   bcs=((OriginBC(), SlipWallBC()), per3[2], per3[3]),
                   ic=(r, θ, φ) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                        p=1e-5 + pin * exp(-(r / σ)^2)))
    return prob
end

function sedov(; N=SEDOV_N, R=1.2, σ=SEDOV_S, art=ArtificialProperties(enabled=true), cfl=0.3,
               nmax=NMAX, filt=compact_filter(), filter_cfl=0.35,
               filter_weighting=:none)
    prob = sedov_problem(; R, σ)
    # The internal energy of the cold gas ahead of the shock oscillates cell by
    # cell, and at the end of the run four of 256 cells there, two to ten cells
    # ahead of the front, carry a negative internal energy (and a negative total
    # energy), which the ideal-gas EOS reports as outside its domain. The case
    # states that rather than rejecting on it, and its caller bounds the count
    # and the defect. bench/archive/shockfoot.jl locates the cells.
    solver, Q = setup(prob, Numerics(n_global=(N, 1, 1), art=art, cfl=cfl,
                                     filter=StateFilter(filt; cfl=filter_cfl,
                                                        weighting=filter_weighting),
                                     control=StepControl(validity=:permissive)))
    run!(solver, Q; tfinal=SEDOV_T, nmax=nmax)
    return case_line_profile(solver, Q)..., completed(solver, SEDOV_T),
           state_report(solver, Q)
end

"""
    origin_blast(r0, w; N, cfl, amplitude, nmax, control) -> (x, rho, completed, solver)

A top-hat deposit of the [`sedov`](@ref) energy, multiplied by `amplitude`, over
the ball of radius `r0` about the spherical origin, its edge a `tanh` of width
`w` spacings, integrated until the shock is near r = 0.43. The rarefaction of
the deposit focuses on the origin and reflects there as a shock, at which the
artificial coefficients of the first nodes set the step, so the case measures
the largest CFL number at which a run without retries completes. A run that
fails throws its [`SolverFailure`](@ref).
"""
function origin_blast(r0, w; N=256, cfl=0.5, amplitude=1.0, nmax=20_000,
                      control=StepControl(validity=:permissive))
    R = 1.2
    h = R / N
    # The top hat's volume is that of the ball, so p = (γ − 1) E / V. The end
    # time scales with the shock speed, which keeps the final radius.
    pin = amplitude * SEDOV_E * 0.4 / (4π / 3 * r0^3)
    tfinal = 0.2 / sqrt(amplitude)
    prob = Problem(eos=IdealSpecies("gas"; gamma=1.4, R=1.0),
                   transport=ConstantTransport(mu0=0.0), metric=SphericalMetric(),
                   domain=((0.0, R), (π / 2, π / 2 + 1), (0.0, 1.0)),
                   bcs=((OriginBC(), SlipWallBC()), per3[2], per3[3]),
                   ic=(r, θ, φ) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                        p=1e-5 + pin * (1 - tanh_blend(r, r0, w * h))))
    solver, Q = setup(prob, Numerics(n_global=(N, 1, 1), cfl=cfl, control=control))
    run!(solver, Q; tfinal=tfinal, nmax=nmax)
    x, rho = case_line_profile(solver, Q)
    return x, rho, completed(solver, tfinal), solver
end

# --- Noh --------------------------------------------------------------------
#
# Cold gas at u = −1 stagnating on a symmetry point. Every feature of the answer
# is a fixed number, so the artificial viscosity has to produce the right
# plateau and avoid depositing spurious entropy at the point of symmetry.
#
# ν = 1 planar (slip wall), ν = 2 cylindrical axis fold, ν = 3 spherical origin
# fold. Only ν = 3 is warm-started: from the singular t = 0 start the origin
# returns a plateau 18% low, the error being made while the shock is within a
# few cells of the origin; see reference/CALIBRATION_APPENDIX.md.

const NOH_G = 5 / 3
const NOH_T = 0.6
const NOH_P0 = 1e-4
const NOH_CFL = 0.15
const NOH_N = (1 => 400, 2 => 256, 3 => 256)
const NOH_T0 = (1 => 0.0, 2 => 0.0, 3 => 0.3)

"""
    noh_problem(ν; N, t0, R, folded) -> Problem

The [`noh_case`](@ref) configuration without its numerics: the geometry of
the ν-dimensional implosion, its symmetry condition, the exact inflow at the
outer boundary and the initial state at `t0`. `N` enters only through the
width of the warm start's blend.

`folded` puts the planar case's stagnation wall on a face-centred symmetry
plane half a cell below the first node instead of on the node itself. The
cylindrical and spherical cases already fold their singular end, so they
reject it.
"""
function noh_problem(ν::Int; N=Dict(NOH_N)[ν], t0=Dict(NOH_T0)[ν], R=1.0,
                     folded=false)
    folded && ν != 1 &&
        error("a face-centred symmetry plane replaces the planar Noh wall " *
              "only; nu = $ν folds its axis or origin already")
    metric = ν == 1 ? CartesianMetric() :
             ν == 2 ? CylindricalMetric() : SphericalMetric()
    lobc = ν == 1 ? (folded ? SymmetryPlaneBC() : SlipWallBC()) :
           ν == 2 ? AxisBC() : OriginBC()
    # The collapsed transverse extents and the warm start's blend width below
    # are R/N on either grid, so a folded run differs from the node-centred one
    # in the wall placement and in nothing else.
    dom2 = ν == 1 ? (0.0, R / N) : ν == 2 ? (0.0, 1.0) : (π / 2, π / 2 + 1)
    dom3 = ν == 1 ? (0.0, R / N) : (0.0, 1.0)
    inflow = DirichletBC((x, y, z, t) -> begin
        # A run that has lost positivity drives solver.t to NaN, and the exact
        # solution would then hand Prim a NaN density — which throws, because
        # Prim requires exactly one of T_ion and rho to be NaN. A sweep needs
        # divergence reported as a result, not raised as an exception, so the
        # boundary state freezes at t0 once the clock stops being finite.
        ρ, uu, _ = noh_exact(x, isfinite(t) ? t + t0 : t0, ν, NOH_G)
        Prim(rho=ρ, u=(uu, 0.0, 0.0), p=NOH_P0)
    end)
    w = 4R / N
    ic = (x, y, z) -> begin
        t0 <= 0 && return Prim(rho=1.0, u=(-1.0, 0.0, 0.0), p=NOH_P0)
        ρin, _, pin = noh_exact(0.0, t0, ν, NOH_G)
        ρout, _, _ = noh_exact(x, t0, ν, NOH_G)
        θ = tanh_blend(x, (NOH_G - 1) / 2 * t0, w)
        Prim(rho=(1 - θ) * ρin + θ * ρout, u=(-θ, 0.0, 0.0),
             p=(1 - θ) * pin + θ * NOH_P0)
    end
    return Problem(eos=IdealSpecies("gas"; gamma=NOH_G, R=1.0),
                   transport=ConstantTransport(mu0=0.0), metric=metric,
                   domain=((0.0, R), dom2, dom3),
                   bcs=((lobc, inflow), per3[2], per3[3]), ic=ic)
end

"""
    noh_case(ν; N, t0, art, cfl, filt, filter_cfl, filter_weighting, folded)
        -> (x, rho, u, p, completed, report)

Noh in ν dimensions, integrated from `t0` to `NOH_T`. `t0 > 0` initializes from
the exact solution, bypassing the uniform cold inflow. The outer boundary
carries the exact time-dependent inflow, which for ν > 1 is compressing as it
converges and is therefore not a constant state.

`folded` moves the planar wall onto a face-centred symmetry plane, which shifts
the grid: the spacing becomes R/(N − ½) and node 1 sits half a cell out from
the wall, with node N still on the outer boundary.

The case runs under `validity = :permissive` and returns the closing
[`StateReport`](@ref) as `report`, so a caller can bound the violation it ends
on rather than accepting whatever it produces.
"""
function noh_case(ν::Int; N=Dict(NOH_N)[ν], t0=Dict(NOH_T0)[ν],
                  art=ArtificialProperties(enabled=true), cfl=NOH_CFL, R=1.0, nmax=NMAX,
                  deriv=lele_d1_6(), filt=compact_filter(), filter_cfl=0.35,
                  filter_weighting=:none, folded=false)
    prob = noh_problem(ν; N, t0, R, folded)
    # The cold inflow ahead of the front carries a negative internal energy at
    # a handful of cells, an odd-even oscillation that travels with the front,
    # for the whole of a run that reaches the correct plateau. Reaching
    # the expected plateau does not make those cells physical, so the case
    # states the violation rather than rejecting on it, and its caller bounds
    # the count and the worst defect. reference/CALIBRATION_APPENDIX.md carries the
    # measured budget.
    solver, Q = setup(prob, Numerics(n_global=(N, 1, 1), art=art, cfl=cfl,
                                     deriv=deriv,
                                     filter=StateFilter(filt; cfl=filter_cfl,
                                                        weighting=filter_weighting),
                                     control=StepControl(validity=:permissive)))
    run!(solver, Q; tfinal=NOH_T - t0, nmax=nmax)
    return case_line_profile(solver, Q)..., completed(solver, NOH_T - t0),
           state_report(solver, Q)
end

# --- Noh on a level at the axis ---------------------------------------------
#
# The cylindrical implosion of `noh_case(2)` with a static first refined level
# over the axis. The shock forms on the tile's fold, so the wall-heating layer
# the axis deposits lies inside the tile, and a tile shorter than the final
# front radius passes the shock out through its coarse-fine face. The uniform
# run at the level's spacing is the reference for everything the tile holds.

"""
    noh_axis_level(; N, m, refined, subcycle, cfl, nmax) -> NamedTuple

Cylindrical Noh from the cold start, as `noh_case(2)`, with a static first
refined level over root nodes 1:m, [0, (m − ½)h] with h = R/(N − ½), whose
tile folds on the axis at the level's spacing. Under `refined = false` it is
the uniform run at that spacing, 3N − 1 nodes, whose node j is the tile's
node j. `subcycle` selects the Berger–Oliger step.

Returns the composite density profile (`x`, `rho`: the tile's nodes, then the
root's beyond the tile), whether the run reached `NOH_T`, the closing
[`StateReport`](@ref), the step count and the composite mass ∫ρ dV per radian
and unit length. Serial only: the profile is read from one rank.
"""
function noh_axis_level(; N=Dict(NOH_N)[2], m=N ÷ 3, refined=true, subcycle=false,
                        cfl=NOH_CFL, nmax=NMAX)
    MPI.Comm_size(MPI.COMM_WORLD) == 1 || error("noh_axis_level runs serially")
    prob = noh_problem(2; N, t0=0.0)
    amr = refined ? AMR(initial=BlockRegion((0, 0, 0), (m, 1, 1)), subcycle=subcycle) :
          nothing
    # Permissive for the reason `noh_case` is: the axis layer carries a few
    # cells of negative internal energy that the guards bound.
    solver, states = setup(prob, Numerics(n_global=(refined ? N : 3N - 1, 1, 1),
                                          art=ArtificialProperties(enabled=true),
                                          cfl=cfl, amr=amr,
                                          control=StepControl(validity=:permissive)))
    run!(solver, states; tfinal=NOH_T, nmax=nmax)
    xs, ρ = Float64[], Float64[]
    for (k, patch) in enumerate(Iterators.reverse(getfield(solver, :patches)))
        ps = CL.PatchSolver(solver, patch)
        Q = states.patches[end - k + 1]
        CL.exchange_state!(Q, ps.decomp)
        CL.primitives!(ps, Q)
        edge = isempty(xs) ? -Inf : xs[end]
        for i in 1:ps.decomp.n_local[1]
            x = xcoord(ps, 1, i)
            x > edge + 1e-12 || continue
            push!(xs, x)
            push!(ρ, ps.rho[padded_index(ps, i, 1, 1)])
        end
    end
    return (x=xs, rho=ρ, completed=completed(solver, NOH_T),
            report=state_report(solver, states), steps=solver.step,
            mass=volume_integral(solver, states, :rho))
end

"The exact Noh mass ∫ρ r dr over [0, R] at time t, cylindrical, per radian."
noh_cylinder_mass(t; R=1.0) =
    (Rs = (NOH_G - 1) / 2 * t; 8Rs^2 + (R^2 - Rs^2) / 2 + t * (R - Rs))

# --- species interface ------------------------------------------------------
#
# A sharp binary interface carried through a periodic domain at uniform ρ, p and
# u. Nothing else happens: no shock, no shear, no pressure gradient, so the
# interface growth measures the effect of artificial species diffusivity. This
# is the only case in the set that isolates C_D.
#
# A periodic domain holds an even number of interfaces, so the profile is a
# slab of the second species over (0.25, 0.75) with two identical tanh edges.
# It is symmetric about x = 0.5 and takes the same value at both ends of the
# domain; a single edge at 0.25 would leave a one-cell step at the seam, which
# rings at the same amplitude on every grid.

const MIX_N = 256
const MIX_T = 0.5
const MIX_U = 1.0

"""
    species_advection(; N, tfin, art, cfl, filt, filter_cfl, delta, callback,
                      control) -> (x, Y1, rho, p, completed)

Uniform advection of a slab bounded by two tanh species interfaces. Returns the
FIRST mass fraction in the slot the shock-tube cases use for velocity, since ρ,
u and p are uniform by construction and carry no information here; at the
default `tfin` the edge that started at x = 0.25 is the last crossing, at
x = 0.75, which is the one `contact_width` reads. `delta` is the interface
width in cells, as in `shock_interface`; `callback` is passed to `run!`.
"""
function species_advection(; N=MIX_N, tfin=MIX_T, art=ArtificialProperties(enabled=true),
                           cfl=0.4, nmax=NMAX, filt=compact_filter(),
                           filter_cfl=0.35, delta=2.0, callback=nothing,
                           control=StepControl())
    eos = IdealMixture([IdealSpecies{Float64}("light", 1.0, 1.4),
                        IdealSpecies{Float64}("heavy", 1.0, 1.4)])
    h = 1.0 / N
    prob = Problem(eos=eos, transport=ConstantTransport(mu0=0.0),
                   domain=((0.0, 1.0), (0.0, h), (0.0, h)), bcs=per3,
                   ic=(x, y, z) -> begin
                       θ = tanh_blend(x, 0.25, delta * h) -
                           tanh_blend(x, 0.75, delta * h)
                       Prim(Y=(1 - θ, θ), u=(MIX_U, 0.0, 0.0), p=1.0, rho=1.0)
                   end)
    solver, Q = setup(prob, Numerics(n_global=(N, 1, 1), art=art, cfl=cfl,
                                     filter=StateFilter(filt; cfl=filter_cfl),
                                     control=control))
    run!(solver, Q; tfinal=tfin, nmax=nmax, callback=callback)
    CL.exchange_state!(Q, solver.decomp)
    CL.primitives!(solver, Q)
    nx = solver.decomp.n_local[1]
    xs = Float64[xcoord(solver, 1, i) for i in 1:nx]
    Y1 = [solver.Y[1][padded_index(solver, i, 1, 1)] for i in 1:nx]
    ρ = [solver.rho[padded_index(solver, i, 1, 1)] for i in 1:nx]
    p = [solver.p[padded_index(solver, i, 1, 1)] for i in 1:nx]
    return xs, Y1, ρ, p, completed(solver, tfin)
end

# --- shock / species interface ----------------------------------------------
#
# A Mach 1.5 shock in air runs into a tanh interface with a heavy gas of SF6's
# density ratio and γ. Crossing the density and γ jump drives the mass
# fractions out of [0, 1] wherever the artificial species diffusivity does not
# hold them, so the excursion history over the run and the interface width at
# the end measure what C_D does at a shocked interface. species_advection
# cannot: its interface moves at uniform pressure and nothing excites it.

const SI_N = 400
const SI_T = 0.25
const SI_MACH = 1.5
const SI_X_SHOCK = 0.15
const SI_X_IFACE = 0.35
const SI_RHO_HEAVY = 5.04          # SF6 at the pre-shock p and T, air = 1
const SI_GAMMA_HEAVY = 1.09

"""
    shock_interface(; N, tfin, art, cfl, delta, nmax, stretch1,
                    rho_heavy, filt, filter_cfl, filter_weighting) -> NamedTuple

Mach `SI_MACH` shock in air (γ = 1.4, R = 1, ρ = 1 and p = 1 ahead of it) at
`SI_X_SHOCK` running into a tanh interface at `SI_X_IFACE` with a heavy gas
(γ = `SI_GAMMA_HEAVY`, R = 1 / `rho_heavy`, so ρ = `rho_heavy` at the
pre-shock p and T; `SI_RHO_HEAVY` by default, SF6's ratio to air, and 100 in
the bulk species channel's guard, where the default channel fails). The
post-shock state follows from the Rankine–Hugoniot relations, and both ends hold their initial state through a `DirichletBC`.
`delta` is the smearing width of the shock and the interface in cells, not a
length as in `tube`, so the sweep in bench/artcal.jl reads directly in cells;
under a `stretch1` it is a length, `delta / (N − 1)`, since the cell width
then varies along the domain.

`stretch1` is an optional `Stretch` on dimension 1, which is the case that
exercises the artificial-property sensors where the physical spacing differs
from the computational one. Dimension 1 is non-periodic and unfolded here, so
it accepts one; `sine_cluster` over the domain `(0, 1)` satisfies the endpoint
check in `setup`.

Returns `(x, Y_air, rho, p, worst_min_Y, worst_max_Y, width_cells, steps,
completed)`. The two `worst` values are the extreme mass fractions over both
species and every step, read from `Q` in a callback because the excursions
are transient and the final profile need not show them; `width_cells` counts
the interior points with 0.05 < Y_air < 0.95 at the end.
"""
function shock_interface(; N=SI_N, tfin=SI_T, art=ArtificialProperties(enabled=true),
                         cfl=0.4, delta=2.0, nmax=NMAX, stretch1=nothing,
                         rho_heavy=SI_RHO_HEAVY, filt=compact_filter(),
                         filter_cfl=0.35, filter_weighting=:none)
    γa = 1.4
    eos = IdealMixture([IdealSpecies{Float64}("air", 1.0, γa),
                        IdealSpecies{Float64}("sf6", 1 / rho_heavy,
                                              SI_GAMMA_HEAVY)])
    M = SI_MACH
    p2 = 1 + 2γa / (γa + 1) * (M^2 - 1)
    r2 = (γa + 1) * M^2 / ((γa - 1) * M^2 + 2)
    u2 = M * sqrt(γa) * (1 - 1 / r2)
    h = 1.0 / (N - 1)
    δ = delta * h
    bcs = (DirichletBC((x, y, z, t) -> Prim(Y=(1.0, 0.0), rho=r2,
                                            u=(u2, 0.0, 0.0), p=p2)),
           DirichletBC((x, y, z, t) -> Prim(Y=(0.0, 1.0), rho=rho_heavy,
                                            u=(0.0, 0.0, 0.0), p=1.0)))
    prob = Problem(eos=eos, transport=ConstantTransport(mu0=0.0),
                   domain=((0.0, 1.0), (0.0, h), (0.0, h)),
                   bcs=(bcs, per3[2], per3[3]),
                   ic=(x, y, z) -> begin
                       s = tanh_blend(x, SI_X_SHOCK, δ)   # 0 post-shock, 1 ahead
                       θ = tanh_blend(x, SI_X_IFACE, δ)   # 0 air, 1 heavy
                       ρ = (1 - s) * r2 + s * ((1 - θ) + θ * rho_heavy)
                       Prim(Y=(1 - θ, θ), rho=ρ, u=((1 - s) * u2, 0.0, 0.0),
                            p=(1 - s) * p2 + s)
                   end)
    # The shocked interface overshoots the mass-fraction bound by about 1.2%
    # at every resolution, inside the default `species_band`, so the case runs
    # strict; the caller guards the excursion itself, much closer than that.
    solver, Q = setup(prob, Numerics(n_global=(N, 1, 1), art=art, cfl=cfl,
                                     filter=StateFilter(filt; cfl=filter_cfl,
                                                        weighting=filter_weighting),
                                     stretch=(stretch1, nothing, nothing),
                                     control=StepControl(retries=4)))
    nx = solver.decomp.n_local[1]
    worst_min = Ref(Inf)
    worst_max = Ref(-Inf)
    function excursion(s, Q)
        for i in 1:nx
            I = padded_index(s, i, 1, 1)
            y = Q[I, 1] / (Q[I, 1] + Q[I, 2])
            worst_min[] = min(worst_min[], y, 1 - y)
            worst_max[] = max(worst_max[], y, 1 - y)
        end
    end
    run!(solver, Q; tfinal=tfin, nmax=nmax, callback=excursion)
    CL.exchange_state!(Q, solver.decomp)
    CL.primitives!(solver, Q)
    xs = Float64[xcoord(solver, 1, i) for i in 1:nx]
    Y1 = [solver.Y[1][padded_index(solver, i, 1, 1)] for i in 1:nx]
    ρ = [solver.rho[padded_index(solver, i, 1, 1)] for i in 1:nx]
    p = [solver.p[padded_index(solver, i, 1, 1)] for i in 1:nx]
    width = count(y -> 0.05 < y < 0.95, Y1)
    comm = solver.decomp.sub[1]
    if MPI.Comm_size(comm) > 1
        worst_min[] = MPI.Allreduce(worst_min[], min, comm)
        worst_max[] = MPI.Allreduce(worst_max[], max, comm)
        width = MPI.Allreduce(width, +, comm)
    end
    return (x=xs, Y_air=Y1, rho=ρ, p=p, worst_min_Y=worst_min[],
            worst_max_Y=worst_max[], width_cells=width, steps=solver.step,
            completed=completed(solver, tfin), report=state_report(solver, Q))
end

"""
    volume_width(x, Y_air, rho_heavy) -> Float64

The 5–95% width in cells of the air volume fraction V = Y/(Y + (1 − Y)/R) of a
`shock_interface` profile on one rank, R = `rho_heavy`: the distance between
the linearly interpolated crossings of 0.05 and 0.95 nearest the node where V
is closest to 1/2. At a density ratio R the 0.05 < Y_air < 0.95 count of
`width_cells` reads 0.84 < V < 0.9995 at R = 100, the heavy-gas tail on the
air side, while this width reads the interface itself.
"""
function volume_width(x, Y_air, rho_heavy)
    V = @. Y_air / (Y_air + (1 - Y_air) / rho_heavy)
    c = argmin(abs.(V .- 0.5))
    # V runs from 1 (air, low x) to 0 (heavy gas): the 0.95 crossing lies
    # towards low x and the 0.05 crossing towards high x.
    function crossing(level, step)
        i = c
        while 1 <= i + step <= length(V)
            a, b = V[i], V[i+step]
            (a - level) * (b - level) <= 0 && a != b &&
                return x[i] + (level - a) / (b - a) * (x[i+step] - x[i])
            i += step
        end
        return NaN
    end
    return abs(crossing(0.05, 1) - crossing(0.95, -1)) / (x[2] - x[1])
end

# --- advected slab at a large density ratio ---------------------------------
#
# The one-dimensional analogue of the bubble advection test of Brill, Olson &
# Bokman (arXiv:2503.12680, 2025, Sec. 3.1): a slab of gas of density R in gas
# of density 1 at uniform p = 1, T = 1 and u = 10, advected for ten periods
# through a periodic unit domain. At uniform (u, p, T) every linear operator of
# the scheme preserves the uniform state to round-off, so the pressure error
# at the end isolates the one term that does not, the Fickian species
# channel's enthalpy flux at unequal gas constants; it is 1e-2 under the
# default channel and round-off under `species_flux = :bulk`. Both gases have
# γ = 1.4 and c_v,i = 1/(ρ_i(γ − 1)), the paper's choice, so the gas constants
# are 1 and 1/R. The interface is the paper's tanh with 99% of its width in
# `Np` cells and the grid has 20 Np points, so the interface's physical
# thickness is 0.05 at every Np. The paper's third material, filling the two
# halves of its two-dimensional domain, has no counterpart here.

const BR_R = 100.0
const BR_NP = 7
const BR_U = 10.0
const BR_PERIODS = 10.0

"""
    brill_slab(; R, Np, art, cfl, periods, nmax, filt, filter_cfl) -> NamedTuple

Slab of density `R` in gas of density 1, `Np` cells across each interface on
20 `Np` points, advected at u = `BR_U` for `periods` periods at uniform
pressure and temperature. Returns `(x, Y_light, rho, p, u, worst_min_Y,
worst_max_Y, p_error, u_error, steps, completed)`: the mass-fraction extremes
over the run as in `shock_interface`, and the pressure and velocity errors at
the end, max |p − 1| and max |u − BR_U| / BR_U, which are the stability metric
of the paper. On a rank-split dimension 1 the extremes are reduced over the
directional communicator.
"""
function brill_slab(; R=BR_R, Np=BR_NP, art=ArtificialProperties(enabled=true), cfl=0.4,
                    periods=BR_PERIODS, nmax=NMAX, filt=compact_filter(),
                    filter_cfl=0.35)
    N = 20 * Np
    h = 1.0 / N
    w = 3 * Np * h / 16
    eos = IdealMixture([IdealSpecies{Float64}("light", 1.0, 1.4),
                        IdealSpecies{Float64}("heavy", 1 / R, 1.4)])
    prob = Problem(eos=eos, transport=ConstantTransport(mu0=0.0),
                   domain=((0.0, 1.0), (0.0, h), (0.0, h)), bcs=per3,
                   ic=(x, y, z) -> begin
                       V = (1 - tanh((abs(x - 0.5) - 0.25) / w)) / 2
                       ρ = V * R + (1 - V)
                       Yh = V * R / ρ
                       Prim(Y=(1 - Yh, Yh), rho=ρ, u=(BR_U, 0.0, 0.0), p=1.0)
                   end)
    solver, Q = setup(prob, Numerics(n_global=(N, 1, 1), art=art, cfl=cfl,
                                     filter=StateFilter(filt; cfl=filter_cfl),
                                     control=StepControl(retries=4)))
    nx = solver.decomp.n_local[1]
    worst_min = Ref(Inf)
    worst_max = Ref(-Inf)
    function excursion(s, Q)
        for i in 1:nx
            I = padded_index(s, i, 1, 1)
            y = Q[I, 1] / (Q[I, 1] + Q[I, 2])
            worst_min[] = min(worst_min[], y, 1 - y)
            worst_max[] = max(worst_max[], y, 1 - y)
        end
    end
    tfin = periods / BR_U
    run!(solver, Q; tfinal=tfin, nmax=nmax, callback=excursion)
    CL.exchange_state!(Q, solver.decomp)
    CL.primitives!(solver, Q)
    xs = Float64[xcoord(solver, 1, i) for i in 1:nx]
    Y1 = [solver.Y[1][padded_index(solver, i, 1, 1)] for i in 1:nx]
    ρ = [solver.rho[padded_index(solver, i, 1, 1)] for i in 1:nx]
    p = [solver.p[padded_index(solver, i, 1, 1)] for i in 1:nx]
    u = [solver.u[padded_index(solver, i, 1, 1)] for i in 1:nx]
    p_error = maximum(abs, p .- 1)
    u_error = maximum(abs, u .- BR_U) / BR_U
    comm = solver.decomp.sub[1]
    if MPI.Comm_size(comm) > 1
        worst_min[] = MPI.Allreduce(worst_min[], min, comm)
        worst_max[] = MPI.Allreduce(worst_max[], max, comm)
        p_error = MPI.Allreduce(p_error, max, comm)
        u_error = MPI.Allreduce(u_error, max, comm)
    end
    return (x=xs, Y_light=Y1, rho=ρ, p=p, u=u, worst_min_Y=worst_min[],
            worst_max_Y=worst_max[], p_error=p_error, u_error=u_error,
            steps=solver.step, completed=completed(solver, tfin))
end

# --- Noh on an anisotropic Cartesian grid -----------------------------------
#
# The ν = 2 implosion of `noh_case` with the axis fold replaced by Cartesian
# coordinates: the full plane converging on its central node, so a curved
# front that crosses the two grid directions at every angle, on a grid whose
# spacing along dimension 1 is 1/AR of the spacing along dimension 2. The
# exact solution is `noh_exact` as before, so the plateau, the front position
# and the pre-shock compression are known numbers along any cut. This is the
# case the directional artificial bulk viscosity is measured on against the
# scalar one (Olson & Lele, J. Comput. Phys. 246, 2013): wherever the front
# is oblique to the grid a scalar β* takes the coarse direction's weight, and
# the diffusive rate then charges that coefficient against the fine spacing.
# The full plane rather than a walled quadrant: the planar wall deficit of
# this solver (reference/CALIBRATION.md) is 63%, and on a quadrant the two
# walls and their corner dominate every measure the comparison reads.
# `noh_aligned` is the planar control on the same grid: the ν = 1 implosion
# along the coarse dimension, on which the front sees one direction only, so
# the two forms must produce the same profile and can differ only in the step.

const NC_L = 0.5          # half-side of the plane; the front ends at r = 0.2
const NC_N = 64           # points per half-side along dimension 2, the coarse one
const NC_CFL = 0.3

"""
    noh_cartesian(; N, AR, L, t0, tfinal, p0, art, cfl, nmax, deriv, filt,
                  filter_cfl) -> NamedTuple

Cylindrical Noh on the Cartesian plane `[−L, L]²` with the exact
time-dependent inflow on all four faces, integrated from `t0` to `tfinal`
(`NOH_T` by default).
Dimension 2 carries `2N − 1` points, `N` per half-side with a node at the
center, and dimension 1 `AR` times as many cells, so its spacing is the
coarse spacing over `AR` exactly. `t0 > 0` starts from the exact solution
blended over four coarse cells at the front, as the spherical case does.
`p0` is the ambient pressure, `NOH_P0` by default; the exact solution holds
in the cold limit only, so a warmer value is a diagnostic of the pressureless
precursor and not a validation run.

Returns the density along the two axis cuts and the diagonal through the
center, outward (`x`, `rho_x`, `y`, `rho_y`, `r_diag`, `rho_diag`), the
plateau sampled over 0.3–0.7 of the front radius, the central deficit, the
front position and 10–90% width along each cut, the L1 density error over
the plane and over the pre-shock region, the step count, the wall time of
the integration, the limiting rate of the last step (the `kind` of
`dt_report`), the closing [`StateReport`](@ref), and the `solver`, its
state `Q`, the `problem` and the `numerics` it ran under, so a caller can
rebuild the run on the same state under another setting. Serial only: the
cuts are read from one rank.
"""
function noh_cartesian(; N=NC_N, AR=4, L=NC_L, t0=0.0, tfinal=NOH_T, p0=NOH_P0,
                       art=ArtificialProperties(enabled=true), cfl=NC_CFL, nmax=NMAX,
                       deriv=lele_d1_6(), filt=compact_filter(), filter_cfl=0.35)
    MPI.Comm_size(MPI.COMM_WORLD) == 1 || error("noh_cartesian runs serially")
    n2 = 2N - 1
    n1 = 2AR * (N - 1) + 1
    h2 = L / (N - 1)
    S = (NOH_G - 1) / 2
    radial(x, y) = (r = hypot(x, y); r > 0 ? (x / r, y / r) : (0.0, 0.0))
    inflow = DirichletBC((x, y, z, t) -> begin
        tt = isfinite(t) ? t + t0 : t0
        ρ, uu, _ = noh_exact(hypot(x, y), tt, 2, NOH_G)
        ex, ey = radial(x, y)
        Prim(rho=ρ, u=(uu * ex, uu * ey, 0.0), p=p0)
    end)
    w = 4h2
    ic = (x, y, z) -> begin
        ex, ey = radial(x, y)
        t0 <= 0 && return Prim(rho=1.0, u=(-ex, -ey, 0.0), p=p0)
        r = hypot(x, y)
        ρin, _, pin = noh_exact(0.0, t0, 2, NOH_G)
        ρout, _, _ = noh_exact(r, t0, 2, NOH_G)
        θ = tanh_blend(r, S * t0, w)
        Prim(rho=(1 - θ) * ρin + θ * ρout, u=(-θ * ex, -θ * ey, 0.0),
             p=(1 - θ) * pin + θ * p0)
    end
    prob = Problem(eos=IdealSpecies("gas"; gamma=NOH_G, R=1.0),
                   transport=ConstantTransport(mu0=0.0),
                   domain=((-L, L), (-L, L), (0.0, h2)),
                   bcs=((inflow, inflow), (inflow, inflow), per3[3]), ic=ic)
    # Permissive for the reason `noh_case` is: the cold precursor carries
    # negative internal energy, and the caller bounds the closing report.
    num = Numerics(n_global=(n1, n2, 1), art=art, cfl=cfl, deriv=deriv,
                   filter=StateFilter(filt; cfl=filter_cfl),
                   control=StepControl(validity=:permissive))
    solver, Q = setup(prob, num)
    wall = @elapsed run!(solver, Q; tfinal=tfinal - t0, nmax=nmax)
    ok = completed(solver, tfinal - t0)
    kind = dt_report(solver, Q).kind
    CL.exchange_state!(Q, solver.decomp)
    CL.primitives!(solver, Q)
    ρ = (i, j) -> solver.rho[padded_index(solver, i, j, 1)]
    xs = Float64[xcoord(solver, 1, i) for i in 1:n1]
    ys = Float64[xcoord(solver, 2, j) for j in 1:n2]
    i0, j0 = AR * (N - 1) + 1, N                  # the central node
    ρx = [ρ(i, j0) for i in i0:n1]
    ρy = [ρ(i0, j) for j in j0:n2]
    # The diagonal through nodes: x_i = y_j at i = i0 + AR (j − j0).
    rd = [sqrt(2) * ys[j] for j in j0:n2]
    ρd = [ρ(i0 + AR * (j - j0), j) for j in j0:n2]
    Rs = S * tfinal
    exact = 16.0
    plat_sum = 0.0; plat_n = 0
    l1_sum = 0.0; pre_sum = 0.0; pre_n = 0
    for j in 1:n2, i in 1:n1
        r = hypot(xs[i], ys[j])
        v = ρ(i, j)
        l1_sum += abs(v - noh_exact(r, tfinal, 2, NOH_G)[1])
        if 0.3Rs <= r <= 0.7Rs
            plat_sum += v; plat_n += 1
        end
        if r > Rs + 0.05
            pre_sum += abs(v - noh_exact(r, tfinal, 2, NOH_G)[1]); pre_n += 1
        end
    end
    cut(x, f) = (front=front_position(x, f, 0.5exact),
                 width=contact_width(x, f, exact, 1 + tfinal / Rs))
    return (x=xs[i0:n1], rho_x=ρx, y=ys[j0:n2], rho_y=ρy, r_diag=rd, rho_diag=ρd,
            plateau=plat_sum / plat_n, deficit=1 - ρ(i0, j0) / exact,
            cut_x=cut(xs[i0:n1], ρx), cut_y=cut(ys[j0:n2], ρy), cut_diag=cut(rd, ρd),
            l1=l1_sum / (n1 * n2), l1_preshock=pre_sum / pre_n,
            steps=solver.step, wall=wall, kind=kind, completed=ok,
            report=state_report(solver, Q), solver=solver, Q=Q,
            problem=prob, numerics=num)
end

"""
    noh_aligned(; N, AR, nx, art, cfl, nmax, filt, filter_cfl, folded) -> NamedTuple

Planar Noh along dimension 2 of an anisotropic grid: `N` points over the unit
interval with the slip wall at the low end and the exact inflow at the high
end, and `nx` periodic points along dimension 1 at 1/AR of that spacing. The
initial data carry no variation along dimension 1, so the solution is the
one-dimensional one at every station and `uniformity` (the largest
transverse variation of the density) measures round-off. Returns the profile
along dimension 2 at the first station, the step count, the wall time, the
limiting rate of the last step and the closing report.

`folded` puts the wall on a face-centred symmetry plane half a cell below the
first node, which makes the dimension-2 spacing 1/(N − ½); dimension 1 keeps
1/AR of it, so the aspect ratio is the same on either grid.
"""
function noh_aligned(; N=Dict(NOH_N)[1], AR=4, nx=12, art=ArtificialProperties(enabled=true),
                     cfl=NC_CFL, nmax=NMAX, filt=compact_filter(),
                     filter_cfl=0.35, folded=false)
    MPI.Comm_size(MPI.COMM_WORLD) == 1 || error("noh_aligned runs serially")
    h2 = folded ? 1.0 / (N - 0.5) : 1.0 / (N - 1)
    h1 = h2 / AR
    inflow = DirichletBC((x, y, z, t) -> Prim(rho=1.0, u=(0.0, -1.0, 0.0),
                                              p=NOH_P0))
    prob = Problem(eos=IdealSpecies("gas"; gamma=NOH_G, R=1.0),
                   transport=ConstantTransport(mu0=0.0),
                   domain=((0.0, nx * h1), (0.0, 1.0), (0.0, h2)),
                   bcs=(per3[1], (folded ? SymmetryPlaneBC() : SlipWallBC(),
                                  inflow), per3[3]),
                   ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, -1.0, 0.0), p=NOH_P0))
    # Permissive for the reason `noh_case` is: the cold precursor carries
    # negative internal energy, and the caller bounds the closing report.
    solver, Q = setup(prob, Numerics(n_global=(nx, N, 1), art=art, cfl=cfl,
                                     filter=StateFilter(filt; cfl=filter_cfl),
                                     control=StepControl(validity=:permissive)))
    wall = @elapsed run!(solver, Q; tfinal=NOH_T, nmax=nmax)
    ok = completed(solver, NOH_T)
    kind = dt_report(solver, Q).kind
    CL.exchange_state!(Q, solver.decomp)
    CL.primitives!(solver, Q)
    ρ = (i, j) -> solver.rho[padded_index(solver, i, j, 1)]
    ys = Float64[xcoord(solver, 2, j) for j in 1:N]
    ρy = [ρ(1, j) for j in 1:N]
    uniformity = maximum(abs(ρ(i, j) - ρy[j]) for j in 1:N, i in 1:nx)
    return (y=ys, rho=ρy, uniformity=uniformity, steps=solver.step, wall=wall,
            kind=kind, completed=ok, report=state_report(solver, Q))
end

# --- the reflected acoustic pulse -------------------------------------------
#
# A left-moving simple wave of the ideal gas, p = 1 + amp exp(-((x - x0)/σ)²)
# with ρ = p^(1/γ) and u = -2 (c - c0)/(γ - 1), between slip walls on [0, 1].
# The periodic mirror on [0, 2) carries the pulse and its image about x = 1
# moving right, so its solution restricted to [0, 1] is the wall problem's
# at every time, reflections and steepening included, and it never evaluates
# a closure row: the difference between the two runs is the closure defect,
# derivative and filter rows together. The pulse leaves x0 = 0.5 leftward at
# c0 = 1.18, reaches the wall near t = 0.42 and is back at x0 near t = 0.85.
# At amp = 0.01 the simple wave steepens over a distance of about seven
# domain lengths and stays smooth; at amp = 0.1 it shocks about 0.7 into its
# path, after the reflection. bench/archive/wallfilter.jl measures the filter's
# wall rows on it and bench/archive/wallclosure.jl the derivative closures.

const PULSE_G = 1.4
const PULSE_X0 = 0.5
const PULSE_S = 0.05

function pulse_prim(::Type{T}, x, amp, sgn) where {T}
    γ = PULSE_G
    p = 1 + amp * exp(-((x - PULSE_X0) / PULSE_S)^2)
    ρ = p^(1 / γ)
    c0 = sqrt(γ)
    c = sqrt(γ * p / ρ)
    u = -sgn * 2 * (c - c0) / (γ - 1)
    return Prim(rho=T(ρ), u=(T(u), zero(T), zero(T)), p=T(p))
end

"""
    pulse_case(T, N; amp, art, mirror=false, deriv, filt, cfl=0.4,
               filter_cfl=0.35, filter_interval=1, control) -> (solver, Q)

The reflected pulse on N nodes over [0, 1] between slip walls, or its
periodic mirror on 2(N − 1) nodes over [0, 2) when `mirror`, in precision
`T`, with the artificial properties on or off (`art`), at t = 0. `deriv`
and `filt` default to the solver's defaults in `T`.
"""
function pulse_case(::Type{T}, N; amp, art, mirror=false, deriv=lele_d1_6(T),
                    filt=compact_filter(T(0.47), T), cfl=0.4, filter_cfl=0.35,
                    filter_interval=1, control=StepControl()) where {T}
    per = (PeriodicBC(), PeriodicBC())
    h = one(T) / T(N - 1)
    n = mirror ? 2(N - 1) : N
    L = mirror ? T(2) : one(T)
    bcs = mirror ? per : (SlipWallBC(), SlipWallBC())
    solver = build_solver(
        Problem(domain=((0.0, L), (0.0, h), (0.0, h)), bcs=(bcs, per, per),
                eos=IdealSpecies(T, "gas"; R=one(T), gamma=T(PULSE_G)),
                transport=ConstantTransport{T}(mu0=zero(T)), ic=nothing),
        Numerics(n_global=(n, 1, 1), art=ArtificialProperties{T}(enabled=art), deriv=deriv,
                 cfl=T(cfl), control=control,
                 filter=StateFilter(filt, interval=filter_interval, cfl=filter_cfl)))
    Q = allocate_state(solver)
    initialize!(solver, Q, (x, y, z) ->
        x <= 1 ? pulse_prim(T, x, amp, 1) : pulse_prim(T, 2 - x, amp, -1))
    return solver, Q
end

"Conserved component `comp` along the interior of dimension 1, in Float64."
function case_line_component(solver, Q, comp)
    CL.exchange_state!(Q, solver.decomp)
    CL.primitives!(solver, Q)
    nx = solver.decomp.n_local[1]
    return [Float64(Q[padded_index(solver, i, 1, 1), comp]) for i in 1:nx]
end

"""
    mirror_line_errors(a, b; W=4) -> (wall, interior, l2)

Node-by-node difference between a wall run's line `a` and the first
`length(a)` nodes of its mirror `b`: the maximum over the wall windows (`W`
nodes at each end), the maximum over the interior, and the root-mean-square
over the line.
"""
function mirror_line_errors(a, b; W=4)
    N = length(a)
    e = abs.(a .- b[1:N])
    wall = maximum(e[[1:W; N-W+1:N]])
    interior = maximum(e[W+1:N-W])
    l2 = sqrt(sum(abs2, e) / N)
    return wall, interior, l2
end

# --- an acoustic pulse at a gas-gas interface --------------------------------
#
# A periodic line x in [0, 2] holds a light gas (R = 1, γ = 1.4) on [0, 1] and
# a heavy one of SF6's density ratio and γ (R = 1/5.04, γ = 1.09) on [1, 2],
# at uniform p = T = 1, joined by tanh interfaces `delta` cells wide at x = 1
# and x = 2 = 0. A right-running Gaussian pulse of pressure amplitude `amp`
# and width `sigma` starts four widths upstream of an interface, from the
# light side (`:lh`, at x = 1/2) or the heavy side (`:hl`, at x = 3/2), and
# runs until the reflected pulse is six widths clear of it. The exact linear
# solution of the sharp interface is a reflected pulse R·amp·g and a
# transmitted one T·amp·g stretched by c_t/c_i, R = (Z_t − Z_i)/(Z_t + Z_i),
# T = 2Z_t/(Z_t + Z_i), Z = ρc. A captured interface is `delta` cells wide, so
# the measured coefficients converge to these as the grid is refined.

const IA_R = (1.0, 1 / 5.04)
const IA_G = (1.4, 1.09)
const IA_SIGMA = 0.04
const IA_N = 1600

_ia_blend(x, x0, w) = (1 + tanh((x - x0) / w)) / 2
# Heavy-gas mass fraction: 1 on (1, 2), 0 on (0, 1), periodic.
_ia_heavy(x, w) = _ia_blend(x, 1.0, w) - _ia_blend(x, 2.0, w) + _ia_blend(x, 0.0, -w)

function _ia_gather(solver, v)
    comm = solver.decomp.sub[1]
    MPI.Comm_size(comm) == 1 && return v
    counts = MPI.Allgather(Int32(length(v)), comm)
    out = Vector{Float64}(undef, sum(counts))
    MPI.Allgatherv!(v, MPI.VBuffer(out, counts), comm)
    return out
end

"""
    interface_pulse(case, N; art=true, amp=1e-4, sigma=IA_SIGMA, delta=2.0,
                    nmax=NMAX) -> NamedTuple

The pulse of `case` (`:lh` or `:hl`) on N nodes under the default numerics,
inviscid. Returns the exact `Rex`, `Tex`, the measured `R`, `T` (projections
of the left-running characteristic (p' − Zu')/2 on the incident side and the
right-running (p' + Zu')/2 on the other onto the exact pulse shapes at their
exact positions), the flux balance `energy` = R² + (Z_i/Z_t)T², exactly 1 for
the linear solution, `err` = max|p' − p'_exact|/amp, the step count, the
transmitted width in cells and whether the run completed.
"""
function interface_pulse(case::Symbol, N::Int; art=true, amp=1e-4, sigma=IA_SIGMA,
                         delta=2.0, nmax=NMAX)
    h = 2.0 / N
    w = delta * h
    (R1, R2), (g1, g2) = IA_R, IA_G
    c1, c2 = sqrt(g1 * R1), sqrt(g2 * R2)
    Z1, Z2 = c1 / R1, c2 / R2                 # ρ = p/(RT) = 1/R
    x0, xI, ci, ct, Zi, Zt = case === :lh ? (0.5, 1.0, c1, c2, Z1, Z2) :
                                            (1.5, 2.0, c2, c1, Z2, Z1)
    tI = (xI - x0) / ci
    tfin = tI + 6sigma / ci
    ic = (x, y, z) -> begin
        θ = _ia_heavy(x, w)
        Rm = (1 - θ) * R1 + θ * R2
        cvm = (1 - θ) * R1 / (g1 - 1) + θ * R2 / (g2 - 1)
        cm = sqrt((1 + Rm / cvm) * Rm)
        dp = amp * exp(-((x - x0) / sigma)^2)
        Prim(Y=(1 - θ, θ), u=(dp * Rm / cm, 0.0, 0.0), p=1 + dp,
             rho=1 / Rm + dp / cm^2)
    end
    eos = IdealMixture([IdealSpecies{Float64}("light", R1, g1),
                        IdealSpecies{Float64}("heavy", R2, g2)])
    prob = Problem(eos=eos, transport=ConstantTransport(mu0=0.0),
                   domain=((0.0, 2.0), (0.0, h), (0.0, h)), bcs=per3, ic=ic)
    solver, Q = setup(prob, Numerics(n_global=(N, 1, 1),
                                     art=ArtificialProperties(enabled=art)))
    run!(solver, Q; tfinal=tfin, nmax=nmax)
    refresh_primitives!(solver, Q)
    nx = solver.decomp.n_local[1]
    I = [padded_index(solver, i, 1, 1) for i in 1:nx]
    xs = _ia_gather(solver, Float64[xcoord(solver, 1, i) for i in 1:nx])
    ρ, u, p, c = (_ia_gather(solver, Float64.(f[I]))
                  for f in (solver.rho, solver.u, solver.p, solver.c))
    dp = p .- 1
    Rex = (Zt - Zi) / (Zt + Zi)
    Tex = 2Zt / (Zt + Zi)
    wrap(x) = mod(x + 1.0, 2.0) - 1.0          # signed distance on the circle
    xr = xI - ci * (tfin - tI)
    xt = xI + ct * (tfin - tI)
    st = sigma * ct / ci
    shape_r = [exp(-(wrap(x - xr) / sigma)^2) for x in xs]
    shape_t = [exp(-(wrap(x - xt) / st)^2) for x in xs]
    left = (dp .- ρ .* c .* u) ./ 2
    right = (dp .+ ρ .* c .* u) ./ 2
    win_r = abs.(wrap.(xs .- xr)) .< 6sigma
    win_t = abs.(wrap.(xs .- xt)) .< 6st
    proj(f, s, m) = sum(f[m] .* s[m]) / sum(s[m] .^ 2)
    R = proj(left, shape_r, win_r) / amp
    T = proj(right, shape_t, win_t) / amp
    err = maximum(abs.(dp .- amp .* (Rex .* shape_r .+ Tex .* shape_t))) / amp
    return (; Rex, Tex, R, T, energy=R^2 + (Zi / Zt) * T^2, err,
            steps=solver.step, cells_t=st / h, completed=completed(solver, tfin))
end

# --- shared measurements ----------------------------------------------------
#
# validation.jl guards these and artcal.jl sweeps them, so both report the
# identical quantity.

"""
    noh_metrics(xs, ρ, ν) -> (plateau, deficit, shock, l1_preshock)

Post-shock plateau (sampled between the symmetry point and the shock, so it
misses both the wall-heating layer and the captured front), the density deficit
at the symmetry point — positive means too hot, hence too rarefied, i.e. wall
heating — the captured shock radius, and the pre-shock L1 error.

The deficit is the first node's, which on a node-centred wall lies on the wall
and on a face-centred symmetry plane lies half a cell out from it. The two
samples are at different distances from the wall, so a folded run is also
worth reading through [`noh_plane_density`](@ref), which continues the profile
onto the plane itself.
"""
function noh_metrics(xs, ρ, ν::Int)
    exact = 4.0^ν
    Rs = (NOH_G - 1) / 2 * NOH_T
    core = [i for i in eachindex(xs) if 0.3Rs <= xs[i] <= 0.7Rs]
    plat = sum(ρ[core]) / length(core)
    pre = [i for i in eachindex(xs) if xs[i] > Rs + 0.05]
    epre = l1(ρ[pre], [noh_exact(xs[i], NOH_T, ν, NOH_G)[1] for i in pre])
    return (plat, 1 - ρ[1] / exact, front_position(xs, ρ, 0.5exact), epre)
end

"""
    noh_plane_density(ρ) -> ρ_wall

Density on a face-centred symmetry plane, from the even continuation of the
first two nodes. A folded run puts node i at (i − ½)h, and the even quadratic
a + b x² through ρ₁ and ρ₂ has a = (9ρ₁ − ρ₂)/8 on the plane.

This is the wall value to compare against a node-centred run's ρ₁, which sits
on its wall. The guards stay on `noh_metrics`, whose deficit reads node 1 in
both cases, because that sample exists on either grid; this one is reported
beside it so the half-cell offset is visible.
"""
noh_plane_density(ρ) = (9ρ[1] - ρ[2]) / 8

"Shu–Osher wave-train window: between the trailing entropy waves and the shock."
so_band(xs) = [i for i in eachindex(xs) if 0.5 <= xs[i] <= 2.2]

"""
    contact_width(xs, ρ, ρa, ρb) -> width

Thickness of a contact discontinuity, as the distance over which ρ crosses from
10% to 90% of the way between the two plateau values. The direct measure of
what C_D and C_beta do to an interface.
"""
function contact_width(xs, ρ, ρa, ρb)
    lo = ρa + 0.1 * (ρb - ρa)
    hi = ρa + 0.9 * (ρb - ρa)
    xlo = front_position(xs, ρ, lo)
    xhi = front_position(xs, ρ, hi)
    return abs(xhi - xlo)
end
