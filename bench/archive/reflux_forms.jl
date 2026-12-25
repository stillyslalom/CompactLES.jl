# How the flux mismatch of a run of flagged coarse-fine lines is deposited
# (src/amr/reflux.jl): the averaged form of the source against other forms, on
# flows that show what a form does to the composition along the face and on
# flows that decide whether a run survives a strong shock leaving a level.
#
# Forms. A "run" is a connected set of flagged lines on one face, D the change
# of state a line's own mismatch asks for, and "mean" the mean over the run by
# the lines' weights. Each form conserves the run's total.
#
#   averaged   the source: every line takes the mean of D.
#   line       every line takes its own D.
#   own_ke     a line keeps its own mass of each species, which carries the
#              velocity and kinetic energy of its correction node; what its
#              momentum and energy change by beyond that takes the mean.
#   own_ie     as own_ke, the mass carrying the node's internal energy too.
#   acoustic   the part of D that changes the pressure is shared among the
#              lines, moved with each line's own composition, velocity and
#              enthalpy, and with it the normal momentum beyond it; the rest
#              stays on its line.
#   donor      mass, normal momentum and energy are shared; the mass that moves
#              between neighbours carries the composition and the tangential
#              velocity of the line it leaves.
#   smoothed   a line exchanges a quarter of the difference of D with each of
#              its neighbours in the run.
#   none       no correction, `PatchInterfaces(conservative = false)`.
#
# Every form but `averaged` has its own fraction of the positivity guard per
# line. The forms are written for a face with one transverse dimension.
#
# Cases, all 2-D with a level that stays where it is, C6 and the default filter,
# CFL 0.4, permissive validity, at most 900 steps:
#
#   layer      a planar shock of pressure ratio 10 leaves a level that spans the
#              domain's width through a layer: composition and spanwise velocity
#              vary along the face alone, the gases are identical (61 x 25 root
#              nodes, subcycled, t = 0.22). Reported: the largest error of the
#              mass fraction and of the spanwise velocity over both levels.
#   blob       the same shock carries a patch of one species across part of the
#              face (t = 0.19). Reported: the largest mass fraction on the lines
#              away from the patch. `blob2` has two unlike gases.
#   slab       a slab of gas at density and pressure 1 along the diagonal of a
#              periodic box, in density 0.3 and pressure p0, sends a planar shock
#              out through two corners of the level (64 x 64 root nodes, level of
#              21 x 21, t = 0.3): `slab6`, `slab3`, `slab2` for p0 = 0.06, 0.03,
#              0.02, subcycled, with a trailing `g` at the global step; `slab3two`
#              with a patch of a lighter gas, `slab3tiles` with the level in tiles
#              of 8, `slab3shift` and `slab2shift` with the level eight nodes further
#              along x (t = 0.25), `slab3fine` and `slab2fine` at 96 x 96 root nodes
#              (level of 31 x 31, t = 0.2).
#   blast      a circular blast in ambient pressure p0 at density 1 (same grid,
#              t = 0.35): `blast50` and `blast5` for p0 = 0.05 and 0.005, with a
#              trailing `g` at the global step, and `blast10fine` for p0 = 0.01 at
#              96 x 96 root nodes (level of 31 x 31).
#   front      a shock of ratio 10 crosses a density front of ratio 0.4 slanted by
#              dx/dy = -1/2, whose foot meets the face where the face ends on a
#              slip wall (61 x 25 root nodes, subcycled, t = 0.24). `front`: planar
#              shock, one gas; `frontS`: the shock slanted by 0.35 as well;
#              `front2`, `frontS2`: two unlike gases.
#   contact    a slab of one gas in another at uniform pressure and velocity
#              crosses a level obliquely (64 x 64 root nodes, t = 0.4). Reported:
#              the mean error of the density and mass fraction on the root.
#
# A line gives the steps, the time reached, the steps that held a correction back,
# the steps with a negative internal energy, the smallest specific internal energy
# with its level and time, the smallest mass fraction, the relative changes of the
# total mass and of the first species' mass, and how the run ended.
#
#   julia --project=. -t 1 bench/archive/reflux_forms.jl
#   julia --project=. -t 1 bench/archive/reflux_forms.jl cases=slab3,blob forms=averaged,line
#
# Serial only. The forms replace the change of state inside `_reflux_apply!` by a
# call inserted in its source text at one place, and the script stops if that place
# has changed. The full set takes about 25 minutes. The measurements are in
# reference/appendix/amr.md under this script's name.

using MPI
MPI.Init(threadlevel=:funneled)
using CompactLES
using Logging, Printf
const CL = CompactLES

const opt = CL.script_args(ARGS, (
    forms = "averaged,line,own_ke,own_ie,acoustic,donor,smoothed,none",
    cases = "layer,blob,blob2,slab6,slab6g,slab3,slab3g,slab2,slab2g,slab3two," *
            "slab3tiles,slab3shift,slab2shift,slab3fine,slab2fine,blast50,blast50g," *
            "blast5,blast5g,blast10fine,front,frontS,front2,frontS2,contact"))

# --- The forms ---------------------------------------------------------------------

const FORM = Ref(:averaged)
const EOS = Ref{Any}(nothing)

mean_over(x, w, run) = sum(x[i] * w[i] for i in run) / sum(w[i] for i in run)

# The specific gas constant and heat at constant volume of a state `u`.
function gas_constants(eos, u, ns)
    eos isa IdealSpecies && return 1.0, 1 / 0.4
    ρ = sum(u[1:ns])
    return sum(u[k] / ρ * eos.Rk[k] for k in 1:ns), sum(u[k] / ρ * eos.cvk[k] for k in 1:ns)
end
function pressure_gamma(u, ns)
    R, cv = gas_constants(EOS[], u, ns)
    ρe = u[end] - sum(abs2, u[ns+1:ns+3]) / 2sum(u[1:ns])
    return ρe * R / cv, 1 + R / cv
end

# Each form writes the new changes N[component, line] from D, the lines' own, U,
# the state of their correction nodes, w, their weights, `run`, the run's lines in
# order along the face, d, the face's normal, and ns, the number of species.
form!(::Val{:line}, N, D, U, w, run, d, ns) = N

# The internal energy per mass that a line's own mass carries.
internal_share(::Val{:own_ke}, u, ns) = 0.0
internal_share(::Val{:own_ie}, u, ns) =
    (ρ = sum(u[1:ns]); max(0.0, (u[end] - sum(abs2, u[ns+1:ns+3]) / 2ρ) / ρ))
function form!(form::Union{Val{:own_ke},Val{:own_ie}}, N, D, U, w, run, d, ns)
    nc = size(D, 1)
    carried = zeros(size(D))
    for i in run
        velocity = U[ns+1:ns+3, i] / sum(U[1:ns, i])
        dρ = sum(D[1:ns, i])
        carried[ns+1:ns+3, i] = velocity * dρ
        carried[nc, i] = (sum(abs2, velocity) / 2 + internal_share(form, U[:, i], ns)) * dρ
    end
    for c in ns+1:nc
        N[c, run] = carried[c, run] .+ mean_over(D[c, :] .- carried[c, :], w, run)
    end
    return N
end

# Move `amount` between neighbours until every line of the run has the mean. What
# leaves line k takes the vector `direction[:, k]` with it.
function exchange!(N, amount, direction, w, run)
    m = mean_over(amount, w, run)
    G = 0.0
    for (i, j) in zip(run, run[2:end])
        G += w[i] * (amount[i] - m)
        k = G > 0 ? i : j
        N[:, i] -= G * direction[:, k] / w[i]
        N[:, j] += G * direction[:, k] / w[j]
    end
    return N
end

function form!(::Val{:donor}, N, D, U, w, run, d, ns)
    nc, L = size(D)
    mass, momentum, energy = zeros(L), zeros(L), zeros(L)
    with_mass, with_momentum, with_energy = zeros(nc, L), zeros(nc, L), zeros(nc, L)
    with_momentum[ns+d, :] .= 1
    with_energy[nc, :] .= 1
    for i in run
        ρ = sum(U[1:ns, i])
        with_mass[:, i] = U[:, i] / ρ
        with_mass[ns+d, i] = 0
        with_mass[nc, i] = sum(abs2, with_mass[ns+1:ns+3, i]) / 2
        mass[i] = sum(D[1:ns, i])
        momentum[i] = D[ns+d, i]
        energy[i] = D[nc, i] - with_mass[nc, i] * mass[i]
    end
    exchange!(N, mass, with_mass, w, run)
    exchange!(N, momentum, with_momentum, w, run)
    return exchange!(N, energy, with_energy, w, run)
end

function form!(::Val{:acoustic}, N, D, U, w, run, d, ns)
    nc, L = size(D)
    sound, momentum = zeros(L), zeros(L)
    with_sound, with_momentum = zeros(nc, L), zeros(nc, L)
    ε = 1e-6
    for i in run
        u = U[:, i]
        ρ = sum(u[1:ns])
        p, γ = pressure_gamma(u, ns)
        c² = γ * p / ρ
        δp = (pressure_gamma(u .+ ε .* D[:, i], ns)[1] -
              pressure_gamma(u .- ε .* D[:, i], ns)[1]) / 2ε
        sound[i] = c² > 0 ? δp / c² : 0.0
        with_sound[:, i] = u / ρ
        with_sound[nc, i] = (u[nc] + p) / ρ
        un = u[ns+d] / ρ
        momentum[i] = D[ns+d, i] - un * sum(D[1:ns, i])
        with_momentum[ns+d, i] = 1
        with_momentum[nc, i] = un
    end
    exchange!(N, sound, with_sound, w, run)
    return exchange!(N, momentum, with_momentum, w, run)
end

function form!(::Val{:smoothed}, N, D, U, w, run, d, ns)
    for (i, j) in zip(run, run[2:end])
        G = min(w[i], w[j]) / 4 * (D[:, i] - D[:, j])
        N[:, i] -= G / w[i]
        N[:, j] += G / w[j]
    end
    return N
end

# Called inside `_reflux_apply!` once the source has filled `runs` and `change`
# with its own form: replace both, one run per line, so that the guard and the
# held corrections work line by line.
function replace_change!(runs, change, buf, carry, junctions, at, cat, solver, states, ℓp)
    FORM[] === :averaged && return nothing
    nc = solver.equations.n_cons
    ns = solver.equations.n_species
    lines = [(jn, k) for (jn, run, _) in runs for k in sort(run)]
    place = Dict(line => i for (i, line) in enumerate(lines))
    w = [buf[at(jn, k, nc + 1)] for (jn, k) in lines]
    D = [(buf[at(jn, k, c)] + carry[cat(jn, k, c)]) / buf[at(jn, k, nc + 1)]
         for c in 1:nc, (jn, k) in lines]
    U = zeros(nc, length(lines))
    for (p, Q) in zip(getfield(solver, :patches), states), cap in p.amr.reflux_captures
        (cap.level == ℓp && !cap.child && cap.bnode > 0) || continue
        for (l, (i1, i2)) in enumerate(Iterators.product(cap.lines...))
            i = get(place, (cap.junction, cap.entry[l]), 0)
            i == 0 && continue
            I = CL._reflux_index(cap, cap.bnode, i1, i2)
            U[:, i] = [parent(Q)[I, c] for c in 1:nc]
        end
    end
    N = copy(D)
    for (jn, run, _) in runs
        members = [place[(jn, k)] for k in sort(run)]
        form!(Val(FORM[]), N, D, U, w, members, junctions[jn].d, ns)
    end
    empty!(runs)
    for (i, (jn, k)) in enumerate(lines)
        push!(runs, (jn, [k], w[i]))
        for c in 1:nc
            change[cat(jn, k, c)] = N[c, i]
        end
    end
    return nothing
end

let source = read(joinpath(pkgdir(CL), "src", "amr", "reflux.jl"), String)
    first_char = findfirst("function _reflux_apply!(", source)[1]
    body = source[first_char:findnext("\nend\n", source, first_char)[end]]
    place = "    # The positivity guard: each run takes the largest fraction"
    count(place, body) == 1 || error("_reflux_apply! has changed: no place for the forms")
    call = "    Main.replace_change!(runs, change, buf, carry, junctions, at, cat, " *
           "solver, states, ℓp)\n"
    CL.include_string(CL, replace(body, place => call * place))
end

# --- The runs ----------------------------------------------------------------------

const WALLS = (SlipWallBC(), SlipWallBC())
const PERIODIC = (PeriodicBC(), PeriodicBC())
const UNIT = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
const GAS = IdealSpecies("gas"; gamma=1.4, R=1.0)
const SAME = IdealMixture([IdealSpecies{Float64}("a", 1.0, 1.4),
                           IdealSpecies{Float64}("b", 1.0, 1.4)])
const UNLIKE = IdealMixture([IdealSpecies{Float64}("a", 1.0, 1.4),
                             IdealSpecies{Float64}("b", 0.5, 1.6)])

# The state of node (i, j): density, first mass fraction, velocity, specific
# internal energy.
function node_state(ps, Q, ns, i, j)
    I = CL.padded_index(ps, i, j, 1)
    ρ = sum(Q[I, k] for k in 1:ns)
    u = ntuple(e -> Q[I, ns+e] / ρ, 3)
    return ρ, Q[I, 1] / ρ, u, Q[I, ns+4] / ρ - sum(abs2, u) / 2
end
nodes(ps) = Iterators.product(1:ps.decomp.n_local[1], 1:ps.decomp.n_local[2])

function measure(name, form, problem; n, box, subcycle=true, tile=0, tfinal)
    FORM[] = form === :none ? :averaged : form
    EOS[] = problem.eos
    solver, states = setup(problem, Numerics(
        n_global=n, cfl=0.4, control=StepControl(validity=:permissive),
        patch_interfaces=PatchInterfaces(conservative=form !== :none),
        amr=AMR(initial=box, regrid_interval=0, subcycle=subcycle, tile=tile)))
    ns = solver.equations.n_species
    start = CL._conserved_budget(solver, states)
    held = negative = 0
    coldest = (Inf, 0, 0.0)
    lowest_fraction = Inf
    function watch(solver, states)
        any_negative = false
        for (index, (ps, Q)) in enumerate(CL.eachpatch(solver, states)), (i, j) in nodes(ps)
            _, Y, _, e = node_state(ps, Q, ns, i, j)
            any_negative |= e <= 0
            lowest_fraction = min(lowest_fraction, Y, 1 - Y)
            e < coldest[1] && (coldest = (e, min(index - 1, 1), solver.t))
        end
        negative += any_negative
        held += haskey(CL.REFLUX_CARRY, solver) &&
                any(v -> any(!iszero, v), values(CL.REFLUX_CARRY[solver].carry))
        return nothing
    end
    ended = "completes"
    seconds = @elapsed with_logger(NullLogger()) do
        try
            run!(solver, states; tfinal, nmax=900, callback=watch)
            solver.t < tfinal && (ended = "stopped at 900 steps")
        catch e
            e isa CL.SolverFailure || rethrow()
            ended = "fails, $(e.reason)"
        end
    end
    final = CL._conserved_budget(solver, states)
    change(a, b) = (b - a) / a
    @printf("%-11s %-9s steps %3d t %.3f held %3d neg %3d emin %10.3e L%d t %.3f",
            name, form, solver.step, solver.t, held, negative, coldest...)
    ns > 1 && @printf(" Ymin %9.2e", lowest_fraction)
    @printf(" dm %8.1e ds %8.1e  %s (%.0f s)\n", change(start.total_mass, final.total_mass),
            change(start.species_masses[1], final.species_masses[1]), ended, seconds)
    flush(stdout)
    return solver, states
end

# The largest of `f(x, y, Y, w)`, w the spanwise velocity, over both levels.
function largest(f, solver, states)
    worst = 0.0
    for (ps, Q) in CL.eachpatch(solver, states), (i, j) in nodes(ps)
        _, Y, u, _ = node_state(ps, Q, 2, i, j)
        worst = max(worst, f(CL.xcoord(ps, 1, i), CL.xcoord(ps, 2, j), Y, u[3]))
    end
    return worst
end

# The tube with a level over the domain's width, and its extents.
const TUBE = (n=(61, 25, 1), box=BlockRegion((24, 0, 0), (13, 25, 1)))
const DX = 1 / 60
const WIDTH = 24DX
tube(eos, ic) = Problem(domain=((0.0, 1.0), (0.0, WIDTH), (0.0, DX)), eos=eos,
                        bcs=(WALLS, WALLS, PERIODIC), ic=ic)
step_down(x) = 0.5 * (1 - tanh(x))

function layer(form)
    composition(y) = 0.5 + 0.3cospi(y / WIDTH)
    shear(y) = 0.2cospi(y / WIDTH)
    problem = tube(SAME, (x, y, z) -> begin
        a, Y = step_down((x - 0.3) / DX), composition(y)
        Prim(Y=(Y, 1 - Y), u=(0.0, 0.0, shear(y)), p=0.1 + 0.9a, rho=0.125 + 0.875a)
    end)
    solver, states = measure("layer", form, problem; TUBE..., tfinal=0.22)
    @printf("    largest error: mass fraction %.2e, spanwise velocity %.2e\n",
            largest((x, y, Y, w) -> abs(Y - composition(y)), solver, states),
            largest((x, y, Y, w) -> abs(w - shear(y)), solver, states))
end

function blob(form, name, eos)
    radius, center = 0.08, 0.3WIDTH
    problem = tube(eos, (x, y, z) -> begin
        a = step_down((x - 0.3) / DX)
        Y = exp(-(((x - 0.6)^2 + (y - center)^2) / radius^2)^2)
        Prim(Y=(Y, 1 - Y), u=(0.0, 0.0, 0.0), p=0.1 + 0.9a, rho=0.125 + 0.875a)
    end)
    solver, states = measure(name, form, problem; TUBE..., tfinal=0.19)
    @printf("    largest mass fraction away from the patch: %.2e\n",
            largest((x, y, Y, w) -> y - center > 2.2radius ? abs(Y) : 0.0, solver, states))
end

function front(form, name, eos, slant)
    problem = tube(eos, (x, y, z) -> begin
        a = step_down((x - 0.22 - slant * (y - WIDTH / 2)) / DX)
        b = step_down((x - 0.5 + 0.5 * (y - WIDTH / 2)) / 1.5DX)
        Prim(Y=(b, 1 - b), u=(0.0, 0.0, 0.0), p=0.1 + 0.9a,
             rho=(0.125 + 0.875a) * (b + 0.4 * (1 - b)))
    end)
    return measure(name, form, problem; TUBE..., tfinal=0.24)
end

# The periodic box with a level inside it.
const BOX = (n=(64, 64, 1), box=BlockRegion((22, 20, 0), (21, 21, 1)))
const SHIFTED = (n=(64, 64, 1), box=BlockRegion((30, 20, 0), (21, 21, 1)))
const FINER = (n=(96, 96, 1), box=BlockRegion((33, 30, 0), (31, 31, 1)))
square(eos, ic) = Problem(domain=UNIT, eos=eos, bcs=(PERIODIC, PERIODIC, PERIODIC), ic=ic)
slab_profile(x, y) = exp(-(sinpi(x - y - 0.05) / 0.2)^8)
slab(p) = square(GAS, (x, y, z) -> begin
    a = slab_profile(x, y)
    Prim(u=(0.0, 0.0, 0.0), p=p + (1 - p) * a, rho=0.3 + 0.7a)
end)
slab_two_gases(p) = square(UNLIKE, (x, y, z) -> begin
    a = slab_profile(x, y)
    b = exp(-(((x - 0.3)^2 + (y - 0.7)^2) / 0.08^2)^2)
    Prim(Y=(1 - b, b), u=(0.0, 0.0, 0.0), p=p + (1 - p) * a, rho=0.3 + 0.7a)
end)
blast(p) = square(GAS, (x, y, z) ->
    Prim(u=(0.0, 0.0, 0.0), p=p + exp(-((x - 0.5)^2 + (y - 0.45)^2) / 0.004), rho=1.0))

function contact(form)
    fraction(x, y) = 0.5 * (1 + tanh(6 * (cospi(2 * (x - y)) + 0.3)))
    problem = square(UNLIKE, (x, y, z) -> begin
        a = fraction(x, y)
        Prim(Y=(a, 1 - a), u=(0.6, -0.2, 0.0), p=1.0, rho=0.3 + 0.7a)
    end)
    solver, states = measure("contact", form, problem; BOX..., tfinal=0.4)
    ps, Q = first(CL.eachpatch(solver, states))
    errors = [begin
                  ρ, Y, _, _ = node_state(ps, Q, 2, i, j)
                  x, y = CL.xcoord(ps, 1, i), CL.xcoord(ps, 2, j)
                  a = fraction(x - 0.6 * 0.4, y + 0.2 * 0.4)
                  (abs(ρ - 0.3 - 0.7a), abs(Y - a))
              end for (i, j) in nodes(ps)]
    @printf("    mean error on the root: density %.3e, mass fraction %.3e\n",
            sum(first, errors) / length(errors), sum(last, errors) / length(errors))
end

const CASES = Dict{String,Function}(
    "layer" => layer,
    "blob" => form -> blob(form, "blob", SAME),
    "blob2" => form -> blob(form, "blob2", UNLIKE),
    "front" => form -> front(form, "front", SAME, 0.0),
    "frontS" => form -> front(form, "frontS", SAME, 0.35),
    "front2" => form -> front(form, "front2", UNLIKE, 0.0),
    "frontS2" => form -> front(form, "frontS2", UNLIKE, 0.35),
    "slab3two" =>
        form -> measure("slab3two", form, slab_two_gases(0.03); BOX..., tfinal=0.3),
    "slab3tiles" =>
        form -> measure("slab3tiles", form, slab(0.03); BOX..., tile=8, tfinal=0.3),
    "slab3shift" =>
        form -> measure("slab3shift", form, slab(0.03); SHIFTED..., tfinal=0.25),
    "slab2shift" =>
        form -> measure("slab2shift", form, slab(0.02); SHIFTED..., tfinal=0.25),
    "slab3fine" => form -> measure("slab3fine", form, slab(0.03); FINER..., tfinal=0.2),
    "slab2fine" => form -> measure("slab2fine", form, slab(0.02); FINER..., tfinal=0.2),
    "blast10fine" =>
        form -> measure("blast10fine", form, blast(0.01); FINER..., tfinal=0.35),
    "contact" => contact)
for (suffix, subcycle) in (("", true), ("g", false))
    for (name, p) in (("slab6", 0.06), ("slab3", 0.03), ("slab2", 0.02))
        CASES[name*suffix] =
            form -> measure(name * suffix, form, slab(p); BOX..., subcycle, tfinal=0.3)
    end
    for (name, p) in (("blast50", 0.05), ("blast5", 0.005))
        CASES[name*suffix] =
            form -> measure(name * suffix, form, blast(p); BOX..., subcycle, tfinal=0.35)
    end
end

for name in split(opt.cases, ','), form in split(opt.forms, ',')
    CASES[String(name)](Symbol(form))
end
