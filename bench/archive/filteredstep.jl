# Is the filtered step between slip walls neutral away from a uniform state on a
# uniform line?
#
#   julia --project=. -t 1 bench/archive/filteredstep.jl
#   julia --project=. -t 1 bench/archive/filteredstep.jl parts=validate,modes
#   julia --project=. -t 1 bench/archive/filteredstep.jl parts=sweep n_hi=40 long=false
#
# A gas at rest at uniform pressure is a steady state of the Euler equations
# whatever its density profile and whatever the grid. The step about it, linearized
# in the pressure p' and the momentum m between two inviscid slip walls, is
#
#   dp'/dt = -c^2 rho D(m / rho),   dm/dt = -D p',
#
# with c^2 rho = gamma p uniform and scaled to one, so the sound speed is
# rho^(-1/2) and the domain length one. D is the closed line's derivative matrix
# with the mapping Jacobian of the grid, and the step is the five-stage scheme
# with m held at zero on both walls, followed by one pass of the state filter on
# p' and m. Both matrices are read off the production plans by applying them to
# the identity. The growth rate is log(max|lambda|)/dt of that step's matrix. It is
# given per unit time, which is a domain transit at the sound speed of the gas of
# density one.
#
# parts:
#   validate   the matrix against centered differences of the production step
#   sweep      the largest growth over the line lengths, per scheme and state
#   modes      the leading mode of the default step off the uniform state

using CompactLES, LinearAlgebra, Printf
const CL = CompactLES

line_matrix(scheme, N, h) = begin
    decomp = CL.Decomp((N, N, 1), (false, true, true); dims=(1, 1, 1))
    f = CL.field(decomp)
    out = CL.field(decomp)
    interior = CL.interior(decomp)
    f[interior] .= Matrix(1.0I, N, N)
    CL.apply_along!(out, CL.plan_direction(decomp, scheme, 1, h), f, decomp)
    Matrix(view(out, interior)[:, :, 1])
end

struct State
    name::String
    density::Function                  # of the physical coordinate on [0, 1]
    stretch::Union{Nothing,Stretch}
end

function node_state(state, N)
    ξ = range(0.0, 1.0, length=N)
    x = state.stretch === nothing ? collect(ξ) : state.stretch.x.(ξ)
    slope = state.stretch === nothing ? ones(N) : 1 ./ state.stretch.dxdξ.(ξ)
    return x, slope, state.density.(x)
end

# The matrix of one step on (p' at every node, m at the interior nodes), and dt.
function step_matrix(D, F, state, N; cfl=0.5, filter_cfl=0.35)
    _, slope, ρ = node_state(state, N)
    D = Diagonal(slope) * D
    keep = [1:N; N+2:2N-1]
    L = [zeros(N, N) -D*Diagonal(1 ./ ρ); -D zeros(N, N)][keep, keep]
    dt = cfl / ((N - 1) * maximum(slope ./ sqrt.(ρ)))
    G = Matrix(1.0I, 2N - 2, 2N - 2)
    register = zero(G)
    for stage in eachindex(CL.RKA)
        register = CL.RKA[stage] * register + dt * (L * G)
        G += CL.RKB[stage] * register
    end
    F === nothing && return G, dt
    w = min(1.0, cfl / filter_cfl)
    pass = w * [F zeros(N, N); zeros(N, N) F][keep, keep] + (1 - w) * I
    return pass * G, dt
end

growth(D, F, state, N) = begin
    G, dt = step_matrix(D, F, state, N)
    log(maximum(abs, eigvals!(G))) / dt
end

contact(ratio; x0=0.1, width=0.05) =
    x -> 1 + (ratio - 1) * (1 - tanh((x - x0) / width)) / 2
walls(a) = sine_cluster(0.0, 1.0, 0.0, a)

const UNIFORM = State("uniform", x -> 1.0, nothing)
const STATES = [
    UNIFORM,
    State("a = 0.25", x -> 1.0, walls(0.25)),
    State("a = 0.5", x -> 1.0, walls(0.5)),
    State("a = 0.8", x -> 1.0, walls(0.8)),
    State("wall/2", contact(1 / 2), nothing),
    State("wall/10", contact(1 / 10), nothing),
    State("wall*2", contact(2.0), nothing),
    State("wall*10", contact(10.0), nothing),
    State("wall*2, a=0.5", contact(2.0), walls(0.5))]

const DERIVATIVES = ["C6 neutral3" => lele_d1_6(), "C8 neutral3" => lele_d1_8(),
                     "C10 neutral3" => lele_d1_10(),
                     "C6 cascade3" => lele_d1_6(closures=:cascade3),
                     "C6 brady_livescu" => lele_d1_6(closures=:brady_livescu)]
const FILTERS = ["none" => nothing, "onesided" => compact_filter(),
                 "cascade" => compact_filter(closures=:cascade)]

# Centered differences of one production step along random directions, on a
# clustered line with a contact, against the matrix.
function validate(N)
    γ = 1.4
    worst = 0.0
    for (dname, deriv) in DERIVATIVES, (fname, filt) in FILTERS
        state = STATES[end]
        F = filt === nothing ? nothing : line_matrix(filt, N, 1.0)
        G, dt = step_matrix(line_matrix(deriv, N, 1 / (N - 1)), F, state, N)
        _, _, ρ = node_state(state, N)
        solver, Q = setup(
            Problem(eos=IdealSpecies("gas"; R=1.0, gamma=γ),
                    transport=ConstantTransport(mu0=0.0),
                    domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                    bcs=((SlipWallBC(), SlipWallBC()), (PeriodicBC(), PeriodicBC()),
                         (PeriodicBC(), PeriodicBC())),
                    ic=(x, y, z) -> Prim(u=(0.0, 0.0, 0.0), p=1 / γ, rho=1.0)),
            Numerics(n_global=(N, 1, 1), deriv=deriv, cfl=0.5,
                     stretch=(state.stretch, nothing, nothing),
                     art=ArtificialProperties(enabled=false),
                     filter=filt === nothing ? StateFilter(interval=0) :
                            StateFilter(filt)))
        array = parent(Q)
        nodes = [CL.padded_index(solver, i, 1, 1) for i in 1:N]
        keep = [1:N; N+2:2N-1]
        stepped(v) = begin
            full = zeros(2N)
            full[keep] = v
            fill!(array, 0.0)
            for i in 1:N
                array[nodes[i], 1] = ρ[i]
                array[nodes[i], 2] = full[N+i]
                array[nodes[i], 5] = (1 / γ + full[i]) / (γ - 1) +
                                     full[N+i]^2 / (2ρ[i])
            end
            solver.t = 0.0
            solver.step = 0
            run!(solver, Q; tfinal=1.0, nmax=1)
            m = array[nodes, 2]
            p = (γ - 1) .* (array[nodes, 5] .- m .^ 2 ./ (2 .* array[nodes, 1]))
            [p; m][keep]
        end
        v = cos.(1:2N-2)
        δ = 1e-5
        difference = (stepped(δ * v) - stepped(-δ * v)) / 2δ
        error = maximum(abs, difference - G * v)
        worst = max(worst, error)
        @printf("  %-17s %-9s %.1e\n", dname, fname, error)
    end
    @printf("largest departure of the matrix from the production step: %.1e\n", worst)
end

function sweep(lengths)
    println("largest growth per unit time over N = $(first(lengths)) to ",
            "$(last(lengths)) ($(length(lengths)) lengths)")
    @printf("%-17s %-9s", "derivative", "filter")
    foreach(s -> @printf(" %13s", s.name), STATES)
    println()
    for (dname, deriv) in DERIVATIVES
        D = Dict(N => line_matrix(deriv, N, 1 / (N - 1)) for N in lengths)
        for (fname, filt) in FILTERS
            F = Dict(N => filt === nothing ? nothing : line_matrix(filt, N, 1.0)
                     for N in lengths)
            @printf("%-17s %-9s", dname, fname)
            for state in STATES
                @printf(" %13.1e", maximum(growth(D[N], F[N], state, N) for N in lengths))
            end
            println()
            flush(stdout)
        end
    end
end

# The leading mode of the default step: its growth, its angular frequency, and
# the points per wavelength c/f of that frequency on the mean spacing.
function modes(lengths)
    @printf("%-14s %5s %10s %10s %8s\n", "state", "N", "growth", "omega", "points")
    for state in STATES[[2, 3, 4, 8]], N in lengths
        G, dt = step_matrix(line_matrix(lele_d1_6(), N, 1 / (N - 1)),
                            line_matrix(compact_filter(), N, 1.0), state, N)
        λ = eigvals!(G)
        lead = λ[argmax(abs.(λ))]
        ω = abs(angle(lead)) / dt
        @printf("%-14s %5d %10.1e %10.2f %8.1f\n", state.name, N, log(abs(lead)) / dt,
                ω, 2π / ω * (N - 1))
    end
end

function main()
    p = CL.script_args(ARGS, (parts="validate,sweep,modes", n_lo=24, n_hi=40, long=true))
    BLAS.set_num_threads(1)
    parts = split(p.parts, ',')
    "validate" in parts && validate(41)
    "sweep" in parts &&
        sweep(p.long ? [p.n_lo:p.n_hi; 51; 64; 81; 101; 129] : collect(p.n_lo:p.n_hi))
    "modes" in parts && modes((41, 51, 64, 81, 101, 129))
end

main()
