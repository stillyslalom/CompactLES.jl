# The spherical origin's timestep: the stiffness of the diffusive terms at its
# first nodes against the rate the step is sized on, and the CFL number at
# which a shock through it completes without retries.
#
#   julia --project=. -t 1 bench/archive/originladder.jl                    # every part
#   julia --project=. -t 1 bench/archive/originladder.jl part=blast
#   julia --project=. -t 1 bench/archive/originladder.jl part=noh cfl=0.5,0.8
#
# The blast and the Noh implosion are `origin_blast` and `noh_case` of
# test/cases.jl. A run that fails reports the time of its SolverFailure.
#
# Parts (`part=` takes a comma list):
#
#   operator   the eigenvalue of largest magnitude of the momentum operator on
#              gas at rest, by Arnoldi iteration on the assembled right-hand
#              side, for the shear stress of a unit viscosity and for a unit
#              artificial bulk stress: on the radial line of the origin, with
#              θ, φ and both resolved, on shells, and at the poles of a shell;
#              under C6 and C10. Beside it the largest CFL number at which that
#              eigenvalue lies within the Runge–Kutta scheme's real-axis limit
#              of 4.657, for the rate 2 Σ_d 1/h_d² and for that rate with
#              1.2/r² added. Then the shear stress of a viscosity that is a
#              Gaussian of the radius on the radial line, and the largest real
#              part of the bulk operator with θ, φ or both resolved
#   blast      top-hat deposits (radius, edge width in spacings) over `cfl`
#   deposit    the completion of a top hat of few spacings, its edge none, one and
#              four spacings wide, against its radius and the CFL number
#   noh        spherical Noh from the warm and the cold start over `cfl`, and the
#              warm start under `detector = :d8` and `smoother = :compact`
#   retries    runs that fail above, under `StepControl(retries = 4)`: the CFL
#              number each is accepted at
#   constants  the largest `cfl` at which the warm start completes, against
#              C_beta under both detectors and against C_mu
#
# The whole script takes about fifteen minutes on one thread. Its transcript is
# bench/archive/results/originladder.txt.

using CompactLES, LinearAlgebra, Logging, Printf, Random
import CompactLES as CL
using CompactLES: script_args

include(joinpath(@__DIR__, "..", "..", "test", "references.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "cases.jl"))

const OPTS = script_args(ARGS, (part = "operator,blast,deposit,noh,retries,constants",
                                cfl = "0.2,0.3,0.5,0.8,1.0,1.2,1.5,1.8,2.0", N = 256))
const PARTS = split(OPTS.part, ",")
const CFLS = parse.(Float64, split(OPTS.cfl, ","))
const RK_REAL = 4.657

# --- the operator ----------------------------------------------------------

"The momentum operator on gas at rest as a product `apply!(out, v)`, with its nodes."
function momentum_operator(n, r0, L, mode, deriv; mu=nothing)
    PER = (PeriodicBC(), PeriodicBC())
    solver, state = setup(
        Problem(metric=SphericalMetric(),
                domain=((r0, r0 + L), n[2] > 1 ? (0.0, 1π) : (π / 2, π / 2 + 1),
                        n[3] > 1 ? (0.0, 2π) : (0.0, 1.0)),
                bcs=((r0 == 0 ? OriginBC() : SlipWallBC(), SlipWallBC()),
                     n[2] > 1 ? (PoleBC(), PoleBC()) : PER, PER),
                transport=ConstantTransport(mu0=Float64(mode === :shear && mu === nothing),
                                            Pr=1e12, Sc=1e12),
                ic=(r, θ, φ) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0), p=1e-8)),
        Numerics(n_global=n, deriv=deriv, filter=nothing))
    ps = CL.sole_patch(solver)
    rest = copy(CL.sole_state(state))
    Q, dQ = copy(rest), zero(rest)
    nodes = vec([CL.padded_index(solver, i, j, k) for i in 1:n[1], j in 1:n[2], k in 1:n[3]])
    m, M, ε = solver.equations.i_mom, length(nodes), 1e-4
    function one_sided!(out, v, sign)
        copyto!(Q, rest)
        for c in 1:3, a in 1:M
            Q[nodes[a], m[c]] += sign * ε * v[a+(c-1)*M]
        end
        CL.exchange_state!(Q, solver.decomp)
        CL.compute_primitives_and_gradients!(ps, Q)
        fill!(ps.mu_art, 0)
        mu === nothing || (ps.mu_art[nodes] .= mu)
        fill!(ps.kappa_art, 0)
        fill!(ps.beta_art, mode === :bulk ? 1.0 : 0.0)
        CL.compute_rhs!(ps, Q, dQ, true, true)
        for c in 1:3, a in 1:M
            out[a+(c-1)*M] = dQ[nodes[a], m[c]]
        end
        return out
    end
    plus, minus = zeros(3M), zeros(3M)
    apply!(out, v) = (one_sided!(plus, v, 1); one_sided!(minus, v, -1);
                      out .= (plus .- minus) ./ 2ε)
    return solver, apply!, nodes
end

"The operator with the viscosity `mu`, one value per node, as a dense matrix."
function dense_operator(n, mode, deriv; mu=nothing)
    solver, apply!, nodes = momentum_operator(n, 0.0, 1.0, mode, deriv; mu)
    N = 3 * length(nodes)
    A, unit = zeros(N, N), zeros(N)
    for j in 1:N
        unit .= 0
        unit[j] = 1
        apply!(view(A, :, j), unit)
    end
    return solver, A, nodes
end

"The eigenvalue of largest magnitude, by `steps` Arnoldi steps with reorthogonalization."
function largest_eigenvalue(apply!, n; steps=120)
    Random.seed!(1)
    k = min(steps, n)
    V, H, w = zeros(n, k + 1), zeros(k + 1, k), zeros(n)
    v = randn(n)
    V[:, 1] = v / norm(v)
    used = k
    for j in 1:k
        apply!(w, V[:, j])
        for _ in 1:2, i in 1:j
            h = dot(view(V, :, i), w)
            H[i, j] += h
            w .-= h .* view(V, :, i)
        end
        H[j+1, j] = norm(w)
        H[j+1, j] < 1e-10 * abs(H[1, 1]) && (used = j; break)
        V[:, j+1] = w / H[j+1, j]
    end
    λ = eigvals(H[1:used, 1:used])
    return λ[argmax(abs.(λ))]
end

function operator_row(label, n, r0, L, mode, scheme, deriv)
    solver, apply!, nodes = momentum_operator(n, r0, L, mode, deriv)
    λ = largest_eigenvalue(apply!, 3 * length(nodes))
    active = solver.decomp.active
    line(I) = 2 * sum((solver.inv_h[d][I] / solver.h[d])^2 for d in 1:3 if active[d])
    without = maximum(line, nodes)
    with = maximum(I -> line(I) + 1.2 * solver.inv_r[I]^2, nodes)
    @printf("%-4s %-5s %-24s %11.2f %10.2f %10.2f %8.2f %8.2f\n", scheme, mode, label,
            real(λ) * solver.h[1]^2, without * solver.h[1]^2, with * solver.h[1]^2,
            RK_REAL * without / abs(λ), RK_REAL * with / abs(λ))
    flush(stdout)
end

function operator_part()
    println("\nlargest eigenvalue λ h_r² of unit ν, the rates × h_r², and the CFL ceilings")
    println("                                         λ       2Σ1/h²   +1.2/r²  ceilings")
    for mode in (:shear, :bulk),
        (scheme, deriv) in (("C6", lele_d1_6()), ("C10", lele_d1_10()))

        row(label, n, r0=0.0, L=1.0) = operator_row(label, n, r0, L, mode, scheme, deriv)
        row("origin, r", (32, 1, 1))
        row("origin, r-θ 24x12", (24, 12, 1))
        row("origin, r-θ 24x24", (24, 24, 1))
        row("origin, r-φ 24x12", (24, 1, 12))
        row("origin, 3-D 16x12x12", (16, 12, 12))
        row("origin, 3-D 16x12x24", (16, 12, 24))
        for m in (0.5, 1, 2, 4)
            row("shell, r, r_in = $(m)h", (32, 1, 1), m / 31)
        end
        row("poles, r-θ, r_in = 0.5h", (16, 16, 1), 1 / 30)
        row("poles, r-θ, r_in = 0.4h", (16, 16, 1), 0.5, 20.0)
        row("poles, 3-D, r_in = 0.5h", (12, 16, 12), 1 / 22)
    end
    println("\nshear stress on the radial line, ν = exp(−((r − r₀)/w)²), lengths in spacings")
    for (scheme, deriv) in (("C6", lele_d1_6()), ("C10", lele_d1_10())),
        w in (1.0, 2.0, 3.0, 4.0), r0 in (0.5, 1.5, 2.5, 3.5, 4.5, 6.0)

        mu = [exp(-((i - 0.5 - r0) / w)^2) for i in 1:24]
        solver, A, nodes = dense_operator((24, 1, 1), :shear, deriv; mu)
        λ = maximum(abs, eigvals(A))
        rate(c) = maximum(mu .* (2 / solver.h[1]^2 .+ c .* solver.inv_r[nodes] .^ 2))
        @printf("%-4s w = %.0f  r0 = %.1f  λ h² %8.2f  ceilings %5.2f %5.2f\n", scheme, w,
                r0, -λ * solver.h[1]^2, RK_REAL * rate(0.0) / λ, RK_REAL * rate(1.2) / λ)
        flush(stdout)
    end
    println("\nlargest real part of the bulk operator, in units of β*/(ρh²)")
    for (scheme, deriv) in (("C6", lele_d1_6()), ("C10", lele_d1_10())),
        n in ((24, 12, 1), (24, 1, 12), (10, 10, 10), (10, 10, 12))

        solver, A, _ = dense_operator(n, :bulk, deriv)
        @printf("%-4s %-13s %9.1e\n", scheme, join(n, "x"),
                maximum(real, eigvals!(A)) * solver.h[1]^2)
        flush(stdout)
    end
end

# --- the runs --------------------------------------------------------------

"The value of `run()`, or the time at which it lost positivity as a string."
function outcome(run)
    try
        return run()
    catch err
        err isa SolverFailure || rethrow()
        return @sprintf("fails at t = %.3g, step %d", err.t, err.step)
    end
end

function blast_row(r0, w, cfl; N=OPTS.N, amplitude=1.0)
    result = outcome() do
        x, rho, ok, solver = origin_blast(r0, w; N, cfl, amplitude)
        @sprintf("%s %5d steps  peak %.4f at %.4f  front %.4f", ok ? "completes" : "stops",
                 solver.step, maximum(rho), x[argmax(rho)], front_position(x, rho, 2.0))
    end
    @printf("r0 = %.2f  w = %d  N = %d  energy x%-4g cfl %.1f  %s\n", r0, w, N, amplitude,
            cfl, result)
    flush(stdout)
end

function blast_part()
    println("\ntop-hat blasts of the Sedov deposit, to t = 0.2, no retries")
    for (r0, w) in ((0.1, 1), (0.1, 4), (0.03, 1)), cfl in CFLS
        blast_row(r0, w, cfl)
    end
    println("a sharp edge, a hundredfold energy, and twice the nodes")
    for r0 in (0.1, 0.03)
        blast_row(r0, 0, 0.5)
        blast_row(r0, 1, 0.5; amplitude=100.0)
        blast_row(r0, 1, 0.5; N=2 * OPTS.N)
    end
end

function deposit_part()
    cfls = (0.5, 0.4, 0.3, 0.2, 0.1, 0.05)
    println("\ncompletion against the deposit's radius in spacings, N = $(OPTS.N), no retries")
    println("w  r0/h    ", join((rpad("cfl $c", 9) for c in cfls)))
    for (w, radii) in ((0, (5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 10, 12, 16)),
                       (1, (4.5, 4.8, 4.9, 5, 5.2, 5.5, 5.7, 5.8, 5.9, 6, 6.1, 6.5, 7, 8,
                            10, 12)),
                       (4, (5, 6, 8, 10))), n in radii
        cells = map(cfls) do cfl
            result = outcome(() -> origin_blast(n * 1.2 / OPTS.N, w; N=OPTS.N, cfl,
                                                nmax=30_000)[3] ? "yes" : "stops")
            rpad(startswith(result, "fails") ? "no" : result, 9)
        end
        println(rpad(w, 3), rpad(n, 8), join(cells))
        flush(stdout)
    end
end

function noh_row(label, cfl; kw...)
    result = outcome() do
        x, rho, u, p, ok, report = noh_case(3; N=OPTS.N, cfl, nmax=30_000, kw...)
        plateau, deficit, shock, pre = noh_metrics(x, rho, 3)
        @sprintf("%s plateau/exact %.4f  deficit %.0f%%  shock %.4f  pre-shock L1 %.2e",
                 ok ? "completes" : "stops", plateau / 64, 100deficit, shock, pre)
    end
    @printf("%-22s cfl %.2f  %s\n", label, cfl, result)
    flush(stdout)
end

function noh_part()
    println("\nspherical Noh to t = 0.6, N = $(OPTS.N), no retries")
    foreach(cfl -> noh_row("warm, t0 = 0.3", cfl), CFLS)
    foreach(cfl -> noh_row("cold, t0 = 0", cfl; t0=0.0), (0.15, CFLS...))
    foreach(cfl -> noh_row("warm, :d8", cfl; art=ArtificialProperties(detector=:d8)), CFLS)
    foreach(cfl -> noh_row("warm, :compact", cfl;
                           art=ArtificialProperties(smoother=:compact)), CFLS)
end

function retry_part()
    println("\nretries = 4, the CFL number accepted")
    control = StepControl(retries=4, validity=:permissive)
    for (r0, w, N, cfl) in ((0.1, 1, 256, 1.2), (0.1, 4, 256, 1.2), (0.03, 1, 256, 1.2),
                            (0.1, 1, 64, 0.5), (0.03, 1, 128, 0.5))
        result = outcome() do
            _, _, _, solver = origin_blast(r0, w; N, cfl, control)
            @sprintf("completes at %.3f in %d steps", solver.cfl, solver.step)
        end
        println("blast r0 = $r0, w = $w, N = $N, from cfl $cfl: $result")
        flush(stdout)
    end
    for (t0, cfl) in ((0.3, 2.0), (0.3, 2.4), (0.0, 0.8), (0.0, 1.5))
        result = outcome() do
            solver, Q = setup(noh_problem(3; N=OPTS.N, t0),
                              Numerics(; n_global=(OPTS.N, 1, 1), cfl, control))
            run!(solver, Q; tfinal=NOH_T - t0, nmax=30_000)
            x, rho = case_line_profile(solver, Q)
            plateau, = noh_metrics(x, rho, 3)
            @sprintf("completes at %.3f in %d steps, plateau/exact %.4f", solver.cfl,
                     solver.step, plateau / 64)
        end
        println("Noh from t0 = $t0, cfl $cfl: $result")
        flush(stdout)
    end
end

function constants_part()
    println("\nthe largest CFL number of the ladder below the first failure, warm start")
    ceiling(; kw...) = begin
        best = "none"
        for cfl in CFLS
            result = outcome(() -> noh_case(3; N=OPTS.N, cfl, nmax=30_000,
                                            art=ArtificialProperties(; kw...)))
            result isa String && break
            best = @sprintf("%.1f (plateau/exact %.4f)", cfl,
                            noh_metrics(result[1], result[2], 3)[1] / 64)
        end
        best
    end
    for C_beta in (0.25, 0.5, 1.0, 2.0, 4.0), detector in (:species_d8, :d8)
        println("C_beta = $C_beta, $detector: ", ceiling(; C_beta, detector))
        flush(stdout)
    end
    for C_mu in (0.002, 0.008, 0.02, 0.05)
        println("C_mu = $C_mu: ", ceiling(; C_mu))
        flush(stdout)
    end
end

# The cases are permissive, and each prints the warning of its closing state.
with_logger(SimpleLogger(devnull, Logging.Warn)) do
    "operator" in PARTS && operator_part()
    "blast" in PARTS && blast_part()
    "deposit" in PARTS && deposit_part()
    "noh" in PARTS && noh_part()
    "retries" in PARTS && retry_part()
    "constants" in PARTS && constants_part()
end
