# A Spitzer conduction front under the implicit conduction of
# src/solver/imex.jl: where the lagged conductivity of the outer iteration
# converges, and how many attempts an interval takes when it does not at
# first. The line [0, 1] between slip walls holds a γ = 5/3 gas at uniform
# density and rest, T falling from 1 to `ratio` through a tanh of `width`
# cells at x = 0.3, κ = k0 T^{5/2}, with the default step rule, no retries and
# the acoustic limit at the default cfl. Each row reports whether the run
# reached t = 0.01, the steps, and the accepted and rejected attempts.
#
#   julia --project=. -t 1 bench/archive/conductionfront.jl [n=128] [rule=error]

using CompactLES, Printf

const CL = CompactLES
const OPT = CL.script_args(ARGS, (n = 128, rule = "error"))

struct Spitzer <: CL.AbstractTransport{Float64}
    k0::Float64
end
CL.transport_coefficients(tr::Spitzer, eos, T_ion, rho, cp, Y::NTuple{N}) where {N} =
    (mu=0.0, kappa=tr.k0 * T_ion^2.5, D=ntuple(_ -> 0.0, N))
CL.transport_at(tr::Spitzer, eos, T_ion, rho, cp, Y, I) =
    (mu=0.0, kappa=tr.k0 * T_ion[I]^2.5, D=CL.UniformDiffusivity(0.0))

function front(ratio, k0, width)
    n = OPT.n
    periodic = (PeriodicBC(), PeriodicBC())
    T0(x) = ratio + (1 - ratio) * (1 - tanh((x - 0.3) * (n - 1) / width)) / 2
    solver, Q = setup(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                bcs=((SlipWallBC(), SlipWallBC()), periodic, periodic),
                eos=IdealSpecies("gas"; R=1.0, gamma=5 / 3), transport=Spitzer(k0),
                ic=(x, y, z) -> Prim(rho=1.0, p=T0(x))),
        Numerics(n_global=(n, 1, 1),
                 implicit=ImplicitConduction(step_rule=Symbol(OPT.rule))))
    outcome = try
        run!(solver, Q; tfinal=0.01)
        "completes"
    catch e
        e isa SolverFailure || rethrow()
        "fails at t = $(round(e.t; sigdigits=2))"
    end
    integ = solver.implicit
    @printf("%-6g %-5g %-6g %5d  %4d / %-4d  %s\n", ratio, k0, width, solver.step,
            integ.accepted, integ.rejected, outcome)
end

function main()
    println("ratio  k0    width  steps  accepted / rejected")
    for (ratio, k0, width) in ((0.5, 1.0, 1), (0.5, 10.0, 1), (0.1, 1.0, 1),
                               (0.1, 10.0, 1), (0.01, 0.1, 1), (0.01, 1.0, 1),
                               (0.01, 1.0, 3), (0.01, 10.0, 6))
        front(ratio, k0, width)
    end
end

main()
