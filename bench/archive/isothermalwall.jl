# Heat loss to the isothermal walls of a two-dimensional viscous shock tube under
# three continuations of the internal energy behind the κ* sensor.
#
#   julia --project=. -t 1 bench/archive/isothermalwall.jl                      # both parts
#   julia --project=. -t 1 bench/archive/isothermalwall.jl part=loss case=1 N=49,97
#   julia --project=. -t 1 bench/archive/isothermalwall.jl part=tube
#
# The tube is 1 × 1/2 with isothermal no-slip walls at both ends and on the lower
# side and a slip wall on the upper one. A diaphragm at x = 1/2 separates gas at
# density 1.2 from gas at `ratio` times it, both at the temperature 1/1.4 (R = 1,
# γ = 1.4, Pr = 0.73). The incident shock leaves a boundary layer on the lower wall
# and reflects from the right end into it.
#
#   odd     the sensor of the code: the temperature is odd about the wall's and the
#           composition even
#   even    the internal energy mirrored evenly, which reads the wall-normal
#           temperature gradient as a cusp. The hook that writes the ghost values is
#           overridden here to obtain it, so this form runs last
#   off     C_kappa = 0 with the other artificial properties on
#
# Parts:
#
#   loss    cases of moderate pressure ratio, in which every state stays
#           admissible: the fraction of the initial total energy lost through the
#           walls by t = 0.5, by form and node count along the tube
#   tube    a pressure ratio of 100 at coarse resolution, to t = 0.6: whether the
#           run completes under the default error policy with the state checked
#           after every step, and the time it stops

using CompactLES, Printf
using CompactLES: script_args

const OPTS = script_args(ARGS, (part = "loss,tube", case = "1,2,3", N = "49,97,161",
                                forms = "odd,off,even"))
const PER = PeriodicBC()

# (pressure ratio, viscosity, wall temperature)
const LOSS_CASES = ((10.0, 3e-3, 0.35), (10.0, 3e-3, 0.714), (4.0, 2e-3, 0.714))
# (nodes, viscosity, wall temperature) at a pressure ratio of 100
const TUBE_CASES = ((65, 1e-3, 0.714), (81, 3e-3, 0.714), (97, 1e-3, 0.35),
                    (97, 3e-3, 0.714), (97, 4e-3, 0.714))

function shock_tube(N; ratio, mu, Twall, form, tfinal)
    art = form == "off" ? ArtificialProperties(C_kappa=0.0) : ArtificialProperties()
    wall = NoSlipWallBC(Twall=Twall)
    solver, Q = setup(
        Problem(domain=((0.0, 1.0), (0.0, 0.5), (0.0, 1.0)),
                transport=ConstantTransport(mu0=mu, Pr=0.73),
                bcs=((wall, wall), (wall, SlipWallBC()), (PER, PER)),
                ic=(x, y, z) -> begin
                    rho = 1.2 * (1 + (ratio - 1) * 0.5 * (1 - tanh((x - 0.5) / 0.03)))
                    Prim(rho=rho, p=rho / 1.4)
                end),
        Numerics(n_global=(N, (N + 1) ÷ 2, 1), art=art,
                 control=StepControl(validity_interval=1)))
    energy(Q) = volume_integral(solver, parent(Q)[:, :, :, end])
    before = energy(Q)
    outcome = try
        run!(solver, Q; tfinal=tfinal, nmax=30_000)
        "completed"
    catch err
        err isa SolverFailure || rethrow()
        "failed"
    end
    return (; outcome, t=solver.t, steps=solver.step, loss=(before - energy(Q)) / before)
end

function loss_part(form, cases, Ns)
    for (ratio, mu, Twall) in cases, N in Ns
        r = shock_tube(N; ratio, mu, Twall, form, tfinal=0.5)
        @printf("loss  ratio %-4g mu %.0e Twall %.3f  %-5s N = %-4d %-9s steps %-5d %.3e\n",
                ratio, mu, Twall, form, N, r.outcome, r.steps, r.loss)
        flush(stdout)
    end
end

function tube_part(form)
    form == "off" && return
    for (N, mu, Twall) in TUBE_CASES
        r = shock_tube(N; ratio=100.0, mu, Twall, form, tfinal=0.6)
        @printf("tube  mu %.0e Twall %.3f  %-5s N = %-4d %-9s t = %.3f\n", mu, Twall, form,
                N, r.outcome, r.t)
        flush(stdout)
    end
end

function main()
    parts = split(OPTS.part, ',')
    cases = LOSS_CASES[parse.(Int, split(string(OPTS.case), ','))]
    Ns = parse.(Int, split(string(OPTS.N), ','))
    for form in sort(split(OPTS.forms, ','); by = ==("even"))
        form == "even" && @eval CompactLES _fill_energy_ghosts!(::NoSlipWallBC, work) = false
        "loss" in parts && Base.invokelatest(loss_part, form, cases, Ns)
        "tube" in parts && Base.invokelatest(tube_part, form)
    end
end

main()
