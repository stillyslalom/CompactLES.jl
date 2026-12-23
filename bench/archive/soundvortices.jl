# How much of a resolved sound wave does the artificial bulk viscosity remove
# where it crosses vortices the grid barely resolves?
#
#   julia --project=. -t 1 bench/archive/soundvortices.jl
#   julia --project=. -t 1 bench/archive/soundvortices.jl N=48 periods=1 mach=0.3
#
# A periodic square carries a random solenoidal velocity field of root-mean-square
# Mach number `mach`, with modes from `k_min` to N/5 and an energy spectrum of
# slope -5/3, and a right-going isentropic wave of relative amplitude `amplitude`
# that spans the domain. The wave alone is recovered as half the difference of two
# runs that differ in its sign, so the pressure of the vortices drops out. The
# printed ratio is the amplitude of its fundamental after `periods` acoustic
# periods over the initial one. It exceeds one where the shear of the vortices
# feeds the wave, so a sensor's loss is read against the `C_beta = 0` row. The
# second column is the mean of β* over the plane, in units of ρcΔ.

using CompactLES, Printf, Random
using CompactLES: padded_index, script_args

function solenoidal_modes(N, k_min)
    rng = MersenneTwister(3)
    k_max = N ÷ 5
    modes = NTuple{4,Float64}[]
    for kx in -k_max:k_max, ky in 0:k_max
        k = hypot(kx, ky)
        (k_min <= k <= k_max && (ky > 0 || kx > 0)) || continue
        push!(modes, (kx, ky, k^(-(5 / 3 + 1) / 2) / k, 2π * rand(rng)))
    end
    return modes
end

# The velocity on the grid, from a stream function, scaled to `mach` (c = 1).
function solenoidal_field(N, k_min, mach)
    modes = solenoidal_modes(N, k_min)
    velocity(x, y) = begin
        u = v = 0.0
        for (kx, ky, a, phase) in modes
            s = -a * sin(2π * (kx * x + ky * y) + phase)
            u += ky * s
            v -= kx * s
        end
        (u, v)
    end
    field = [velocity((i - 1) / N, (j - 1) / N) for i in 1:N, j in 1:N]
    rms = sqrt(sum(f -> f[1]^2 + f[2]^2, field) / N^2)
    return [f .* (mach / rms) for f in field]
end

# The pressure fundamental and the mean β*/(ρcΔ) at `tfinal`.
function wave_run(art, field, amplitude, tfinal)
    N = size(field, 1)
    node(x) = mod(round(Int, x * N), N) + 1
    ic = (x, y, z) -> begin
        u, v = field[node(x), node(y)]
        q = amplitude * sin(2π * x)
        Prim(u=(u + q, v, 0.0), rho=1 + q, p=(1 + q)^1.4 / 1.4)
    end
    periodic = (PeriodicBC(), PeriodicBC())
    solver, Q = setup(
        Problem(eos=IdealSpecies("gas"; R=1.0, gamma=1.4),
                transport=ConstantTransport(mu0=0.0),
                domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                bcs=(periodic, periodic, periodic), ic=ic),
        Numerics(n_global=(N, N, 1), art=art))
    tfinal > 0 && run!(solver, Q; tfinal=tfinal)
    refresh_primitives!(solver, Q)
    pressure = sum(solver.p[padded_index(solver, i, j, 1)] * cispi(-2(i - 1) / N)
                   for i in 1:N, j in 1:N) * 2 / N^2
    beta = sum(solver.beta_art[padded_index(solver, i, j, 1)] for i in 1:N, j in 1:N) / N
    return pressure, beta
end

function main()
    p = script_args(ARGS, (N=64, periods=2.0, mach=0.3, amplitude=0.01,
                           k_min=3))
    field = solenoidal_field(p.N, p.k_min, p.mach)
    @printf("N = %d, %g periods, Mach %g\n", p.N, p.periods, p.mach)
    @printf("%-22s %-15s %s\n", "beta_sensor", "amplitude ratio", "mean beta*/(rho c h)")
    for (label, art) in ((":strain", ArtificialProperties()),
                         (":gated_strain", ArtificialProperties(beta_sensor=:gated_strain)),
                         (":dilatation", ArtificialProperties(beta_sensor=:dilatation)),
                         (":ungated_dilatation",
                          ArtificialProperties(beta_sensor=:ungated_dilatation)),
                         ("C_beta = 0", ArtificialProperties(C_beta=0.0)))
        wave(t) = begin
            plus, beta = wave_run(art, field, p.amplitude, t)
            minus, _ = wave_run(art, field, -p.amplitude, t)
            abs(plus - minus) / 2, beta
        end
        start, _ = wave(0.0)
        final, beta = wave(p.periods)
        @printf("%-22s %-15.4f %.4f\n", label, final / start, beta)
        flush(stdout)
    end
end

main()
