# The two-dimensional checks of the incompressible solver
# (src/solver/incompressible.jl).
#
#   part=order   The Taylor–Green vortex, an exact solution whose convective
#                term is a pure gradient, periodic on [0, 2π)² and between
#                slip walls on [0, π]², at N = 16, 32, 64 to t = 1: the
#                velocity and pressure errors and their orders, the
#                conjugate-gradient iterations per stage, and the divergence.
#   part=energy  The work of the projected inviscid right-hand side on the
#                kinetic energy relative to ‖u‖ ‖P N‖, and the energy change
#                over 50 steps at cfl 0.5, under both convective forms, on a
#                periodic plane, a slip box, a no-slip box and a 3-D box with
#                slip walls in z.
#   part=walls   Between no-slip walls: plane Poiseuille flow from rest to
#                t = 1 at ν = 1 under a unit body force, and a manufactured
#                steady flow in a unit box at ν = 0.05 to t = 0.5, whose
#                pressure cos πx cos πy has a gradient along every wall: the
#                velocity errors and orders, the pressure error, the largest
#                wall velocity, the divergence and the iterations per stage.
#
# Run from the checkout root:
#   julia --project=. -t 1 bench/archive/incompressible_checks.jl part=order
#   julia --project=. -t 1 bench/archive/incompressible_checks.jl part=energy
#   julia --project=. -t 1 bench/archive/incompressible_checks.jl part=walls
#
# Keys: part (order), convection (skew; the order part's form), rtol (1e-12).

using CompactLES, MPI, Printf

const DEFAULTS = (part="order", convection=:skew, rtol=1e-12)
const C = CompactLES.Incompressible

function tgv(N; walls, convection, rtol, nu=0.1, t_end=1.0, cfl=0.2)
    L = walls ? π : 2π
    n = walls ? N + 1 : N
    s = C.IncompressibleSolver((n, n, 1); lengths=(L, L, 1.0),
                               periodic=(!walls, !walls, true), nu=nu,
                               convection=convection, rtol=rtol)
    C.set_velocity!(s, (x, y, z) -> (sin(x) * cos(y), -cos(x) * sin(y), 0.0))
    C.run!(s; t_end=t_end, cfl=cfl)
    F = exp(-2nu * s.t)
    err = 0.0
    for i in (1, 2), I in C.interior(s.decomp)
        x = C._position(s, I, i)
        x[i] > L - s.h[i] / 4 && continue          # the slot above a closed end
        exact = i == 1 ? sin(x[1]) * cos(x[2]) * F : -cos(x[1]) * sin(x[2]) * F
        err = max(err, abs(s.U[i][I] - exact))
    end
    C._momentum!(s, s.t)
    C._project!(s, s.R)
    perr = 0.0
    for I in C.interior(s.decomp)
        x, y, _ = C._position(s, I, 0)
        perr = max(perr, abs(s.phi[I] - (cos(2x) + cos(2y)) * F^2 / 4))
    end
    return (; err, perr, its=s.total_iterations / (5s.step), div=C.max_divergence(s))
end

function order(opt)
    for walls in (false, true)
        println(walls ? "slip-wall box [0, π]²" : "periodic [0, 2π)²")
        prev = nothing
        for N in (16, 32, 64)
            r = tgv(N; walls, convection=opt.convection, rtol=opt.rtol)
            ou = prev === nothing ? NaN : log2(prev.err / r.err)
            op = prev === nothing ? NaN : log2(prev.perr / r.perr)
            @printf("  N = %3d  u %.3e (%.2f)  p %.3e (%.2f)  CG/stage %.1f  div %.1e\n",
                    N, r.err, ou, r.perr, op, r.its, r.div)
            prev = r
        end
    end
end

u2(x, y, z) = (sin(x) * cos(y) + 0.3 * sin(2y + 0.4) * cos(x),
               -cos(x) * sin(y) + 0.2 * cos(3x - 1), 0.0)
u3(x, y, z) = (sin(x) * cos(y) * cos(z) + 0.2 * sin(y + 2z), -cos(x) * sin(y) * cos(z),
               0.3 * cos(x - y) * sin(z))

function energy(opt)
    cases = (("periodic 32²", (32, 32, 1), (true, true, true), (2π, 2π, 1.0), u2, :slip),
             ("slip box 33²", (33, 33, 1), (false, false, true), (π, π, 1.0), u2, :slip),
             ("no-slip box 33²", (33, 33, 1), (false, false, true), (π, π, 1.0), u2,
              :noslip),
             ("3-D slip z 16²×17", (16, 16, 17), (true, true, false), (2π, 2π, π), u3,
              :slip))
    for (label, n, periodic, lengths, u, walls) in cases, form in (:skew, :divergence)
        s = C.IncompressibleSolver(n; lengths, periodic, walls, convection=form,
                                   rtol=opt.rtol)
        C.set_velocity!(s, u)
        C._momentum!(s, 0.0)
        C._project!(s, s.R)
        dot(f, g) = sum(C._component_dot(s, i, f[i], g[i]) for i in s.dims)
        work = dot(s.U, s.R) / sqrt(dot(s.U, s.U) * dot(s.R, s.R))
        K0 = C.kinetic_energy(s)
        C.run!(s; t_end=100.0, cfl=0.5, nmax=50)
        @printf("%-20s %-10s  work %+.2e  K/K0 - 1 after 50 steps %+.2e\n", label, form,
                work, C.kinetic_energy(s) / K0 - 1)
    end
end

# The largest tangential velocity on the walls of a planar run, the entries of
# the dummy midpoint slots included, which are zero.
function wall_velocity(s)
    worst = 0.0
    for i in (1, 2)
        d = 3 - i
        s.decomp.periodic[d] && continue
        for I in C.interior(s.decomp)
            I[d] - s.decomp.n_halo_d[d] in (1, s.n_global[d]) &&
                (worst = max(worst, abs(s.U[i][I])))
        end
    end
    return worst
end

box_u(x, y) = π * sinpi(x)^2 * sinpi(2y)
box_v(x, y) = -box_u(y, x)

# The steady force of the box flow, (u·∇)u + ∇p − ν∇²u, of component 1. The
# flow is antisymmetric under exchange of the axes, (u, v)(x, y) =
# −(v, u)(y, x), and the pressure symmetric, so component 2 is the same
# expression with the axes exchanged and the viscous term reversed.
box_force(i, x, y, nu) = i == 1 ? box_force(x, y, nu) : box_force(y, x, -nu)
function box_force(x, y, nu)
    u, v = box_u(x, y), box_v(x, y)
    ux = π^2 * sinpi(2x) * sinpi(2y)
    uy = 2π^2 * sinpi(x)^2 * cospi(2y)
    lap = 2π^3 * cospi(2x) * sinpi(2y) - 4π^3 * sinpi(x)^2 * sinpi(2y)
    return u * ux + v * uy - π * sinpi(x) * cospi(y) - nu * lap
end

function walls(opt)
    report(label, n, s, err, prev, perr) =
        @printf("  %-11s N = %3d  u %.3e (%.2f)  p %.2e  wall %.1e  div %.1e  CG/stage %.1f\n",
                label, n - 1, err, prev === nothing ? NaN : log2(prev / err), perr,
                wall_velocity(s), C.max_divergence(s), s.total_iterations / (5s.step))
    prev = nothing
    for n in (9, 17, 33)
        s = C.IncompressibleSolver((8, n, 1); lengths=(1.0, 1.0, 1.0), nu=1.0,
                                   periodic=(true, false, true), walls=:noslip,
                                   forcing=(i, x, y, z, t) -> i == 1 ? 1.0 : 0.0)
        C.set_velocity!(s, (x, y, z) -> (0.0, 0.0, 0.0))
        C.run!(s; t_end=1.0, cfl=1.0)
        err = maximum(abs(s.U[1][I] - (y = C._position(s, I, 1)[2]; y * (1 - y) / 2))
                      for I in C.interior(s.decomp))
        report("Poiseuille", n, s, err, prev, NaN)
        prev = err
    end
    prev = nothing
    nu = 0.05
    for n in (17, 33, 65)
        s = C.IncompressibleSolver((n, n, 1); lengths=(1.0, 1.0, 1.0), nu=nu,
                                   periodic=(false, false, true), walls=:noslip,
                                   forcing=(i, x, y, z, t) ->
                                       i == 3 ? 0.0 : box_force(i, x, y, nu))
        C.set_velocity!(s, (x, y, z) -> (box_u(x, y), box_v(x, y), 0.0))
        C.run!(s; t_end=0.5, cfl=0.9)
        err = perr = 0.0
        for I in C.interior(s.decomp)
            x, y, _ = C._position(s, I, 1)
            x < 1 && (err = max(err, abs(s.U[1][I] - box_u(x, y))))
            x, y, _ = C._position(s, I, 0)
            perr = max(perr, abs(s.phi[I] - cospi(x) * cospi(y)))
        end
        report("box", n, s, err, prev, perr)
        prev = err
    end
end

function main(opt)
    opt.part == "order" ? order(opt) :
    opt.part == "energy" ? energy(opt) :
    opt.part == "walls" ? walls(opt) :
    throw(ArgumentError("part must be order, energy or walls, not $(opt.part)"))
end

const _opt = CompactLES.script_args(ARGS, DEFAULTS)
mpi_main(() -> main(_opt))
