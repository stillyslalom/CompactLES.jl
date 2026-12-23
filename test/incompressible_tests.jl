# The incompressible solver (src/solver/incompressible.jl) on the two-dimensional
# Taylor–Green vortex, an exact solution whose convective term is a pure
# gradient: the velocity decays as exp(−2νt) and the kinematic pressure is
# (cos 2x + cos 2y) exp(−4νt)/4. Periodic on [0, 2π)², and between slip walls
# on [0, π]², where the walls are symmetry planes of the solution and the run
# reproduces the periodic one at twice the points. The decomposed run against
# the undivided one is the "incompressible" phase of mpi_tests.jl.
#
# Serial. Included by runtests.jl, and runnable on its own:
#
#   julia --project=. test/incompressible_tests.jl

if !@isdefined(CL)
    using MPI
    MPI.Init(threadlevel=:funneled)
    using CompactLES
    using Test
    const CL = CompactLES
end
const INC = CL.Incompressible

function incompressible_tgv(N; walls=false, nu=0.1, t_end=0.5, cfl=0.2)
    L = walls ? π : 2π
    n = walls ? N + 1 : N
    s = INC.IncompressibleSolver((n, n, 1); lengths=(L, L, 1.0),
                                 periodic=(!walls, !walls, true), nu=nu,
                                 comm=MPI.COMM_SELF)
    INC.set_velocity!(s, (x, y, z) -> (sin(x) * cos(y), -cos(x) * sin(y), 0.0))
    CL.run!(s; t_end=t_end, cfl=cfl)
    F = exp(-2nu * s.t)
    err = 0.0
    for i in (1, 2), I in CL.interior(s.decomp)
        x = INC._position(s, I, i)
        x[i] > L - s.h[i] / 4 && continue          # the slot above a closed end
        exact = i == 1 ? sin(x[1]) * cos(x[2]) * F : -cos(x[1]) * sin(x[2]) * F
        err = max(err, abs(s.U[i][I] - exact))
    end
    # The pressure at t from the projection of the right-hand side there.
    INC._momentum!(s, s.t)
    INC._project!(s, s.R)
    perr = 0.0
    for I in CL.interior(s.decomp)
        x, y, _ = INC._position(s, I, 0)
        perr = max(perr, abs(s.phi[I] - (cos(2x) + cos(2y)) * F^2 / 4))
    end
    return (; s, err, perr)
end

@testset "incompressible solver: Taylor–Green" begin
    coarse = incompressible_tgv(16)
    fine = incompressible_tgv(32)
    order = log2(coarse.err / fine.err)
    porder = log2(coarse.perr / fine.perr)
    @test 5.8 < order < 6.3
    @test 5.8 < porder < 6.3
    @test INC.max_divergence(fine.s) < 1e-12
    # The convective term does no work on this flow, so over a short step
    # the energy falls at the discrete viscous rate, to the relative change
    # 2ν dt of that rate over the step.
    s = fine.s
    K0 = INC.kinetic_energy(s)
    rate = INC.viscous_dissipation(s)
    dt = 1e-5
    CL.step!(s, dt)
    @test abs((K0 - INC.kinetic_energy(s)) / dt - rate) < 1e-5 * rate

    # Slip walls on [0, π]² are symmetry planes of the vortex: N intervals
    # there reproduce 2N periodic points.
    box = incompressible_tgv(16; walls=true)
    @test abs(box.err - fine.err) < 1e-3 * fine.err
    @test INC.max_divergence(box.s) < 1e-12

    # A no-slip box is not a Taylor–Green solution: the projection holds the
    # divergence at the solve tolerance and the tangential velocity on the
    # walls at zero, and the unforced flow loses energy at every step.
    s = INC.IncompressibleSolver((17, 17, 1); lengths=(π, π, 1.0),
                                 periodic=(false, false, true), nu=0.1,
                                 walls=:noslip, comm=MPI.COMM_SELF)
    INC.set_velocity!(s, (x, y, z) -> (sin(x) * cos(y), -cos(x) * sin(y), 0.0))
    energy = [INC.kinetic_energy(s)]
    CL.run!(s; t_end=0.2, cfl=0.2, callback=s -> push!(energy, INC.kinetic_energy(s)))
    @test INC.max_divergence(s) < 1e-11
    @test all(<(0), diff(energy))
    o1, o2, o3 = s.decomp.n_halo_d
    @test all(iszero, view(s.U[1], :, [o2 + 1, o2 + 17], o3 + 1))
    @test all(iszero, view(s.U[2], [o1 + 1, o1 + 17], :, o3 + 1))

    # Plane Poiseuille flow from rest under a unit body force: the wall stays
    # at zero, and the steady profile y(1 − y)/2 is approached at second order.
    errs = map((9, 17)) do n
        s = INC.IncompressibleSolver((8, n, 1); lengths=(1.0, 1.0, 1.0), nu=1.0,
                                     periodic=(true, false, true), walls=:noslip,
                                     forcing=(i, x, y, z, t) -> i == 1 ? 1.0 : 0.0,
                                     comm=MPI.COMM_SELF)
        INC.set_velocity!(s, (x, y, z) -> (0.0, 0.0, 0.0))
        CL.run!(s; t_end=1.0, cfl=1.0)
        o1, o2, o3 = s.decomp.n_halo_d
        profile = view(s.U[1], o1 + 1, o2+1:o2+n, o3 + 1)
        @test profile[1] == 0 && profile[n] == 0
        maximum(abs, profile .- [y * (1 - y) / 2 for y in range(0, 1; length=n)])
    end
    @test errs[1] < 1.5e-3
    @test 3.5 < errs[1] / errs[2] < 4.5

    # The skew-symmetric convective term does no work on the discrete kinetic
    # energy, periodic and between slip walls, where the divergence form does.
    u(x, y, z) = (sin(x) * cos(y) + 0.3 * sin(2y + 0.4) * cos(x),
                  -cos(x) * sin(y) + 0.2 * cos(3x - 1), 0.0)
    for (periodic, n, L) in ((true, 32, 2π), (false, 33, π)), form in (:skew, :divergence)
        s = INC.IncompressibleSolver((n, n, 1); lengths=(L, L, 1.0),
                                     periodic=(periodic, periodic, true),
                                     convection=form, comm=MPI.COMM_SELF)
        INC.set_velocity!(s, u)
        CL.run!(s; t_end=10.0, cfl=0.5, nmax=10)
        INC._momentum!(s, s.t)
        INC._project!(s, s.R)
        dot(f, g) = sum(INC._component_dot(s, i, f[i], g[i]) for i in s.dims)
        work = abs(dot(s.U, s.R)) / sqrt(dot(s.U, s.U) * dot(s.R, s.R))
        form === :skew ? (@test work < 1e-12) : (@test work > 1e-8)
    end

    # Ten steps of 0.1 accumulate to a rounding short of 1: the last one is
    # stretched onto the endpoint rather than followed by a step of 1e-16,
    # which would leave the pressure round-off.
    s = INC.IncompressibleSolver((16, 16, 1); lengths=(2π, 2π, 1.0), nu=0.1,
                                 comm=MPI.COMM_SELF)
    vortex(x, y, z) = (sin(x) * cos(y), -cos(x) * sin(y), 0.0)
    INC.set_velocity!(s, vortex)
    CL.run!(s; t_end=1.0, dt=0.1)
    @test s.step == 10 && s.t == 1.0
    @test maximum(abs(s.phi[I] - (cos(2x) + cos(2y)) * exp(-0.4) / 4)
                  for I in CL.interior(s.decomp)
                  for (x, y, _) in (INC._position(s, I, 0),)) < 1e-3

    # The default pressure tolerance is one the element type reaches. Between
    # closed walls it is reached only because the round-off sum of the residual,
    # which the singular operator cannot reduce, is removed in every iteration.
    single(n; kwargs...) = INC.set_velocity!(
        INC.IncompressibleSolver((n, n, 1); nu=0.1, T=Float32,
                                 comm=MPI.COMM_SELF, kwargs...), vortex)
    for n in (16, 64)
        s = single(n)
        for _ in 1:4
            CL.step!(s, 0.01)
        end
        @test INC.max_divergence(s) < 1e-4
    end
    s = single(17; lengths=(π, π, 1.0), periodic=(false, false, true), walls=:noslip)
    CL.step!(s, 0.01)
    @test INC.max_divergence(s) < 1e-5
    # A zero tolerance runs the solve into breakdown, where the curvature
    # vanishes and the iteration ends with its last finite residual.
    message = try
        CL.step!(single(16; rtol=0), 0.01)
        ""
    catch err
        sprint(showerror, err)
    end
    @test occursin("Float32", message) && !occursin("NaN", message)

    @test_throws ArgumentError INC.IncompressibleSolver((16, 1, 1); comm=MPI.COMM_SELF)
    @test_throws ArgumentError INC.IncompressibleSolver((16, 16, 1); walls=:open,
                                                        comm=MPI.COMM_SELF)
    @test_throws ArgumentError INC.IncompressibleSolver((16, 16, 1); convection=:rotational,
                                                        comm=MPI.COMM_SELF)
end
