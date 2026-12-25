# The positivity limiter of `Numerics(positivity_limiter = true)`: the face
# form of the divergence it rests on, a run it never acts in (bitwise the
# unlimited run), a strong shock in one dimension that it keeps admissible, an
# expansion far below the initial internal energy that it leaves alone, the
# shares of a cold stream's cells beside hot gas, a shock reflected by two
# walls, the CFL number at which its first-order bound fails, a mixture, a
# viscous isothermal wall, and the bound it takes from the state of the first
# `run!` and keeps in later ones; on the radial lines folded at the cylindrical axis and the spherical
# origin, the face form with the fold's face value, a run it never acts in, a
# blast it keeps admissible while conserving, and the Noh implosions under
# strict validity; on same-level patches and on refined levels, under either
# interface flux (`:ghost` under `limited_ghost`), a run it never acts in and a
# strong shock it keeps admissible (the planar Noh too, on four patches and in
# Float32 on one, whose cold gas takes the floor of the bound on ρe), there
# with the shell's admissible fallback on subcycled tiles, and on tiles at the
# cylindrical axis and the r-z corner, a run it never acts in and the strong
# shocks, there with the admissible fallback of a regrid's fill on regridded
# tiles under :ghost; the face values of an open interface end on a smooth
# field, the interface flux setup takes, and a tile too short for its face
# form, refused at setup and left out by a regrid. The rejected configurations
# are in capability_tests.jl, the decomposed run in the MPI suite's "positivity
# limiter" phase.
#
# Serial. Included by runtests.jl, and runnable on its own:
#
#   julia --project=. test/positivity_tests.jl

if !@isdefined(CL)
    using MPI
    MPI.Init(threadlevel=:funneled)
    @isdefined(build_solver) || include(joinpath(@__DIR__, "build_solver.jl"))
    using CompactLES
    using Test
    using Printf
    const CL = CompactLES
    include(joinpath(@__DIR__, "references.jl"))
    include(joinpath(@__DIR__, "cases.jl"))
end

const POS_GAS = IdealSpecies("gas"; gamma=1.4, R=1.0)

# A closed line's points with ρ ≤ 0 or ρe ≤ 0, counted after every step.
function pos_bad_points(solver, Q; tfinal, nmax=typemax(Int))
    bad = Ref(0)
    count_bad = (s, q) -> (r = state_report(s, q);
                           bad[] += r.negative_density + r.inadmissible; nothing)
    run!(solver, Q; tfinal, nmax, callback=count_bad)
    return bad[]
end

# A radial line of the unit interval folded at r = 0: the spherical origin
# (θ at π/2) or the cylindrical axis, a slip wall outside.
function pos_radial(metric; N, ic=(r, a, b) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                                    p=1 + 1e-2 * exp(-20r^2)),
                    kw...)
    sphere = metric isa SphericalMetric
    prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0), metric=metric,
                   domain=((0.0, 1.0), sphere ? (π / 2, π / 2 + 1) : (0.0, 1.0),
                           (0.0, 1.0)),
                   bcs=((sphere ? OriginBC() : AxisBC(), SlipWallBC()), per3[2], per3[3]),
                   ic=ic)
    return setup(prob, Numerics(; n_global=(N, 1, 1), kw...))
end

# The r-z plane over the unit square, folded at the axis and by a symmetry
# plane at z = 0, slip walls outside.
function pos_rz(; N, ic, kw...)
    prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                   metric=CylindricalMetric(), domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                   bcs=((AxisBC(), SlipWallBC()), per3[2], (SymmetryPlaneBC(), SlipWallBC())),
                   ic=ic)
    return setup(prob, Numerics(; n_global=(N, 1, N), kw...))
end

# The fold's face value of the running sum of `div`, the divergence of `f`
# with parity σ, as a stage takes it.
function pos_fold_face(lim, f, div, σ, halo)
    anchor = zeros(1, 1, 1)
    CL._limiter_anchor_point!(anchor, f, div, lim.weight_set.weights[1], 0.0, 1.0, 1, 1, false,
                              true, σ, 0, lim.weight_set.deriv_lhs, lim.weight_set.deriv_rhs,
                              halo..., 1, 1, 1)
    return anchor[1]
end

# The interface settings of a limited run that keeps `:ghost` at its patch and
# level interfaces when `flux` is `:ghost` (`limited_ghost`, off by default).
kept(flux) = PatchInterfaces(flux=flux, limited_ghost=true)

# The interface settings of a bitwise comparison between a limited run and an
# unlimited one: the conservative coarse-fine coupling is not taken under the
# limiter, so the unlimited run is built without it.
uncorrected(flux) = PatchInterfaces(kept(flux); conservative=false)

# The interface flux and whether the level subcycles, for the strong shocks
# on refined levels: the closure rows at the global step and subcycled, the
# ghost flux subcycled. `limited_ghost` is off by default, and the
# ghost flux at the global step is held by the bitwise testsets, which run
# every combination, and by the regridded Noh tiles.
const GHOST_FLUX_CASES = ((:closure, false), (:closure, true), (:ghost, true))

# A deterministic field in [−½, ½), from a linear congruential generator.
function pos_noise(N)
    s = UInt64(0x9e3779b97f4a7c15)
    return [(s = s * 0x5851f42d4c957f2d + 0x14057b7ef767814f; (s >> 11) / 2.0^53 - 0.5)
            for _ in 1:N]
end

@testset "positivity limiter" begin
    @testset "face weights of the divergence" begin
        # Σ_i W_i (D f)_i = f_N − f_1 on every closed line and 0 on every
        # periodic one, for each direction's plan and a random f.
        bcs = ((SlipWallBC(), SlipWallBC()), (PeriodicBC(), PeriodicBC()),
               (NoSlipWallBC(), NoSlipWallBC()))
        for deriv in (lele_d1_6(), lele_d1_8(), lele_d1_6(closures=:brady_livescu))
            s = build_solver(
                Problem(domain=((0.0, 1.0), (0.0, 0.3), (0.0, 1.1)), bcs=bcs, eos=POS_GAS,
                        ic=nothing),
                Numerics(n_global=(56, 16, 52), deriv=deriv, positivity_limiter=true))
            lim = only(getfield(s, :positivity).limiters)
            dec = s.decomp
            o = dec.n_halo_d
            f = similar(s.tmp_a)
            f .= sin.(LinearIndices(f)) .* 0.5
            out = zero(f)
            worst = 0.0
            for d in 1:3
                CL.exchange_dim!(f, dec, d)
                CL.div_along!(out, f, s, d, 1)
                n = dec.n_local[d]
                nA, nB = CL._transverse(dec.n_local, d)
                for b in 1:nB, a in 1:nA
                    node(p) = CL._line_node(d, p, a, b, o...)
                    S = sum(lim.weight_set.weights[d][p+o[d]] * out[node(p)] for p in 1:n)
                    ref = dec.periodic[d] ? 0.0 : f[node(n)] - f[node(1)]
                    worst = max(worst, abs(S - ref))
                end
            end
            @test worst < 1e-12
            @test all(>(0), lim.weight_set.weights[1]) && all(>(0), lim.weight_set.weights[3])
        end
        # The wall node's weight under the default closure rows, which sets
        # the first-order bound there.
        W1 = getfield(build_solver(
            Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                    bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]), eos=POS_GAS,
                    ic=nothing),
            Numerics(n_global=(48, 1, 1), positivity_limiter=true)),
                      :positivity).limiters[1].weight_set.weights[1]
        @test W1[5] * 47 ≈ 0.2149 atol = 1e-4
    end

    @testset "a run it never acts in is the unlimited run" begin
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=1e-4),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                       bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]),
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.1, 0.0),
                                            p=1 + 1e-2 * exp(-((x - 0.3)^2 +
                                                                (y - 0.5)^2) / 0.01)))
        runs = map((false, true)) do on
            s, Q = setup(prob, Numerics(n_global=(48, 40, 1), positivity_limiter=on,
                                        art=ArtificialProperties(enabled=true)))
            run!(s, Q; tfinal=1.0, nmax=40)
            (s, Q)
        end
        (s0, Q0), (s1, Q1) = runs
        counts = CL.positivity_counts(s1)
        @test counts.stage_faces > 0 && counts.filter_faces > 0
        @test counts.stage_limited == 0 && counts.filter_limited == 0
        @test s0.step == s1.step && s0.t == s1.t
        @test parent(Q0) == parent(Q1)
    end

    @testset "a strong shock in one dimension stays admissible" begin
        # Woodward–Colella at a quarter of the battery's resolution: the
        # unlimited run leaves points with ρe ≤ 0 ahead of the fronts, the
        # limited one none, at the same closing density profile.
        N = 200
        h = 1.0 / (N - 1)
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, h), (0.0, h)),
                       bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]),
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                            p=1000 * (1 - tanh_blend(x, 0.1, 2h)) +
                              0.01 * (tanh_blend(x, 0.1, 2h) - tanh_blend(x, 0.9, 2h)) +
                              100 * tanh_blend(x, 0.9, 2h)))
        results = map((false, true)) do on
            s, Q = setup(prob, Numerics(n_global=(N, 1, 1), cfl=0.3,
                                        art=ArtificialProperties(enabled=true),
                                        filter=StateFilter(compact_filter(); cfl=0.35),
                                        control=StepControl(validity=:permissive),
                                        positivity_limiter=on))
            bad = Ref(0)
            coldest = Ref(Inf)
            run!(s, Q; tfinal=WC_T, callback=(s, q) -> begin
                r = state_report(s, q)
                bad[] += r.negative_density + r.inadmissible
                x, ρ, u, p = case_line_profile(s, q)
                coldest[] = min(coldest[], minimum(p) / 0.4)
                nothing
            end)
            (s, coldest[], bad[], case_line_profile(s, Q)[2])
        end
        (s0, _, bad0, ρ0), (s1, coldest, bad1, ρ1) = results
        @test bad0 > 0
        @test bad1 == 0
        @test s1.t == s0.t
        counts = CL.positivity_counts(s1)
        @test counts.stage_limited > 0 && counts.filter_limited > 0
        # The limiter acts ahead of the fronts; the profile moves little.
        @test sum(abs, ρ1 .- ρ0) / sum(abs, ρ0) < 0.02
        lim = only(getfield(s1, :positivity).limiters)
        @test lim.eps_rho ≈ 0.01 && lim.eps_e ≈ 0.01 * 0.01 / 0.4
        # A limited write is brought to the ρe the first-order flux gives, not
        # to a fraction of the cell's own, which repeated writes would take to
        # round-off of E and the artificial conductivity into the step.
        @test coldest > 1e-4 * lim.eps_e
        @test s1.step < 1.05 * s0.step
    end

    @testset "a uniform expansion far below the initial ρe is left alone" begin
        # u = H (x − ½) at uniform pressure keeps its form: every density
        # falls by a = 1 + H t and the pressure by a^γ, here to 1/117 of the
        # initial one, below the run's ε. The high-order flux resolves it, and
        # a bound of ε, or of the first-order flux's own ρe, would blend the
        # whole line toward that flux and heat it.
        H = 20.0
        a = 30.0
        h = 1 / 99
        ρ0(ξ) = 1 + 2 * exp(-(ξ / 0.15)^2)
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, h), (0.0, h)),
                       bcs=((ExtrapolationBC(), ExtrapolationBC()), per3[2], per3[3]),
                       ic=(x, y, z) -> Prim(rho=ρ0(x - 0.5), u=(H * (x - 0.5), 0.0, 0.0),
                                            p=1.0))
        s, Q = setup(prob, Numerics(n_global=(100, 1, 1), cfl=0.3,
                                    art=ArtificialProperties(enabled=true),
                                    positivity_limiter=true))
        run!(s, Q; tfinal=(a - 1) / H)
        x, ρ, u, p = case_line_profile(s, Q)
        @test maximum(p) / 0.4 < only(getfield(s, :positivity).limiters).eps_e
        exact = ρ0.((x .- 0.5) ./ a) ./ a
        @test sum(abs, ρ .- exact) / sum(exact) < 2e-3
        @test maximum(abs, p .* a^1.4 .- 1) < 2e-2
        counts = CL.positivity_counts(s)
        @test counts.stage_limited == 0 && counts.filter_limited == 0
    end

    @testset "a limited blast conserves on a periodic grid" begin
        # Periodic in both directions, so W = h and the corrections conserve
        # the plain sums; the filter conserves there too.
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=per3,
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                            p=1e-3 + exp(-((x - 0.5)^2 + (y - 0.5)^2) /
                                                         0.004)))
        s, Q = setup(prob, Numerics(n_global=(48, 48, 1), cfl=0.4,
                                    art=ArtificialProperties(enabled=true),
                                    control=StepControl(validity=:permissive),
                                    positivity_limiter=true))
        total(c) = sum(Q[CL.padded_index(s, i, j, 1), c] for i in 1:48, j in 1:48)
        mass0, energy0 = total(1), total(5)
        bad = pos_bad_points(s, Q; tfinal=1.0, nmax=40)
        counts = CL.positivity_counts(s)
        @test counts.stage_limited > 0 && counts.filter_limited > 0
        @test bad == 0
        @test abs(total(1) - mass0) / mass0 < 1e-13
        @test abs(total(5) - energy0) / energy0 < 1e-13
    end

    @testset "a cold stream beside hot gas leaves no side unguaranteed" begin
        # Hot gas at rest beside cold gas in transverse motion at Mach 100. The
        # share of a cold cell's increment across the contact is measured by
        # the speed of its hot neighbour as well: measured by the cell's own,
        # it is a hundredth of the other, and the first-order bound fails at
        # every cell of the contact at any CFL number a run would take.
        p_cold = 1e-4
        v_cold = 100 * sqrt(1.4 * p_cold)
        stream(x, y, z) = abs(x - 0.5) < 0.25 ?
                          Prim(rho=1.0, u=(0.0, v_cold, 0.0), p=p_cold) :
                          Prim(rho=1.0, u=(0.0, 0.0, 0.0), p=1.0)
        cold(bcs) = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                            domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=bcs,
                            ic=stream)
        s, Q = setup(cold(per3), Numerics(n_global=(32, 32, 1), cfl=0.2,
                                          art=ArtificialProperties(enabled=false),
                                          control=StepControl(validity=:permissive),
                                          positivity_limiter=true))
        bad = pos_bad_points(s, Q; tfinal=1.0, nmax=30)
        counts = CL.positivity_counts(s)
        @test counts.stage_limited > 0
        @test counts.unguaranteed == 0
        @test bad == 0

        # Two patches meeting at the contact: each takes the speeds across the
        # shared node from the other's state, so both hold one rate there.
        s, Q = setup(cold(((SlipWallBC(), SlipWallBC()), per3[2], per3[3])),
                     Numerics(n_global=(65, 32, 1), cfl=0.2,
                              art=ArtificialProperties(enabled=true),
                              control=StepControl(validity=:permissive),
                              execution=Execution(patch_grid=(2, 1, 1)),
                              patch_interfaces=:closure, positivity_limiter=true))
        CL.sync_patches!(s, Q)
        CL.refresh_primitives!(s, Q)
        rates = map(zip(getfield(s, :positivity).limiters, CL.eachpatch(s, Q))) do (lim, (ps, q))
            fill!(lim.scratch.rates, NaN)
            CL._share_rates!(lim, ps, q, 1:3)
            # The halo a node reads its neighbours through holds no rate here.
            i = ps.patch.id == 1 ? ps.decomp.n_local[1] : 1
            (own=[lim.scratch.rates[CL.padded_index(ps, i, j, 1)] for j in 1:32],
             x=xcoord(ps, 1, i))
        end
        @test rates[1].x == rates[2].x
        @test rates[1].own == rates[2].own
        @test all(isfinite, rates[1].own)
    end

    @testset "a blast moved over a periodic grid is the same blast" begin
        # A limited run and the same run moved by (11, 8) nodes, whose fronts
        # lie elsewhere against the periodic ends. A limited face at an end
        # changes the face value the line's running sum starts from.
        N = 32
        apart(x, x0) = min(abs(x - x0), 1 - abs(x - x0))
        moved(m, n) = begin
            x0, y0 = 0.5 + m / N - (m > N ÷ 2), 0.5 + n / N - (n > N ÷ 2)
            prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                           domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=per3,
                           ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                p=1e-3 + exp(-(apart(x, x0)^2 + apart(y, y0)^2) / 0.004)))
            s, Q = setup(prob, Numerics(n_global=(N, N, 1), cfl=0.3,
                                        art=ArtificialProperties(enabled=false),
                                        control=StepControl(validity=:permissive),
                                        positivity_limiter=true))
            run!(s, Q; tfinal=1.0, nmax=12)
            @test CL.positivity_counts(s).stage_limited > 0
            [Q[CL.padded_index(s, i, j, 1), c] for i in 1:N, j in 1:N, c in 1:5]
        end
        centred = moved(0, 0)
        @test maximum(abs, circshift(centred, (11, 8, 0)) .- moved(11, 8)) <
              1e-10 * maximum(abs, centred)
    end

    @testset "a strong blast against two walls stays admissible" begin
        # The normal momentum flux of a wall carries the artificial normal
        # stress. With the wall's face left whole beside a first-order interior
        # face, the reflected shock leaves the wall nodes, of a fifth of a cell,
        # with more kinetic energy than E along both walls; the CFL number is
        # below the one at which the first-order bound fails.
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                       bcs=((SlipWallBC(), SlipWallBC()), (SlipWallBC(), SlipWallBC()),
                            per3[3]),
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                            p=1e-6 + exp(-((x - 0.25)^2 + (y - 0.25)^2) / 0.004)))
        s, Q = setup(prob, Numerics(n_global=(48, 48, 1), cfl=0.3,
                                    art=ArtificialProperties(enabled=true),
                                    control=StepControl(validity=:permissive),
                                    positivity_limiter=true))
        bad = pos_bad_points(s, Q; tfinal=0.3, nmax=400)
        @test s.t == 0.3
        @test bad == 0
        @test CL.positivity_counts(s).unguaranteed == 0
    end

    @testset "a light gas driven into a heavy one stays admissible" begin
        # Two species of unlike γ and gas constant on a periodic line: the
        # half states aggregate the partial densities, and the correction of
        # each one conserves it.
        mixture = IdealMixture([IdealSpecies("light"; gamma=5 / 3, R=4.0),
                                IdealSpecies("heavy"; gamma=1.1, R=0.25)])
        N = 128
        slab(x) = (tanh((x - 0.3) / 0.01) - tanh((x - 0.7) / 0.01)) / 2
        prob = Problem(eos=mixture, transport=ConstantTransport(mu0=1e-5, Pr=0.7, Sc=1.0),
                       domain=((0.0, 1.0), (0.0, 1 / N), (0.0, 1 / N)), bcs=per3,
                       ic=(x, y, z) -> (f = slab(x);
                                        Prim(rho=0.1 * (1 - f) + f, u=(0.0, 0.0, 0.0),
                                             p=100 * (1 - f) + 0.01 * f, Y=(1 - f, f))))
        for on in (false, true)
            s, Q = setup(prob, Numerics(n_global=(N, 1, 1), cfl=0.3,
                                        art=ArtificialProperties(enabled=true),
                                        control=StepControl(validity=:permissive),
                                        positivity_limiter=on))
            total(c) = sum(Q[CL.padded_index(s, i, 1, 1), c] for i in 1:N)
            before = total.((1, 2, 6))
            bad = pos_bad_points(s, Q; tfinal=0.004)
            @test s.t == 0.004
            @test (bad == 0) == on
            on || continue
            counts = CL.positivity_counts(s)
            @test counts.stage_limited > 0 && counts.filter_limited > 0
            @test counts.unguaranteed == 0
            @test all(abs.(total.((1, 2, 6)) .- before) .< 1e-12 .* before)
        end
    end

    @testset "a strong shock onto a viscous isothermal wall stays admissible" begin
        # Hot gas between two cold no-slip walls it slides along: the viscous
        # and conductive fluxes are a part of the high-order increment, and the
        # walls set the velocity and the temperature after each stage.
        N = 100
        wall = NoSlipWallBC(Twall=0.01)
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=1e-4),
                       domain=((0.0, 1.0), (0.0, 1 / N), (0.0, 1 / N)),
                       bcs=((wall, wall), per3[2], per3[3]),
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 2 * sinpi(x), 0.0),
                            p=0.01 + 50 * (1 - tanh((abs(x - 0.5) - 0.1) / 0.015))))
        for on in (false, true)
            s, Q = setup(prob, Numerics(n_global=(N, 1, 1), cfl=0.3,
                                        art=ArtificialProperties(enabled=true),
                                        control=StepControl(validity=:permissive),
                                        positivity_limiter=on))
            bad = pos_bad_points(s, Q; tfinal=0.06)
            @test s.t == 0.06
            @test (bad == 0) == on
            on || continue
            counts = CL.positivity_counts(s)
            @test counts.stage_limited > 0 && counts.filter_limited > 0
            @test counts.unguaranteed == 0
        end
    end

    @testset "the CFL number at which the first-order bound fails" begin
        wall2 = (SlipWallBC(), SlipWallBC())
        limit(bcs, n; metric=CartesianMetric(), tile=(0, 0, 0), refined=false,
              rows=nothing) =
            CL._limiter_cfl_limit(bcs, metric, CL.lele_d1_6(Float64), n, 5, (1.0, 1.0, 1.0),
                                  (1, 1, 1), rows, tile, refined, Float64)
        # The values bisection on whole steps gives at these resolutions.
        @test limit((wall2, per3[2], per3[3]), (64, 1, 1)) ≈ 0.6394 atol = 1e-3
        @test limit((wall2, per3[2], per3[3]), (64, 64, 1)) ≈ 0.3739 atol = 1e-3
        @test limit((wall2, wall2, per3[3]), (32, 64, 1)) ≈ 0.3067 atol = 1e-3
        @test limit((wall2, wall2, wall2), (32, 32, 32)) ≈ 0.2376 atol = 1e-3
        @test limit(per3, (32, 32, 1)) ≈ 1.0518 atol = 1e-3
        @test limit(((OriginBC(), SlipWallBC()), per3[2], per3[3]), (48, 1, 1);
                    metric=SphericalMetric()) ≈ 0.3212 rtol = 1e-2
        # A Dirichlet plane is not held, so its node sets nothing.
        fixed = DirichletBC((x, y, z, t) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0), p=1.0))
        @test limit(((fixed, fixed), per3[2], per3[3]), (64, 1, 1)) > 0.9
        # A tile of a refined level holds the nodes it shares with another.
        rows = CL._limiter_end_rows(CL.lele_d1_6(Float64), :closure, :extended, nothing)
        @test 0.4 < limit(per3, (48, 48, 1); rows, refined=true, tile=(8, 8, 8)) < 0.6

        # The θ pass itself, in gas at rest: face values that empty either cell
        # of every face leave no side unguaranteed just below that number, and
        # the corner's sides above it.
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                       bcs=(wall2, wall2, per3[3]),
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0), p=1.0))
        s, Q = setup(prob, Numerics(n_global=(32, 64, 1), cfl=0.3,
                                    art=ArtificialProperties(enabled=true),
                                    positivity_limiter=true))
        run!(s, Q; tfinal=1.0, nmax=1)
        ps, lim = CL.sole_patch(s), only(getfield(s, :positivity).limiters)
        state = CL.sole_state(Q)
        dt = CL.compute_dt(s, Q) / 0.3  # at a CFL number of one
        advance = maximum(CL._stage_advance, 1:5)
        CL._share_rates!(lim, ps, state, 1:3)
        faces = lim.scratch.faces
        function sides(cfl)
            lim.counters.counts .= 0
            for d in 1:2, sgn in (1, -1)
                for c in 1:5
                    fill!(faces[c], 0.0)
                end
                # A wall's own face, face 0 or n, is never limited and stays 0.
                n, o = ps.decomp.n_local[d], ps.decomp.n_halo_d[d]
                for I in CartesianIndices(faces[5])
                    o < I[d] < o + n || continue
                    faces[5][I] = isodd(I[d]) ? 1e3 * sgn : -1e3 * sgn
                end
                CL._limit_faces!(lim, ps, state, d, advance * cfl * dt, 1)
            end
            return lim.counters.counts[5]
        end
        @test sides(0.303) == 0
        @test sides(0.311) > 0
    end

    @testset "face form of a radial line folded at r = 0" begin
        # The running sum from the fold's face value returns the far node's
        # flux, and the interior face relation holds at every face from the
        # fold up, the mirror taking F̂_{−s} = σ F̂_s and f_{1−l} = σ f_l.
        N = 96
        worst_far = 0.0
        worst_relation = 0.0
        for metric in (SphericalMetric(), CylindricalMetric()),
            deriv in (lele_d1_6(), lele_d1_8(), lele_d1_10())
            s, _ = pos_radial(metric; N, deriv, positivity_limiter=true)
            lim = only(getfield(s, :positivity).limiters)
            o = s.decomp.n_halo_d[1]
            idx(i) = CL.padded_index(s, i, 1, 1)
            r = [CL.xcoord(s, 1, i) for i in 1:N]
            lhs, rhs = lim.weight_set.deriv_lhs, lim.weight_set.deriv_rhs
            for σ in (1, -1), g in (cos.(3 .* r) .* (σ > 0 ? 1 : r) .+ r .^ 2,
                                    pos_noise(N))
                f = zero(s.tmp_a)
                for i in 1:N
                    f[idx(i)] = g[i]
                end
                out = zero(f)
                CL.div_along!(out, f, s, 1, σ)
                F0 = pos_fold_face(lim, f, out, σ, s.decomp.n_halo_d)
                W1 = lim.weight_set.weights[1]
                F = F0 .+ [0.0; cumsum([W1[o+i] * out[idx(i)] for i in 1:N])]
                worst_far = max(worst_far, abs(F[end] - g[N]))
                face(k) = k >= 0 ? F[k+1] : σ * F[1-k]
                node(l) = l >= 1 ? g[l] : σ * g[1-l]
                for k in 0:N÷2
                    left = face(k) + sum(lhs[q] * (face(k - q) + face(k + q))
                                         for q in eachindex(lhs))
                    right = sum(rhs[m] * sum(node(k + l) for l in 1-m:m)
                                for m in eachindex(rhs))
                    worst_relation = max(worst_relation, abs(left - right))
                end
            end
            # The face value of an even field is the Shu–Osher flux function at
            # r = 0: 1 for a constant, −h²/12 for r².
            h = s.h[1]
            for (g, F0) in ((ones(N), 1.0), (r .^ 2, -h^2 / 12))
                f = zero(s.tmp_a)
                for i in 1:N
                    f[idx(i)] = g[i]
                end
                out = zero(f)
                CL.div_along!(out, f, s, 1, 1)
                @test pos_fold_face(lim, f, out, 1, s.decomp.n_halo_d) ≈ F0 rtol = 1e-9
            end
        end
        @test worst_far < 1e-12
        @test worst_relation < 1e-12
    end

    @testset "a radial run it never acts in is the unlimited run" begin
        for metric in (SphericalMetric(), CylindricalMetric())
            runs = map((false, true)) do on
                s, Q = pos_radial(metric; N=64, positivity_limiter=on,
                                  art=ArtificialProperties(enabled=true))
                run!(s, Q; tfinal=1.0, nmax=40)
                (s, Q)
            end
            (s0, Q0), (s1, Q1) = runs
            counts = CL.positivity_counts(s1)
            @test counts.stage_faces > 0 && counts.filter_faces > 0
            @test counts.stage_limited == 0 && counts.filter_limited == 0
            @test s0.step == s1.step && s0.t == s1.t
            @test parent(Q0) == parent(Q1)
        end
    end

    @testset "a limited blast through the origin conserves and stays admissible" begin
        # Σ W J ρ and Σ W J E change only through the outer face, where the
        # slip wall carries none: the spherical mass and energy fluxes are odd
        # at the origin, so the fold's face carries none either, and a limited
        # filter pass weights both by J.
        blast(r, θ, φ) = Prim(rho=1.0, u=(0.0, 0.0, 0.0), p=1e-4 + exp(-(r / 0.08)^2))
        s, Q = pos_radial(SphericalMetric(); N=96, ic=blast, cfl=0.3,
                          art=ArtificialProperties(enabled=true),
                          control=StepControl(validity=:permissive),
                          positivity_limiter=true)
        lim = only(getfield(s, :positivity).limiters)
        o = s.decomp.n_halo_d[1]
        total(c) = sum(lim.weight_set.weights[1][o+i] / s.inv_J[CL.padded_index(s, i, 1, 1)] *
                       Q[CL.padded_index(s, i, 1, 1), c] for i in 1:96)
        mass0, energy0 = total(1), total(5)
        bad = pos_bad_points(s, Q; tfinal=1.0, nmax=60)
        counts = CL.positivity_counts(s)
        @test counts.stage_limited > 0 && counts.filter_limited > 0
        @test bad == 0
        @test abs(total(1) - mass0) / mass0 < 1e-13
        @test abs(total(5) - energy0) / energy0 < 1e-13
    end

    @testset "Noh through the axis and the origin under strict validity" begin
        # The validation battery's configurations at a third of its resolution,
        # under the default strict validity, which rejects an inadmissible state.
        for ν in (2, 3)
            prob = noh_problem(ν; N=96)
            s, Q = setup(prob, Numerics(n_global=(96, 1, 1), cfl=NOH_CFL,
                                        art=ArtificialProperties(enabled=true),
                                        filter=StateFilter(compact_filter(); cfl=0.35),
                                        positivity_limiter=true))
            run!(s, Q; tfinal=NOH_T - Dict(NOH_T0)[ν])
            @test s.t ≈ NOH_T - Dict(NOH_T0)[ν]
            counts = CL.positivity_counts(s)
            @test counts.stage_limited > 0
            report = state_report(s, Q)
            @test report.inadmissible == 0 && report.negative_density == 0
        end
    end

    @testset "an r-z run it never acts in is the unlimited run" begin
        pulse(r, θ, z) = Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                              p=1 + 1e-2 * exp(-20 * (r^2 + (z - 0.2)^2)))
        runs = map((false, true)) do on
            s, Q = pos_rz(; N=48, ic=pulse, positivity_limiter=on,
                          art=ArtificialProperties(enabled=true))
            run!(s, Q; tfinal=1.0, nmax=30)
            (s, Q)
        end
        (s0, Q0), (s1, Q1) = runs
        counts = CL.positivity_counts(s1)
        @test counts.stage_faces > 0 && counts.filter_faces > 0
        @test counts.stage_limited == 0 && counts.filter_limited == 0
        @test s0.step == s1.step && s0.t == s1.t
        @test parent(Q0) == parent(Q1)
    end

    @testset "an r-z blast at the corner of the axis and the plane stays admissible" begin
        # The blast sits on the corner cell, so its first steps limit the axis
        # face, the plane face and the corner together.
        blast(r, θ, z) = Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                              p=1e-4 + exp(-(r^2 + z^2) / 0.08^2))
        s, Q = pos_rz(; N=48, ic=blast, cfl=0.3, art=ArtificialProperties(enabled=true),
                      control=StepControl(validity=:permissive), positivity_limiter=true)
        bad = pos_bad_points(s, Q; tfinal=1.0, nmax=40)
        counts = CL.positivity_counts(s)
        @test counts.stage_limited > 0 && counts.filter_limited > 0
        @test bad == 0
    end

    @testset "an r-z blast moved along a periodic z is the same blast" begin
        # As on the periodic plane above. The face at the periodic end of z is
        # held twice by one rank, and its two copies take one θ only if the
        # rates of the cells beyond the end are there.
        N = 32
        apart(z, z0) = min(abs(z - z0), 1 - abs(z - z0))
        moved(n) = begin
            z0 = 0.5 + n / N
            prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                           metric=CylindricalMetric(),
                           domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                           bcs=((AxisBC(), SlipWallBC()), per3[2], per3[3]),
                           ic=(r, θ, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                p=1e-3 + exp(-((r - 0.4)^2 + apart(z, z0)^2) / 0.004)))
            s, Q = setup(prob, Numerics(n_global=(N, 1, N), cfl=0.3,
                                        art=ArtificialProperties(enabled=false),
                                        control=StepControl(validity=:permissive),
                                        positivity_limiter=true))
            run!(s, Q; tfinal=1.0, nmax=12)
            @test CL.positivity_counts(s).stage_limited > 0
            [Q[CL.padded_index(s, i, 1, k), c] for i in 1:N, k in 1:N, c in 1:5]
        end
        centred = moved(0)
        @test maximum(abs, circshift(centred, (0, 11, 0)) .- moved(11)) <
              1e-10 * maximum(abs, centred)
    end

    @testset "the bound is taken from the first run! and kept" begin
        prob = Problem(eos=POS_GAS, domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                       bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]),
                       ic=(x, y, z) -> Prim(rho=2 + sin(2π * x), u=(0.0, 0.0, 0.0),
                                            p=1.0))
        s, Q = setup(prob, Numerics(n_global=(64, 1, 1), positivity_limiter=true))
        run!(s, Q; tfinal=1.0, nmax=2)
        lim = only(getfield(s, :positivity).limiters)
        ρmin = minimum(Q[CL.padded_index(s, i, 1, 1), 1] for i in 1:64)
        @test lim.eps_rho == 0.01 * ρmin || lim.eps_rho ≈ 0.01 * ρmin
        # A continued run keeps it, whatever state it starts from, and one from a
        # state `initialize!` has written takes its own.
        eps_rho = lim.eps_rho
        Q .*= 2
        run!(s, Q; tfinal=1.0, nmax=3)
        @test lim.eps_rho == eps_rho
        initialize!(s, Q, (x, y, z) -> Prim(rho=4 + 2sin(2π * x), u=(0.0, 0.0, 0.0),
                                            p=1.0))
        run!(s, Q; tfinal=1.0, nmax=4)
        @test lim.eps_rho ≈ 0.02 rtol = 0.05
    end

    @testset "a run in two calls is the run in one" begin
        # Behind the rarefaction of a strong shock tube the internal energy falls
        # below that of the initial state, so a bound taken again by the second
        # call would limit other faces.
        function tube(; stops, kw...)
            prob = Problem(eos=POS_GAS, domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                           bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]),
                           ic=(x, y, z) -> Prim(rho=x < 0.5 ? 1.0 : 0.125,
                                                u=(0.0, 0.0, 0.0),
                                                p=x < 0.5 ? 1.0 : 1e-5))
            s, Q = setup(prob, Numerics(; n_global=(100, 1, 1), cfl=0.4,
                                        control=StepControl(validity=:permissive),
                                        positivity_limiter=true, kw...))
            bounds = map(stops) do stop
                run!(s, Q; tfinal=1.0, nmax=stop)
                lims = getfield(s, :positivity).limiters
                @test all(l -> l.active && l.eps_e == first(lims).eps_e, lims)
                (first(lims).eps_rho, first(lims).eps_e)
            end
            @test allequal(bounds)
            return s, Q
        end
        for kw in ((;), (; amr=AMR(initial=BlockRegion((40, 0, 0), (21, 1, 1)), tile=8,
                                   regrid_interval=5)))
            s1, Q1 = tube(; stops=(60,), kw...)
            s2, Q2 = tube(; stops=(40, 60), kw...)
            @test CL.positivity_counts(s1).stage_limited > 0
            @test s1.t == s2.t && s1.step == s2.step == 60
            pair = zip(CL.eachpatch(s1, Q1), CL.eachpatch(s2, Q2))
            @test all(pair) do ((ps, a), (_, b))
                I = CL.interior(ps.decomp)
                parent(a)[I, :] == parent(b)[I, :]
            end
        end
    end

    @testset "a marginally inadmissible point entering run! leaves it on" begin
        # A limited run can return a cell its node terms alone took just below
        # zero. A run whose bounds are taken from that state keeps the limiter,
        # with the bound of the admissible points, and returns an admissible state.
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=per3,
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                            p=1e-3 + exp(-((x - 0.5)^2 + (y - 0.5)^2) /
                                                         0.004)))
        N = 32
        s, Q = setup(prob, Numerics(n_global=(N, N, 1), cfl=0.4,
                                    art=ArtificialProperties(enabled=true),
                                    control=StepControl(validity=:permissive),
                                    positivity_limiter=true))
        run!(s, Q; tfinal=1.0, nmax=10)
        idx(i, j) = CL.padded_index(s, i, j, 1)
        internal(I) = Q[I, 5] - (Q[I, 2]^2 + Q[I, 3]^2) / (2 * Q[I, 1])
        I = idx(3, 5)
        Q[I, 5] = (Q[I, 2]^2 + Q[I, 3]^2) / (2 * Q[I, 1]) - 1e-21
        @test internal(I) < 0
        emin = minimum(internal(idx(i, j)) for i in 1:N, j in 1:N if (i, j) != (3, 5))
        total(c) = sum(Q[idx(i, j), c] for i in 1:N, j in 1:N)
        mass0, energy0 = total(1), total(5)
        CL._forget_limiter_bounds!(s)
        run!(s, Q; tfinal=1.0, nmax=20)
        lim = only(getfield(s, :positivity).limiters)
        @test lim.active
        @test lim.eps_e ≈ 0.01 * emin
        report = state_report(s, Q)
        @test report.inadmissible == 0 && report.negative_density == 0
        @test abs(total(1) - mass0) / mass0 < 1e-13
        @test abs(total(5) - energy0) / energy0 < 1e-13
    end

    @testset "a patched run it never acts in is the unlimited patched run" begin
        # Two same-level patches along x, whose interface closes the divergence
        # with its own rows or with the gradient's from ghost values, and a
        # wall at either end.
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=1e-4),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                       bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]),
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.1, 0.1, 0.0),
                                            p=1 + 1e-2 * exp(-((x - 0.45)^2 +
                                                                (y - 0.5)^2) / 0.01)))
        for flux in (:closure, :ghost)
            runs = map((false, true)) do on
                s, Q = setup(prob, Numerics(n_global=(96, 40, 1), positivity_limiter=on,
                                            art=ArtificialProperties(enabled=true),
                                            execution=Execution(patch_grid=(2, 1, 1)),
                                            patch_interfaces=kept(flux)))
                run!(s, Q; tfinal=1.0, nmax=40)
                (s, Q)
            end
            (s0, Q0), (s1, Q1) = runs
            @test s1.interface_flux === flux
            counts = CL.positivity_counts(s1)
            @test counts.stage_faces > 0 && counts.filter_faces > 0
            @test counts.stage_limited == 0 && counts.filter_limited == 0
            @test s0.step == s1.step && s0.t == s1.t
            @test all(parent(Q0.patches[i]) == parent(Q1.patches[i]) for i in eachindex(Q0.patches))
        end
    end

    @testset "an open interface end takes the flux of a smooth field" begin
        # Under :ghost a patch's line is open at the interface: weight h/2 at
        # the shared node and the face values anchored by the derivative's face
        # relation near the low end. On a smooth periodic flux of two patches,
        # one stage's face values meet the point flux at both shared nodes, on
        # both patches, and the exact flux at every face, as the closure rows'
        # anchor meets it at the node and less closely beside it.
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=per3,
                       ic=(x, y, z) -> Prim(rho=1.0 + 0.2sin(2π * x), u=(0.5, 0.0, 0.0),
                                            p=1.0))
        exact(x) = 0.5 * (1.0 + 0.2sin(2π * x))
        dt = 1e-3
        errors = map((:closure, :ghost)) do flux
            s, Q = setup(prob, Numerics(n_global=(64, 1, 1),
                                        art=ArtificialProperties(enabled=true),
                                        execution=Execution(patch_grid=(2, 1, 1)),
                                        patch_interfaces=kept(flux), positivity_limiter=true))
            CL.sync_patches!(s, Q)
            CL._positivity_setup!(s, Q)
            lims = CL._follow_patches!(s, getfield(s, :positivity))
            dQs = CL.Workspace(Q).dQ.patches
            CL._level_rhs!(s, only(getfield(s, :levels)), Q.patches,
                           CL._limiter_stage_rhs(lims, dQs, 1, dt), false)
            ends = 0.0
            inner = 0.0
            for (i, (ps, q)) in enumerate(CL.eachpatch(s, Q))
                lim = lims[i]
                @test lim.open[1] == (flux === :ghost, flux === :ghost)
                CL._line_faces!(lim, ps, q, 1, 1, 1.0, 0.0)
                n = ps.decomp.n_local[1]
                face(p) = lim.scratch.faces[1][CL.padded_index(ps, 1, 1, 1) +
                                       CartesianIndex(p - 1, 0, 0)] / dt
                x(p) = CL.xcoord(ps, 1, p)
                ends = max(ends, abs(face(0) - exact(x(1))), abs(face(n) - exact(x(n))))
                inner = max(inner, maximum(abs(face(p) - exact((x(p) + x(p + 1)) / 2))
                                           for p in 1:n-1))
            end
            (ends, inner)
        end
        (ends_c, inner_c), (ends_g, inner_g) = errors
        @test ends_c < 1e-14
        @test ends_g < 1e-9
        @test inner_g < 1e-4 && inner_g < inner_c / 10
    end

    # (x, ρ) at every node of a line, a shared interface node once.
    function pos_line(s, Q)
        pts = Dict{Float64,Float64}()
        for (ps, q) in CL.eachpatch(s, Q),
            i in 1:ps.decomp.n_local[1]
            pts[CL.xcoord(ps, 1, i)] = q[CL.padded_index(ps, i, 1, 1), 1]
        end
        x = sort(collect(keys(pts)))
        return x, [pts[k] for k in x]
    end

    @testset "a strong shock through two patch interfaces stays admissible" begin
        # Woodward–Colella on three patches: the left shock crosses the first
        # interface and the collision the second. The limited patched run
        # leaves no inadmissible point and stays as close to the limited single
        # patch as the unlimited patched run is to the unlimited single patch,
        # under either interface flux.
        N = 200
        h = 1.0 / (N - 1)
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, h), (0.0, h)),
                       bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]),
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                            p=1000 * (1 - tanh_blend(x, 0.1, 2h)) +
                              0.01 * (tanh_blend(x, 0.1, 2h) - tanh_blend(x, 0.9, 2h)) +
                              100 * tanh_blend(x, 0.9, 2h)))
        run_wc(patches, on, flux=:closure) = begin
            s, Q = setup(prob, Numerics(n_global=(N, 1, 1), cfl=0.3,
                                        art=ArtificialProperties(enabled=true),
                                        filter=StateFilter(compact_filter(); cfl=0.35),
                                        control=StepControl(validity=:permissive),
                                        execution=Execution(patch_grid=(patches, 1, 1)),
                                        patch_interfaces=kept(flux),
                                        positivity_limiter=on))
            bad = pos_bad_points(s, Q; tfinal=WC_T)
            (s, bad, pos_line(s, Q)...)
        end
        _, _, _, ρs0 = run_wc(1, false)
        _, _, _, ρs1 = run_wc(1, true)
        for flux in (:closure, :ghost)
            (s0, bad0, x0, ρ0), (s1, bad1, x1, ρ1) = run_wc(3, false, flux),
                                                     run_wc(3, true, flux)
            @test s1.interface_flux === flux
            @test bad0 > 0
            @test bad1 == 0
            @test s1.t == s0.t
            counts = CL.positivity_counts(s1)
            @test counts.stage_limited > 0 && counts.filter_limited > 0
            @test length(x1) == N
            L1(a, b) = sum(abs, a .- b) / sum(abs, b)
            @test L1(ρ1, ρs1) < 2 * L1(ρ0, ρs0)
        end
    end

    @testset "planar Noh on four patches leaves no inadmissible point" begin
        # Ahead of the shock the cold gas has ρe/E = 3e-4, and the high-order
        # flux keeps pushing the nodes there down. A limited write that aims at
        # a fraction of the cell's own ρe takes such a node below the rounding
        # step of E within a few writes; the aim at the first-order flux's ρe,
        # and the floor at `LIMITER_ENERGY_ULPS` eps |E| under it, do not.
        s, Q = setup(noh_problem(1; N=256, t0=0.0),
                     Numerics(n_global=(256, 1, 1), art=ArtificialProperties(enabled=true),
                              cfl=NOH_CFL, positivity_limiter=true,
                              control=StepControl(validity=:permissive),
                              execution=Execution(patch_grid=(4, 1, 1)),
                              patch_interfaces=:closure))
        @test pos_bad_points(s, Q; tfinal=NOH_T) == 0
        @test completed(s, NOH_T)
        counts = CL.positivity_counts(s)
        @test counts.stage_limited > 0 && counts.filter_limited > 0
        @test counts.unguaranteed <= 4
    end

    @testset "planar Noh in Float32 leaves no inadmissible point" begin
        # In Float32 the cold gas holds a few thousand rounding steps of E, so
        # writes that aim at a fraction of the cell's own ρe pass below the
        # rounding step after two, and without the floor such a run on one
        # patch left more than ten thousand inadmissible point-steps.
        s, Q = setup(noh_problem(1; N=256, t0=0.0),
                     Numerics(n_global=(256, 1, 1), art=ArtificialProperties(enabled=true),
                              cfl=NOH_CFL, positivity_limiter=true,
                              control=StepControl(validity=:permissive),
                              execution=Execution(storage=Float32)))
        @test eltype(Q) === Float32
        @test pos_bad_points(s, Q; tfinal=NOH_T) == 0
        @test isapprox(s.t, NOH_T; rtol=1e-5)
        counts = CL.positivity_counts(s)
        @test counts.stage_limited > 0 && counts.filter_limited > 0
        @test counts.unguaranteed <= 100
    end

    @testset "the interface flux setup takes under the limiter" begin
        # By default setup closes the patch and level interfaces of a limited
        # run with the closure rows. Under `limited_ghost` it keeps :ghost with the
        # artificial properties on, on static and regridded tiles of a radial
        # grid as well; without them a part of the flux takes the divergence's
        # one-sided rows at the interface, and setup closes it with the closure
        # rows.
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=per3,
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0), p=1.0))
        num(art) = Numerics(n_global=(64, 1, 1), art=ArtificialProperties(enabled=art),
                            execution=Execution(patch_grid=(2, 1, 1)),
                            positivity_limiter=true)
        warn = Base.CoreLogging.Warn
        closed = (:warn, r"^positivity_limiter: the limiter takes interface lines")
        art_off = (:warn, r"with the artificial properties off")
        s, _ = @test_logs closed min_level=warn setup(prob, num(true))
        @test s.interface_flux === :closure
        rnum(regrid_interval) =
            Numerics(n_global=(96, 1, 1), art=ArtificialProperties(enabled=true),
                     positivity_limiter=true,
                     amr=AMR(; initial=BlockRegion((0, 0, 0), (25, 1, 1)), tile=8,
                             regrid_interval))
        noh = noh_problem(2; N=96, t0=0.0)
        s, _ = @test_logs closed min_level=warn setup(noh, rnum(0))
        @test s.interface_flux === :closure
        ghost(numerics) = Numerics(numerics; patch_interfaces=kept(:ghost))
        s, _ = @test_logs min_level=warn setup(prob, ghost(num(true)))
        @test s.interface_flux === :ghost
        s, _ = @test_logs art_off min_level=warn setup(prob, ghost(num(false)))
        @test s.interface_flux === :closure
        for regrid_interval in (0, 10)
            s, _ = @test_logs min_level=warn setup(noh, ghost(rnum(regrid_interval)))
            @test s.interface_flux === :ghost
        end
    end

    @testset "a limited blast conserves across patch interfaces" begin
        # Periodic along both directions and split along x, without the
        # artificial properties and the filter, whose fluxes at the shared node
        # differ between the two patches: the composite sum, each patch's
        # weights and the shared node in both patches, is conserved.
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=per3,
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                            p=1e-5 + exp(-((x - 0.45)^2 + (y - 0.5)^2) /
                                                         0.004)))
        s, Q = setup(prob, Numerics(n_global=(96, 48, 1), cfl=0.3, filter=nothing,
                                    art=ArtificialProperties(enabled=false),
                                    control=StepControl(validity=:permissive),
                                    execution=Execution(patch_grid=(2, 1, 1)),
                                    patch_interfaces=:closure, positivity_limiter=true))
        lims = getfield(s, :positivity)
        function total(c)
            acc = 0.0
            for (p, (ps, q)) in enumerate(CL.eachpatch(s, Q))
                W = lims[p].weight_set.weights
                o = ps.decomp.n_halo_d
                for j in 1:ps.decomp.n_local[2], i in 1:ps.decomp.n_local[1]
                    acc += W[1][i+o[1]] * W[2][j+o[2]] * q[CL.padded_index(ps, i, j, 1), c]
                end
            end
            return acc
        end
        mass0, energy0 = total(1), total(5)
        bad = pos_bad_points(s, Q; tfinal=1.0, nmax=40)
        counts = CL.positivity_counts(s)
        @test counts.stage_limited > 0
        @test bad == 0
        @test abs(total(1) - mass0) / mass0 < 1e-13
        @test abs(total(5) - energy0) / energy0 < 1e-13
    end

    # Refined levels under either interface flux.
    pos_level(n, amr, on; patch_interfaces, kw...) =
        Numerics(; n_global=n, art=ArtificialProperties(enabled=true),
                 filter=StateFilter(compact_filter(); cfl=0.35),
                 control=StepControl(validity=:permissive), patch_interfaces,
                 amr, positivity_limiter=on, kw...)

    @testset "a refined run it never acts in is the unlimited refined run" begin
        # Tiles over a quiet pulse, at the global step and subcycled.
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=1e-4),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                       bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]),
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.1, 0.1, 0.0),
                                            p=1 + 1e-2 * exp(-((x - 0.45)^2 +
                                                                (y - 0.5)^2) / 0.01)))
        # The conservative coarse-fine coupling is not taken under the
        # limiter, so the unlimited run goes without it too.
        for flux in (:closure, :ghost), sub in (false, true)
            runs = map((false, true)) do on
                s, Q = setup(prob, pos_level((48, 48, 1),
                                             AMR(initial=BlockRegion((12, 12, 0), (24, 24, 1)),
                                                 tile=8, subcycle=sub), on;
                                             patch_interfaces=uncorrected(flux)))
                run!(s, Q; tfinal=1.0, nmax=6)
                (s, Q)
            end
            (s0, Q0), (s1, Q1) = runs
            counts = CL.positivity_counts(s1)
            @test counts.stage_faces > 0 && counts.filter_faces > 0
            @test counts.stage_limited == 0 && counts.filter_limited == 0
            @test s0.step == s1.step && s0.t == s1.t
            @test all(parent(Q0.patches[i]) == parent(Q1.patches[i]) for i in eachindex(Q0.patches))
        end
    end

    @testset "a strong shock through a refined box stays admissible" begin
        # Woodward–Colella with a box over the collision, at the global step
        # and subcycled with the closure rows and subcycled with the ghost
        # flux (`GHOST_FLUX_CASES`). The parent's nodes the restriction
        # overwrites are not held, and their state reaches no first-order
        # flux of a held node.
        N = 200
        h = 1.0 / (N - 1)
        prob = Problem(eos=POS_GAS, transport=ConstantTransport(mu0=0.0),
                       domain=((0.0, 1.0), (0.0, h), (0.0, h)),
                       bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]),
                       ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                            p=1000 * (1 - tanh_blend(x, 0.1, 2h)) +
                              0.01 * (tanh_blend(x, 0.1, 2h) - tanh_blend(x, 0.9, 2h)) +
                              100 * tanh_blend(x, 0.9, 2h)))
        for (flux, sub) in GHOST_FLUX_CASES
            bads = map((false, true)) do on
                s, Q = setup(prob, pos_level((N, 1, 1),
                                             AMR(initial=BlockRegion((110, 0, 0), (60, 1, 1)),
                                                 subcycle=sub), on; cfl=0.3,
                                             patch_interfaces=kept(flux)))
                bad = pos_bad_points(s, Q; tfinal=WC_T)
                @test completed(s, WC_T)
                on && @test CL.positivity_counts(s).stage_limited > 0
                bad
            end
            @test bads[1] > 0
            @test bads[2] == 0
        end
    end

    @testset "a limited blast on subcycled tiles leaves no inadmissible point" begin
        # Across the shock the Lagrange chain and the cubic Hermite blend in
        # time set shell nodes of the tiles' coarse-fine faces to ρe < 0
        # between admissible parent nodes (two by the last step of this run
        # without the fallback), and those nodes take the multilinear
        # interpolant of the parent's endpoint states instead.
        for flux in (:closure, :ghost)
            s = build_solver(Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                                     bcs=((SlipWallBC(), SlipWallBC()),
                                          (SlipWallBC(), SlipWallBC()), per3[3]),
                                     eos=POS_GAS, ic=nothing),
                             Numerics(n_global=(48, 48, 1),
                                      art=ArtificialProperties(enabled=true), cfl=0.4,
                                      control=StepControl(validity=:permissive),
                                      positivity_limiter=true,
                                      patch_interfaces=PatchInterfaces(flux=flux,
                                                                       limited_ghost=true),
                                      amr=AMR(initial=BlockRegion((12, 12, 0), (24, 24, 1)),
                                              regrid_interval=0, subcycle=true, tile=8)))
            Q = allocate_state(s)
            initialize!(s, Q, (x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                                p=1e-3 + exp(-((x - 0.5)^2 +
                                                               (y - 0.45)^2) / 0.004)))
            @test pos_bad_points(s, Q; tfinal=0.25) == 0
            @test completed(s, 0.25)
        end
    end

    @testset "Noh through the axis on a level under strict validity" begin
        # The cylindrical implosion on a box at the axis over the first N ÷ 6 + 1
        # root nodes, whose shock leaves the box through its coarse-fine face.
        # The level advances at the global step, so it runs with the closure
        # rows alone (`GHOST_FLUX_CASES`).
        N = Dict(NOH_N)[2]
        for flux in (:closure,)
            s, Q = setup(noh_problem(2; N, t0=0.0),
                         Numerics(n_global=(N, 1, 1), art=ArtificialProperties(enabled=true),
                                  cfl=NOH_CFL, patch_interfaces=kept(flux),
                                  positivity_limiter=true,
                                  amr=AMR(initial=BlockRegion((0, 0, 0), (N ÷ 6 + 1, 1, 1)))))
            run!(s, Q; tfinal=NOH_T)
            @test completed(s, NOH_T)
            report = state_report(s, Q)
            @test report.inadmissible == 0 && report.negative_density == 0
        end
    end

    @testset "tiles of the r-z plane it never acts in are the unlimited tiled run" begin
        # Tiles over a quiet pulse at the corner of the axis and the plane at
        # z = 0, at the global step and subcycled: each tile's radial pass
        # keeps its own rates and θ, and a stage exchanges θ at the tiles'
        # shared faces along r and along z.
        pulse(r, θ, z) = Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                              p=1 + 1e-2 * exp(-20 * (r^2 + (z - 0.2)^2)))
        for flux in (:closure, :ghost), sub in (false, true)
            runs = map((false, true)) do on
                s, Q = pos_rz(; N=40, ic=pulse, art=ArtificialProperties(enabled=true),
                              filter=StateFilter(compact_filter(); cfl=0.35),
                              patch_interfaces=uncorrected(flux), positivity_limiter=on,
                              amr=AMR(initial=BlockRegion((0, 0, 0), (17, 1, 17)), tile=8,
                                      subcycle=sub))
                run!(s, Q; tfinal=1.0, nmax=6)
                (s, Q)
            end
            (s0, Q0), (s1, Q1) = runs
            @test length(Q1.patches) == 5
            counts = CL.positivity_counts(s1)
            @test counts.stage_faces > 0 && counts.filter_faces > 0
            @test counts.stage_limited == 0 && counts.filter_limited == 0
            @test s0.step == s1.step && s0.t == s1.t
            @test all(parent(Q0.patches[i]) == parent(Q1.patches[i]) for i in eachindex(Q0.patches))
        end
    end

    @testset "a converging shock through r-z tiles at the corner stays admissible" begin
        # The converging shock of the corner reproducer on tiles over the
        # corner of the axis and the plane at z = 0, whose shared faces it
        # crosses, in the configurations of `GHOST_FLUX_CASES`: three by three
        # tiles over the first 25 root nodes along r and z.
        prob = Problem(eos=POS_GAS, metric=CylindricalMetric(),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                       bcs=((AxisBC(), SlipWallBC()), per3[2],
                            (SymmetryPlaneBC(), SlipWallBC())),
                       ic=(r, θ, z) -> (d = tanh_blend(hypot(r, z), 0.7, 0.024);
                                        Prim(rho=1.0 + 3.0 * d, p=0.1 + 19.9 * d)))
        corner = BlockRegion((0, 0, 0), (25, 1, 25))
        for (flux, sub) in GHOST_FLUX_CASES
            s, Q = setup(prob, Numerics(n_global=(32, 1, 32), patch_interfaces=kept(flux),
                                        amr=AMR(initial=corner, tile=8, subcycle=sub),
                                        control=StepControl(validity=:permissive),
                                        positivity_limiter=true))
            bad = pos_bad_points(s, Q; tfinal=0.165)
            @test completed(s, 0.165)
            @test CL.positivity_counts(s).stage_limited > 0
            @test bad == 0
        end
    end

    @testset "Noh through the axis on tiles under strict validity" begin
        # The cylindrical implosion on tiles of edge 8 at the axis over the
        # first 25 root nodes, whose shared faces the shock crosses on its way
        # out, in the configurations of `GHOST_FLUX_CASES`.
        for (flux, sub) in GHOST_FLUX_CASES
            s, Q = setup(noh_problem(2; N=96, t0=0.0),
                         Numerics(n_global=(96, 1, 1), cfl=NOH_CFL,
                                  art=ArtificialProperties(enabled=true),
                                  patch_interfaces=kept(flux), positivity_limiter=true,
                                  amr=AMR(initial=BlockRegion((0, 0, 0), (25, 1, 1)),
                                          tile=8, subcycle=sub)))
            run!(s, Q; tfinal=NOH_T)
            @test completed(s, NOH_T)
            @test CL.positivity_counts(s).stage_limited > 0
            report = state_report(s, Q)
            @test report.inadmissible == 0 && report.negative_density == 0
        end
    end

    @testset "a fill ahead of a strong shock in cold gas stays admissible" begin
        # Tiles of edge 8 at the axis over the first 25 root nodes, filled
        # again from the root as a regrid fills a new tile, the root holding a
        # jump at r = 0.15 from hot gas at rest to cold gas moving toward the
        # axis, whose ρe is 3e-4 of E. The interpolation of order 8 leaves
        # nodes ahead of the jump with ρe ≤ 0, as the unlimited run's fill
        # shows; the fill of a limited run gives them the multilinear state of
        # their parent nodes, under either interface flux.
        prob = Problem(eos=IdealSpecies("gas"; gamma=NOH_G, R=1.0),
                       transport=ConstantTransport(mu0=0.0), metric=CylindricalMetric(),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                       bcs=((AxisBC(), SlipWallBC()), per3[2], per3[3]),
                       ic=(r, θ, z) -> r < 0.15 ?
                                       Prim(rho=16.0, u=(0.0, 0.0, 0.0), p=16 / 3) :
                                       Prim(rho=1.0, u=(-1.0, 0.0, 0.0), p=NOH_P0))
        filled(on, flux) = begin
            s, Q = setup(prob, Numerics(n_global=(96, 1, 1),
                                        art=ArtificialProperties(enabled=true),
                                        patch_interfaces=kept(flux), positivity_limiter=on,
                                        amr=AMR(initial=BlockRegion((0, 0, 0), (25, 1, 1)),
                                                tile=8, level_interpolation_order=8)))
            @test s.interface_flux === flux
            CL._fill_tiles_from_parent!(s, Q.patches, getfield(s, :levels)[2])
            report = state_report(s, Q)
            report.inadmissible + report.negative_density
        end
        for flux in (:ghost, :closure)
            @test filled(false, flux) > 0
            @test filled(true, flux) == 0
        end
    end

    @testset "Noh through the axis on regridded tiles under :ghost stays admissible" begin
        # Tiles of edge 8 regridded every 10 steps from a box over the first
        # 49 root nodes. A new tile ahead of the outgoing shock is filled from
        # the root where the gas is cold and moving fast; without the fill's
        # admissible fallback the run leaves inadmissible points after its
        # regrids.
        s, Q = setup(noh_problem(2; N=160, t0=0.0),
                     Numerics(n_global=(160, 1, 1), cfl=NOH_CFL,
                              art=ArtificialProperties(enabled=true),
                              patch_interfaces=kept(:ghost), positivity_limiter=true,
                              control=StepControl(validity=:permissive),
                              amr=AMR(initial=BlockRegion((0, 0, 0), (49, 1, 1)), tile=8,
                                      regrid_interval=10)))
        @test s.interface_flux === :ghost
        bad = pos_bad_points(s, Q; tfinal=NOH_T, nmax=6000)
        @test completed(s, NOH_T)
        @test bad == 0
    end

    @testset "a tile too short for the limiter is refused at setup, left out by a regrid" begin
        # The converging shock of the r-z corner at 32²: the last lattice cell
        # of edge 8 at the outer faces spans 7 of the 31 root spacings, and the
        # line of a tile over it, 22 nodes between an interface and a wall,
        # takes no face form under the closure rows. A regrid leaves that cell
        # to the root; a level given over it is refused, static or regridded.
        # Under :ghost the same line is open at its interface end and passes,
        # and setup accepts the level.
        prob = Problem(eos=POS_GAS, metric=CylindricalMetric(),
                       domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                       bcs=((AxisBC(), SlipWallBC()), per3[2],
                            (SymmetryPlaneBC(), SlipWallBC())),
                       ic=(r, θ, z) -> (d = tanh_blend(hypot(r, z), 0.7, 0.024);
                                        Prim(rho=1.0 + 3.0 * d, p=0.1 + 19.9 * d)))
        num(region; flux=:closure, kw...) =
            Numerics(n_global=(32, 1, 32), patch_interfaces=kept(flux),
                     amr=AMR(; initial=region, tile=8, kw...),
                     control=StepControl(validity=:permissive), positivity_limiter=true)
        s, Q = setup(prob, num(BlockRegion((0, 0, 0), (25, 1, 25)); regrid_interval=10))
        bad = pos_bad_points(s, Q; tfinal=0.165)
        @test completed(s, 0.165)
        @test bad == 0
        @test all(r -> r.offset[1] + r.extent[1] <= 25 && r.offset[3] + r.extent[3] <= 25,
                  level_regions(s, 1))
        whole = BlockRegion((0, 0, 0), (32, 1, 32))
        @test_throws "positivity_limiter: a refined patch is too short" setup(prob, num(whole))
        @test_throws "positivity_limiter: a refined patch is too short" setup(
            prob, num(whole; regrid_interval=10))
        s, _ = setup(prob, num(whole; flux=:ghost))
        @test length(level_regions(s, 1)) == 16
    end
end
