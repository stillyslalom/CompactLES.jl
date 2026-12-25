# The combinations of docs/src/reference/capabilities.md, held against the
# setup checks. Each rejected combination must raise the error the page
# quotes, and a smoke subset of the accepted rows, one host and one device
# row, is built at a small size and advanced three steps. A setup check
# changed without the page fails here. Every accepted row, with the
# checkpoint round trips, is in test/capability_matrix.jl, which the weekly
# validation workflow runs.
#
# Standalone: julia --project=. -O1 test/capability_tests.jl
# The serial suite includes it.

using Test
using MPI
MPI.Initialized() || MPI.Init(threadlevel=:funneled)
using CompactLES
using CompactLES.Regions: Box

include("capability_cases.jl")

@testset "capability matrix" begin
    C = Capabilities
    per, wall, axis = C.per, C.wall, C.axis
    stretched = (sine_cluster(0.0, 1.0, 0.5, 0.5), nothing, nothing)
    t0 = time()

    @testset "accepted: smoke rows" begin
        name, eos, ic = C.EOSES[1]
        for (backend, precision) in C.PAIRS
            ok = C.advances(C.problem(; eos, ic),
                            Numerics(; n_global=(32, 1, 1),
                                     execution=Execution(; storage=backend => precision)))
            ok || @warn "capability matrix: $name on $backend at $precision did not advance"
            @test ok
        end
    end

    @testset "rejected at setup" begin
        gas = C.problem()
        cyl = C.problem(bcs=axis, domain=C.cyl_domain, metric=CylindricalMetric(),
                        ic=C.ic_radial)
        sph = C.problem(bcs=(wall, (PoleBC(), PoleBC()), per),
                        domain=((0.5, 1.0), (0.0, π), (0.0, 2π)),
                        metric=SphericalMetric(), ic=C.ic_shell)
        n1 = (48, 1, 1)
        box = AMR(initial=Box((0.3, 0, 0), (0.7, 1, 1)))
        feature = (x, y, z, t) -> abs(x - 0.5) < 0.1
        rejects(msg, prob, num) = @test_throws msg setup(prob, num)
        # The phases of setup that hold these checks, without building a solver.
        function accepts(prob, num; precision=Float64)
            inp = CompactLES._build_inputs(precision, prob, num, CompactLES.LevelSetup(),
                                           nothing)
            CompactLES._validate_config(inp)
            geom = CompactLES._derive_geometry_and_folds(inp)
            @test geom isa CompactLES.GeometrySetup{precision}
        end

        rejects("AxisBC requires CylindricalMetric",
                C.problem(bcs=axis), Numerics(n_global=(24, 1, 1)))
        rejects("OriginBC requires SphericalMetric",
                C.problem(bcs=((OriginBC(), SlipWallBC()), per, per)),
                Numerics(n_global=(24, 1, 1)))
        rejects("PoleBC must be applied at both ends of θ",
                C.problem(bcs=(wall, (PoleBC(), SlipWallBC()), per),
                          domain=((0.5, 1.0), (0.0, π), (0.0, 1.0)),
                          metric=SphericalMetric(), ic=C.ic_shell),
                Numerics(n_global=(16, 16, 1)))
        rejects("CylindricalMetric: radial node 1 lies on the axis r = 0",
                C.problem(bcs=(wall, per, per), domain=((0.0, 1.0), (0.0, 2π), (0.0, 1.0)),
                          metric=CylindricalMetric(), ic=C.ic_shell),
                Numerics(n_global=(24, 1, 1)))
        rejects("SphericalMetric: radial node 1 lies on the origin r = 0",
                C.problem(bcs=(wall, per, per),
                          domain=((0.0, 1.0), (π / 2, π / 2 + 1), (0.0, 1.0)),
                          metric=SphericalMetric(), ic=C.ic_shell),
                Numerics(n_global=(24, 1, 1)))
        rejects("SphericalMetric: θ node 1 lies on a pole",
                C.problem(bcs=(wall, wall, per), domain=((0.5, 1.0), (0.0, π), (0.0, 1.0)),
                          metric=SphericalMetric(), ic=C.ic_shell),
                Numerics(n_global=(16, 16, 1)))
        rejects("SphericalMetric: θ node 16 lies on a pole",
                C.problem(bcs=(wall, wall, per), domain=((0.5, 1.0), (0.1, π), (0.0, 1.0)),
                          metric=SphericalMetric(), ic=C.ic_shell),
                Numerics(n_global=(16, 16, 1), execution=Execution(storage=Float32)))
        for θdomain in ((π / 2 - 0.5, π / 2 + 0.5), (0.0, π))
            rejects("SphericalMetric: a collapsed θ must lie at π/2",
                    C.problem(bcs=((OriginBC(), SlipWallBC()), per, per),
                              domain=((0.0, 1.0), θdomain, (0.0, 1.0)),
                              metric=SphericalMetric(), ic=C.ic_radial),
                    Numerics(n_global=(24, 1, 1)))
        end
        # A fold pairs each azimuthal point with the one half a circle away. The
        # tolerance on the circle covers the Float32 representation of 2π.
        disk(θ, θbc=per) = C.problem(bcs=(axis[1], θbc, per), metric=CylindricalMetric(),
                                     domain=((0.0, 1.0), (0.0, θ), (0.0, 1.0)),
                                     ic=C.ic_radial)
        n2 = (16, 16, 1)
        for (θ, θbc) in ((π, per), (π / 2, wall))
            rejects("AxisBC with θ resolved requires θ periodic over 2π", disk(θ, θbc),
                    Numerics(n_global=n2))
        end
        rejects("PoleBC with φ resolved requires φ periodic over 2π",
                C.problem(bcs=(wall, (PoleBC(), PoleBC()), per), metric=SphericalMetric(),
                          domain=((0.5, 1.0), (0.0, π), (0.0, π)), ic=C.ic_shell),
                Numerics(n_global=(16, 16, 12)))
        rejects("OriginBC with φ resolved requires φ periodic over 2π",
                C.problem(bcs=((OriginBC(), SlipWallBC()), per, per),
                          domain=((0.0, 1.0), (π / 2, π / 2 + 1), (0.0, π)),
                          metric=SphericalMetric(), ic=C.ic_radial),
                Numerics(n_global=(16, 1, 12)))
        for precision in (Float64, Float32)
            accepts(disk(2π), Numerics(n_global=n2); precision)
        end
        # Coordinates outside the metric's range.
        ring(r; bcs=(wall, per, per)) =
            C.problem(; bcs, metric=CylindricalMetric(), ic=C.ic_shell,
                      domain=(r, (0.0, 2π), (0.0, 1.0)))
        rejects("CylindricalMetric: radial node 1 lies at r = -0.52 < 0; start the " *
                "radial domain at r = 0 with AxisBC", ring((-0.52, 1.0)),
                Numerics(n_global=(24, 1, 1)))
        rejects("CylindricalMetric: r (dimension 1) cannot be periodic",
                ring((0.5, 1.0); bcs=(per, per, per)), Numerics(n_global=(24, 1, 1)))
        shell(θ, θbc) = C.problem(bcs=(wall, θbc, per), metric=SphericalMetric(),
                                  domain=((0.5, 1.0), θ, (0.0, 1.0)), ic=C.ic_shell)
        rejects("outside (0, π)", shell((0.1, 4.0), wall), Numerics(n_global=n2))
        rejects("SphericalMetric: θ (dimension 2) cannot be periodic",
                shell((0.5, 2.5), per), Numerics(n_global=n2))
        rejects("SymmetryPlaneBC on dimension 1 requires CartesianMetric or the z " *
                "dimension of CylindricalMetric",
                C.problem(bcs=((SymmetryPlaneBC(), SlipWallBC()), per, per),
                          domain=((0.5, 1.0), (0.0, 1.0), (0.0, 1.0)),
                          metric=CylindricalMetric(), ic=C.ic_shell),
                Numerics(n_global=(24, 1, 1)))
        rejects("the LODI formulation requires a face whose normal metric scale " *
                "factor is one",
                C.problem(bcs=(wall, (SlipWallBC(), NSCBCOutflowBC(pinf=1.0)), per),
                          domain=((0.5, 1.0), (0.0, 1.0), (0.0, 1.0)),
                          metric=CylindricalMetric(), ic=C.ic_shell),
                Numerics(n_global=(16, 16, 1)))
        rejects("folded dimensions cannot be stretched",
                C.problem(bcs=((SymmetryPlaneBC(), SlipWallBC()), per, per)),
                Numerics(n_global=(32, 1, 1), stretch=stretched))
        rejects("stretched dimensions must be non-periodic",
                gas, Numerics(n_global=(32, 1, 1), stretch=stretched))
        rejects("patch decomposition across a coordinate fold is not supported",
                cyl, Numerics(n_global=(16, 48, 1), execution=Execution(patch_grid=(1, 2, 1))))
        rejects("patch decomposition across a SymmetryPlaneBC is not supported",
                C.problem(bcs=(per, per, (SymmetryPlaneBC(), SlipWallBC()))),
                Numerics(n_global=(48, 1, 16), execution=Execution(patch_grid=(2, 1, 1))))
        rejects("patch interfaces carry closure variants for a tridiagonal filter only",
                gas, Numerics(n_global=n1, filter=pyranda_filter(),
                              execution=Execution(patch_grid=(2, 1, 1))))
        rejects("patch interfaces support the :delta4 and :species_d8 detectors only",
                gas, Numerics(n_global=n1, execution=Execution(patch_grid=(2, 1, 1)),
                              art=ArtificialProperties(detector=:d8)))
        rejects("an explicit process grid cannot combine with patch_grid",
                gas, Numerics(n_global=n1,
                              execution=Execution(patch_grid=(2, 1, 1), dims=(1, 1, 1))))
        rejects("the patched dimension cannot be stretched",
                C.problem(bcs=(wall, per, per)),
                Numerics(n_global=n1, execution=Execution(patch_grid=(2, 1, 1)),
                         stretch=stretched))
        rejects("AMR: cannot be combined with a patch_grid",
                gas, Numerics(n_global=n1, execution=Execution(patch_grid=(2, 1, 1)), amr=box))
        rejects("AMR: requires CartesianMetric or CylindricalMetric with θ collapsed",
                cyl, Numerics(n_global=(48, 16, 1), amr=box))
        rejects("AMR: requires CartesianMetric or CylindricalMetric with θ collapsed",
                sph, Numerics(n_global=(16, 16, 1), amr=box))
        held = DirichletBC(Prim(rho=1.0, u=(0.0, 0.0, 0.0), p=1.0))
        rejects("a refined level cannot carry",
                C.problem(bcs=((SlipWallBC(), held), per, per)),
                Numerics(n_global=n1, amr=AMR(initial=BlockRegion((38, 0, 0), (10, 1, 1)))))
        rejects("along periodic dimension 1", gas,
                Numerics(n_global=n1, amr=AMR(initial=BlockRegion((0, 0, 0), (42, 1, 1)))))
        rejects("AMR: requires a uniform grid",
                C.problem(bcs=(wall, per, per)), Numerics(n_global=n1, stretch=stretched,
                                                          amr=box))
        axis_rz = C.problem(bcs=axis, metric=CylindricalMetric(), ic=C.ic_radial)
        at_plane = BlockRegion((0, 0, 0), (12, 1, 1))
        # A second level reaching the axis starts on its parent's first node,
        # offset -1; one at offset 0 stops short of it inside the margin.
        rejects("offset -1 reaches the AxisBC of dimension 1",
                axis_rz, Numerics(n_global=n1, amr=AMR(initial=[at_plane,
                                                                BlockRegion((0, 0, 0),
                                                                            (12, 1, 1))])))
        rejects("AMR: regridding moves one refined level", gas,
                Numerics(n_global=n1, amr=AMR(initial=[Box((0.25, 0, 0), (0.75, 1, 1)),
                                                       Box((0.4, 0, 0), (0.6, 1, 1))],
                                              regrid_interval=1)))
        rejects("requires tile > 0 and regridding", gas,
                Numerics(n_global=n1, amr=AMR(initial=feature, max_levels=3)))
        rejects("regridding more than one refined level runs on the host backend only",
                gas, Numerics(n_global=n1, execution=Execution(storage=C.device()),
                              amr=AMR(initial=feature, regrid_interval=1, tile=4,
                                      max_levels=3)))
        rejects("level_restriction = :filter is host-only", gas,
                Numerics(n_global=n1, execution=Execution(storage=C.device()),
                         amr=AMR(initial=Box((0.3, 0, 0), (0.7, 1, 1)),
                                 level_restriction=:filter)))
        rejects("rebalance repartitions a tiled level at the regrid cadence", gas,
                Numerics(n_global=n1, amr=AMR(initial=feature, regrid_interval=1,
                                              rebalance=1.5)))
        rejects("interface_flux = :ghost (the default) requires an unstretched " *
                "CartesianMetric, or CylindricalMetric with θ collapsed, at a patch " *
                "or level interface; pass interface_flux = :closure",
                C.problem(bcs=(wall, per, per), metric=CylindricalMetric(),
                          domain=((0.5, 1.5), (0.0, 2π), (0.0, 1.0)), ic=C.ic_shell),
                Numerics(n_global=(48, 16, 1), execution=Execution(patch_grid=(2, 1, 1))))
        rejects("interface_flux = :ghost (the default) reads the gradient plans' " *
                "interface rows, which exist under interface_rhs = :extended only; " *
                "pass interface_flux = :closure",
                gas, Numerics(n_global=n1, patch_interfaces=PatchInterfaces(rhs=:onesided),
                              execution=Execution(patch_grid=(2, 1, 1))))
        rejects(["interface_flux = :ghost (the default) with molecular transport at a " *
                 "refined level supports IdealMixture, Nasa9Mixture and StiffenedGas",
                 "use interface_flux = :closure for this EOS"],
                C.problem(eos=C.EOSES[5][2], transport=ConstantTransport(mu0=1e-3)),
                Numerics(n_global=n1, amr=box, art=ArtificialProperties(enabled=false)))
        # With the artificial properties on, the default, no coarse-fine face
        # reads the gradient ring and the same level is accepted.
        @test C.advances(C.problem(eos=C.EOSES[5][2],
                                   transport=ConstantTransport(mu0=1e-3)),
                         Numerics(n_global=n1, amr=box))
        rejects("polar_truncation applies to CylindricalMetric", sph,
                Numerics(n_global=(16, 16, 1), polar_truncation=2.0))
        rejects("polar_truncation requires θ resolved and periodic over 2π",
                C.problem(bcs=axis, metric=CylindricalMetric(), ic=C.ic_radial),
                Numerics(n_global=(24, 1, 1), polar_truncation=2.0))
        rejects("polar_truncation requires an unstretched radial dimension",
                C.problem(bcs=(wall, per, per), domain=((0.5, 1.5), (0.0, 2π), (0.0, 1.0)),
                          metric=CylindricalMetric(), ic=C.ic_shell),
                Numerics(n_global=(16, 32, 1), polar_truncation=2.0,
                         stretch=(sine_cluster(0.5, 1.5, 0.5, 0.3), nothing, nothing)))
        rejects("polar_truncation takes a single patch without refinement",
                C.problem(bcs=(wall, per, per), domain=((0.5, 1.5), (0.0, 2π), (0.0, 1.0)),
                          metric=CylindricalMetric(), ic=C.ic_shell),
                Numerics(n_global=(48, 32, 1), execution=Execution(patch_grid=(2, 1, 1)),
                         polar_truncation=2.0))
        rejects("polar_truncation runs on the host backend only", cyl,
                Numerics(n_global=(16, 32, 1), polar_truncation=2.0,
                         execution=Execution(storage=C.device())))
        closed = C.problem(bcs=(wall, per, per))
        limited(; kw...) = Numerics(; n_global=(64, 1, 1), positivity_limiter=true, kw...)
        rejects("positivity_limiter: supports the CartesianMetric, the r-z plane",
                cyl, Numerics(n_global=(24, 16, 1), positivity_limiter=true))
        rejects("positivity_limiter: supports an unstretched grid only", closed,
                limited(stretch=stretched))
        rejects("positivity_limiter: on a radial grid takes the filter weighting :none",
                cyl, limited(filter=StateFilter(weighting=:volume)))
        # Interfaces under :ghost, the default, close with the closure rows
        # under the limiter, with a warning.
        for num in (limited(execution=Execution(patch_grid=(2, 1, 1))), limited(amr=box))
            s, _ = @test_logs (:warn, r"closure") match_mode=:any setup(closed, num)
            @test getfield(s, :interface_flux) === :closure
        end
        # The first-order bound fails in the corner of a box of slip walls
        # above a CFL number of 0.34. An unlimited run has no such bound.
        corner(cfl, on) = setup(C.problem(bcs=(wall, wall, per)),
                                Numerics(; n_global=(32, 32, 1), cfl,
                                         positivity_limiter=on))
        @test_logs (:warn, r"positivity_limiter.*cfl = 0\.34") match_mode=:any corner(0.5, true)
        @test_logs min_level=Base.CoreLogging.Warn corner(0.2, true)
        @test_logs min_level=Base.CoreLogging.Warn corner(0.5, false)
        rejects("positivity_limiter: on refined levels takes level_restriction = :inject",
                closed, limited(amr=AMR(initial=Box((0.3, 0, 0), (0.7, 1, 1)),
                                        level_restriction=:filter),
                                patch_interfaces=:closure))
        rejects("the face relation of the filter needs at least", closed,
                Numerics(n_global=(40, 1, 1), positivity_limiter=true,
                         execution=Execution(patch_grid=(2, 1, 1)),
                         patch_interfaces=:closure))
        rejects("positivity_limiter: on a DeviceBackend supports a refined level as one box",
                C.problem(bcs=(wall, wall, per)),
                Numerics(n_global=(48, 48, 1), positivity_limiter=true,
                         execution=Execution(storage=C.device()), patch_interfaces=:closure,
                         amr=AMR(initial=Box((0.3, 0.3, 0), (0.7, 0.7, 1)), tile=8)))
        rejects("positivity_limiter: supports the ideal-gas EOS",
                C.problem(bcs=(wall, per, per), eos=C.EOSES[3][2]), limited())
        rejects("positivity_limiter: does not combine with implicit conduction", closed,
                limited(implicit=ImplicitConduction()))
        rejects("positivity_limiter: does not support folded ends other than r = 0",
                C.problem(bcs=((AxisBC(), SlipWallBC()), per,
                               (SlipWallBC(), SymmetryPlaneBC())),
                          domain=C.cyl_domain, metric=CylindricalMetric(), ic=C.ic_radial),
                Numerics(n_global=(64, 1, 64), positivity_limiter=true))
        rejects("positivity_limiter: does not support folded ends other than r = 0",
                C.problem(bcs=((SymmetryPlaneBC(), SlipWallBC()), per, per)), limited())
        rejects("the face relation of the filter needs at least", closed,
                Numerics(n_global=(20, 1, 1), positivity_limiter=true))
        # The last cell of the tile lattice spans 7 of the 63 spacings.
        rejects("positivity_limiter: a refined patch is too short", closed,
                limited(amr=AMR(initial=BlockRegion((0, 0, 0), (64, 1, 1)), tile=8),
                        patch_interfaces=:closure))
        # The bulk channel, on the r-z plane and on the radial line of a
        # sphere. One species leaves it off, and a Cartesian grid keeps it.
        bulk(n) = Numerics(n_global=n, art=ArtificialProperties(species_flux=:bulk))
        pair, one = C.EOSES[2][2], C.EOSES[1][2]
        annulus(eos) = C.problem(; eos, metric=CylindricalMetric(), ic=C.ic_shell,
                                 bcs=(wall, per, wall),
                                 domain=((0.5, 1.0), (0.0, 1.0), (0.0, 1.0)))
        rejects("species_flux = :bulk requires CartesianMetric", annulus(pair),
                bulk((24, 1, 24)))
        rejects("species_flux = :bulk requires CartesianMetric",
                C.problem(eos=pair, metric=SphericalMetric(), ic=C.ic_shell,
                          bcs=(wall, per, per),
                          domain=((0.5, 1.0), (π / 2, π / 2 + 1), (0.0, 1.0))),
                bulk((24, 1, 1)))
        accepts(annulus(one), bulk((24, 1, 24)))
        accepts(C.problem(eos=pair), bulk((24, 1, 1)))
        # A body force normal to a mirrored face, and one along the plane.
        plane, radial = (SymmetryPlaneBC(), SlipWallBC()), (AxisBC(), SlipWallBC())
        gravity = (ConstantBodyForce((0.0, -1.0, 0.0)),)
        rejects("ConstantBodyForce has a component along dimension 2, normal to its " *
                "SymmetryPlaneBC",
                Problem(domain=C.unit, bcs=(per, plane, per), ic=C.ic_gas,
                        eos=C.EOSES[1][2], sources=gravity),
                Numerics(n_global=(16, 16, 1)))
        rejects("ConstantBodyForce has a component along dimension 1, normal to its AxisBC",
                Problem(domain=C.unit, bcs=(radial, per, per), ic=C.ic_radial,
                        eos=C.EOSES[1][2], metric=CylindricalMetric(),
                        sources=(ConstantBodyForce((1.0, 0.0, 0.0)),)),
                Numerics(n_global=(24, 1, 1)))
        accepts(Problem(domain=C.unit, bcs=(plane, wall, per), ic=C.ic_gas,
                        eos=C.EOSES[1][2], sources=gravity),
                Numerics(n_global=(16, 16, 1)))
        # Each scheme in the other's place, and every preset in its own.
        rejects("deriv must be a first-derivative scheme", gas,
                Numerics(n_global=(32, 1, 1), deriv=compact_filter()))
        rejects("filter must be a compact filter", gas,
                Numerics(n_global=(32, 1, 1), filter=lele_d1_6()))
        for deriv in (lele_d1_6(), lele_d1_8(), lele_d1_10(),
                      CompactLES.pade_d1_4()),
            filt in (compact_filter(), pyranda_filter(), gaussian_filter())
            @test CompactLES._validate_scheme_roles(deriv, filt) === nothing
        end
        rejects("the solver components carry different floating-point types", gas,
                Numerics(n_global=(32, 1, 1), deriv=lele_d1_6(Float32)))

        # Checkpoints: a slab layout has none, and the element type and the
        # thermodynamics must match.
        dir = mktempdir()
        slabs, states = setup(gas, Numerics(n_global=n1,
                                            execution=Execution(patch_grid=(2, 1, 1))))
        @test_throws "a same-level patch layout (patch_grid) has no checkpoint" save_checkpoint(
            slabs, states, joinpath(dir, "slabs"))
        solver, Q = setup(gas, Numerics(n_global=(32, 1, 1),
                                        execution=Execution(storage=Float32)))
        save_checkpoint(solver, Q, joinpath(dir, "single"))
        solver64, Q64 = setup(gas, Numerics(n_global=(32, 1, 1)))
        @test_throws "element type mismatch" load_checkpoint!(solver64, Q64,
                                                              joinpath(dir, "single"))
        save_checkpoint(solver64, Q64, joinpath(dir, "double"))
        other, Qo = setup(C.problem(eos=IdealSpecies("gas"; R=1, gamma=1.3)),
                          Numerics(n_global=(32, 1, 1)))
        @test_throws "configuration mismatch" load_checkpoint!(other, Qo,
                                                               joinpath(dir, "double"))
    end
    println("capability matrix: $(round(time() - t0; digits=1)) s")
end
