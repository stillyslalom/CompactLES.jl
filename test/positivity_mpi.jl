# Included by mpi_tests.jl after its MPI harness definitions.

# The positivity limiter on a decomposed line: the running sums meet across
# rank boundaries through the gathered line totals, one closed direction
# (anchored at the wall flux) and one periodic (anchored through the face
# relation), split in turn. A blast in a box limited from its first steps,
# against the same run on one rank, which every rank computes for itself. A cold
# stream beside hot gas is split as well: the share of a cell's increment is
# measured by the speeds of its neighbours, some of them across a rank
# boundary.
function test_positivity_limiter()
    section("positivity limiter: decomposed against one rank")
    gas = IdealSpecies("gas"; gamma=1.4, R=1.0)
    ic(x, y, z) = Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                       p=1e-3 + exp(-((x - 0.45)^2 + (y - 0.5)^2) / 0.004))
    # Mach 100 along y in the cold gas, the contacts wavy so that both splits
    # cross them.
    stream(x, y, z) = abs(x - 0.45 - 0.1 * sinpi(2y)) < 0.25 ?
                      Prim(rho=1.0, u=(0.0, 100 * sqrt(1.4e-4), 0.0), p=1e-4) :
                      Prim(rho=1.0, u=(0.0, 0.0, 0.0), p=1.0)
    function make(comm_here, dims_here; initial=ic, cfl=0.4, nmax=40)
        s = build_solver(
            Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                    bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]), eos=gas,
                    ic=nothing),
            Numerics(n_global=(SPLITN, SPLITN, 1), art=ArtificialProperties(enabled=true),
                     cfl=cfl, control=StepControl(validity=:permissive),
                     positivity_limiter=true,
                     execution=Execution(comm=comm_here, dims=dims_here)))
        Q = allocate_state(s)
        initialize!(s, Q, initial)
        run!(s, Q; tfinal=1.0, nmax)
        return s, Q
    end
    # The largest difference of this rank's interior from the one-rank state.
    function apart(s, Q, ref, Qref)
        off = s.decomp.offset
        worst = 0.0
        for j in 1:s.decomp.n_local[2], i in 1:s.decomp.n_local[1], k in 1:s.equations.n_cons
            a = Q[padded_index(s, i, j, 1), k]
            b = Qref[padded_index(ref, i + off[1], j + off[2], 1), k]
            worst = max(worst, abs(a - b))
        end
        return gmax(worst) / maximum(abs, parent(Qref))
    end
    cold, Qcold = make(MPI.COMM_SELF, (1, 1, 1); initial=stream, cfl=0.2, nmax=20)
    ccold = CL.positivity_counts(cold)
    for ax in 1:2
        s, Q = make(comm, splitdims(ax); initial=stream, cfl=0.2, nmax=20)
        c = CL.positivity_counts(s)
        check("cold stream, split axis $ax: state against one rank (relative)",
              apart(s, Q, cold, Qcold), 1e-8)
        check("cold stream, split axis $ax: stage faces limited (relative difference)",
              abs(c.stage_limited - ccold.stage_limited) / ccold.stage_limited, 1e-2)
        check("cold stream, split axis $ax: unguaranteed sides", c.unguaranteed, 0.5)
    end
    ref, Qref = make(MPI.COMM_SELF, (1, 1, 1))
    cref = CL.positivity_counts(ref)
    for ax in 1:2
        s, Q = make(comm, splitdims(ax))
        c = CL.positivity_counts(s)
        # The running sums gathered across ranks differ from the serial ones in
        # the last bits, and θ, which falls to zero where a side's first-order
        # half state leaves its bound, is not continuous in them: the state
        # differs by 1.6e-10 after 40 steps at np = 2 and by 5e-15 after 20.
        check("split axis $ax: state against one rank (relative)",
              apart(s, Q, ref, Qref), 1e-8)
        check("split axis $ax: clock against one rank", abs(s.t - ref.t) / ref.t, 1e-8)
        check("split axis $ax: stage faces limited (relative difference)",
              abs(c.stage_limited - cref.stage_limited) / cref.stage_limited, 1e-2)
        check("split axis $ax: faces tested, counted once", abs(c.stage_faces -
              cref.stage_faces) + abs(c.filter_faces - cref.filter_faces), 0.5)
        report = state_report(s, Q)
        check("split axis $ax: inadmissible points at the end",
              report.inadmissible + report.negative_density, 0.5)
    end
    check("one rank: the limiter acted (expect > 0)",
          cref.stage_limited > 0 && cref.filter_limited > 0 ? 0.0 : 1.0, 0.5)

    # A blast through the spherical origin, the radial line split across every
    # rank: the fold's rank holds the face register at r = 0, and the face two
    # ranks share takes the same θ on both from the exchanged cell rates.
    section("positivity limiter: a radial line split across ranks against one rank")
    N = 96
    blast(r, θ, φ) = Prim(rho=1.0, u=(0.0, 0.0, 0.0), p=1e-4 + exp(-(r / 0.08)^2))
    function sphere(comm_here, dims_here)
        s = build_solver(
            Problem(domain=((0.0, 0.0 + 1.0), (π / 2, π / 2 + 1.0), (0.0, 0.0 + 1.0)),
                    metric=SphericalMetric(),
                    bcs=((OriginBC(), SlipWallBC()), per3[2], per3[3]), eos=gas, ic=nothing),
            Numerics(n_global=(N, 1, 1), art=ArtificialProperties(enabled=true), cfl=0.3,
                     control=StepControl(validity=:permissive), positivity_limiter=true,
                     execution=Execution(comm=comm_here, dims=dims_here)))
        Q = allocate_state(s)
        initialize!(s, Q, blast)
        run!(s, Q; tfinal=1.0, nmax=60)
        return s, Q
    end
    sref, Qsref = sphere(MPI.COMM_SELF, (1, 1, 1))
    csref = CL.positivity_counts(sref)
    s, Q = sphere(comm, splitdims(1))
    c = CL.positivity_counts(s)
    worst = 0.0
    for i in 1:s.decomp.n_local[1], k in 1:s.equations.n_cons
        a = Q[padded_index(s, i, 1, 1), k]
        b = Qsref[padded_index(sref, i + s.decomp.offset[1], 1, 1), k]
        worst = max(worst, abs(a - b))
    end
    check("radial split: state against one rank (relative)",
          gmax(worst) / maximum(abs, parent(Qsref)), 1e-12)
    check("radial split: clock against one rank", abs(s.t - sref.t) / sref.t, 1e-12)
    check("radial split: stage faces limited (relative difference)",
          abs(c.stage_limited - csref.stage_limited) / max(csref.stage_limited, 1), 1e-2)
    check("radial split: faces tested, counted once",
          abs(c.stage_faces - csref.stage_faces) +
          abs(c.filter_faces - csref.filter_faces), 0.5)
    report = state_report(s, Q)
    check("radial split: inadmissible points at the end",
          report.inadmissible + report.negative_density, 0.5)
    check("radial, one rank: the limiter acted (expect > 0)",
          csref.stage_limited > 0 && csref.filter_limited > 0 ? 0.0 : 1.0, 0.5)

    # A blast at the corner of the r-z axis and a symmetry plane at z = 0,
    # split along r and along z in turn: the rates the z faces read cross the
    # rank boundary with the radial pass's exchange, and the plane's face
    # register sits on the rank holding z = 0.
    section("positivity limiter: the r-z plane split across ranks against one rank")
    corner(r, θ, z) = Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                           p=1e-4 + exp(-(r^2 + z^2) / 0.06^2))
    function plane(comm_here, dims_here)
        s = build_solver(
            Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), metric=CylindricalMetric(),
                    bcs=((AxisBC(), SlipWallBC()), per3[2], (SymmetryPlaneBC(), SlipWallBC())),
                    eos=gas, ic=nothing),
            Numerics(n_global=(SPLITN, 1, SPLITN), art=ArtificialProperties(enabled=true),
                     cfl=0.3, control=StepControl(validity=:permissive),
                     positivity_limiter=true,
                     execution=Execution(comm=comm_here, dims=dims_here)))
        Q = allocate_state(s)
        initialize!(s, Q, corner)
        run!(s, Q; tfinal=1.0, nmax=40)
        return s, Q
    end
    pref, Qpref = plane(MPI.COMM_SELF, (1, 1, 1))
    cpref = CL.positivity_counts(pref)
    for ax in (1, 3)
        s, Q = plane(comm, splitdims(ax))
        c = CL.positivity_counts(s)
        off = s.decomp.offset
        worst = 0.0
        for k in 1:s.decomp.n_local[3], i in 1:s.decomp.n_local[1], q in 1:s.equations.n_cons
            a = Q[padded_index(s, i, 1, k), q]
            b = Qpref[padded_index(pref, i + off[1], 1, k + off[3]), q]
            worst = max(worst, abs(a - b))
        end
        # θ is not continuous in the gathered running sums' last bits, as in
        # the Cartesian case above: 1.9e-12 at np = 2 split along r.
        check("r-z split axis $ax: state against one rank (relative)",
              gmax(worst) / maximum(abs, parent(Qpref)), 1e-8)
        check("r-z split axis $ax: stage faces limited (relative difference)",
              abs(c.stage_limited - cpref.stage_limited) / max(cpref.stage_limited, 1),
              1e-2)
        check("r-z split axis $ax: faces tested, counted once",
              abs(c.stage_faces - cpref.stage_faces) +
              abs(c.filter_faces - cpref.filter_faces), 0.5)
        report = state_report(s, Q)
        check("r-z split axis $ax: inadmissible points at the end",
              report.inadmissible + report.negative_density, 0.5)
    end
    check("r-z, one rank: the limiter acted (expect > 0)",
          cpref.stage_limited > 0 ? 0.0 : 1.0, 0.5)

    # A limited run keeps `:ghost` at its patch and level interfaces only
    # under `interface_limited_ghost`, off by default, which the builds below
    # pass.
    # Two same-level patches split along x, each on its own share of the
    # ranks and decomposed within it at np > 2, against both patches on one
    # rank, under either interface flux: a patch's lines end at the interface
    # as at a wall, closed by the interface rows or open, and the θ of the
    # faces about the shared node crosses it.
    for flux in (:closure, :ghost)
        section("positivity limiter: same-level patches across ranks against one " *
                "rank, :$flux")
        function patched(comm_here)
            s = build_solver(
                Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                        bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]), eos=gas,
                        ic=nothing),
                Numerics(n_global=(96, 32, 1), art=ArtificialProperties(enabled=true),
                         cfl=0.4, control=StepControl(validity=:permissive),
                         positivity_limiter=true,
                         patch_interfaces=PatchInterfaces(flux=flux, limited_ghost=true),
                         execution=Execution(patch_grid=(2, 1, 1), comm=comm_here)))
            Q = allocate_state(s)
            initialize!(s, Q, (x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                                p=1e-3 + exp(-((x - 0.5)^2 +
                                                               (y - 0.5)^2) / 0.004)))
            run!(s, Q; tfinal=1.0, nmax=40)
            return s, Q
        end
        tref, Qtref = patched(MPI.COMM_SELF)
        ctref = CL.positivity_counts(tref)
        s, Q = patched(comm)
        c = CL.positivity_counts(s)
        worst = 0.0
        for (ps, q) in CL.eachpatch(s, Q)
            pref = getfield(tref, :patches)[ps.patch.id]
            qref = Qtref.patches[ps.patch.id]
            off = ps.decomp.offset
            for j in 1:ps.decomp.n_local[2], i in 1:ps.decomp.n_local[1],
                k in 1:s.equations.n_cons
                a = q[padded_index(ps, i, j, 1), k]
                b = qref[padded_index(CL.PatchSolver(tref, pref), i + off[1], j + off[2],
                                      1), k]
                worst = max(worst, abs(a - b))
            end
        end
        scale = maximum(q -> maximum(abs, parent(q)), Qtref.patches)
        tag = "patches, :$flux"
        # The limited blast amplifies round-off under either flux once the
        # limiter acts: on one rank, one unit in the last place of one node's
        # initial density moves the state after 40 steps by 1.5e-11 under
        # :closure and by 5.4e-8 under :ghost, where the growth starts at the
        # shared node, whose two end faces under :ghost carry values that
        # differ by the scheme's own mismatch; by step 80 it moves the density
        # by 8e-4 (:closure) and 1.5e-3 (:ghost) in L1 and by step 300 by 2e-2
        # and 4e-2. The decomposed runs depart by as much as the one-ulp
        # change (3.9e-8 at np = 8, 4.7e-8 at np = 4).
        tol = flux === :ghost ? 1e-6 : 1e-8
        check("$tag: interface flux kept", s.interface_flux === flux ? 0.0 : 1.0, 0.5)
        check("$tag: state against one rank (relative)", gmax(worst) / scale, tol)
        check("$tag: clock against one rank", abs(s.t - tref.t) / tref.t, tol)
        check("$tag: stage faces limited (relative difference)",
              abs(c.stage_limited - ctref.stage_limited) / max(ctref.stage_limited, 1),
              1e-2)
        check("$tag: faces tested, counted once",
              abs(c.stage_faces - ctref.stage_faces) +
              abs(c.filter_faces - ctref.filter_faces), 0.5)
        report = state_report(s, Q)
        check("$tag: inadmissible points at the end",
              report.inadmissible + report.negative_density, 0.5)
        check("$tag, one rank: the limiter acted (expect > 0)",
              ctref.stage_limited > 0 && ctref.filter_limited > 0 ? 0.0 : 1.0, 0.5)
    end

    # The same decomposed runs on device storage, under FORCE_KA and
    # FORCE_DEVICE_EXCHANGE, against the host runs on the same ranks: the
    # line planes cross to the host for the gathered offsets and back, and at
    # the interface the θ planes stage through the host messages.
    section("positivity limiter: device storage against the host, decomposed")
    cpu = KernelAbstractions.CPU()
    function staged(build)
        CL.FORCE_KA[] = true
        CL.FORCE_DEVICE_EXCHANGE[] = true
        try
            return build()
        finally
            CL.FORCE_KA[] = false
            CL.FORCE_DEVICE_EXCHANGE[] = false
        end
    end
    function blast2(backend)
        s = build_solver(
            Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                    bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]), eos=gas,
                    ic=nothing),
            Numerics(n_global=(SPLITN, SPLITN, 1), art=ArtificialProperties(enabled=true),
                     cfl=0.4, control=StepControl(validity=:permissive),
                     positivity_limiter=true,
                     execution=Execution(dims=splitdims(1), storage=backend)))
        Q = allocate_state(s)
        initialize!(s, Q, ic)
        run!(s, Q; tfinal=1.0, nmax=20)
        return s, Q
    end
    s1, Q1 = blast2(CPUBackend())
    s2, Q2 = staged(() -> blast2(DeviceBackend(cpu)))
    check("device split x: bitwise against the host",
          gmax(maximum(abs.(parent(Q1) .- parent(Q2)))), 1e-300)
    check("device split x: counts and steps agree",
          CL.positivity_counts(s1) == CL.positivity_counts(s2) && s1.step == s2.step ?
          0.0 : 1.0, 0.5)
    # A pressure jump beside the interface, whose shock limits the faces about
    # the shared node from one side first, so that the exchange acts.
    function patched2(backend, flux)
        s = build_solver(
            Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                    bcs=((SlipWallBC(), SlipWallBC()), per3[2], per3[3]), eos=gas,
                    ic=nothing),
            Numerics(n_global=(96, 1, 1), art=ArtificialProperties(enabled=true), cfl=0.3,
                     control=StepControl(validity=:permissive), positivity_limiter=true,
                     filter=StateFilter(cfl=0.35),
                     patch_interfaces=PatchInterfaces(flux=flux, limited_ghost=true),
                     execution=Execution(patch_grid=(2, 1, 1), storage=backend)))
        Q = allocate_state(s)
        initialize!(s, Q, (x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                            p=1000 * (1 - tanh_blend(x, 0.45, 2 / 95)) +
                                              0.01))
        run!(s, Q; tfinal=1.0, nmax=30)
        return s, Q
    end
    for flux in (:closure, :ghost)
        s1, Q1 = patched2(CPUBackend(), flux)
        s2, Q2 = staged(() -> patched2(DeviceBackend(cpu), flux))
        worst = isempty(Q1.patches) ? 0.0 :
                maximum(maximum(abs.(parent(Q1.patches[i]) .- parent(Q2.patches[i])))
                        for i in eachindex(Q1.patches))
        check("device patches, :$flux: bitwise against the host", gmax(worst), 1e-300)
        check("device patches, :$flux: counts and steps agree",
              CL.positivity_counts(s1) == CL.positivity_counts(s2) && s1.step == s2.step ?
              0.0 : 1.0, 0.5)
    end

    # A refined level of tiles, which the level's rank subset holds, a tile
    # decomposed within its owners where they are several, at the global step
    # and subcycled, under either interface flux, against every patch on one
    # rank: the tiles' shared faces take one θ through the level's records and
    # communicator. The subcycled run's root step is three of the global run's,
    # and its limiter acts within the steps taken; at a lower ambient pressure,
    # where it acts sooner, a last-bit difference in the root's decomposed
    # running sums flips a θ in the cold gas and the states differ by 3e-5
    # after twelve steps.
    for flux in (:closure, :ghost), sub in (false, true)
        section("positivity limiter: refined tiles across ranks against one rank" *
                (sub ? ", subcycled" : "") * ", :$flux")
        function refined(comm_here)
            s = build_solver(Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                                     bcs=((SlipWallBC(), SlipWallBC()),
                                          (SlipWallBC(), SlipWallBC()), per3[3]),
                                     eos=gas, ic=nothing),
                             Numerics(n_global=(48, 48, 1),
                                      art=ArtificialProperties(enabled=true), cfl=0.4,
                                      control=StepControl(validity=:permissive),
                                      positivity_limiter=true,
                                      patch_interfaces=PatchInterfaces(flux=flux,
                                                                       limited_ghost=true),
                                      execution=Execution(comm=comm_here),
                                      amr=AMR(initial=BlockRegion((12, 12, 0), (24, 24, 1)),
                                              regrid_interval=0, subcycle=sub, tile=8)))
            Q = allocate_state(s)
            initialize!(s, Q, (x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                                p=1e-3 + exp(-((x - 0.5)^2 +
                                                               (y - 0.45)^2) / 0.004)))
            run!(s, Q; tfinal=1.0, nmax=20)
            return s, Q
        end
        rref, Qrref = refined(MPI.COMM_SELF)
        crref = CL.positivity_counts(rref)
        s, Q = refined(comm)
        c = CL.positivity_counts(s)
        rpatches = getfield(rref, :patches)
        worst = 0.0
        for (ps, q) in CL.eachpatch(s, Q)
            k = findfirst(p -> p.level == ps.patch.level && p.region == ps.patch.region,
                          rpatches)
            pr = CL.PatchSolver(rref, rpatches[k])
            off = ps.decomp.offset
            for j in 1:ps.decomp.n_local[2], i in 1:ps.decomp.n_local[1],
                n in 1:s.equations.n_cons
                a = q[padded_index(ps, i, j, 1), n]
                b = Qrref.patches[k][padded_index(pr, i + off[1], j + off[2], 1), n]
                worst = max(worst, abs(a - b))
            end
        end
        scale = maximum(q -> maximum(abs, parent(q)), Qrref.patches)
        tag = (sub ? "subcycled tiles" : "tiles") * ", :$flux"
        check("$tag: state against one rank (relative)", gmax(worst) / scale, 1e-8)
        check("$tag: clock against one rank", abs(s.t - rref.t) / rref.t, 1e-8)
        check("$tag: stage faces limited (relative difference)",
              abs(c.stage_limited - crref.stage_limited) / max(crref.stage_limited, 1),
              1e-2)
        # The root's passes drop the tiles' residual, and the face relation of
        # such a pass is measured at a face that depends on the split.
        check("$tag: filter faces limited (relative difference)",
              abs(c.filter_limited - crref.filter_limited) / max(crref.filter_limited, 1),
              1e-2)
        report = state_report(s, Q)
        check("$tag: inadmissible points at the end",
              report.inadmissible + report.negative_density, 0.5)
        sub && check("$tag, one rank: the limiter acted (expect > 0)",
                     crref.stage_limited > 0 ? 0.0 : 1.0, 0.5)
    end

    # Tiles at the corner of the r-z axis and the plane at z = 0, the level's
    # tiles held by the ranks of the level, at the global step and subcycled,
    # under either interface flux, against every patch on one rank: the θ of a
    # face two tiles share along r or along z crosses between ranks through
    # the level's records, and each tile's radial pass keeps its rates for its
    # z faces. As for the Cartesian tiles above, the limiter acts within the
    # twenty steps of the subcycled run, whose root step is three of the global
    # run's. The root has 36 nodes a side so that its blocks at eight ranks,
    # four along one dimension, keep the nine points the filter takes.
    for flux in (:closure, :ghost), sub in (false, true)
        section("positivity limiter: r-z tiles across ranks against one rank" *
                (sub ? ", subcycled" : "") * ", :$flux")
        function rztiled(comm_here)
            s = build_solver(Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                                     metric=CylindricalMetric(),
                                     bcs=((AxisBC(), SlipWallBC()), per3[2],
                                     (SymmetryPlaneBC(), SlipWallBC())),
                                     eos=gas, ic=nothing),
                             Numerics(n_global=(36, 1, 36),
                                      art=ArtificialProperties(enabled=true), cfl=0.3,
                                      control=StepControl(validity=:permissive),
                                      positivity_limiter=true,
                                      patch_interfaces=PatchInterfaces(flux=flux,
                                                                       limited_ghost=true),
                                      execution=Execution(comm=comm_here),
                                      amr=AMR(initial=BlockRegion((0, 0, 0), (17, 1, 17)),
                                              regrid_interval=0, subcycle=sub, tile=8)))
            Q = allocate_state(s)
            initialize!(s, Q, corner)
            run!(s, Q; tfinal=1.0, nmax=20)
            return s, Q
        end
        zref, Qzref = rztiled(MPI.COMM_SELF)
        czref = CL.positivity_counts(zref)
        s, Q = rztiled(comm)
        c = CL.positivity_counts(s)
        zpatches = getfield(zref, :patches)
        worst = 0.0
        for (ps, q) in CL.eachpatch(s, Q)
            k = findfirst(p -> p.level == ps.patch.level && p.region == ps.patch.region,
                          zpatches)
            pr = CL.PatchSolver(zref, zpatches[k])
            off = ps.decomp.offset
            n = ps.decomp.n_local
            for kk in 1:n[3], i in 1:n[1], m in 1:s.equations.n_cons
                a = q[padded_index(ps, i, 1, kk), m]
                b = Qzref.patches[k][padded_index(pr, i + off[1], 1, kk + off[3]), m]
                worst = max(worst, abs(a - b))
            end
        end
        scale = maximum(q -> maximum(abs, parent(q)), Qzref.patches)
        tag = (sub ? "subcycled r-z tiles" : "r-z tiles") * ", :$flux"
        check("$tag: state against one rank (relative)", gmax(worst) / scale, 1e-8)
        check("$tag: clock against one rank", abs(s.t - zref.t) / zref.t, 1e-8)
        check("$tag: stage faces limited (relative difference)",
              abs(c.stage_limited - czref.stage_limited) / max(czref.stage_limited, 1),
              1e-2)
        report = state_report(s, Q)
        check("$tag: inadmissible points at the end",
              report.inadmissible + report.negative_density, 0.5)
        sub && check("$tag, one rank: the limiter acted (expect > 0)",
                     czref.stage_limited > 0 ? 0.0 : 1.0, 0.5)
    end

    # The shell's admissible fallback on a box decomposed over its level's
    # ranks, limiter off, subcycled: each rank gathers the multilinear rings of
    # the others' components beside the chain's, against one rank, which reads
    # the parent's boxes directly. The shell takes the fallback at 346 nodes
    # by the last step of the one-rank run.
    section("shell fallback: a decomposed box against one rank")
    function boxed(comm_here)
        s = build_solver(Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                                 bcs=((SlipWallBC(), SlipWallBC()),
                                      (SlipWallBC(), SlipWallBC()), per3[3]),
                                 eos=gas, transport=ConstantTransport(mu0=0.0), ic=nothing),
                         Numerics(n_global=(48, 48, 1),
                                  art=ArtificialProperties(enabled=true), cfl=0.4,
                                  control=StepControl(validity=:permissive),
                                  execution=Execution(comm=comm_here),
                                  amr=AMR(initial=BlockRegion((20, 18, 0), (10, 10, 1)),
                                          regrid_interval=0, subcycle=true)))
        Q = allocate_state(s)
        initialize!(s, Q, (x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                            p=1e-3 + exp(-((x - 0.5)^2 +
                                                           (y - 0.45)^2) / 0.004)))
        run!(s, Q; tfinal=1.0, nmax=20)
        return s, Q
    end
    bref, Qbref = boxed(MPI.COMM_SELF)
    s, Q = boxed(comm)
    boxes = [p for p in getfield(s, :patches) if p.level == 1]
    span = isempty(boxes) ? 0 : MPI.Comm_size(boxes[1].decomp.comm)
    check("decomposed box: the box spans several ranks (expect > 1)",
          gmax(Float64(span)) > 1 ? 0.0 : 1.0, 0.5)
    bpatches = getfield(bref, :patches)
    worst = 0.0
    for (ps, q) in CL.eachpatch(s, Q)
        k = findfirst(p -> p.level == ps.patch.level, bpatches)
        pr = CL.PatchSolver(bref, bpatches[k])
        off = ps.decomp.offset
        for j in 1:ps.decomp.n_local[2], i in 1:ps.decomp.n_local[1],
            n in 1:s.equations.n_cons
            a = q[padded_index(ps, i, j, 1), n]
            b = Qbref.patches[k][padded_index(pr, i + off[1], j + off[2], 1), n]
            worst = max(worst, abs(a - b))
        end
    end
    scale = maximum(q -> maximum(abs, parent(q)), Qbref.patches)
    check("decomposed box: state against one rank (relative)", gmax(worst) / scale, 1e-8)
    check("decomposed box: clock against one rank", abs(s.t - bref.t) / bref.t, 1e-8)
end
