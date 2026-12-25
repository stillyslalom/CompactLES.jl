# What the I/O paths carry beyond the state array: the checkpoint's element type
# and mutable run state, the boundary-switch record, the frame numbering of a
# restarted FieldWriter, and the byte order the VTK headers declare. Included by
# runtests.jl, and runnable on its own:
#
#   julia --project=. test/io_tests.jl
#
# Serial. The decomposition-dependent half of the per-rank checkpoint is covered
# by test/mpi_tests.jl and the shared-file path by test/hdf5_tests.jl, both of
# which check the same header fields through their own readers.

if !@isdefined(CL)
    using MPI
    MPI.Init(threadlevel=:funneled)
    @isdefined(build_solver) || include(joinpath(@__DIR__, "build_solver.jl"))
    using CompactLES
    using Test
    const CL = CompactLES
end
using CompactLES: padded_index, global_xcoord, FieldSnapshot, hdf5_available,
                  PatchSolver, container_extension

const io_per = (PeriodicBC(), PeriodicBC())

# Dimension 1 is closed to hold a boundary condition under test; the other
# two are periodic, which keeps the grid small enough to build several of
# these.
io_solver(lo, hi; ) =
    build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=((lo, hi), io_per, io_per),
                ic=nothing),
        Numerics(n_global=(12, 12, 12), art=ArtificialProperties(enabled=false)))

io_state(solver) = begin
    Q = allocate_state(solver)
    initialize!(solver, Q, (x, y, z) -> Prim(u=(sin(2π * y), 0, 0),
                                             p=1 + 0.1cos(2π * z), rho=1 + 0.2x))
    Q
end

@testset "checkpoint carries the mutable run state" begin
    dir = mktempdir()
    # Under a directory that does not exist yet, which the writer creates.
    stem = joinpath(dir, "frames", "state")

    s = io_solver(ExtrapolationBC(), SlipWallBC())
    Q = io_state(s)
    s.t = 0.37
    s.step = 42
    s.cfl = 0.125            # what a StepControl retry leaves behind
    s.dt_prev = 1.5e-4
    s.rate_prev = 987.5
    s.filter_rate_prev = (12.5, 250.0, 0.0)
    save_checkpoint(s, Q, stem)
    @test isfile(stem * ".r0000.ckpt")

    s2 = io_solver(ExtrapolationBC(), SlipWallBC())
    Q2 = allocate_state(s2)
    load_checkpoint!(s2, Q2, stem)
    @test s2.t == 0.37
    @test s2.step == 42
    @test s2.cfl == 0.125
    @test s2.dt_prev == 1.5e-4
    @test s2.rate_prev == 987.5
    @test s2.filter_rate_prev == (12.5, 250.0, 0.0)
    @test all(Q2[padded_index(s2, i, j, k), c] == Q[padded_index(s, i, j, k), c]
              for c in 1:5, i in 1:12, j in 1:12, k in 1:12)

    # Another boundary condition changes what the face does for the rest of
    # the run; the configuration record refuses it unless the load allows it.
    sp = io_solver(SlipWallBC(), SlipWallBC())
    @test_throws "configuration mismatch" load_checkpoint!(sp, allocate_state(sp), stem)
    load_checkpoint!(sp, allocate_state(sp), stem; allow=(:boundaries,))
    @test sp.dt_prev == 1.5e-4

    # The set is replaced through `.tmp` files and a commit marker, neither of
    # which outlives a completed save.
    @test !isfile(stem * ".r0000.ckpt.tmp") && !isfile(CL._ckpt_marker(stem))
    # A `.tmp` without the marker is a write the job was killed in: the load
    # reads the previous file, and the next save writes over the remainder.
    write(stem * ".r0000.ckpt.tmp", "truncated")
    s3 = io_solver(ExtrapolationBC(), SlipWallBC())
    load_checkpoint!(s3, allocate_state(s3), stem)
    @test s3.step == 42
    # With the marker, the `.tmp` is the newer set's file, which the load
    # renames over the old one before it reads.
    s.step = 43
    open(io -> CL._write_checkpoint(io, s, Q, nothing), stem * ".r0000.ckpt.tmp", "w")
    write(CL._ckpt_marker(stem), "1")
    load_checkpoint!(s3, allocate_state(s3), stem)
    @test s3.step == 43
    @test !isfile(stem * ".r0000.ckpt.tmp") && !isfile(CL._ckpt_marker(stem))

    # The marker of a set that another number of ranks wrote: one rank reaches
    # one of its files, so neither the load nor the save may rename that file
    # and remove the marker, which would leave the rest of the set unmarked.
    s.step = 44
    tmp, marker = stem * ".r0000.ckpt.tmp", CL._ckpt_marker(stem)
    open(io -> CL._write_checkpoint(io, s, Q, nothing), tmp, "w")
    for (text, message) in (("4", "written by 4 rank(s) and this run has 1"),
                            ("", "unreadable commit marker"))
        write(marker, text)
        kept = read(stem * ".r0000.ckpt")
        @test_throws message load_checkpoint!(s3, allocate_state(s3), stem)
        @test_throws message save_checkpoint(s, Q, stem)
        @test isfile(tmp) && read(marker, String) == text
        @test read(stem * ".r0000.ckpt") == kept
    end
    rm(marker)
    rm(tmp)

    # A file of any other version is refused by its version word.
    other = read(stem * ".r0000.ckpt")
    other[9:16] .= reinterpret(UInt8, [Int64(CL.CKPT_VERSION - 1)])
    write(joinpath(dir, "other.r0000.ckpt"), other)
    @test_throws "version mismatch" load_checkpoint!(s, allocate_state(s),
                                                     joinpath(dir, "other"))

    # A file that ends early names itself and the part that was being read.
    whole = read(stem * ".r0000.ckpt")
    for (kept, part) in ((64, "header"), (length(whole) - 100, "state block"))
        write(joinpath(dir, "short.r0000.ckpt"), whole[1:kept])
        @test_throws "read the $part of $(joinpath(dir, "short.r0000.ckpt"))" (
            load_checkpoint!(s3, allocate_state(s3), joinpath(dir, "short")))
    end

    rm(dir; recursive=true)
end

@testset "restart continues the run bit for bit" begin
    # A Sod tube with the artificial properties on: the coefficients the last
    # right-hand side left on the patch size the first step after the
    # restart, so a checkpoint without them would take a different one.
    wall = (SlipWallBC(), SlipWallBC())
    mk(; art=ArtificialProperties()) = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(wall, io_per, io_per),
                ic=nothing), Numerics(n_global=(96, 1, 1), cfl=0.4, art=art))
    ic(x, y, z) = x < 0.5 ? Prim(u=(0, 0, 0), p=1.0, rho=1.0) :
                            Prim(u=(0, 0, 0), p=0.1, rho=0.125)
    dir = mktempdir()
    stem = joinpath(dir, "sod")
    s = mk()
    Q = allocate_state(s)
    initialize!(s, Q, ic)
    run!(s, Q; tfinal=1.0, nmax=20)
    save_checkpoint(s, Q, stem)
    @test maximum(s.beta_art) > 0          # the record is not trivially zero
    run!(s, Q; tfinal=1.0, nmax=40)

    r = mk()
    Qr = allocate_state(r)
    load_checkpoint!(r, Qr, stem)
    @test r.step == 20
    run!(r, Qr; tfinal=1.0, nmax=40)
    @test r.step == 40
    @test r.t == s.t
    @test r.dt_prev == s.dt_prev
    inner = CL.interior(s.decomp)
    @test parent(Qr)[inner, :] == parent(Q)[inner, :]
    @test r.mu_art[inner] == s.mu_art[inner]
    @test r.beta_art[inner] == s.beta_art[inner]

    # The primitives are current on return, so a callback may read them.
    r2 = mk()
    Q2 = allocate_state(r2)
    load_checkpoint!(r2, Q2, stem)
    @test all(r2.rho[I] == mixture_density(r2, Q2, I) for I in inner)

    # A solver that does not compute the coefficients is refused: it would
    # ignore a record the writer's next step depended on, and the reverse
    # would start from zeros the writer did not have.
    # The configuration record sees the change first; allowing it leaves the
    # coefficient record's own check in force.
    off = mk(art=ArtificialProperties(enabled=false))
    @test_throws "configuration mismatch" load_checkpoint!(
        off, allocate_state(off), stem)
    @test_throws "artificial-property mismatch" load_checkpoint!(
        off, allocate_state(off), stem; allow=(:numerics,))
    save_checkpoint(off, allocate_state(off), joinpath(dir, "off"))
    @test_throws "artificial-property mismatch" load_checkpoint!(
        mk(), allocate_state(s), joinpath(dir, "off"); allow=(:numerics,))
    rm(dir; recursive=true)
end

@testset "restart keeps the positivity limiter's bounds" begin
    # A tube of pressure ratio 1e5, whose rarefaction takes the internal energy
    # below the initial minimum, the scale of the bounds. The restart limits the
    # faces the uninterrupted run limits.
    wall = (SlipWallBC(), SlipWallBC())
    prob = Problem(eos=IdealSpecies("gas"; gamma=1.4, R=1.0),
                   domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(wall, io_per, io_per),
                   ic=(x, y, z) -> Prim(rho=x < 0.5 ? 1.0 : 0.125, u=(0.0, 0.0, 0.0),
                                        p=x < 0.5 ? 1.0 : 1e-5))
    num(limited) = Numerics(n_global=(100, 1, 1), cfl=0.4, positivity_limiter=limited,
                            patch_interfaces=PatchInterfaces(flux=:closure),
                            control=StepControl(validity=:permissive))
    bounds(s) = (s.positivity.eps_rho, s.positivity.eps_e)
    dir = mktempdir()
    stem = joinpath(dir, "limited")
    s, Q = setup(prob, num(true))
    run!(s, Q; tfinal=1.0, nmax=40)
    kept = bounds(s)
    @test kept[2] ≈ 0.01 * 1e-5 / 0.4
    save_checkpoint(s, Q, stem)
    p, Qp = setup(s, Q)                                 # a phase change, alike
    r, Qr = setup(prob, num(true))
    load_checkpoint!(r, Qr, stem)
    @test bounds(r) == bounds(p) == kept
    inner = CL.interior(s.decomp)
    run!(s, Q; tfinal=1.0, nmax=60)
    @test CL.positivity_counts(s).stage_limited > 0
    for (o, Qo) in ((r, Qr), (p, Qp))
        run!(o, Qo; tfinal=1.0, nmax=60)
        @test o.t == s.t && bounds(o) == kept
        @test parent(Qo)[inner, :] == parent(Q)[inner, :]
    end

    # A solver without the limiter refuses the file, naming the option, and
    # ignores the bounds when the load allows the difference; so does a phase
    # that turns it off. One turned on finds no bounds and takes its own.
    off, Qoff = setup(prob, num(false))
    @test_throws "positivity_limiter: file true, solver (absent)" load_checkpoint!(
        off, Qoff, stem)
    load_checkpoint!(off, Qoff, stem; allow=(:numerics,))
    @test off.step == 40 && off.positivity === nothing
    q, Qq = setup(s, Q; numerics=num(false))
    @test q.positivity === nothing
    on, Qon = setup(q, Qq; numerics=num(true))
    @test bounds(on) == (0.0, 0.0)
    run!(on, Qon; tfinal=1.0, nmax=61)
    @test 0 < bounds(on)[2] < kept[2]
    rm(dir; recursive=true)
end

@testset "restart keeps the limits of the implicit step" begin
    # A heat pulse at a CFL number far above the one the rule on the temperature
    # change needs, so that `dt_limit` sizes every step, then `dt_cap`, as a
    # rollback leaves it.
    prob = Problem(domain=((-1.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                   bcs=(io_per, io_per, io_per),
                   eos=IdealSpecies("gas"; R=1e-10, gamma=1 + 1e-10),
                   transport=ConstantTransport(mu0=1e-6, Pr=1e-6, Sc=1.0),
                   ic=(x, y, z) -> Prim(rho=1.0, u=(0.0, 0.0, 0.0),
                                        p=1e-10 * (1 + exp(-(x / 0.2)^2))))
    num(; implicit=ImplicitConduction(step_rule=:temperature, target_change=0.02),
        cfl=1e4) =
        Numerics(n_global=(64, 1, 1), cfl=cfl, art=ArtificialProperties(enabled=false),
                 filter=StateFilter(interval=0), implicit=implicit)
    limits(s) = (s.implicit.dt_limit, s.implicit.dt_cap)
    dir = mktempdir()
    stem = joinpath(dir, "implicit")
    s, Q = setup(prob, num())
    inner = CL.interior(s.decomp)
    # The first interval has no limit yet and is covered in pieces.
    run!(s, Q; tfinal=1e-3)
    for capped in (false, true)
        run!(s, Q; tfinal=1.0, nmax=s.step + 2)
        capped && (s.implicit.dt_cap = 0.3 * s.dt_prev)
        kept = limits(s)
        @test kept[1] < 1 && isfinite(kept[2]) == capped
        save_checkpoint(s, Q, stem)
        r, Qr = setup(prob, num())
        load_checkpoint!(r, Qr, stem)
        p, Qp = setup(s, Q)
        @test limits(r) == limits(p) == kept
        run!(s, Q; tfinal=1.0, nmax=s.step + 1)
        @test s.dt_prev == minimum(kept)                # the limit sizes the step
        run!(s, Q; tfinal=1.0, nmax=s.step + 3)
        for (o, Qo) in ((r, Qr), (p, Qp))
            run!(o, Qo; tfinal=1.0, nmax=s.step)
            @test (o.t, o.dt_prev, limits(o)) == (s.t, s.dt_prev, limits(s))
            @test parent(Qo)[inner, :] == parent(Q)[inner, :]
        end
    end
    # Another CFL number asked of a phase lifts the cap with the one a retry had
    # lowered; a phase without the scheme leaves the limits.
    p, _ = setup(s, Q; numerics=num(cfl=2e4))
    @test limits(p) == (s.implicit.dt_limit, Inf)
    e, _ = setup(s, Q; numerics=num(implicit=nothing))
    @test e.implicit === nothing && e.t == s.t == e.tstage
    # The scheme is one entry of the numerics, the caller's transport the same.
    diffs = CL.configuration_differences(CL.configuration_record(s),
                                         CL.configuration_record(e))
    @test first.(diffs) == ["numerics"]
    @test any(startswith("implicit.target_change: file 0.02"), last(only(diffs)))
    rm(dir; recursive=true)
end

@testset "hierarchy checkpoint: layout, tag history and bitwise continuation" begin
    # A regridded Sod run checkpointed between checks and continued from a
    # solver built with the initial region: the restart rebuilds the recorded
    # tile set, restores the tag history, and the continued states agree bit
    # for bit with the uninterrupted run, the regrids after the restart
    # included.
    wall = (SlipWallBC(), SlipWallBC())
    ic(x, y, z) = x < 0.5 ? Prim(u=(0, 0, 0), p=1.0, rho=1.0) :
                            Prim(u=(0, 0, 0), p=0.1, rho=0.125)
    initial = BlockRegion((85, 0, 0), (31, 1, 1))
    mk(; tile=0) = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(wall, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(201, 1, 1), cfl=0.2,
                 amr=AMR(initial=initial, subcycle=true, regrid_interval=5, tile=tile)))
    same(a, b, decomp) = (inner = CL.interior(decomp);
                          parent(a)[inner, :] == parent(b)[inner, :])
    dir = mktempdir()
    for (label, tile) in (("tiled", 8), ("box", 0))
        stem = joinpath(dir, label)
        s = mk(tile=tile)
        states = allocate_state(s)
        initialize!(s, states, ic)
        run!(s, states; tfinal=1.0, nmax=23)
        spec = getfield(s, :regrid)
        regs = level_regions(s, 1)
        created = deepcopy(spec.created)
        checks, last_step, t_save = spec.checks, spec.last_step, s.t
        @test regs != level_regions(mk(tile=tile), 1)   # the layout has moved
        save_checkpoint(s, states, stem)
        run!(s, states; tfinal=1.0, nmax=130)
        @test level_regions(s, 1) != regs                 # ...and moves again

        r = mk(tile=tile)
        sr = allocate_state(r)
        load_checkpoint!(r, sr, stem)
        rspec = getfield(r, :regrid)
        @test r.step == 23 && r.t == t_save
        @test level_regions(r, 1) == regs
        @test length(sr.patches) == length(r.patches) == length(regs) + 1
        @test rspec.created == created
        @test rspec.checks == checks && rspec.last_step == last_step
        run!(r, sr; tfinal=1.0, nmax=130)
        @test r.t == s.t && r.step == s.step == 130
        @test level_regions(r, 1) == level_regions(s, 1)
        @test getfield(r, :regrid).created == spec.created
        @test all(same(sr.patches[i], states.patches[i], s.patches[i].decomp)
                  for i in eachindex(states.patches))
        @test all(r.patches[i].beta_art == s.patches[i].beta_art
                  for i in eachindex(states.patches))
    end

    # A file of one hierarchy refused by a solver of another: unrefined, a
    # different lattice, and a static tiled level with no RegridSpec to
    # rebuild through.
    stem = joinpath(dir, "tiled")
    plain = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(wall, io_per, io_per),
                ic=nothing), Numerics(n_global=(201, 1, 1)))
    @test_throws "refinement mismatch" load_checkpoint!(plain, allocate_state(plain),
                                                        stem)
    other = mk(tile=4)
    @test_throws "tile mismatch" load_checkpoint!(other, allocate_state(other), stem)
    static = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(wall, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(201, 1, 1), amr=AMR(initial=initial, regrid_interval=0, tile=8)))
    @test_throws "cannot rebuild" load_checkpoint!(static, allocate_state(static),
                                                   stem; allow=(:numerics,))

    # A static three-level hierarchy round-trips onto the layout it was
    # built with and continues bit for bit; another level-2 region is refused.
    per3 = ntuple(_ -> io_per, 3)
    r1 = BlockRegion((40, 0, 0), (16, 1, 1))
    e1 = 3 * 16 - 2
    r2 = BlockRegion((3 * 40 + e1 ÷ 4, 0, 0), (e1 ÷ 2, 1, 1))
    mk3(regions) = build_solver(
        Problem(domain=((0.0, 2π), (0.0, 1.0), (0.0, 1.0)), bcs=per3, ic=nothing),
        Numerics(n_global=(96, 1, 1), art=ArtificialProperties(enabled=false),
                 amr=AMR(initial=regions, regrid_interval=0)))
    wave(x, y, z) = Prim(u=(0.5, 0, 0), p=1.0, rho=1 + 0.2sin(x))
    s3 = mk3([r1, r2])
    st3 = allocate_state(s3)
    initialize!(s3, st3, wave)
    run!(s3, st3; tfinal=1.0, nmax=5)
    save_checkpoint(s3, st3, joinpath(dir, "three"))
    run!(s3, st3; tfinal=1.0, nmax=10)
    q3 = mk3([r1, r2])
    sq3 = allocate_state(q3)
    load_checkpoint!(q3, sq3, joinpath(dir, "three"))
    @test nlevels(q3) == 3 && q3.step == 5
    run!(q3, sq3; tfinal=1.0, nmax=10)
    @test q3.t == s3.t
    @test all(same(sq3.patches[i], st3.patches[i], s3.patches[i].decomp) for i in eachindex(st3.patches))
    wrong = mk3([r1, BlockRegion((3 * 40 + e1 ÷ 4 + 2, 0, 0), (e1 ÷ 2 - 4, 1, 1))])
    @test_throws "level 2 layout mismatch" load_checkpoint!(
        wrong, allocate_state(wrong), joinpath(dir, "three"))
    rm(dir; recursive=true)
end

@testset "interface divergence rows survive regrids and a restart" begin
    # Every refined patch a regrid or a restart builds plans its divergence
    # with the source scheme's rows at both ends, box and tiled alike, and
    # the restarted run continues bit for bit.
    wall = (SlipWallBC(), SlipWallBC())
    ic(x, y, z) = x < 0.5 ? Prim(u=(0, 0, 0), p=1.0, rho=1.0) :
                            Prim(u=(0, 0, 0), p=0.1, rho=0.125)
    bl = lele_d1_6(closures=:brady_livescu)
    mk(; tile=0) = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(wall, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(201, 1, 1), cfl=0.2,
                 patch_interfaces=PatchInterfaces(divergence=bl),
                 amr=AMR(initial=BlockRegion((85, 0, 0), (31, 1, 1)), subcycle=true,
                         regrid_interval=5, tile=tile)))
    function rows_ok(s)
        all(getfield(s, :patches)[2:end]) do p
            ref = CL.plan_direction(p.decomp, lele_d1_6(), 1, p.h[1];
                                    lo_closures=bl.closures, hi_closures=bl.closures)
            p.plans.div_plans[1].clo == ref.clo && p.plans.div_plans[1].chi == ref.chi
        end
    end
    dir = mktempdir()
    for tile in (8, 0)
        stem = joinpath(dir, "tile$tile")
        s = mk(tile=tile)
        @test getfield(s, :schemes).interface_divergence === bl
        states = allocate_state(s)
        initialize!(s, states, ic)
        run!(s, states; tfinal=1.0, nmax=23)
        @test level_regions(s, 1) != level_regions(mk(tile=tile), 1)
        @test rows_ok(s)
        save_checkpoint(s, states, stem)
        run!(s, states; tfinal=1.0, nmax=40)
        r = mk(tile=tile)
        sr = allocate_state(r)
        load_checkpoint!(r, sr, stem)
        @test rows_ok(r)
        run!(r, sr; tfinal=1.0, nmax=40)
        @test r.t == s.t && level_regions(r, 1) == level_regions(s, 1)
        @test rows_ok(r)
        @test all(eachindex(states.patches)) do i
            inner = CL.interior(s.patches[i].decomp)
            parent(sr.patches[i])[inner, :] == parent(states.patches[i])[inner, :]
        end
    end
    rm(dir; recursive=true)
end

@testset "checkpoint round trip in Float32" begin
    T = Float32
    dir = mktempdir()
    stem = joinpath(dir, "f32")
    mk32() = build_solver(
        Problem(domain=((0.0, one(T)), (0.0, one(T)), (0.0, one(T))),
                bcs=ntuple(_ -> io_per, 3), transport=ConstantTransport{T}(),
                eos=IdealSpecies(T, "gas"; R=1.0, gamma=1.4), ic=nothing),
        Numerics(n_global=(12, 12, 12), art=ArtificialProperties{T}(enabled=false),
                 deriv=lele_d1_6(T), filter=compact_filter(T(0.45), T)))
    s = mk32()
    Q = io_state(s)
    @test parent(Q) isa Array{T,4}
    s.t = T(0.25)
    s.step = 5
    save_checkpoint(s, Q, stem)

    s2 = mk32()
    Q2 = allocate_state(s2)
    load_checkpoint!(s2, Q2, stem)
    @test s2.step == 5
    @test all(Q2[padded_index(s2, i, j, k), c] == Q[padded_index(s, i, j, k), c]
              for c in 1:5, i in 1:12, j in 1:12, k in 1:12)

    # The payload is raw binary, so reading a Float32 block at Float64 does not
    # produce wrong numbers, it runs off the end of the file. The element type
    # is stored to make that a message instead.
    s64 = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=ntuple(_ -> io_per, 3),
                ic=nothing),
        Numerics(n_global=(12, 12, 12), art=ArtificialProperties(enabled=false)))
    @test_throws "element type mismatch" load_checkpoint!(s64,
                                                          allocate_state(s64),
                                                          stem)
    rm(dir; recursive=true)
end

@testset "checkpoint configuration record" begin
    # The record separates what the header's names and extents cannot: the same
    # species names over different constants, a changed coefficient in a
    # thermodynamic table, a different energy reference, and a different
    # numerical or boundary configuration over the same state layout.
    line = (SlipWallBC(), SlipWallBC())
    mk(; eos, transport=ConstantTransport(), deriv=lele_d1_6(), filter_interval=1) =
        build_solver(Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                             bcs=(line, io_per, io_per), eos=eos, transport=transport,
                             ic=nothing),
                     Numerics(n_global=(12, 1, 1), art=ArtificialProperties(enabled=false),
                              deriv=deriv, filter=StateFilter(interval=filter_interval)))
    rec(s) = CL.configuration_record(s)
    groups(a, b) = first.(CL.configuration_differences(rec(a), rec(b)))
    pair(g1, g2) = IdealMixture([IdealSpecies("a", 1.0, g1), IdealSpecies("b", 2.0, g2)])

    # Equivalent configurations built twice produce the same record, the
    # tabulated ones included.
    air = ["N2", "O2"]
    n9() = Nasa9Mixture(air)
    @test isempty(groups(mk(eos=pair(1.4, 1.6)), mk(eos=pair(1.4, 1.6))))
    @test isempty(groups(mk(eos=n9(), transport=CeaTransport(n9())),
                         mk(eos=n9(), transport=CeaTransport(n9()))))
    # Keyed on content: no entry carries a module path, so moving a type into
    # another module leaves old checkpoints loadable.
    r = rec(mk(eos=n9(), transport=CeaTransport(n9())))
    @test !any(v -> occursin("CompactLES.", v), r.values)
    @test "eos.sp[2].intervals[1].a[3]" in r.paths

    # Thermodynamics: the same names with a different gamma, one NASA-9
    # coefficient changed by one part in 1e12, another energy reference, and
    # the species order.
    @test groups(mk(eos=pair(1.4, 1.6)), mk(eos=pair(1.4, 1.5))) == ["thermodynamics"]
    sp = n9().sp
    iv = sp[2].intervals[1]
    nudged = CL.Nasa9Interval(iv.Tmin, iv.Tmax,
                              ntuple(i -> i == 3 ? iv.a[3] * (1 + 1e-12) : iv.a[i], 7),
                              iv.b1)
    o2 = CL.Nasa9Species(sp[2].name, sp[2].R, [nudged; sp[2].intervals[2:end]])
    @test groups(mk(eos=n9()), mk(eos=Nasa9Mixture([sp[1], o2]))) == ["thermodynamics"]
    @test groups(mk(eos=n9()), mk(eos=Nasa9Mixture(air; reference=:formation))) ==
          ["thermodynamics"]
    @test "thermodynamics" in groups(mk(eos=pair(1.4, 1.6)),
                                     mk(eos=IdealMixture([IdealSpecies("b", 2.0, 1.6),
                                                          IdealSpecies("a", 1.0, 1.4)])))

    dir = mktempdir()
    stem = joinpath(dir, "record")
    s = mk(eos=pair(1.4, 1.6))
    save_checkpoint(s, allocate_state(s), stem)
    load_checkpoint!(mk(eos=pair(1.4, 1.6)), allocate_state(s), stem)
    err = try
        load_checkpoint!(mk(eos=pair(1.4, 1.5)), allocate_state(s), stem;
                         allow=CL.CONFIG_ALLOWABLE_GROUPS)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("configuration mismatch", err)
    @test occursin("eos.sp[2].gamma: file 1.6, solver 1.5", err)
    @test occursin("cannot be allowed", err)
    @test_throws ArgumentError load_checkpoint!(s, allocate_state(s), stem;
                                                allow=(:thermodynamics,))
    @test_throws ArgumentError load_checkpoint!(s, allocate_state(s), stem;
                                                allow=(:filter,))
    n9_stem = joinpath(dir, "nasa9")
    save_checkpoint(mk(eos=n9()), allocate_state(mk(eos=n9())), n9_stem)
    @test_throws "configuration mismatch" load_checkpoint!(
        mk(eos=Nasa9Mixture([sp[1], o2])), allocate_state(mk(eos=n9())), n9_stem)
    # The extrapolation policy decides the temperature a stored energy means
    # beyond the fitted range, so it is a thermodynamics entry: a checkpoint
    # written under `:polynomial` refuses the default `:linear` mixture, naming
    # the entry, and loads into a mixture that states `:polynomial`.
    poly() = Nasa9Mixture(air; extrapolate=:polynomial)
    poly_stem = joinpath(dir, "nasa9_polynomial")
    save_checkpoint(mk(eos=poly()), allocate_state(mk(eos=poly())), poly_stem)
    err = try
        load_checkpoint!(mk(eos=n9()), allocate_state(mk(eos=n9())), poly_stem)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("eos.extrapolate: file :polynomial, solver :linear", err)
    @test occursin("cannot be allowed", err)
    load_checkpoint!(mk(eos=poly()), allocate_state(mk(eos=poly())), poly_stem)

    # Numerics, transport and boundaries: refused by default, accepted when
    # the group is named, and the state is restored either way.
    s.step = 3
    save_checkpoint(s, allocate_state(s), stem)
    for (kw, group) in (((deriv=lele_d1_8(),), :numerics),
                        ((filter_interval=2,), :numerics),
                        ((transport=ConstantTransport(mu0=1e-3),), :transport))
        other = mk(; eos=pair(1.4, 1.6), kw...)
        e = try
            load_checkpoint!(other, allocate_state(other), stem)
            ""
        catch x
            sprint(showerror, x)
        end
        @test occursin("allow = (:$group,)", e)
        @test_logs (:info, r"allowed configuration change") match_mode=:any begin
            load_checkpoint!(other, allocate_state(other), stem; allow=(group,))
        end
        @test other.step == 3
    end
    wall = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                bcs=((NoSlipWallBC(Twall=1.0), SlipWallBC()), io_per, io_per),
                eos=pair(1.4, 1.6), ic=nothing),
        Numerics(n_global=(12, 1, 1), art=ArtificialProperties(enabled=false)))
    @test_throws "boundaries" load_checkpoint!(wall, allocate_state(wall), stem)
    load_checkpoint!(wall, allocate_state(wall), stem; allow=(:boundaries,))

    # Azimuthal mode truncation is a numerics entry, present only when on, so
    # a record from before the entry existed matches a solver without it and
    # differs from one with it in the numerics group alone.
    cyl(κ) = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 2π), (0.0, 1.0)), metric=CylindricalMetric(),
                bcs=((AxisBC(), SlipWallBC()), io_per, io_per), ic=nothing),
        Numerics(n_global=(12, 16, 1), art=ArtificialProperties(enabled=false),
                 polar_truncation=κ))
    on, off = cyl(1.0), cyl(0.0)
    @test !("polar_truncation" in rec(off).paths)
    @test groups(on, off) == ["numerics"]
    predates = rec(on)
    keep = findall(!=("polar_truncation"), predates.paths)
    predates = CL.ConfigurationRecord(predates.version, predates.groups[keep],
                                      predates.paths[keep], predates.values[keep])
    @test isempty(CL.configuration_differences(predates, rec(off)))
    # The parent-level masks of a refined solver, entered where changed.
    level = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(line, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(48, 1, 1),
                 amr=AMR(initial=BlockRegion((16, 0, 0), (12, 1, 1)), regrid_interval=0)))
    plain = rec(level)
    @test !any(startswith("child_mask"), plain.paths)
    changed = CL.with_knob(CL.MASK_CHILD_SENSORS => false, CL.CHILD_MASK_REACH => 3) do
        rec(level)
    end
    @test CL.configuration_differences(plain, changed) ==
          ["numerics" => ["child_mask.sensors: file (absent), solver false",
                          "child_mask.reach: file (absent), solver 3"]]
    cyl_stem = joinpath(dir, "truncated")
    save_checkpoint(on, allocate_state(on), cyl_stem)
    @test_throws "allow = (:numerics,)" load_checkpoint!(off, allocate_state(off),
                                                         cyl_stem)
    load_checkpoint!(off, allocate_state(off), cyl_stem; allow=(:numerics,))
    save_checkpoint(off, allocate_state(off), cyl_stem)
    load_checkpoint!(cyl(0.0), allocate_state(off), cyl_stem)

    bytes = read(stem * ".r0000.ckpt")
    image = take!(CL._write_configuration(IOBuffer(), rec(s)))
    at = findfirst(image, bytes)

    # A record of another version cannot be compared entry by entry.
    newer = copy(bytes)
    newer[first(at):first(at)+7] .= reinterpret(UInt8, [Int64(99)])
    write(joinpath(dir, "newer.r0000.ckpt"), newer)
    @test_throws "record version mismatch" load_checkpoint!(
        s, allocate_state(s), joinpath(dir, "newer"))
    rm(dir; recursive=true)
end

@testset "FieldWriter start_index continues a frame sequence" begin
    dir = mktempdir()
    s = io_solver(SlipWallBC(), SlipWallBC())
    Q = io_state(s)
    # Also a prefix whose directory does not exist, which the writer creates.
    writer = FieldWriter(joinpath(dir, "out", "field"); fields=(:rho,),
                         start_index=12)
    writer(s, Q)
    s.t = 0.1
    writer(s, Q)
    @test isfile(joinpath(dir, "out", "field_0012.pvtr"))
    @test isfile(joinpath(dir, "out", "field_0013.pvtr"))
    @test !isfile(joinpath(dir, "out", "field_0000.pvtr"))

    pvd = read(joinpath(dir, "out", "field.pvd"), String)
    @test occursin("field_0012.pvtr", pvd)
    @test occursin("field_0013.pvtr", pvd)
    @test !occursin("field_0000", pvd)

    # The default writer is unchanged by the keyword.
    plain = FieldWriter(joinpath(dir, "plain"); fields=(:rho,))
    plain(s, Q)
    @test isfile(joinpath(dir, "plain_0000.pvtr"))

    # The HDF5 format names what it needs when the extension is not loaded, at
    # construction rather than at the first frame; test/hdf5_tests.jl covers it
    # when it is. An unknown format is refused.
    hdf5_available() ||
        @test_throws "using HDF5" FieldWriter(joinpath(dir, "h5"); format=:hdf5)
    @test_throws ArgumentError FieldWriter(joinpath(dir, "nc"); format=:netcdf)
    @test plain.format === :vtk
    rm(dir; recursive=true)
end

@testset "multiblock VTK: one piece per patch, covered nodes blanked" begin
    # Four 37-node tiles of a 2-D level under a 48 x 48 root: five pieces
    # under one index, the root carrying the ghost array that blanks the
    # nodes the tiles cover entirely and the tiles carrying none.
    solver = build_solver(
        Problem(domain=((0.0, 2π), (0.0, 2π), (0.0, 1.0)), bcs=(io_per, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(48, 48, 1), art=ArtificialProperties(enabled=false),
                 amr=AMR(initial=BlockRegion((12, 12, 0), (24, 24, 1)), regrid_interval=0,
                         tile=12)))
    states = allocate_state(solver)
    initialize!(solver, states, (x, y, z) ->
        Prim(u=(0.4, 0.3, 0), p=1.0, rho=1 + 0.1 * sin(x) * sin(y)))
    dir = mktempdir()
    save_vtk(solver, states, joinpath(dir, "amr"); fields=(:rho, :velocity))
    vtm = read(joinpath(dir, "amr.vtm"), String)
    @test count("<DataSet", vtm) == 5
    @test count("<Block", vtm) == 2
    @test length(filter(endswith(".vtr"), readdir(dir))) == 5
    root_piece = read(joinpath(dir, "amr.L0.T0001.r0000.vtr"), String)
    @test occursin("Name=\"vtkGhostType\"", root_piece)
    @test occursin("Name=\"rho\"", root_piece) && occursin("Name=\"velocity\"", root_piece)
    tile_piece = read(joinpath(dir, "amr.L1.T0001.r0000.vtr"), String)
    @test !occursin("vtkGhostType", tile_piece)
    @test occursin("WholeExtent=\"0 36 0 36 0 0\"", tile_piece)
    # The ghost array hides exactly the fully covered root nodes: the
    # interior of the 24 x 24 region, 23 x 23 nodes, and not its faces.
    root = PatchSolver(solver, solver.patches[1])
    ranges = CL._output_ranges(root, (1, 1, 1), nothing)
    ghost = CL._vtk_ghost_points(root, ranges)
    @test count(==(CL.VTK_HIDDENPOINT), ghost) == 23 * 23
    @test count(==(0xff), root.amr.covered) == 23 * 23
    @test container_extension(solver) == ".vtm"

    # A FieldWriter on the state vector numbers .vtm frames into its .pvd.
    writer = FieldWriter(joinpath(dir, "series"); fields=(:rho,))
    writer(solver, states)
    @test isfile(joinpath(dir, "series_0000.vtm"))
    @test occursin("series_0000.vtm", read(joinpath(dir, "series.pvd"), String))

    # A slice names a root plane: through the refined region it reaches the
    # tiles the plane meets (root node 20 is inside the first tile column
    # only), outside it the root alone, and beyond the domain it is refused.
    save_vtk(solver, states, joinpath(dir, "cut"); fields=(:rho,), slice=(1, 20))
    @test count("<DataSet", read(joinpath(dir, "cut.vtm"), String)) == 3
    save_vtk(solver, states, joinpath(dir, "edge"); fields=(:rho,), slice=(1, 5))
    @test count("<DataSet", read(joinpath(dir, "edge.vtm"), String)) == 1
    @test_throws ArgumentError save_vtk(solver, states, joinpath(dir, "bad");
                                        fields=(:rho,), slice=(1, 49))
    # A stride acts in each patch's own node space.
    save_vtk(solver, states, joinpath(dir, "coarse"); fields=(:rho,), stride=2)
    @test occursin("WholeExtent=\"0 18 0 18 0 0\"",
                   read(joinpath(dir, "coarse.L1.T0001.r0000.vtr"), String))
    rm(dir; recursive=true)
end

# The `FieldData` record of a VTK file, read from its ASCII arrays as a reader
# would: a string array as the strings its zero-terminated codes spell, an
# `Int64` or `Float64` array as numbers. The header ends at the appended data.
function read_vtk_record(path)
    raw = read(path)
    stop = findfirst(codeunits("<AppendedData"), raw)
    head = String(raw[1:(stop === nothing ? length(raw) : first(stop) - 1)])
    rec = Dict{String,Vector}()
    block = match(r"<FieldData>(.*?)</FieldData>"s, head)
    block === nothing && return rec
    pat = r"<(?:Data)?Array type=\"(\w+)\" Name=\"([^\"]+)\" " *
          r"NumberOfTuples=\"(\d+)\" format=\"ascii\">([^<]*)<"
    for m in eachmatch(pat, block.captures[1])
        kind, name, n, body = m.captures[1], m.captures[2], parse(Int, m.captures[3]),
                              split(m.captures[4])
        if kind == "String"
            strs, cur = String[], UInt8[]
            for b in parse.(UInt8, body)
                if b == 0
                    push!(strs, String(copy(cur)))
                    empty!(cur)
                else
                    push!(cur, b)
                end
            end
            rec[name] = strs
        else
            rec[name] = parse.(kind == "Int64" ? Int64 : Float64, body)
        end
        length(rec[name]) == n || error("$name: $(length(rec[name])) values, not $n")
    end
    return rec
end

# The three coordinate vectors of a rectilinear piece, the first three
# appended blocks.
function vtr_coordinates(path)
    raw = read(path)
    pos = last(findfirst(codeunits("<AppendedData encoding=\"raw\">\n_"), raw)) + 1
    out = Vector{Float64}[]
    for _ in 1:3
        n = Int(only(reinterpret(UInt64, raw[pos:pos+7])))
        push!(out, collect(reinterpret(Float64, raw[pos+8:pos+7+n])))
        pos += 8 + n
    end
    return out
end

@testset "domain accessors: conditions and bounds of the whole domain" begin
    walls = (SlipWallBC(), SlipWallBC())
    s = build_solver(
        Problem(domain=((-1.0, -1.0 + 1.0), (0.5, 0.5 + 1.0), (0.0, 0.0 + 1.0)),
                bcs=(walls, io_per, io_per), ic=nothing),
        Numerics(n_global=(12, 12, 12), art=ArtificialProperties(enabled=false)))
    @test boundary_conditions(s) == (walls, io_per, io_per)
    @test domain_bounds(s) == ((-1.0, 0.5, 0.0), (0.0, 1.5, 1.0))
    @test CL.boundary_kinds(s) == ((:open, :open), (:periodic, :periodic),
                                   (:periodic, :periodic))
    # The folds: the spherical origin and poles are axes, their bounds the
    # faces half a spacing outside the first and last nodes.
    sph = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, π), (0.0, 2π)), metric=SphericalMetric(),
                bcs=((OriginBC(), SlipWallBC()), (PoleBC(), PoleBC()), io_per), ic=nothing),
        Numerics(n_global=(16, 16, 12), art=ArtificialProperties(enabled=false)))
    @test CL.boundary_kinds(sph) == ((:axis, :open), (:axis, :axis),
                                     (:periodic, :periodic))
    lo, hi = domain_bounds(sph)
    @test lo == (0.0, 0.0, 0.0) && hi[1] == 1.0 && hi[2] ≈ π && hi[3] ≈ 2π
    @test global_xcoord(sph, 2, 1) ≈ lo[2] + sph.h[2] / 2
    # A stretched dimension's bounds are the mapping's endpoints.
    st = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(walls, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(16, 12, 1),
                 stretch=(sine_cluster(0.0, 1.0, 0.3, 0.4), nothing, nothing),
                 art=ArtificialProperties(enabled=false)))
    @test domain_bounds(st)[1][1] ≈ 0.0 atol = 1e-15
    @test domain_bounds(st)[2][1] ≈ 1.0
    # A slab layout: the domain's conditions, not the interface markers on
    # the slabs' internal faces.
    slabs = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(walls, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(32, 12, 1), art=ArtificialProperties(enabled=false),
                 execution=Execution(patch_grid=(2, 1, 1))))
    @test any(p -> p.bcs[1][2] isa CL.InterfaceBC, slabs.patches)
    @test boundary_conditions(slabs) == (walls, io_per, io_per)
    # Without per-species gas constants, none is recorded.
    @test CL._gas_constants(StiffenedGas()) === nothing
    nasa = Nasa9Mixture(["He", "Ar"])
    @test CL._gas_constants(nasa) == Float64.(nasa.Rk)
end

@testset "VTK FieldData records the run" begin
    dir = mktempdir()
    eos = IdealMixture([IdealSpecies{Float64}("light", 2.0, 1.4),
                        IdealSpecies{Float64}("heavy", 0.5, 1.1)])
    walls = (SlipWallBC(), SlipWallBC())
    s = build_solver(
        Problem(domain=((-1.0, -1.0 + 2.0), (0.5, 0.5 + 1.0), (0.0, 0.0 + 1.0)), eos=eos,
                bcs=(walls, io_per, io_per), ic=nothing),
        Numerics(n_global=(24, 12, 1), art=ArtificialProperties(enabled=false)))
    Q = allocate_state(s)
    initialize!(s, Q, (x, y, z) -> Prim(Y=(0.3, 0.7), u=(0.1, 0, 0), p=1.0, rho=2 + x))
    s.t = 0.375
    expected = Dict{String,Vector}(
        "species_names" => ["light", "heavy"], "gas_constants" => [2.0, 0.5],
        "metric" => ["cartesian"],
        "boundary" => ["open", "open", "periodic", "periodic", "periodic", "periodic"],
        "domain" => [-1.0, 1.0, 0.5, 1.5, 0.0, 1.0], "TIME" => [0.375],
        "n_global" => [24, 12, 1], "n_sampled" => [24, 12, 1], "stride" => [1, 1, 1])
    save_vtk(s, Q, joinpath(dir, "plain"); fields=(:rho, :Y))
    for f in ("plain.pvtr", "plain.r0000.vtr")
        @test read_vtk_record(joinpath(dir, f)) == expected
    end
    # The arrays in the order the docstring lists them.
    txt = read(joinpath(dir, "plain.pvtr"), String)
    @test [m.captures[1] for m in eachmatch(r"Name=\"(\w+)\" NumberOfTuples", txt)] ==
          ["species_names", "gas_constants", "metric", "boundary", "domain", "TIME",
           "n_global", "n_sampled", "stride"]

    # Strided: from the record and the written coordinates a reader recovers
    # the spacing, the period of the periodic dimension and the wall bounds.
    # `n_global` stays the solver's node count and `n_sampled` is the count of
    # the grid as written.
    save_vtk(s, Q, joinpath(dir, "coarse"); fields=(:rho,), stride=(3, 2, 1))
    rec = read_vtk_record(joinpath(dir, "coarse.pvtr"))
    @test rec["stride"] == [3, 2, 1] && rec["n_global"] == [24, 12, 1]
    @test rec["n_sampled"] == [8, 6, 1]
    @test read_vtk_record(joinpath(dir, "coarse.r0000.vtr")) == rec
    cx, cy, _ = vtr_coordinates(joinpath(dir, "coarse.r0000.vtr"))
    @test [length(cx), length(cy)] == rec["n_sampled"][1:2]
    hx, hy = (cx[2] - cx[1]) / rec["stride"][1], (cy[2] - cy[1]) / rec["stride"][2]
    @test (rec["n_global"][1] - 1) * hx ≈ rec["domain"][2] - rec["domain"][1]
    @test rec["n_global"][2] * hy ≈ rec["domain"][4] - rec["domain"][3]
    @test cx[1] == rec["domain"][1] && cy[1] == rec["domain"][3]

    # A slice keeps the record, in the container and the piece.
    save_vtk(s, Q, joinpath(dir, "cut"); fields=(:rho,), slice=(1, 7), stride=2)
    for f in ("cut.pvtr", "cut.r0000.vtr")
        rec = read_vtk_record(joinpath(dir, f))
        @test rec["stride"] == [2, 2, 2] && rec["domain"] == expected["domain"]
        @test rec["n_global"] == [24, 12, 1] && rec["n_sampled"] == [1, 6, 1]
    end

    # Mirror planes: the bounds are the planes, half a spacing outside the
    # first and last written nodes of a strided file, with the spacing from
    # the bounds and the node count (L/N with both ends folded, L/(N - 1/2)
    # with one).
    for (bc, folds) in (((SymmetryPlaneBC(), SymmetryPlaneBC()), 2),
                        ((SymmetryPlaneBC(), SlipWallBC()), 1))
        m = build_solver(
            Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(bc, io_per, io_per),
                    ic=nothing),
            Numerics(n_global=(16, 12, 1), art=ArtificialProperties(enabled=false)))
        Qm = allocate_state(m)
        initialize!(m, Qm, (x, y, z) -> Prim(p=1.0, rho=1 + x))
        stem = joinpath(dir, "mirror$folds")
        save_vtk(m, Qm, stem; fields=(:rho,), stride=3)
        rec = read_vtk_record(stem * ".pvtr")
        @test rec["boundary"][1:2] == (folds == 2 ? ["mirror", "mirror"] :
                                                    ["mirror", "open"])
        lo, hi = rec["domain"][1], rec["domain"][2]
        N = rec["n_global"][1]
        h = (hi - lo) / (folds == 2 ? N : N - 0.5)
        cx = vtr_coordinates(stem * ".r0000.vtr")[1]
        @test cx[1] ≈ lo + h / 2
        @test cx[2] - cx[1] ≈ rec["stride"][1] * h
        @test cx[end] ≈ (folds == 2 ? hi - h / 2 : hi)
    end

    # A resolved angle: the structured piece and container, with the axis.
    cyl = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 2π), (0.0, 1.0)), metric=CylindricalMetric(),
                bcs=((AxisBC(), SlipWallBC()), io_per, io_per), ic=nothing),
        Numerics(n_global=(12, 16, 1), art=ArtificialProperties(enabled=false)))
    Qc = allocate_state(cyl)
    initialize!(cyl, Qc, (r, θ, z) -> Prim(p=1.0, rho=1 + r^2))
    save_vtk(cyl, Qc, joinpath(dir, "disk"); fields=(:rho,))
    for f in ("disk.pvts", "disk.r0000.vts")
        rec = read_vtk_record(joinpath(dir, f))
        @test rec["metric"] == ["cylindrical"] && rec["species_names"] == ["gas"]
        @test rec["boundary"] == ["axis", "open", "periodic", "periodic", "periodic",
                                  "periodic"]
        @test rec["domain"] ≈ [0.0, 1.0, 0.0, 2π, 0.0, 1.0]
    end

    # A refined run: the index and every piece, each piece with its level, the
    # root grid's node count and its own patch's count as written, which the
    # index, holding no one grid, leaves out.
    amr = build_solver(
        Problem(domain=((0.0, 2π), (0.0, 2π), (0.0, 1.0)), bcs=(io_per, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(48, 48, 1), art=ArtificialProperties(enabled=false),
                 amr=AMR(initial=BlockRegion((12, 12, 0), (24, 24, 1)), regrid_interval=0,
                         tile=12)))
    states = allocate_state(amr)
    initialize!(amr, states, (x, y, z) -> Prim(u=(0.4, 0.3, 0), p=1.0, rho=1.0))
    save_vtk(amr, states, joinpath(dir, "amr"); fields=(:rho,), stride=2)
    rec = read_vtk_record(joinpath(dir, "amr.vtm"))
    @test !haskey(rec, "level") && rec["n_global"] == [48, 48, 1]
    @test !haskey(rec, "n_sampled")
    @test rec["stride"] == [2, 2, 2] && rec["domain"] ≈ [0, 2π, 0, 2π, 0, 1]
    for (f, ℓ) in (("amr.L0.T0001.r0000.vtr", 0), ("amr.L1.T0001.r0000.vtr", 1))
        piece = read_vtk_record(joinpath(dir, f))
        @test piece["level"] == [ℓ]
        # One rank holds the whole patch, so the piece is the patch as written.
        cx, cy, _ = vtr_coordinates(joinpath(dir, f))
        @test piece["n_sampled"] == [length(cx), length(cy), 1]
        @test delete!(delete!(copy(piece), "level"), "n_sampled") == rec
    end
    @test read_vtk_record(joinpath(dir, "amr.L0.T0001.r0000.vtr"))["n_sampled"] ==
          [24, 24, 1]
    @test boundary_conditions(amr) == (io_per, io_per, io_per)
    rm(dir; recursive=true)
end

@testset "field_snapshot: the unpadded grid and fields in memory" begin
    # A density linear in the coordinates and a sheared velocity make every
    # gathered value definitional: the snapshot must reproduce them at its
    # own coordinates, and the derived fields must equal the padded ones.
    rho_fn(x, y, z) = 1 + 0.1x + 0.2y + 0.3z
    solver = build_solver(
        Problem(domain=((0.0, 2.0), (0.0, 1.0), (0.0, 0.5)), bcs=(io_per, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(24, 16, 12)))
    Q = allocate_state(solver)
    initialize!(solver, Q, (x, y, z) ->
        Prim(u=(sin(2π * y), 0, 0), p=1.0, rho=rho_fn(x, y, z)))
    run!(solver, Q; tfinal=1.0, nmax=1)
    beta_before = copy(solver.beta_art)
    snap = field_snapshot(solver, Q; fields=(:rho, :velocity, :Y, :vorticity_magnitude,
                                             :beta_art))
    @test snap isa FieldSnapshot{Float64}
    @test size(snap) == (24, 16, 12)
    @test snap.coords == ntuple(d -> [global_xcoord(solver, d, g)
                                      for g in 1:solver.n_global[d]], 3)
    @test snap.t == solver.t && snap.step == 1
    @test (snap.level, snap.offset) == (0, (0, 0, 0)) && !any(snap.covered)
    @test Set(keys(snap)) == Set((:rho, :velocity, :Y, :vorticity_magnitude, :beta_art))
    @test size(snap[:velocity]) == (24, 16, 12, 3)
    @test size(snap[:Y]) == (24, 16, 12, 1)
    interior(a) = a[padded_index(solver, 1, 1, 1):padded_index(solver, 24, 16, 12)]
    for name in (:rho, :beta_art, :vorticity_magnitude)
        @test snap[name] == interior(field_array(solver, Q, name))
    end
    @test snap[:velocity][:, :, :, 1] == interior(field_array(solver, Q, :u))
    @test solver.beta_art == beta_before
    X, Y, Z = cartesian_coordinates(snap)
    @test X[:, 1, 1] == snap.coords[1] && Z[1, 1, :] == snap.coords[3]
    @test occursin("24 × 16 × 12", sprint(show, snap))

    @test_throws ArgumentError field_snapshot(solver, Q; fields=(:bogus,))
    @test_throws ArgumentError field_snapshot(solver, Q; fields=(:rho, :rho))

    # The patch-layout form: one snapshot per patch, the root first, each
    # tile at its level's spacing and offset, and the root's fully covered
    # nodes flagged as the VTK ghost array blanks them.
    amr = build_solver(
        Problem(domain=((0.0, 2π), (0.0, 2π), (0.0, 1.0)), bcs=(io_per, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(48, 48, 1), art=ArtificialProperties(enabled=false),
                 amr=AMR(initial=BlockRegion((12, 12, 0), (24, 24, 1)), regrid_interval=0,
                         tile=12)))
    states = allocate_state(amr)
    wave(x, y) = 1 + 0.1 * sin(x) * sin(y)
    initialize!(amr, states, (x, y, z) -> Prim(u=(0.4, 0.3, 0), p=1.0, rho=wave(x, y)))
    snaps = field_snapshot(amr, states; fields=[:rho])
    @test [s.level for s in snaps] == [0, 1, 1, 1, 1]
    @test [s.offset for s in snaps[2:end]] ==
          [(36, 36, 0), (36, 72, 0), (72, 36, 0), (72, 72, 0)]
    @test all(size(s) == (37, 37, 1) for s in snaps[2:end])
    @test count(snaps[1].covered) == 23 * 23 && !any(s -> any(s.covered), snaps[2:end])
    spacing(s) = s.coords[1][2] - s.coords[1][1]
    @test spacing(snaps[2]) ≈ spacing(snaps[1]) / 3
    @test maximum(maximum(abs, s[:rho] .- [wave(x, y) for x in s.coords[1],
                                           y in s.coords[2], z in s.coords[3]])
                  for s in snaps) < 1e-14

    # A curvilinear block keeps its metric coordinates, and the Cartesian
    # positions follow from them.
    cyl = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 2π), (0.0, 1.0)), metric=CylindricalMetric(),
                bcs=((AxisBC(), SlipWallBC()), io_per, io_per), ic=nothing),
        Numerics(n_global=(16, 16, 1), art=ArtificialProperties(enabled=false)))
    Qc = allocate_state(cyl)
    initialize!(cyl, Qc, (r, θ, z) -> Prim(p=1.0, rho=1 + r^2))
    snapc = field_snapshot(cyl, Qc; fields=(:rho,))
    X, Y, _ = cartesian_coordinates(snapc)
    r, θ = snapc.coords[1], snapc.coords[2]
    @test X ≈ [r[i] * cos(θ[j]) for i in 1:16, j in 1:16, k in 1:1]
    @test Y ≈ [r[i] * sin(θ[j]) for i in 1:16, j in 1:16, k in 1:1]
    @test snapc[:rho][:, 1, 1] ≈ 1 .+ r .^ 2
end

@testset "field_snapshot: the record of the run and a window" begin
    eos = IdealMixture([IdealSpecies{Float64}("light", 2.0, 1.4),
                        IdealSpecies{Float64}("heavy", 0.5, 1.1)])
    walls = (SlipWallBC(), SlipWallBC())
    s = build_solver(
        Problem(domain=((0.0, 2.0), (0.0, 1.0), (0.0, 0.5)), eos=eos,
                bcs=(walls, io_per, io_per), ic=nothing),
        Numerics(n_global=(24, 16, 12), art=ArtificialProperties(enabled=false)))
    Q = allocate_state(s)
    initialize!(s, Q, (x, y, z) -> Prim(Y=(0.3 + 0.1x, 0.7 - 0.1x), u=(sin(2π * y), 0, 0),
                                        p=1.0, rho=1 + 0.1x + 0.2y))
    fields = (:rho, :velocity, :X, :vorticity_magnitude)
    full = field_snapshot(s, Q; fields)
    @test full.species_names == ["light", "heavy"] && full.gas_constants == [2.0, 0.5]
    @test full.boundary == ((:open, :open), (:periodic, :periodic), (:periodic, :periodic))
    @test full.domain == domain_bounds(s) && full.n_global == (24, 16, 12)

    # An index window is the same block of the whole snapshot, placed by its
    # offset; a BlockRegion and a coordinate box select the same nodes.
    box = field_snapshot(s, Q; fields, window=(5:12, nothing, 3:3))
    @test size(box) == (8, 16, 1) && box.offset == (4, 0, 2)
    @test box.coords == (full.coords[1][5:12], full.coords[2], full.coords[3][3:3])
    for name in fields
        f = full[name]
        @test box[name] == f[5:12, :, 3:3, ntuple(_ -> Colon(), ndims(f) - 3)...]
    end
    @test (box.species_names, box.boundary, box.domain, box.n_global) ==
          (full.species_names, full.boundary, full.domain, full.n_global)
    region = field_snapshot(s, Q; fields=(:rho,), window=BlockRegion((4, 0, 2), (8, 16, 1)))
    @test region[:rho] == box[:rho] && region.offset == box.offset
    x, z = full.coords[1], full.coords[3]
    coord = field_snapshot(s, Q; fields=(:rho,), window=((x[5], x[12]), nothing, (z[3], z[3])))
    @test coord[:rho] == box[:rho] && coord.offset == box.offset
    # With a plane.
    cut = field_snapshot(s, Q; fields=(:rho,), normal=2, index=5,
                         window=(5:12, nothing, nothing))
    @test size(cut) == (8, 1, 12) && cut[:rho] == full[:rho][5:12, 5:5, :]
    @test_throws ArgumentError field_snapshot(s, Q; window=(0:3, nothing, nothing))
    @test_throws ArgumentError field_snapshot(s, Q; window=((5.0, 6.0), nothing, nothing))
    @test_throws ArgumentError field_snapshot(s, Q; window=(5:12, nothing, nothing),
                                              normal=1, index=2)
    @test_throws ArgumentError field_snapshot(s, Q; window=(1:3,))

    # The patch-layout form: a window of root nodes takes every node of a
    # level inside it. Root nodes 10 to 20 are level-1 nodes 28 to 58, which
    # reach the first tile (nodes 37 to 73) and no other.
    amr = build_solver(
        Problem(domain=((0.0, 2π), (0.0, 2π), (0.0, 1.0)), bcs=(io_per, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(48, 48, 1), art=ArtificialProperties(enabled=false),
                 amr=AMR(initial=BlockRegion((12, 12, 0), (24, 24, 1)), regrid_interval=0,
                         tile=12)))
    states = allocate_state(amr)
    initialize!(amr, states, (x, y, z) -> Prim(u=(0.4, 0.3, 0), p=1.0,
                                               rho=1 + 0.1 * sin(x) * sin(y)))
    whole = field_snapshot(amr, states; fields=[:rho])
    part = field_snapshot(amr, states; fields=[:rho], window=(10:20, 10:20, nothing))
    @test [p.level for p in part] == [0, 1]
    @test part[1][:rho] == whole[1][:rho][10:20, 10:20, :]
    @test part[1].covered == whole[1].covered[10:20, 10:20, :]
    @test part[2].offset == whole[2].offset == (36, 36, 0) && size(part[2]) == (22, 22, 1)
    @test part[2][:rho] == whole[2][:rho][1:22, 1:22, :]
    @test all(p -> p.n_global == (48, 48, 1) && p.boundary == whole[1].boundary, part)

    # A level across a periodic seam: an index window of every root node leaves
    # out the level's nodes between root node 48 and the seam, which splits the
    # tile into two runs and two snapshots; a coordinate window over the whole
    # period keeps it whole.
    seam = build_solver(
        Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), bcs=(io_per, io_per, io_per),
                ic=nothing),
        Numerics(n_global=(48, 1, 1), art=ArtificialProperties(enabled=false),
                 amr=AMR(initial=BlockRegion((44, 0, 0), (8, 1, 1)), regrid_interval=0)))
    seam_states = allocate_state(seam)
    initialize!(seam, seam_states, (x, y, z) -> Prim(p=1.0, rho=1 + 0.1 * sin(2π * x)))
    level1(snaps) = [p for p in snaps if p.level == 1]
    tile = only(level1(field_snapshot(seam, seam_states; fields=[:rho])))
    runs = level1(field_snapshot(seam, seam_states; fields=[:rho],
                                 window=(1:48, nothing, nothing)))
    @test length(runs) == 2 && sum(p -> size(p)[1], runs) == size(tile)[1] - 2
    @test vcat((p[:rho][:, 1, 1] for p in runs)...) ==
          tile[:rho][[1:(runs[1].offset[1] - tile.offset[1] + size(runs[1])[1]);
                      (runs[2].offset[1] - tile.offset[1] + 1):size(tile)[1]], 1, 1]
    kept = only(level1(field_snapshot(seam, seam_states; fields=[:rho],
                                      window=((0.0, 1.0), nothing, nothing))))
    @test kept[:rho] == tile[:rho] && kept.offset == tile.offset
end

@testset "VTK headers declare the byte order actually written" begin
    # The appended blocks go out in native order, so the declaration follows
    # ENDIAN_BOM rather than asserting little-endian.
    @test CL.VTK_BYTE_ORDER ==
          (Base.ENDIAN_BOM == 0x04030201 ? "LittleEndian" : "BigEndian")
    dir = mktempdir()
    s = io_solver(SlipWallBC(), SlipWallBC())
    Q = io_state(s)
    save_vtk(s, Q, joinpath(dir, "dump"); fields=(:rho,))
    for name in ("dump.r0000.vtr", "dump.pvtr")
        @test occursin("byte_order=\"$(CL.VTK_BYTE_ORDER)\"",
                       read(joinpath(dir, name), String))
    end
    writer = FieldWriter(joinpath(dir, "series"); fields=(:rho,))
    writer(s, Q)
    @test occursin("byte_order=\"$(CL.VTK_BYTE_ORDER)\"",
                   read(joinpath(dir, "series.pvd"), String))
    rm(dir; recursive=true)
end

@testset "halo exchange refuses a foreign element type" begin
    # The staging buffers are Vector{T} for a Decomp{T}. Converting a field of
    # another type into and back out of them element by element would lose
    # precision on the way out and cost a pass over the slab each way.
    s = io_solver(SlipWallBC(), SlipWallBC())
    decomp = s.decomp
    wrong = zeros(Float32, size(CL.field(decomp)))
    @test_throws MethodError CL.exchange_halos!(wrong, decomp)
    @test_throws MethodError CL.exchange_dim!(wrong, decomp, 1)
    @test_throws "Vector{Float64}" CL.exchange_dim_batch!([wrong], decomp, 1)
    # ...and the decomposition's own type still goes through.
    @test CL.exchange_halos!(CL.field(decomp), decomp) isa Array{Float64,3}
end
