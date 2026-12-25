# The conservative coarse-fine coupling (src/amr/reflux.jl) against the uncorrected
# one (`PatchInterfaces(conservative = false)`), on three cases:
#
#   sod    the two-level Sod tube of test/level_tests.jl (root N = 201 between
#          slip walls, a box over [0.6, 0.8], CFL 0.4) to t = 0.2, so the shock
#          crosses both faces, global step and subcycled, with the parent's
#          derivative mask (`MASK_CHILD_DERIVATIVE`) off and on. Reported: the
#          relative change of the composite mass and energy in the conserved
#          quadrature (`_conserved_budget`).
#   wave   a 2-D entropy wave, ρ = 1 + 0.2 sin(2π(x − u t) + 0.37) cos(2π(y − v t))
#          at (u, v) = (0.5, 0.25), through a centred box on the periodic unit
#          square at N = 24, 48, 96, to t = 0.3, the artificial properties and
#          the filter off. Reported: the largest density error over the
#          level's nodes and its orders.
#   noh    cylindrical Noh from the cold start (`noh_axis_level` of
#          test/cases.jl, root N = 256, CFL 0.15) with a static tile over the
#          first 43 root nodes, whose face the shock leaves near t = 0.5, to
#          t = 0.6, with that mask off and on and the budget ledger: the mass the
#          right-hand sides, the filter passes and the correction move, against
#          the inflow through the outer boundary, the composite mass less the
#          inflow, and the share of the quadrature's correction Ω.
#
# Each runs uncorrected, gated (the default) and with every line corrected. The
# source has no setting for the last: `with_every_line` evaluates a gate that
# flags every line into the package and restores the source's afterwards.
#
#   julia --project=. -t 4 bench/archive/reflux.jl
#   julia --project=. -t 4 bench/archive/reflux.jl cases=noh
#
# Serial only; the three take about five minutes after the package loads. The
# measurements are in reference/appendix/amr.md under this script's name, whose
# table of other gates and placements comes from variants of the source that were
# not kept.

using MPI
MPI.Init(threadlevel=:funneled)
using CompactLES
using Printf
const CL = CompactLES

const opt = CL.script_args(ARGS, (cases = "sod,wave,noh",))

const UNIT = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
static_level(box, subcycle) = AMR(initial=box, subcycle=subcycle, regrid_interval=0)

# Run `f` with the gate of src/amr/reflux.jl flagging every junction line.
function with_every_line(f)
    source = read(joinpath(pkgdir(CL), "src", "amr", "reflux.jl"), String)
    first_char = findfirst("function _reflux_gated(", source)[1]
    gate = source[first_char:findnext("\nend\n", source, first_char)[end]]
    CL.include_string(CL, "_reflux_gated(buf, o::Int, side::Int) = true")
    try
        return Base.invokelatest(f)
    finally
        CL.include_string(CL, gate)
    end
end

function sod(; subcycle, mask, conservative)
    CL.MASK_CHILD_DERIVATIVE[] = mask
    wall2 = (SlipWallBC(), SlipWallBC())
    per = (PeriodicBC(), PeriodicBC())
    ic(x, y, z) = x < 0.5 ? Prim(u=(0, 0, 0), p=1.0, rho=1.0) :
                            Prim(u=(0, 0, 0), p=0.1, rho=0.125)
    s, q = setup(Problem(domain=UNIT, bcs=(wall2, per, per), ic=ic),
                 Numerics(n_global=(201, 1, 1), cfl=0.4,
                          patch_interfaces=PatchInterfaces(; conservative),
                          amr=static_level(BlockRegion((120, 0, 0), (41, 1, 1)), subcycle)))
    b0 = CL._conserved_budget(s, q)
    run!(s, q; tfinal=0.2, nmax=40000)
    b1 = CL._conserved_budget(s, q)
    CL.MASK_CHILD_DERIVATIVE[] = true
    return ((b1.total_mass - b0.total_mass) / b0.total_mass,
            (b1.total_energy - b0.total_energy) / b0.total_energy)
end

function wave(N; conservative)
    u0 = (0.5, 0.25)
    f(x, y, t) = 1 + 0.2 * sin(2π * (x - u0[1] * t) + 0.37) * cos(2π * (y - u0[2] * t))
    per3 = ntuple(_ -> (PeriodicBC(), PeriodicBC()), 3)
    box = BlockRegion((N ÷ 4, N ÷ 4, 0), (N ÷ 2 + 1, N ÷ 2 + 1, 1))
    s, q = setup(Problem(domain=UNIT, bcs=per3,
                         ic=(x, y, z) -> Prim(u=(u0[1], u0[2], 0.0), p=1.0,
                                              rho=f(x, y, 0.0))),
                 Numerics(n_global=(N, N, 1), cfl=0.4, filter=nothing,
                          art=ArtificialProperties(enabled=false),
                          patch_interfaces=PatchInterfaces(; conservative),
                          amr=static_level(box, false)))
    run!(s, q; tfinal=0.3)
    e = 0.0
    for (ps, Q) in CL.eachpatch(s, q)
        ps.patch.level == 1 || continue
        nl, pad = ps.decomp.n_local, ps.decomp.n_halo_d
        for j in 1:nl[2], i in 1:nl[1]
            x, y = CL.xcoord(ps, 1, i), CL.xcoord(ps, 2, j)
            e = max(e, abs(Q[i + pad[1], j + pad[2], 1 + pad[3], 1] - f(x, y, s.t)))
        end
    end
    return e
end

const COUPLINGS = ("uncorrected", "gated", "every line")

# `f(conservative)` under a coupling of `COUPLINGS`.
coupled(f, coupling) = coupling == "every line" ? with_every_line(() -> f(true)) :
                       f(coupling == "gated")

function noh(coupling, mask)
    CL.MASK_CHILD_DERIVATIVE[] = mask
    prob = noh_problem(2; N=256, t0=0.0)
    r, share = coupled(coupling) do conservative
        solver, states = setup(prob, Numerics(
            n_global=(256, 1, 1), cfl=NOH_CFL, control=StepControl(validity=:permissive),
            patch_interfaces=PatchInterfaces(; conservative),
            amr=static_level(BlockRegion((0, 0, 0), (43, 1, 1)), false)))
        # Ω's part of the mass, in the first step past t = 0.2 and at the end.
        omega() = sum(CL._junction_integral(ps, view(parent(Q), :, :, :, 1))
                      for (ps, Q) in CL.eachpatch(solver, states))
        early = Ref(NaN)
        watch(s, _) = (isnan(early[]) && s.t >= 0.2 && (early[] = omega()); nothing)
        ledger = CL._ledger_begin!(solver, states)
        run!(solver, states; tfinal=NOH_T, nmax=10^7, observer=ledger, callback=watch)
        CL._ledger_end!(ledger, solver, states), (early[], omega())
    end
    CL.MASK_CHILD_DERIVATIVE[] = true
    piece(name) = sum((v[1] for (k, v) in r.pieces if k[1] === name); init=0.0)
    inflow = piece(:wall_flux)
    final = noh_cylinder_mass(NOH_T)
    @printf("  mask %-3s %-12s right-hand sides %.6f  filter %+.2e  correction %+.2e  \
             inflow %.6f\n", mask ? "on" : "off", coupling, piece(:rhs), piece(:filter),
            piece(:reflux), inflow)
    @printf("  %21s of the final mass: composite less inflow %+.2e  Ω at t = 0.2 %+.1e  \
             at the end %+.2e\n", "", (r.final[1] - r.initial[1] - inflow) / final,
            share[1] / final, share[2] / final)
end

function main()
    cases = split(opt.cases, ',')
    if "sod" in cases
        println("sod: relative change of the composite mass and energy, t = 0.2")
        for subcycle in (false, true), mask in (false, true), coupling in COUPLINGS
            m, E = coupled(conservative -> sod(; subcycle, mask, conservative), coupling)
            @printf("  %-9s mask %-3s %-12s mass %+.2e  energy %+.2e\n",
                    subcycle ? "subcycled" : "global", mask ? "on" : "off", coupling, m, E)
        end
    end
    if "wave" in cases
        println("wave: largest density error on the level, t = 0.3")
        for coupling in COUPLINGS
            es = [coupled(conservative -> wave(N; conservative), coupling)
                  for N in (24, 48, 96)]
            @printf("  %-12s %s  orders %.2f %.2f\n", coupling,
                    join([@sprintf("%.3e", e) for e in es], " "), log2(es[1] / es[2]),
                    log2(es[2] / es[3]))
        end
    end
    if "noh" in cases
        include(joinpath(@__DIR__, "..", "..", "test", "references.jl"))
        include(joinpath(@__DIR__, "..", "..", "test", "cases.jl"))
        println("noh: a tile over 43 root nodes, t = 0.6")
        for mask in (false, true), coupling in COUPLINGS
            Base.invokelatest(noh, coupling, mask)
        end
    end
end

main()
