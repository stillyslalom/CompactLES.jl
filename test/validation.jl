# Shock-capturing validation battery. Slower than the unit tests; run after
# runtests.jl and mpi_tests.jl are green, alongside test/convergence.jl.
#
#   julia --project=. -t auto test/validation.jl
#   julia --project=. test/validation.jl --generate   # rebuild stored references
#
# The cases themselves live in test/cases.jl, shared with bench/artcal.jl so the
# calibration study and this battery cannot drift apart. This file holds the
# reference and guard for each case.
#
# The battery is split by what each case can be measured against, because the
# two kinds of reference carry very different weight:
#
#   ANALYTIC — independent of this code, so a failure means the code is wrong.
#     Lax    — exact Riemann solution; a stiffer star state than Sod, with a
#              contact the artificial diffusivity has to hold together.
#     Sedov  — self-similar blast trajectory in spherical geometry: a real
#              strong shock driven out through the origin fold, rather than the
#              manufactured smooth fields test/convergence.jl folds.
#     Noh    — exact at all times, in all three geometries. The honest test of
#              an artificial-viscosity code: plateau, shock speed and pre-shock
#              compression are all fixed numbers, so wall heating at the
#              symmetry point shows up as a density deficit with nowhere to
#              hide. This is the case that constrains C_beta and the CFL.
#     Interface pulse — an acoustic pulse reflected and transmitted at an
#              air/SF6 interface in both directions, against the
#              coefficients of the acoustic impedances.
#
#   Stored — this code at 4x resolution. A regression guard, not validation.
#     Shu–Osher        — shock/entropy-wave interaction, the problem the
#                        high-order interior scheme exists for. The criterion is
#                        survival of the post-shock wave train, and there is
#                        no closed form for its amplitude.
#     Woodward–Colella — blast-wave collision; strong-shock robustness plus the
#                        collided contact position after two reflections.
#
#   Measured — no reference at all; the guard holds this code to its own
#   current behaviour so a later change is measured against it.
#     Shock/interface — a Mach 1.5 shock in air into an air/SF6 interface.
#                       The mass fractions leave [0, 1] as the shock crosses
#                       the density and γ jump, and ring inside it behind
#                       the interface; the guards bound the worst excursion
#                       over the run, the ringing in the final profile and
#                       the interface width at the end.
#     Advected slab  — a slab of density ratio 100 at uniform p, T and u;
#                       the species channel must hold that state to
#                       round-off.
#
# Guards are set from measured behaviour, as in test/convergence.jl, at roughly
# 1.5–2x the measured value. The measured numbers print every run; a moved digit
# after a change not intended to touch numerics indicates a numerical effect.
#
# Measured on this code (serial, C6, ArtificialProperties defaults, filter_cfl = 0.35,
# compact_filter(0.47) with its one-sided wall rows; each case's CFL is in
# test/cases.jl):
#
#   Lax        L1 rho 4.93e-3, u 7.46e-3, p 7.55e-3
#   Shu-Osher  L1 rho 6.74e-3, wave train 2.09e-2, train peak 4.680
#   Woodward   L1 rho 3.153e-2, peak rho 6.638 at x = 0.7772
#   Sedov      R_s 0.8083 vs 0.8000 analytic (+1.04%), peak rho 5.14 (jump 6)
#   Noh nu=1   plateau 3.9988/4    shock 0.2021/0.2   wall deficit 24%
#   Noh nu=2   plateau 15.010/16   shock 0.2091/0.2   wall deficit 55%
#   Noh nu=3   plateau 62.598/64   shock 0.2089/0.2   wall deficit 26%
#   Shock/SF6  worst Y -0.0050 / 1.0050, width 5 cells, 642 steps, TV - 1 0.0045
#   Pulse lh   N=1600  R 0.3189/0.3290  T 1.3293/1.3290  energy 0.9937  err 7.9e-2
#   Pulse hl   N=1600  R -0.3258/-0.3290  T 0.6710/0.6710  energy 0.9981  err 3.0e-2
#   Slab 100   max|p - 1| 5.2e-11, max|u - u0|/u0 7.4e-13, worst Y -0.0547, 4016 steps
#   Noh aligned N=100 AR=4    plateau 4.0030/4   deficit 33%   shock 0.2084   4925 steps
#   Noh plane   N=24  AR=2    plateau 11.862/16  front 0.236/0.2  L1 rho 0.895  745 steps
#   Noh nu=2 on a level at the axis, N=256, against the uniform run on 767 nodes
#   (plateau 15.6523, deficit 50.9%, shock 0.2033, mass -4.45e-7, 6640 steps):
#     level over 85 nodes   plateau 15.6523  deficit 50.8%  shock 0.2033
#                           mass -9.7e-7  max |rho - uniform| 6.58e-3  6641 steps
#     level over 43 nodes   plateau 14.9758  deficit 50.7%  shock 0.2098
#                           mass -1.72e-5  6020 steps
#
# Three cases run twice, once with the wall on a node and once on a
# face-centred symmetry plane half a cell outside it. The folded grid has no
# node on the wall, so it is shifted by half a cell and the wall value is the
# even continuation of the first two nodes; the guarded deficit stays the first
# node's, which both grids have, and the plane's prints beside it.
#
#   Woodward folded   L1 rho 2.982e-2, peak rho 6.6283 at x = 0.7781
#   Noh nu=1 folded   plateau 3.9990/4  shock 0.2024  wall deficit 26%
#                     (on the plane 27%)
#   Noh aligned folded N=100 AR=4  plateau 3.9994/4  wall deficit 29%
#                     (on the plane 30%)  shock 0.2093  4887 steps
#
# The two rows with a spherical origin moved when the artificial bulk stress
# came to be differenced there together with the pressure, in place of the
# area form less its hoop part (`_isotropic_gradient`, metric.jl). The two
# forms differ by the scheme's error on the first nodes: Sedov's peak density
# went from 5.1403 to 5.1408, and spherical Noh from plateau 62.581, wall
# deficit 25.3% and pre-shock L1 1.93e-3 to 62.598, 26.0% and 1.90e-3. R_s,
# the shock position and the counts of inadmissible cells held to the digits
# printed, and the planar and cylindrical rows are bit-identical. The rate
# `max_rate` charges for the shear stress on a spherical grid then moved the
# last digit of the first and the last of these, to 5.1409 and 1.88e-3. No
# guard moved.
#
# Every row was re-measured when the default filter strength went from
# αf = 0.45 to 0.47, and both STORED references were regenerated with it.
# The weaker filter raised the Woodward peak (6.616 to 6.638) and lowered its
# L1, held Lax, Shu-Osher, Sedov and the pulses to the third digit, and moved
# the Noh plateaus in the fifth; the nu = 2 wall deficit rose from 55% to 57%
# and the slab's worst Y from -0.0472 to -0.0547. The aligned case's
# transverse round-off fell from 2.1e-7 to 1.8e-9. No guard moved.
#
# Against the node-centred rows: the folded Woodward L1 is 6% lower at the same
# contact node, the planar Noh wall deficit is 1 point higher and the aligned
# one 5 points lower, both shock positions sit 0.0003 and 0.0009 further out,
# the pre-shock L1 is 18% lower planar and 40% higher aligned, and the aligned
# step count falls from 4966 to 4938. The aligned transverse round-off falls
# from 2.1e-7 to 5.1e-10 at a wall that carries no closure row, so its guard is
# 5e-9 rather than the node-centred 5e-7.
#
# The C6 default closure is `:neutral3`. Under `:cascade3` the rows above
# read Woodward 3.22e-2 / 6.617, Noh nu=1 3.9899 / 0.2043 / 50%, Noh aligned
# 3.9952 / 52% / 0.2109 / 4926 steps and Noh plane 11.862 / 0.907 / 759 steps,
# the other cases unchanged. Those four were taken before the detector's wall
# mirror, below.
#   Woodward, C6 :brady_livescu   L1 rho 3.153e-2, peak rho 6.638 at x = 0.7772
#   Noh nu=1 warm t0=0.3, C6 :brady_livescu   rho[1:4] 3.991 3.992 3.995 4.001
#   Noh nu=1 cold, C6 :brady_livescu   plateau 4.0021/4  shock 0.2020  wall deficit 22%
#
# The three Brady–Livescu rows guard the supported high-order wall
# configuration: the rows under the default filter reproduce the default
# closure's Woodward profile, hold the resolved warm Noh wall, and complete
# the singular cold start at the case's CFL number with the default
# closure's plateau and a smaller wall deficit.
#
# The fold rows moved when the same detector took the
# half-offset mirror at a coordinate fold on every field rather than on an
# odd one alone. On a half-offset grid the mirror and the clamp
# differ on one tap, the outermost of the first interior cell's stencil, so
# only the cell beside the fold changes and the three rows moved in their
# fourth or fifth digit: Sedov (peak rho 5.128 and closing e_min -0.00415
# before), Noh nu=2 (plateau 15.0088, wall deficit 54%, L1 pre-shock
# 3.61e-04) and Noh nu=3 (plateau 62.5549, L1 pre-shock 6.62e-04). R_s and
# both shock positions held to the digits printed, as did every row with no
# fold in it: Lax, Shu-Osher, both Woodward rows, planar Noh, the warm
# Brady-Livescu wall, the interface case and the two anisotropic Cartesian
# rows. No guard moved; the deficit percentage above is the one printed
# number that rounds differently.
#
# Three changes moved the level rows at once. Differencing the ghost fluxes'
# remainder through the gradient rows moved the level over 85 nodes from
# 6641 to 6639 steps and its closing e_min from -0.0087 to -0.0086, and the
# level over 43 nodes to plateau 14.9115, shock 0.2086 and 6010 steps. The
# conserved quadrature, whole cells at the parent's face node, the level's
# nodes from the third in and the junction's correction Ω beside its face,
# moved the masses to -9.7e-7 and -1.18e-3. The conservative coupling leaves
# the level over 85 nodes bitwise, since no unresolved feature reaches its
# face, and moves the level over 43 nodes to plateau 14.906, deficit 51.8%,
# shock 0.2094 and 6029 steps, with its mass at -3.6e-7, within 1e-6 of the
# exact one as the uniform run's is; without Ω it would read +3.96e-4, Ω's
# share at the density crater the crossing leaves beside the face. No guard
# moved; both masses are guarded at 1e-5.
#
# Both level rows moved again when the parent's derivative mask became the
# default and the coupling's gate came to test the parent's uncovered nodes
# alone. The level over 85 nodes went from 6639 to 6641 steps, its deficit
# from 50.8% to 50.9% and its closing e_min from -0.0086 to -0.0087; the
# level over 43 nodes went to the row above, its mass from -3.6e-7 to +8.4e-6,
# inside its guard. No guard moved.
#
# Both level rows moved when a parent's sensors came to be dropped at the nodes
# its child's restriction overwrites (`MASK_CHILD_SENSORS`). The level over 85
# nodes kept its plateau, front and mass and moved its difference from the
# uniform run on the tile from 6.02e-3 to 6.58e-3. The level over 43 nodes,
# whose shock leaves through the coarse-fine face, went from plateau 14.9514,
# shock 0.2108 and 6006 steps to the row above, nearer the exact front, and
# its mass from +6.7e-6 to -1.72e-5. That mass is what the coupling's
# correction leaves of a defect of 1.7e-3, and it has taken either sign as the
# parent's treatment changed, so its guard is 3e-5 and the other level's stays
# at 1e-5.
#
# The four nu = 2 rows moved when the radial momentum of the r-z metric took
# its pressure term as dp/dr instead of (1/r)D(r p) - p/r, the form that
# amplified a grid-scale mode at the axis under the default filter. The axis
# deficits moved: 57% to 55% on 256 nodes, 46.6% to 50.9% on the uniform 767
# and on the level over 85 nodes, 59.9% to 60.9% on the level over 43, whose
# plateau fell from 14.804. The
# other plateaus and every shock position held to the digits printed, as did
# every row off the r-z metric. No guard moved.
#
# The slip-wall rows moved when `SlipWallBC` took the
# symmetry plane's flux contract: zero normal species and total-energy flux
# and zero tangential momentum flux at the wall plane. The wall no longer
# conducts heat across itself, so the two cases that reflect a Noh implosion
# off a slip wall show much less wall heating. Planar Noh reads plateau
# 3.9988, shock 0.2021 and a wall deficit of 24%, against 3.9883 / 0.2049 /
# 50% before, and the aligned AR = 4 case 4.0035 / 33% / 0.2084 in 4966 steps
# against 3.9792 / 54% / 0.2146 in 4997. The other rows
# hold to the digits printed: Lax, Shu-Osher, both Woodward rows, Sedov, the
# cylindrical and spherical folds, the warm Brady-Livescu wall, the interface
# case and the AR = 2 plane, whose four faces carry inflow rather than walls.
# Neither stored reference was regenerated. The aligned case's transverse
# round-off reads 2.1e-7 against 7.8e-9 before, so its guard widens from 1e-7
# to 5e-7. N6i finds a finite, path-sensitive interaction whose endpoint mode
# localizes near the captured shock; a matched uniform-strip control damps the
# same m = 2 perturbation. The envelope is specific to this preset,
# not a stability certificate (CALIBRATION_APPENDIX.md, "The aligned Noh
# transverse mode").
#
# The wall rows moved again when the sensor smoother and
# the `:d8` ring detector took node-centred closure rows at a reflecting wall,
# the rows the fourth-difference detector's mirror already reads. The
# `:gaussian` smoother is the default, and its rows folded onto the
# half-offset mirror, half a cell out at a wall node, so every case with a
# gradient against a wall moved: planar Noh (plateau 3.9851, shock 0.2054,
# wall deficit 54% before), the aligned AR = 4 case (3.9747 / 57% / 0.2161 /
# 5059 steps before) and the warm Brady-Livescu wall in its last digit
# (3.988 3.993 3.995 4.000 before). Lax, Shu-Osher, both Woodward rows,
# Sedov, the cylindrical and spherical folds, the interface case and the
# AR = 2 plane did not move to the digits printed, and neither stored
# reference was regenerated. The transverse round-off of the aligned case
# reads 7.8e-9 against 2.8e-6 before, below the 1.4e-8 it read under the
# clamp, so its guard returns from 5e-6 to the 1e-7 it carried then.
#
# The wall rows moved when the fourth-difference
# detector stopped clamping the field at a reflecting wall and took the
# node-centred mirror there (`sensor_mirror`, artificial.jl). The artificial
# coefficients beside a wall fall to what the interior sensor gives, so the
# rows carrying a gradient against a wall moved and no others did: planar Noh
# (plateau 3.9901, shock 0.2045, wall deficit 53% before), the warm
# Brady-Livescu wall (3.992 3.996 3.996 4.000 before), the aligned AR = 4 case
# (3.9960 / 53% / 0.2115 / 4918 steps before) and Woodward, whose 4x reference
# was regenerated with it (3.217e-2 against the old reference). Lax, Shu-Osher,
# Sedov, the cylindrical and spherical folds, the interface case and the AR = 2
# plane did not move to the digits printed, and Shu-Osher's regenerated
# reference reproduced its L1 unchanged. The transverse round-off of the
# aligned case reaches 2.8e-6 against 1.4e-8 before, all of it in the last
# third of the run, and its guard widened from 1e-7 to 5e-6; the wall carries
# the interior's artificial viscosity and no more.
#
# The wall rows moved when compact_filter's closure rows
# went from the reduced-order cascade to the one-sided eighth-order rows.
# Every case has closed ends, so every row was re-taken;
# only the ones with a gradient at a closed end moved: planar Noh (plateau
# 3.9957 and deficit 60% before, the wall deficit the change exists for,
# at a plateau 0.15% lower), the aligned and plane Noh cases, and the two
# STORED cases, whose 4x references were regenerated under the new rows
# (Shu-Osher read 6.86e-3 against the old reference, Woodward 6.616). Lax,
# Sedov, the folds and the interface case did not move to the digits
# printed. The transverse round-off guard of the aligned case widened from
# 1e-8 to 1e-7 for the wider rows (measured 1.4e-8). The comparison behind
# the change is in reference/CALIBRATION_APPENDIX.md.
#
# The Noh, Shu-Osher, Sedov and interface rows moved when
# filter_weight began reading each direction's own hyperbolic rate
# (|u_d| + c)/h_d in place of the maximum that sized the step.
# Every Noh case is diffusion-limited at the front under C_beta = 1, so its
# passes there were at cfl/filter_cfl strength before and are relaxed by the
# diffusive share now: the plateaus rose at nu = 2 and 3, the wall deficits
# fell at nu = 1 and 2, and the aligned AR = 4 row came up to the AR = 1
# profile, which is the change's purpose. Before it the rows read Shu-Osher
# 6.91e-3, Sedov 0.8086 (+1.07%) / 5.12, Noh 3.9957 / 0.2047 / 63%,
# 15.002 / 0.2092 / 56%, 62.502 / 0.2090 / 28%, SF6 -0.0135 / 1.0135 / 646,
# aligned 3.9161 / 50% / 0.2116 / 5149, plane 11.766 / 0.898 / 752. Lax and
# Woodward are acoustic-limited and did not move to the digits printed.
#
# The Woodward and Noh rows moved when the filter_cfl default
# went from 0 to 0.35: those cases run below the reference CFL, so their filter
# passes are relaxed, while Lax, Shu-Osher, Sedov and the interface case did not
# move to the digits printed. Unrelaxed, the rows read Woodward 3.25e-2 / 6.608
# and Noh 3.9971 / 64%, 14.988 / 56%, 62.406 / 27%. The Noh plateaus moved
# again in the fifth digit (3.9959, 15.0020, 62.5012 before) when run! began
# sizing the first step from the initial data's artificial coefficients; no
# other row moved to the digits printed.
#
# All rows were re-measured when ArtificialProperties.smoother moved to
# :gaussian; reference/CALIBRATION_APPENDIX.md carries why, and the previous set under
# :compact for comparison. Every plateau and every pre-shock L1 improved, wall
# heating worsened at nu = 1 and nu = 2 and improved at nu = 3, and the two
# STORED cases drifted by about 1% and 3% of their L1. None of that is a bug:
# it is a different regularization, held to the same guards.
#
# Four significant figures is as far as these are reproducible. A shock-capturing
# run integrates thousands of steps through a nonlinear sensor, so an arithmetic
# reassociation anywhere in the artificial-property path moves the last digit or
# two. The smooth-field orders in test/convergence.jl ARE bit-reproducible and
# are the place to look when a change is supposed to be numerics-neutral.
#
# Two operating limits found while building this, both real; the numbers behind
# them are in reference/CALIBRATION_APPENDIX.md.
#
#   * The Noh cases run at cfl 0.15, the value they were calibrated at. The
#     planar wall, the cylindrical axis and the warm-started spherical origin
#     complete from cfl 0.9. reference/CALIBRATION_APPENDIX.md has the ladders.
#   * The singular t = 0 start of spherical Noh completes at the default CFL
#     number and returns a plateau 18% low at any, so the case starts warm. A
#     sharp-edged top-hat blast at the origin with a radius below about nine
#     spacings can fail at any CFL number.
#
# --- What has been checked against something other than this code ------------
#
# The two STORED cases are regression guards by construction, so they were spot
# checked separately against quantities that do not come from here:
#
#   Shu-Osher shock position at t = 1.8. The front travels at the Mach-3 speed
#   into the (rho=1, p=1) mean state, S = 3*sqrt(1.4), putting it at
#   x = -4 + 1.8 S = 2.3894. Measured 2.3905 in the N=3200 reference and 2.3890
#   at N=1600 — 0.05%, and not a number this code could get right by accident.
#   The post-shock mean density is 3.847 against the exact post-shock (= left)
#   state 3.8571, 0.25% low, which is the captured-shock smearing.
#
#   Woodward-Colella peak density. Converged here to 6.52 at x = 0.767 (6.57 at
#   N=400 falling monotonically to 6.52 at N=6400). Published reference
#   solutions put the peak near 6.4; schemes that under-resolve the collided
#   shell report ~5.4 at 400 points. So this code is ~2% high against the
#   literature figure and on the correct side of the under-resolution error,
#   which is the expected signature of a low-dissipation scheme on a thin
#   contact. It is a spot check against a number read from a paper, not a
#   digitized profile, and should be treated as such.

using MPI
MPI.Init(threadlevel=:funneled)
using CompactLES
using Printf, Test

const CL = CompactLES
include("references.jl")
include("cases.jl")

const REFDIR = joinpath(@__DIR__, "refs")
const GENERATE = "--generate" in ARGS

isroot() = MPI.Comm_rank(MPI.COMM_WORLD) == 0
# Each case that has a folded twin below records its numbers here as it runs,
# so the twin prints the node-centred wall beside the plane without running
# the node-centred case a second time.
const NODE_ROWS = Dict{Symbol,Any}()
say(args...) = isroot() && println(args...)
# Runtime format string: @printf demands a literal, and one call site below
# builds its format by concatenation.
sayf(fmt, args...) = isroot() && print(Printf.format(Printf.Format(fmt), args...))

"Read a stored reference profile as (x, rho, u, p)."
function read_ref(name)
    path = joinpath(REFDIR, name)
    isfile(path) || error("missing reference $path — run with --generate")
    cols = [Float64[] for _ in 1:4]
    for line in eachline(path)
        (isempty(line) || startswith(line, '#')) && continue
        for (c, tok) in enumerate(split(line, ','))
            push!(cols[c], parse(Float64, tok))
        end
    end
    Tuple(cols)
end

function write_ref(name, prof; note)
    mkpath(REFDIR)
    open(joinpath(REFDIR, name), "w") do io
        println(io, "# ", note)
        println(io, "# x,rho,u,p")
        for i in eachindex(prof[1])
            @printf(io, "%.10e,%.10e,%.10e,%.10e\n",
                    prof[1][i], prof[2][i], prof[3][i], prof[4][i])
        end
    end
    println("wrote $name (", length(prof[1]), " points)")
end

"""
    regenerate(name, case, N, xt; delta, note)

Run `case` at 4x resolution and store it on the test grid as `name`. `delta` is
the test resolution's initial smearing width, passed explicitly so the reference
solves the same continuous problem the test does rather than a sharper one — see
the note on `tube` in cases.jl.
"""
function regenerate(name, case, N, xt; delta, note)
    xr, ρr, ur, pr, _ = case(N=4N, delta=delta)
    isroot() && write_ref(name,
        (xt, [interp1(xr, ρr, x) for x in xt], [interp1(xr, ur, x) for x in xt],
             [interp1(xr, pr, x) for x in xt]);
        note="$note, this code at N=$(4N) interpolated to N=$N")
end

# ===========================================================================
say("\n=== Lax shock tube (analytic: exact Riemann) ===")

let (xs, ρ, u, p, ok) = lax()
    @test ok
    ex = [riemann_profile(x, LAX_T, 0.5, LAX_L, LAX_R, 1.4) for x in xs]
    eρ = l1(ρ, [e[1] for e in ex])
    eu = l1(u, [e[2] for e in ex])
    ep = l1(p, [e[3] for e in ex])
    sayf("  N=%d  L1: rho %.3e  u %.3e  p %.3e\n", LAX_N, eρ, eu, ep)
    @test eρ < 1.0e-2
    @test eu < 1.5e-2
    @test ep < 1.5e-2
end

# ===========================================================================
say("\n=== Shu–Osher shock/entropy-wave interaction (stored reference) ===")

GENERATE && regenerate("shu_osher.csv", shu_osher, SO_N,
                       [-5.0 + (i - 1) * 10 / (SO_N - 1) for i in 1:SO_N];
                       delta=2 * 10 / (SO_N - 1), note="Shu-Osher t=1.8")

let (xs, ρ, u, p, ok) = shu_osher()
    @test ok
    xr, ρr, _, _ = read_ref("shu_osher.csv")
    ref = [interp1(xr, ρr, x) for x in xs]
    band = so_band(xs)
    sayf("  N=%d   L1 rho %.3e   L1 rho in wave train %.3e   train peak %.4f\n",
         SO_N, l1(ρ, ref), l1(ρ[band], ref[band]), maximum(ρ[band]))
    @test l1(ρ, ref) < 1.5e-2
    @test l1(ρ[band], ref[band]) < 4e-2
    @test maximum(ρ[band]) > 4.3
end

# ===========================================================================
say("\n=== Woodward–Colella blast-wave interaction (stored reference) ===")

GENERATE && regenerate("woodward_colella.csv", woodward, WC_N,
                       [(i - 1) / (WC_N - 1) for i in 1:WC_N];
                       delta=2 / (WC_N - 1), note="Woodward-Colella t=0.038")

let (xs, ρ, u, p, ok) = woodward()
    @test ok
    xr, ρr, _, _ = read_ref("woodward_colella.csv")
    eρ = l1(ρ, [interp1(xr, ρr, x) for x in xs])
    imax = argmax(ρ)
    sayf("  N=%d   L1 rho %.3e   peak rho %.4f at x = %.4f\n",
         WC_N, eρ, ρ[imax], xs[imax])
    @test all(isfinite, ρ) && minimum(ρ) > 0
    @test eρ < 6e-2
    @test 0.75 < xs[imax] < 0.80      # collided contact position
    NODE_ROWS[:woodward] = (l1=eρ, peak=ρ[imax], x=xs[imax])
end

# Both walls on face-centred symmetry planes. The grid shifts by half a cell
# and carries N cells over the unit interval rather than N − 1, so the L1 is
# against the same stored reference interpolated to the shifted nodes and the
# two rows are comparable but not identical by construction.
let (xs, ρ, u, p, ok) = woodward(; folded=true)
    @test ok
    xr, ρr, _, _ = read_ref("woodward_colella.csv")
    eρ = l1(ρ, [interp1(xr, ρr, x) for x in xs])
    imax = argmax(ρ)
    n = NODE_ROWS[:woodward]
    sayf("  N=%d   symmetry planes   L1 rho %.3e   peak rho %.4f at x = %.4f" *
         "   (walls %.3e / %.4f at %.4f)\n",
         WC_N, eρ, ρ[imax], xs[imax], n.l1, n.peak, n.x)
    @test all(isfinite, ρ) && minimum(ρ) > 0
    @test eρ < 6e-2                   # measured 3.033e-2, as the node-centred
    @test 0.75 < xs[imax] < 0.80      # guard is set from 3.215e-2
end

# The supported high-order wall configuration: C6 `:brady_livescu` under the
# default one-sided filter rows completes the shock-bounded wall to the
# default closure's profile (measured L1 3.217e-2 against 3.220e-2, the
# contact at the same node). The rows fail this case under the filter's
# cascade rows and fail the singular start of cold Noh under either, so the
# guard is this case and the warm-started wall below, not the battery;
# reference/CALIBRATION_APPENDIX.md has the qualification.
let (xs, ρ, u, p, ok) = woodward(; deriv=lele_d1_6(closures=:brady_livescu))
    @test ok
    xr, ρr, _, _ = read_ref("woodward_colella.csv")
    eρ = l1(ρ, [interp1(xr, ρr, x) for x in xs])
    imax = argmax(ρ)
    sayf("  N=%d   C6 :brady_livescu   L1 rho %.3e   peak rho %.4f at x = %.4f\n",
         WC_N, eρ, ρ[imax], xs[imax])
    @test all(isfinite, ρ) && minimum(ρ) > 0
    @test eρ < 6e-2
    @test 0.75 < xs[imax] < 0.80
end

# ===========================================================================
say("\n=== Sedov–Taylor blast through the spherical origin (analytic) ===")

let (rs, ρ, u, p, ok, report) = sedov()
    @test ok
    Rex = sedov_shock_radius(SEDOV_E, SEDOV_T, 3, 1.4)
    Rnum = front_position(rs, ρ, 2.0)          # outermost crossing of 2·ρ₀
    sayf("  N=%d  R_s %.4f vs %.4f analytic (%+.2f%%)  peak rho %.3f (jump 6)\n",
         SEDOV_N, Rnum, Rex, 100 * (Rnum / Rex - 1), maximum(ρ))
    @test abs(Rnum / Rex - 1) < 0.03
    @test maximum(ρ) > 4.5                     # jump is 6; capture smears it
    @test minimum(ρ) > 0
    # The negative internal energy ahead of the shock, bounded. The case runs
    # permissive, so nothing else would notice this count growing.
    sayf("        closing state: %d inadmissible cell(s), e_min %+.5f
",
         report.inadmissible, report.e_min)
    @test report.inadmissible <= 12
    @test report.e_min > -0.5
    @test report.nonfinite == 0 && report.negative_density == 0
end

# ===========================================================================
say("\n=== Noh implosion, three geometries (analytic at all times) ===")

# The case runs under `validity = :permissive`, so the state it ends on is
# reported rather than rejected. The guards below bound that state as well as
# the solution: the number of cells the EOS calls inadmissible, and the worst
# internal energy among them. Reaching the plateau is not by itself evidence
# that the trajectory stayed physical, and a permissive mode that reported a
# growing violation without failing would otherwise hide it.
for (ν, ptol, ncell) in ((1, 0.01, 12), (2, 0.10, 12), (3, 0.15, 12))
    xs, ρ, u, p, ok, report = noh_case(ν)
    @test ok
    plat, deficit, Rnum, epre = noh_metrics(xs, ρ, ν)
    exact = 4.0^ν
    sayf("  nu=%d N=%d  plateau %.4f (exact %.1f)  wall deficit %+.0f%%  " *
         "shock %.4f/%.4f  L1 pre-shock rho %.2e\n",
         ν, Dict(NOH_N)[ν], plat, exact, 100deficit, Rnum,
         (NOH_G - 1) / 2 * NOH_T, epre)
    sayf("        closing state: %d inadmissible cell(s), e_min %+.4f
",
         report.inadmissible, report.e_min)
    @test abs(plat / exact - 1) < ptol
    @test 0 < deficit < 0.7                   # wall heating budget
    @test abs(Rnum - (NOH_G - 1) / 2 * NOH_T) < 0.025
    @test epre < 5e-2
    # The negative internal energy ahead of the front, bounded. Both are "no
    # worse than" guards on the measured values in reference/CALIBRATION_APPENDIX.md,
    # not targets.
    @test report.inadmissible <= ncell
    @test report.e_min > -1.0
    @test report.nonfinite == 0 && report.negative_density == 0
    ν == 1 && (NODE_ROWS[:noh1] = (plateau=plat, deficit=deficit, shock=Rnum,
                                   epre=epre))
end

# The planar wall on a face-centred symmetry plane, from the same cold start at
# the same N, CFL and permissive validity policy. The deficit guarded here is
# the first node's, as it is above, and that node sits half a cell out from the
# plane; the density continued onto the plane itself prints beside it.
let (xs, ρ, u, p, ok, report) = noh_case(1; folded=true)
    @test ok
    plat, deficit, Rnum, epre = noh_metrics(xs, ρ, 1)
    dplane = 1 - noh_plane_density(ρ) / 4
    n = NODE_ROWS[:noh1]
    sayf("  nu=1 N=%d symmetry plane  plateau %.4f (exact 4.0)  deficit " *
         "node 1 %+.0f%% plane %+.0f%%  shock %.4f/%.4f  L1 pre-shock rho " *
         "%.2e\n",
         Dict(NOH_N)[1], plat, 100deficit, 100dplane, Rnum,
         (NOH_G - 1) / 2 * NOH_T, epre)
    sayf("        node-centred wall: plateau %.4f  deficit %+.0f%%  shock " *
         "%.4f  L1 pre-shock rho %.2e\n",
         n.plateau, 100n.deficit, n.shock, n.epre)
    sayf("        closing state: %d inadmissible cell(s), e_min %+.4f\n",
         report.inadmissible, report.e_min)
    # The node-centred case's guards, measured 3.9990, 25%, 0.2024, 2.95e-6
    # and 7 cells against its 3.9988, 24%, 0.2021, 3.60e-6 and 6.
    @test abs(plat / 4 - 1) < 0.01
    @test 0 < deficit < 0.7
    @test abs(Rnum - (NOH_G - 1) / 2 * NOH_T) < 0.025
    @test epre < 5e-2
    @test report.inadmissible <= 12
    @test report.e_min > -1.0
    @test report.nonfinite == 0 && report.negative_density == 0
end

# The supported high-order wall configuration at a stagnation wall: the
# planar case warm-started from the exact solution at t0 = 0.3, so the wall
# carries the rho = 4 plateau and no singular start, under C6
# `:brady_livescu` and the default filter rows. Measured rho[1:4] 3.989
# 3.993 3.995 4.000 against the default closure's 4.025 3.988 3.993 4.007.
let (xs, ρ, u, p, ok, report) = noh_case(1; t0=0.3,
                                          deriv=lele_d1_6(closures=:brady_livescu))
    @test ok
    sayf("  nu=1 N=%d warm t0=0.3, C6 :brady_livescu   rho[1:4] %.3f %.3f %.3f %.3f\n",
         Dict(NOH_N)[1], ρ[1], ρ[2], ρ[3], ρ[4])
    @test all(r -> abs(r / 4 - 1) < 0.03, ρ[1:4])
    @test report.nonfinite == 0 && report.negative_density == 0
end

# The same rows from the singular cold start of the case above, at the case's
# CFL number. The rows once failed this start within a few steps and were
# qualified on resolved starts only; with the detector's wall mirror and the
# slip-wall flux contract in place they complete it, and this guard keeps
# that. The bounds are the default closure's, measured under these rows at
# plateau 4.0013, deficit 22% (the first node; the third and fourth overshoot
# the plateau by 6% and 13%) and shock 0.2019.
let (xs, ρ, u, p, ok, report) = noh_case(1; deriv=lele_d1_6(closures=:brady_livescu))
    @test ok
    plat, deficit, Rnum, epre = noh_metrics(xs, ρ, 1)
    sayf("  nu=1 N=%d cold, C6 :brady_livescu   plateau %.4f  deficit %+.0f%%  " *
         "shock %.4f  L1 pre-shock rho %.2e\n",
         Dict(NOH_N)[1], plat, 100deficit, Rnum, epre)
    sayf("        closing state: %d inadmissible cell(s), e_min %+.4f\n",
         report.inadmissible, report.e_min)
    @test abs(plat / 4 - 1) < 0.01
    @test 0 < deficit < 0.7
    @test abs(Rnum - (NOH_G - 1) / 2 * NOH_T) < 0.025
    @test epre < 5e-2
    @test report.inadmissible <= 12
    @test report.e_min > -1.0
    @test report.nonfinite == 0 && report.negative_density == 0
end

# The cylindrical implosion with a static first refined level on the axis,
# against the uniform run at the level's spacing. Over the first N ÷ 3 root
# nodes the tile holds the shock for the whole run, and the axis layer, the
# plateau, the front and the mass are the uniform run's: the guards bound the
# differences to it as well as the errors against the exact solution. Over
# the first N ÷ 6 + 1 nodes the shock leaves the tile through its coarse-fine
# face near t = 0.5; the post-shock state inside the tile falls towards the
# uniform coarse run's, and the coupling's correction holds the mass.
let ufine = noh_axis_level(; refined=false)
    @test ufine.completed
    uplat, udef, ushock, _ = noh_metrics(ufine.x, ufine.rho, 2)
    exact_mass = noh_cylinder_mass(NOH_T)
    sayf("  nu=2 uniform at the level's spacing, %d nodes  plateau %.4f  deficit " *
         "%+.1f%%  shock %.4f  mass %+.2e  %d steps\n", length(ufine.x), uplat,
         100udef, ushock, ufine.mass / exact_mass - 1, ufine.steps)
    for (m, label) in ((Dict(NOH_N)[2] ÷ 3, "holds the shock"),
                       (Dict(NOH_N)[2] ÷ 6 + 1, "passes the shock out"))
        r = noh_axis_level(; m=m)
        @test r.completed
        plat, deficit, Rnum, epre = noh_metrics(r.x, r.rho, 2)
        drift = r.mass / exact_mass - 1
        # The tile's nodes are the uniform run's nodes 1:length(tile).
        tile = findall(i -> abs(r.x[i] - ufine.x[i]) < 1e-12, 1:length(r.x) - 1)
        dtile = maximum(i -> abs(r.rho[i] - ufine.rho[i]), tile)
        sayf("  level over %d root nodes (%s)  plateau %.4f  deficit %+.1f%%  " *
             "shock %.4f  L1 pre-shock rho %.2e\n", m, label, plat, 100deficit,
             Rnum, epre)
        sayf("        mass %+.2e  max |rho - uniform| on the tile %.2e  %d steps\n",
             drift, dtile, r.steps)
        sayf("        closing state: %d inadmissible cell(s), e_min %+.4f\n",
             r.report.inadmissible, r.report.e_min)
        @test abs(plat / 16 - 1) < 0.10
        @test 0 < deficit < 0.7
        @test abs(Rnum - (NOH_G - 1) / 2 * NOH_T) < 0.025
        @test epre < 5e-2
        @test r.report.inadmissible <= 12
        @test r.report.e_min > -1.0
        @test r.report.nonfinite == 0 && r.report.negative_density == 0
        @test abs(drift) < (m == Dict(NOH_N)[2] ÷ 3 ? 1e-5 : 3e-5)
        if m == Dict(NOH_N)[2] ÷ 3
            @test abs(plat - uplat) < 1e-3
            @test abs(deficit - udef) < 5e-3
            @test abs(Rnum - ushock) < 1e-3
            @test dtile < 0.05
            @test abs(r.steps - ufine.steps) <= 10
        end
    end
end

# ===========================================================================
say("\n=== Mach 1.5 shock into an air/SF6 interface (measured, no reference) ===")

# The bounds are "no worse than" guards set just outside the measured values,
# not the 1.5–2x of the cases above: the excursion is the residual the
# mass-fraction bound `C_Y` leaves at a three-cell contact, which the guard
# exists to see move in either direction. The same case reaches -0.204 with
# `C_Y = 0`. The ringing inside [0, 1], where the bound is zero, is guarded
# through the total variation of the final profile beyond the 1 a monotone
# profile carries: 0.0788 under the Fickian channel at `C_D = 0.01`, where a
# two-cell lump of SF6 separates from the light side of the interface, 0.0066
# under `detector = :delta4, C_D = 0.1`, and 0.0045 at the defaults.
let r = shock_interface()
    @test r.completed
    tv_excess = sum(abs, diff(r.Y_air)) - 1
    sayf("  N=%d  worst Y: min %+.4f  max %.4f   width %d cells   steps %d   " *
         "TV - 1 %.4f\n", SI_N, r.worst_min_Y, r.worst_max_Y, r.width_cells,
         r.steps, tv_excess)
    @test all(isfinite, r.rho) && minimum(r.rho) > 0
    @test r.worst_min_Y > -0.02
    @test r.worst_max_Y < 1.02
    @test r.width_cells <= 6
    @test tv_excess < 0.03
    # The case runs strict, so the state it ends on has passed the species
    # band already; the report restates that from the validation sweep's side.
    @test state_valid(r.report)
    @test r.report.rho_min > 0
end

# An advected slab of density ratio 100 at uniform p, T and u, ten periods
# (`brill_slab`): the default species channel holds the uniform state to
# round-off whatever the composition, where the Fickian channel's enthalpy
# flux moves the pressure by 4.0e-2 at the same constants.
let r = brill_slab()
    @test r.completed
    sayf("  slab ratio %g  max|p - 1| %.1e  max|u - u0|/u0 %.1e  worst Y %+.4f  steps %d\n",
         BR_R, r.p_error, r.u_error, r.worst_min_Y, r.steps)
    @test r.p_error < 1e-9
    @test r.u_error < 1e-9
    @test r.worst_min_Y > -0.1
end

# ===========================================================================
say("\n=== Acoustic pulse at an air/SF6 interface (analytic: impedance) ===")

# The captured interface is two cells wide, so the reflection coefficient
# converges to the sharp-interface value with the grid (second order in the
# width, measured 400 to 3200 by bench/archive/interfaceacoustics.jl); the guards are
# on the N = 1600 row.
for case in (:lh, :hl)
    r = interface_pulse(case, IA_N)
    @test r.completed
    sayf("  %s N=%d  R %.5f (exact %.5f)  T %.5f (exact %.5f)  energy %.5f  " *
         "err %.3e  steps %d\n", case, IA_N, r.R, r.Rex, r.T, r.Tex, r.energy,
         r.err, r.steps)
    @test abs(r.R - r.Rex) < 0.02
    @test abs(r.T - r.Tex) < 2e-3
    @test abs(r.energy - 1) < 0.012
    @test r.err < 0.15
end

# ===========================================================================
say("
=== Noh on anisotropic Cartesian grids (analytic; measured guards) ===")

# The two cases the directional-bulk-viscosity measurement was made on
# (reference/CALIBRATION_APPENDIX.md), kept under the scalar form as guards on
# the solver's behaviour on grids of aspect ratio 4 and 2. Both are held to
# the measured values, 1.5–2x out: the step counts are the aspect-ratio
# penalty of the scalar form and the relaxed filter's pass count with it,
# and a change to either moves them first.
#
# Both run under `validity = :permissive` for the reason the three geometries
# above do, and their closing states are bounded the same way, at twice the
# measured counts: 72 inadmissible cells on either aligned wall (six per
# transverse station, as on the planar line) and 538 over the AR = 2 plane,
# with e_min -0.0313, -0.0045 and -0.0226.
const ALIGNED_CELLS = 144
const CARTESIAN_CELLS = 1100
let r = noh_aligned(; N=100, AR=4)
    @test r.completed
    plat, deficit, Rnum, epre = noh_metrics(r.y, r.rho, 1)
    sayf("  aligned N=100 AR=4   plateau %.4f (exact 4)  wall deficit %+.0f%%  " *
         "shock %.4f/0.2  steps %d  transverse %.1e
",
         plat, 100deficit, Rnum, r.steps, r.uniformity)
    @test abs(plat / 4 - 1) < 0.03
    @test 0 < deficit < 0.7
    @test abs(Rnum - 0.2) < 0.025
    # The endpoint mode localizes near the captured shock; the matched uniform
    # strip damps the same m = 2 perturbation. This 5e-7 envelope applies only
    # to N=100, AR=4, nx=12 at t=0.6; its 2.1e-7 baseline and controlled-mode
    # evidence are in CALIBRATION_APPENDIX.md, "The aligned Noh transverse
    # mode".
    @test r.uniformity < 5e-7
    @test r.steps < 8000
    sayf("        closing state: %d inadmissible cell(s), e_min %+.4f
",
         r.report.inadmissible, r.report.e_min)
    @test r.report.inadmissible <= ALIGNED_CELLS
    @test r.report.e_min > -1.0
    @test r.report.nonfinite == 0 && r.report.negative_density == 0
    NODE_ROWS[:aligned] = (plateau=plat, deficit=deficit, shock=Rnum,
                           steps=r.steps, uniformity=r.uniformity)
end

# The same anisotropic grid with the wall on a face-centred symmetry plane.
# The transverse uniformity is the same round-off measurement as above, on a
# wall that carries no closure row.
let r = noh_aligned(; N=100, AR=4, folded=true)
    @test r.completed
    plat, deficit, Rnum, epre = noh_metrics(r.y, r.rho, 1)
    dplane = 1 - noh_plane_density(r.rho) / 4
    n = NODE_ROWS[:aligned]
    sayf("  aligned N=100 AR=4 symmetry plane   plateau %.4f (exact 4)  " *
         "deficit node 1 %+.0f%% plane %+.0f%%  shock %.4f/0.2  steps %d  " *
         "transverse %.1e\n",
         plat, 100deficit, 100dplane, Rnum, r.steps, r.uniformity)
    sayf("        node-centred wall: plateau %.4f  deficit %+.0f%%  shock " *
         "%.4f  steps %d  transverse %.1e\n",
         n.plateau, 100n.deficit, n.shock, n.steps, n.uniformity)
    @test abs(plat / 4 - 1) < 0.03
    @test 0 < deficit < 0.7
    @test abs(Rnum - 0.2) < 0.025
    # Measured 5.1e-10, against 2.1e-7 on the node-centred wall, so the
    # node-centred envelope would not see a regression here. The bound is ten
    # times the measured value, which is a round-off quantity on a path the
    # node-centred row's note describes as sensitive.
    @test r.uniformity < 5e-9
    @test r.steps < 8000              # measured 4938, against 4966
    sayf("        closing state: %d inadmissible cell(s), e_min %+.4f
",
         r.report.inadmissible, r.report.e_min)
    @test r.report.inadmissible <= ALIGNED_CELLS
    @test r.report.e_min > -1.0
    @test r.report.nonfinite == 0 && r.report.negative_density == 0
end
let r = noh_cartesian(; N=24, AR=2)
    @test r.completed
    sayf("  cartesian N=24 AR=2  plateau %.3f (exact 16)  center deficit %+.0f%%  " *
         "front x %.4f y %.4f diag %.4f /0.2  L1 rho %.3f  steps %d
",
         r.plateau, 100r.deficit, r.cut_x.front, r.cut_y.front, r.cut_diag.front,
         r.l1, r.steps)
    @test r.plateau > 10.5
    # The half-plateau crossing sits outside 0.2 while the plateau is 12 of
    # 16: measured 0.236, 0.235 and 0.234 on the three cuts.
    @test all(f -> abs(f - 0.2) < 0.06, (r.cut_x.front, r.cut_y.front, r.cut_diag.front))
    @test r.l1 < 1.2
    @test r.steps < 1200
    sayf("        closing state: %d inadmissible cell(s), e_min %+.4f
",
         r.report.inadmissible, r.report.e_min)
    @test r.report.inadmissible <= CARTESIAN_CELLS
    @test r.report.e_min > -1.0
    @test r.report.nonfinite == 0 && r.report.negative_density == 0
end

say("\nvalidation battery complete")
