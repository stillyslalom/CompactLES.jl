# Included by mpi_tests.jl: the hooks must be harmless on nonowners, and the
# corrected flux must enter the distributed compact solve, not just edge rows.
#
# The slip-wall case carries a tangential velocity in its initial data, so
# that the tangential momentum fluxes its contract zeros are nonzero to
# begin with.
@isdefined(build_solver) || include(joinpath(@__DIR__, "build_solver.jl"))
using CompactLES: compute_rhs!, apply_bcs!, padded_index

function test_no_slip_wall_flux()
    section("no-slip wall flux: impermeability and distributed divergence")
    for T in (Float64, Float32), ax in 1:3, iso in (false, true)
        # Alternate channels across axes; the serial tests isolate nonzero
        # artificial coefficients independently of the detector response.
        channel = (:fickian, :bulk, :partial_density)[ax]
        wall = NoSlipWallBC(Twall=iso ? T(2) : T(NaN))
        bcs = ntuple(d -> d == ax ? (wall, wall) : per3[d], 3)
        ng = ntuple(d -> d == ax ? SPLITN : 1, 3)
        eos = IdealMixture([IdealSpecies{T}("a", T(1), T(1.4)),
                            IdealSpecies{T}("b", T(0.7), T(1.3))])
        function build_wall(comm_here, dims_here)
            sol = build_solver(
                Problem(domain=((0.0, one(T)), (0.0, one(T)), (0.0, one(T))), bcs=bcs,
                        eos=eos, transport=ConstantTransport{T}(mu0=T(0.01)), ic=nothing),
                Numerics(n_global=ng,
                         art=ArtificialProperties{T}(enabled=true, species_flux=channel),
                         deriv=lele_d1_6(T),
                         filter=StateFilter(compact_filter(T(0.45), T), interval=0),
                         execution=Execution(comm=comm_here, dims=dims_here)))
            state = allocate_state(sol)
            initialize!(sol, state, (x, y, z) -> begin
                r = (x, y, z)[ax]
                a = T(0.4) + T(0.1) * cos(T(2pi) * r)
                Prim(rho=one(T) + T(0.05) * sin(T(pi) * r),
                     T_ion=T(2) + T(0.1) * r, Y=(a, 1-a))
            end)
            apply_bcs!(sol, state)
            rhs = zero(state)
            compute_rhs!(sol, state, rhs)
            return sol, state, rhs
        end
        s, Q, dQ = build_wall(comm, splitdims(ax))
        # Each rank builds its own full reference on COMM_SELF: no rank can
        # skip the distributed calls while a peer is waiting in their solve.
        ref, Qref, dQref = build_wall(MPI.COMM_SELF, (1, 1, 1))
        err = 0.0
        for I in CL.interior(s.decomp), c in 1:s.equations.n_cons
            loc = Tuple(I) .- s.decomp.n_halo_d
            J = padded_index(ref, (loc .+ s.decomp.offset)...)
            err = max(err, abs(Float64(dQ[I, c] - dQref[J, c])))
        end
        tol = T === Float32 ? 5e-4 : 1e-8
        label = "$T dim=$ax iso=$iso"
        check("wall-corrected distributed RHS $label", gmax(err), tol)
        leakage = 0.0
        heaterr = 0.0
        for side in 1:2
            plane = CL.wallplane(s.decomp, ax, side)
            plane === nothing && continue
            for I in plane
                for sp in 1:s.equations.n_species
                    leakage = max(leakage, abs(Float64(s.flux[ax, sp][I])))
                end
                heat = iso ? -(s.transport.mu0 * s.cp_mix[I] / s.transport.Pr +
                               s.kappa_art[I]) * s.grad_T_ion[ax][I] : zero(T)
                delta_heat = s.flux[ax, s.equations.i_energy][I] - heat
                heaterr = max(heaterr, abs(Float64(delta_heat)))
            end
        end
        check("zero normal species flux $label", gmax(leakage), 1e-300)
        check("prescribed normal heat flux $label", gmax(heaterr), 1e-300)
        owns_neither = all(side -> CL.wallplane(s.decomp, ax, side) === nothing, 1:2)
        check("interior ranks participate $label",
              abs(gsum(Int(owns_neither)) - max(np-2, 0)), 0.5)
    end
    # The ghost values of the internal energy past an isothermal wall are
    # written, or its odd part solved for, on the ranks at the wall and inside
    # it alike. A linear temperature then leaves no artificial conductivity at
    # any node of the split line; an even mirror leaves 1e-5 at the walls.
    for detector in (:species_d8, :d8)
        s = build_solver(
            Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), ic=nothing,
                    bcs=((NoSlipWallBC(Twall=1.0), NoSlipWallBC(Twall=2.0)), per3[2],
                         per3[3]),
                    transport=ConstantTransport(mu0=0.01)),
            Numerics(n_global=(SPLITN, 1, 1), art=ArtificialProperties(; detector),
                     execution=Execution(dims=splitdims(1))))
        Q = allocate_state(s)
        initialize!(s, Q, (x, y, z) -> Prim(rho=1.0, T_ion=1 + x))
        apply_bcs!(s, Q)
        compute_rhs!(s, Q, zero(Q))
        kappa = maximum(s.kappa_art[I] for I in CL.interior(s.decomp))
        check("κ* of a linear temperature between isothermal walls, $detector",
              gmax(kappa), 1e-10)
    end
    # The velocity sensor of a shear odd about its no-slip wall and even about its
    # slip wall, which `:d8` takes from two sets of wall rows. The resolved level
    # is C_mu h (k h)^4 under `:delta4` and lower under `:d8`.
    for detector in (:delta4, :d8)
        s = build_solver(
            Problem(domain=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), ic=nothing,
                    bcs=((NoSlipWallBC(), SlipWallBC()), per3[2], per3[3])),
            Numerics(n_global=(SPLITN, 1, 1),
                     art=ArtificialProperties(; C_mu=0.002, detector, mu_sensor=:velocity),
                     execution=Execution(dims=splitdims(1))))
        Q = allocate_state(s)
        initialize!(s, Q, (x, y, z) -> Prim(rho=1.0, T_ion=1.0, u=(0.0, sinpi(x / 2), 0.0)))
        apply_bcs!(s, Q)
        compute_rhs!(s, Q, zero(Q))
        mu = maximum(s.mu_art[I] for I in CL.interior(s.decomp))
        h = 1 / (SPLITN - 1)
        check("μ* of a shear between a no-slip and a slip wall, $detector", gmax(mu),
              1.01 * 0.002 * h * (pi * h / 2)^4)
    end
end

function test_slip_wall_flux()
    section("slip wall flux: the symmetry plane and the distributed divergence")
    for T in (Float64, Float32), ax in 1:3
        channel = (:fickian, :bulk, :partial_density)[ax]
        wall = SlipWallBC()
        bcs = ntuple(d -> d == ax ? (wall, wall) : per3[d], 3)
        ng = ntuple(d -> d == ax ? SPLITN : 1, 3)
        eos = IdealMixture([IdealSpecies{T}("a", T(1), T(1.4)),
                            IdealSpecies{T}("b", T(0.7), T(1.3))])
        function build_slip(comm_here, dims_here)
            sol = build_solver(
                Problem(domain=((0.0, one(T)), (0.0, one(T)), (0.0, one(T))), bcs=bcs,
                        eos=eos, transport=ConstantTransport{T}(mu0=T(0.01)), ic=nothing),
                Numerics(n_global=ng,
                         art=ArtificialProperties{T}(enabled=true, species_flux=channel),
                         deriv=lele_d1_6(T),
                         filter=StateFilter(compact_filter(T(0.45), T), interval=0),
                         execution=Execution(comm=comm_here, dims=dims_here)))
            state = allocate_state(sol)
            initialize!(sol, state, (x, y, z) -> begin
                r = (x, y, z)[ax]
                a = T(0.4) + T(0.1) * cos(T(2pi) * r)
                # Odd normal velocity, even tangential velocity: the
                # symmetry the contract rests on.
                vel = ntuple(d -> d == ax ? T(0.1) * sin(T(pi) * r) :
                                            T(0.08) * cos(T(pi) * r), 3)
                Prim(rho=one(T) + T(0.05) * sin(T(pi) * r),
                     T_ion=T(2) + T(0.1) * r, Y=(a, 1-a), u=vel)
            end)
            apply_bcs!(sol, state)
            rhs = zero(state)
            compute_rhs!(sol, state, rhs)
            return sol, state, rhs
        end
        s, Q, dQ = build_slip(comm, splitdims(ax))
        ref, Qref, dQref = build_slip(MPI.COMM_SELF, (1, 1, 1))
        err = 0.0
        for I in CL.interior(s.decomp), c in 1:s.equations.n_cons
            loc = Tuple(I) .- s.decomp.n_halo_d
            J = padded_index(ref, (loc .+ s.decomp.offset)...)
            err = max(err, abs(Float64(dQ[I, c] - dQref[J, c])))
        end
        tol = T === Float32 ? 5e-4 : 1e-8
        label = "$T dim=$ax"
        check("slip-corrected distributed RHS $label", gmax(err), tol)
        leakage = 0.0
        traction = 0.0
        normal = 0.0
        for side in 1:2
            plane = CL.wallplane(s.decomp, ax, side)
            plane === nothing && continue
            for I in plane
                for sp in 1:s.equations.n_species
                    leakage = max(leakage, abs(Float64(s.flux[ax, sp][I])))
                end
                leakage = max(leakage,
                              abs(Float64(s.flux[ax, s.equations.i_energy][I])))
                for t in 1:3
                    t == ax && continue
                    traction = max(traction,
                                   abs(Float64(s.flux[ax, s.equations.i_mom[t]][I])))
                end
                normal = max(normal,
                             abs(Float64(s.flux[ax, s.equations.i_mom[ax]][I])))
            end
        end
        check("zero normal species and energy flux $label", gmax(leakage), 1e-300)
        check("zero tangential traction $label", gmax(traction), 1e-300)
        # The reciprocal is infinite, and the check fails, if the hook has
        # also zeroed the normal momentum flux the wall carries.
        check("normal traction retained $label", 1 / gmax(normal), 10.0)
        owns_neither = all(side -> CL.wallplane(s.decomp, ax, side) === nothing, 1:2)
        check("interior ranks participate $label",
              abs(gsum(Int(owns_neither)) - max(np-2, 0)), 0.5)
    end
end
