# Open boundaries

At a subsonic boundary, some information travels into the domain and some
travels out. Prescribing the complete primitive state replaces both sets and
reflects outgoing disturbances. Navier--Stokes characteristic boundary
conditions (NSCBC) instead alter only incoming wave amplitudes.

## Local wave picture

Ignoring transverse and viscous terms momentarily, the normal Euler equations
can be decomposed into acoustic, entropy, vorticity, and species waves. Their
normal characteristic speeds are `u_n-c`, `u_n`, and `u_n+c`. The face normal
and local Mach number determine which waves enter.

CompactLES uses a local-one-dimensional-inviscid approximation (LODI). The
one-sided compact derivative first evaluates the ordinary boundary RHS. NSCBC
then replaces selected incoming amplitudes and maps only their difference back
to conserved-variable time derivatives.

## Subsonic outflow

At a subsonic outflow, one acoustic wave enters. `NSCBCOutflowBC` replaces its
amplitude by a pressure-relaxation model,

```math
L^* = K(p-p_\infty),\qquad
K=\sigma(1-M^2)c/L_{ref}.
```

Here ``L^*`` is the imposed incoming acoustic wave amplitude, ``p_\infty`` the
far-field pressure target (`pinf`), ``M`` the local Mach number, ``c`` the sound
speed, ``\sigma`` the relaxation coefficient (`sigma`), and ``L_{ref}`` the
relaxation length (`Lref`), which sets the scale over which the relaxation acts
and defaults to the domain extent normal to the face.

This does not impose `p=pinf` pointwise. It slowly controls the mean pressure
while permitting outgoing waves to leave. `sigma` balances pressure anchoring
against reflection; its appropriate value depends on the domain length and
unsteadiness.

Supersonic outflow receives no correction because every inviscid characteristic
leaves the domain.

### Backflow

A vortex that crosses the face, or suction from within the domain, can reverse
the normal velocity over part of an outflow. The entropy, vorticity and species
waves then enter as well. Their amplitudes computed from the interior continue
its normal gradients outward, so that a stream entering down a temperature
gradient lowers the face temperature without bound. Where the flow enters below
a normal Mach number of one, `NSCBCOutflowBC` therefore sets these amplitudes to
zero:

```math
L_2^*=0,\qquad L_3^*=L_4^*=0,\qquad L_{s,k}^*=0 .
```

The entering gas then has the entropy, transverse velocity and composition that
the face held at the reversal, carried along the face by the transverse flow.
Each replaced amplitude is proportional to ``u_n``, so the switch is continuous
where the flow turns, and a face with outward flow throughout is unaffected.

The condition holds no ambient state. Under sustained suction it draws in the
gas on the face indefinitely, which is bounded but is not a prescribed
far-field gas; a face through which gas is meant to enter takes
`NSCBCInflowBC`. A supersonic normal velocity into the domain is not supported
at an outflow: every wave enters, none is corrected, and a full state from
[`DirichletBC`](@ref) is required.

## Subsonic inflow

At a subsonic inflow, all but one acoustic wave enter. `NSCBCInflowBC` relaxes
the incoming acoustic, entropy, transverse-velocity, and species waves toward
target velocity, temperature, and composition while preserving the outgoing
acoustic wave computed by the interior solution.

Targets may be constant or supplied as a pointwise function of position and
stage time. The target must be thermodynamically meaningful for the selected
EOS.

## Transverse and viscous effects

The LODI approximation separates normal waves. With the transverse
convective terms kept, the rate of each incoming characteristic variable is
the imposed amplitude plus a transverse contribution ``\mathcal{T}``: for the
acoustic wave ``u_t\cdot\nabla_t p + \rho c^2\,\nabla_t\cdot u_t \pm \rho c\,
u_t\cdot\nabla_t u_n``, for the entropy wave ``u_t\cdot(c^2\nabla_t\rho -
\nabla_t p)``, for a transverse velocity ``u_t\cdot\nabla_t u_t + \nabla_t
p/\rho`` and for a species ``u_t\cdot\nabla_t Y_k``. Both conditions carry
``-\beta_t\mathcal{T}`` in every imposed amplitude, where `beta_t` weights the
share of the transverse contribution. At the inflow the default is the full
share: the relaxed quantities then follow their targets through a
transverse flow at the face, whereas a relaxation acting on the LODI
amplitude alone holds them off their targets by the transverse contribution
over the relaxation rate. The pressure part ``\nabla_t p/\rho`` of a
transverse velocity's contribution is weighted by the smaller of `beta_t` and
the local Mach number ``M``. It is the transverse acceleration of an acoustic
wave: an acoustic wave leaving through an inflow face carries a transverse
velocity whose rate at the face, once the normal convection that the imposed
amplitude replaces is removed, is ``-(1 - M)\nabla_t p/\rho``. The weight
``M`` leaves exactly that rate. Under the full share the face would hold the
transverse velocity against the wave and send vorticity into the domain.
At the outflow the default is the local Mach
number, a damped share that keeps the incoming acoustic wave from reflecting
obliquely incident waves. A negative value selects the local Mach number
at either face. Viscous boundary terms are retained as computed and are not
included in the characteristic derivation.

Current NSCBC is intended for faces whose normal coordinate has unit scale
factor: Cartesian faces, cylindrical radial or axial faces, and spherical
radial faces. Angular faces require additional metric terms in the wave
analysis and should not be assumed equivalent. The transverse terms of both
conditions include the curvature parts of the transverse velocity gradient,
those of a collapsed transverse dimension among them: on the axial face of an
axisymmetric grid the transverse divergence is ``\partial u_r/\partial r +
u_r/r``, and the two terms are equal beside the axis. At the outer radial
face of a cylindrical or spherical grid the outflow's radiation condition
carries the ``u_r/r`` of each curved transverse direction, and its
transverse term omits that part.

## EOS dependence

Wave speeds and primitive amplitudes are general, but mapping a pressure-wave
correction to total energy depends on

```math
\phi=\left.\frac{\partial(\rho e)}{\partial p}\right|_{\rho,Y}.
```

The full differential of the internal energy is

```math
d(\rho e)=\phi\,dp+p\sum_k\frac{\partial\phi}{\partial Y_k}\,dY_k
+\sum_k\varepsilon_k\,d\rho_k .
```

Composition relaxation needs the derivatives of ``\phi`` with respect to mass
fractions. The last term is the energy that a change of the partial densities
carries at fixed pressure. It vanishes for ideal and stiffened gases. For a
thermally perfect gas ``\varepsilon_k=e_k(T)-c_{v,k}(T)\,T``, which holds the
variation of the heat capacity and the energy of formation. With this term the
imposed pressure and temperature rates do not depend on the enthalpy reference
of a [`Nasa9Mixture`](@ref).

The three functions are part of the EOS extension contract, so the ideal,
NASA-9, and stiffened-gas models share one boundary implementation. An equation
of state defined outside the package must supply them to be used with an NSCBC
face, and [`setup`](@ref) rejects one that does not.

## Parallel ordering

NSCBC evaluates full-field compact derivatives before selecting the rank-local
boundary plane. Those derivatives are collective along a decomposed direction,
so every rank must enter them even if only one rank owns the face. A boundary
implementation that returns before the collective will deadlock.

The same requirement explains why a run that changes its boundary conditions
must end at one completed step on every rank before the phase change,
`setup(solver, Q; bcs)`, builds the next phase. End it with a callback trigger,
never an unreduced local condition.

## Validation responsibility

Non-reflecting is an approximation, not a mathematical guarantee. Evaluate a
boundary by comparing the quantity of interest with a longer domain or a known
outgoing-wave solution. A small reflection coefficient for one frequency,
angle, and Mach number does not validate a boundary for all disturbances.
