# Wave-flow coupling
When the flow model and the wave model run together (the default when `wavemodel` is on), they are coupled both ways:

* __flow to waves__: the waves propagate on the water depth of the flow model (`wavewaterlevel`, tide, surge and wave set-up) and are refracted and Doppler shifted by the currents (`wavecurrent`);
* __waves to flow__: the gradient of the radiation stresses forces the flow (`waveflowcoupling`). This drives the wave set-up and set-down, the wave-driven (longshore and rip) currents and, with the wave group model, the infragravity waves.

The waves also see the flow wind forcing (`Wind`) for the wind input.

## Wave force
The radiation stresses are calculated from the wave spectrum (Longuet-Higgins and Stewart 1964):

$$
S_{xx} = \rho g \int\!\!\int E\left(n\cos^2\theta + n - \tfrac{1}{2}\right) d\sigma\, d\theta, \quad
S_{xy} = \rho g \int\!\!\int E\, n\cos\theta\sin\theta\, d\sigma\, d\theta, \quad
S_{yy} = \rho g \int\!\!\int E\left(n\sin^2\theta + n - \tfrac{1}{2}\right) d\sigma\, d\theta
$$

(plus the roller stresses with the wave group model) and the wave force per unit area is

$$
F_x = -\left(\frac{\partial S_{xx}}{\partial x} + \frac{\partial S_{xy}}{\partial y}\right), \qquad
F_y = -\left(\frac{\partial S_{xy}}{\partial x} + \frac{\partial S_{yy}}{\partial y}\right)
$$

On a spherical grid the gradients in $x$ use the width of the cells at their latitude $\phi$, and the divergence of the radiation stresses has two more terms because the directions of the East and the North change along a parallel: $2 S_{xy}\tan\phi/R$ in $F_x$ and $(S_{yy} - S_{xx})\tan\phi/R$ in $F_y$, where $R$ is the radius of the Earth.

The force is applied to the flow together with the bottom friction in a simple semi-implicit step:

$$
u^{n+1} = \frac{u^* + \Delta t\, F_x/(\rho h)}{1 + \Delta t\, c_f |u^*| / h}
$$

Both terms scale with $1/h$ so the velocity stays bounded in very shallow water (it tends to the balance between the wave force and the bottom friction). The forces are output as `Fwx` and `Fwy` (N/m2).

## Coupling interval
How often the two models exchange information depends on the wave engine:

| Engine | Default coupling | `dtcouple` |
|---|---|---|
| wavemodel 1 (implicit) | every 600 s | wave update interval. The flow sees the same wave force until the next update. 10-15 min is typical; up to 1 h for slowly varying conditions |
| wavemodel 2 (explicit) | every flow step | 0: every flow step (the wave model sub-cycles if its time step is smaller). > 0: the waves are only advanced every `dtcouple` seconds |
| wavemodel 3 (wave groups) | every flow step | always 0 (the wave groups must be resolved) |

At each update the waves use the depth and currents of the flow at that time.

# Usage
## Wave set-up and longshore current on a beach
Implicit waves updated every 5 min on a tidal flow:

```
topo = beach.nc?z
endtime = 21600
outputtimestep = 1800
outvars = zs,zsmean,h,u,v,umean,vmean,Hs,Dir,Fwx,Fwy

# flow
left = tide.txt, 3
aoibnd = 1
cf = 0.003

# waves
wavemodel = 1
dtcouple = 300
nfreq = 25
ndir = 36
waveleft = waves.txt, 2
waveaoibnd = 1
wavebndtaper = 600
```

Use `zsmean` and `umean`/`vmean` to look at the wave set-up and the wave-driven currents: the instantaneous fields also contain the seiches and eddies of the basin.

## Switches
| Keyword | Default | Description |
|---|---|---|
| `waveflowcoupling` | true | Wave forces on the flow. With false the waves still see the flow but don't force it (e.g. to compare with/without wave set-up) |
| `wavewaterlevel` | true | The waves use the flow water depth. With false the depth is calculated from `zsinit` and the bathymetry |
| `wavecurrent` | true | Wave-current interaction (Doppler shift and refraction by the currents) |
| `dtcouple` | see above | Coupling interval |

With `waveflowcoupling = false`, `wavewaterlevel = false` and `wavecurrent = false` the wave model does not depend on the flow and its kinematics are only calculated once (faster).

# Validation
The inbuilt test `test = 23` checks the wave set-up on a beach (implicit waves, Hs = 1.5 m, T = 8 s, updated every 30 s). In the steady state the pressure gradient must balance the wave force in the surf zone:

$$
\rho g h \frac{\partial \bar{\eta}}{\partial x} = F_x
$$

| Check | Model |
|---|---|
| Momentum balance in the surf zone (mean relative difference) | 1.2 % |
| Wave set-up at the shoreline | 0.13 m |
| Mean cross-shore velocity | < 0.005 m/s |

The same balance is checked on a spherical grid at 60 degrees North in `test = 25`: the mean relative difference is 1.6 % on the GPU and 4.6 % on the CPU. Most of it comes from the rounding errors of the area of the cells of the flow model (`calcCM`) in single precision on fine grids (20 m here).

A longshore current test with oblique waves (20 deg) gives a steady longshore current balanced by the bottom friction (alongshore wave force vs $\rho c_f |U| v$ within 4-7 % in the inner surf zone).

# Beware
* The wave forces are not applied with the multilayer engine (`engine = 5`); the log gives a warning.
* With the implicit engine and a long `dtcouple` the wave force changes in steps at each update; this can generate small seiches in enclosed basins. Use a shorter `dtcouple` or `wavebndtaper` at the start of the simulation.
* A cold start (calm sea, no set-up) followed by the sudden arrival of the wave forcing generates a seiche. Taper the wave boundary (`wavebndtaper`) and look at the averaged fields (`zsmean`).
* The wave force is a depth-averaged force. Undertow (the vertical structure of the cross-shore current) is not represented: the mean cross-shore current is close to zero in the steady state.
* The flow bottom friction (`cf`) controls the strength of the wave-driven currents.
