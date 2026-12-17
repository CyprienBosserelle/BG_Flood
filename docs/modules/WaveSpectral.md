# Spectral wave models (wavemodel 1 and 2)
The spectral engines solve the action balance equation (as SWAN and WAVEWATCH III do) for the action density $N(x,y,\sigma,\theta,t) = E/\sigma$:

$$
\frac{\partial N}{\partial t} + \frac{\partial c_x N}{\partial x} + \frac{\partial c_y N}{\partial y} + \frac{\partial c_\sigma N}{\partial \sigma} + \frac{\partial c_\theta N}{\partial \theta} = \frac{S_{tot}}{\sigma}
$$

where $c_x, c_y$ are the group velocity plus the current, $c_\theta$ is the refraction by depth and current gradients and $c_\sigma$ is the frequency shift due to time varying depth and currents. $S_{tot}$ is the sum of the source terms (wind, whitecapping, breaking, bottom friction, see [Wave models](Waves.md)).

The two engines solve the same equation with the same physics. They differ in the way they march in time.

### Spherical grid
On a longitude/latitude grid (`spherical = 1`) the propagation in space is written with the longitude $\lambda$, the latitude $\phi$ and the radius of the Earth $R$ (`Radius`):

$$
\frac{\partial N}{\partial t} + \frac{1}{R\cos\phi}\left(\frac{\partial c_x N}{\partial \lambda} + \frac{\partial c_y \cos\phi\, N}{\partial \phi}\right) + \frac{\partial c_\sigma N}{\partial \sigma} + \frac{\partial c_\theta N}{\partial \theta} = \frac{S_{tot}}{\sigma}
$$

and the turning of the waves along a great circle is added to the refraction (with $\theta$ anticlockwise from the East, as in SWAN and WAVEWATCH III):

$$
c_\theta = c_{\theta,\,refraction} - \frac{c_g \cos\theta \tan\phi}{R}
$$

The equation is discretised with the same finite volumes as the flow: the fluxes are multiplied by the length of the faces and divided by the area of the cells.

## Implicit engine (wavemodel = 1)
The implicit engine is similar to SWAN: first order upwind in space, implicit in time, solved with the four-sweep Gauss-Seidel technique (each sweep propagates the waves travelling in one quadrant of directions; on the GPU the cells are processed along diagonal fronts). It is unconditionally stable so the wave model only needs to be updated every `dtcouple` seconds:

* Stationary mode (default): at each update the wave field is the steady state solution for the current depth, currents and wind. Iterations stop when the change of Hs between iterations is smaller than `wavedrel` (relative) or `wavedhabs` (absolute) in `wavenpnts` % of the wet cells, or after `wavemaxiter` iterations.
* Nonstationary mode (`wavestationary = false`): one implicit (backward Euler) time step of `dtcouple` per update. The waves take time to travel across the domain, which matters for large domains or fast changing forcing.
* Warm start (`wavewarmstart = true`): the first update (at the start of the simulation) is stationary and all the following ones are nonstationary. This avoids the spin up of a cold start.

The log gives the number of iterations and the percentage of converged cells at each update.

## Explicit engine (wavemodel = 2)
The explicit engine is second order upwind in space (MUSCL reconstruction with a slope limiter `wavetheta`: 1 minmod (default) to 2 superbee) and second order in time (Heun). The time step follows the CFL condition (`waveCFL = 0.5`) and is sub-cycled within the flow time step when needed. The refraction and frequency shift are clipped to a Courant number `ctmax = 0.5` (similar to WAVEWATCH III).

`wavesolver = 1` uses a first order upwind scheme in space and time (more diffusive but cheaper).

By default the explicit engine runs at every flow time step. `dtcouple` can be used to update the waves less often.

# Usage
## Wave only, swell on a coast
A swell coming from the west-south-west on a coast, implicit engine, single frequency, lateral boundaries with zero gradient:

```
topo = bathy.nc?z
flowmodel = false
endtime = 3600
outputtimestep = 600
outvars = Hs,Dir,Tp,Qb,Dbr

wavemodel = 1
dtcouple = 600
nfreq = 1
fmin = 0.0833
ndir = 36

waveleft = waves.txt, 2
waveaoibnd = 1
```

with `waves.txt`:
```
0.0  2.0  12.0  250.0  15.0
```

## Wind sea with a full spectrum
```
wavemodel = 1
dtcouple = 1800
nfreq = 25
ndir = 36
Wind = mywind.txt
wavewarmstart = true
```
The wind input uses the same `Wind` forcing as the flow model.

## Explicit engine
```
wavemodel = 2
nfreq = 20
fmin = 0.05
fmax = 0.4
ndir = 36
waveleft = waves.nc, 2
waveCFL = 0.5
```

## Performance tips
* The implicit engine with `dtcouple` of 10-15 min is usually the cheapest option. The cost of an update depends on the number of iterations (often 5-20 when the previous solution is used as first guess).
* For the explicit engine on the GPU, `wavebinchunk` sets how many spectral bins are propagated together. The default (`ndir`) is a good compromise; `wavebinchunk = nfreq*ndir` is the fastest but needs more memory.
* When the flow does not change the depth or currents (no flow model, or `wavewaterlevel = false` and `wavecurrent = false`), the wave kinematics are only calculated once.
* A directional sector (`dirstart`, `dirend`) reduces the number of bins (see [Wave models](Waves.md)).

## Solver settings

| Keyword | Engine | Default | Description |
|---|---|---|---|
| `dtcouple` | 1, 2 | 600 s (1), 0 (2) | Interval between two wave updates |
| `wavestationary` | 1 | true | Stationary solution at each update |
| `wavewarmstart` | 1 | false | Stationary first update then nonstationary |
| `wavemaxiter` | 1 | 50 | Maximum number of iterations per update |
| `wavedrel`, `wavedhabs`, `wavenpnts` | 1 | 0.01, 0.005 m, 99.5 % | Convergence criteria (SWAN DREL, DHABS, NPNTS) |
| `wavecdd`, `wavecss` | 1 | 1.0 | Blending of central (0) and upwind (1) differences in direction and frequency (SWAN CDD, CSS) |
| `wavesolver` | 2 | 2 | 1: first order, 2: second order |
| `wavetheta` | 2 | 1.0 | Slope limiter (1 minmod to 2 superbee) |
| `waveCFL` | 2 | 0.5 | Courant number |
| `ctmax` | 2 | 0.5 | Maximum Courant number of the refraction and frequency shift |
| `refraction`, `freqshift` | 1, 2 | true | Switches for the refraction and the frequency shift |

# Validation
These cases are run as part of the inbuilt tests (`test = 20` and `test = 21`).

| Case | Engine | Model | Theory |
|---|---|---|---|
| Energy front after 60 s, flat bed 20 m, T = 8 s | explicit | 448 m | $c_g t$ = 445 m |
| Shoaling, 20 m to 3.9 m depth (normal incidence) | explicit | Hs = 1.165 m | 1.163 m (linear theory) |
| Refraction of 30 deg waves on a slope, direction at 7.9 m depth | implicit | 22.2 deg | 21.3 deg (Snell's law) |
| Shoaling and refraction, Hs at 7.9 m depth | implicit | 1.004 m | 1.004 m |
| Battjes and Janssen breaking on a beach, Hs at 1.65 m depth | implicit | 1.097 m | 1.096 m (1D energy flux balance) |
| Uniform wave field with Neumann lateral boundaries | both | max deviation < 0.001 m | 0 |

## Spherical grid
These cases are part of the inbuilt test `test = 25` (5-degree directional bins, SnapWave-like engine (wavemodel 4) included):

| Case | Explicit (2) | Implicit (1) | SnapWave-like (4) | Theory |
|---|---|---|---|---|
| Swell across an ocean basin (36 to 60 degrees North, 0.5 degree cells), direction at 24 degrees from the boundary (250 degrees at the boundary) | 268.2 deg | 268.9 deg | 268.1 deg | 268.0 deg (great circle rays) |
| Same case, Hs | 1.015 m | 1.011 m | 1.017 m | 1.016 m |
| Swell to the North from 20 to 50 degrees North, 2 resolution levels, Hs | 1.227 m | 1.241 m | 1.231 m | 1.225 m (convergence of the meridians) |
| Refraction of 30 deg waves on a slope at 60 degrees North, direction at 7.9 m depth | 21.2 deg | 21.6 deg | 21.1 deg | 21.3 deg (Snell's law) |
| Same case, Hs | 1.001 m | 1.006 m | 0.998 m | 1.004 m |

## Shoaling and refraction
The figures below are made with `tools/Validation/wave_shoaling_refraction.py`, which builds the cases (a planar slope from 20 m to 3 m depth, T = 8 s, narrow directional spreading), runs both engines and compares the steady state with linear wave theory:

```
python tools/Validation/wave_shoaling_refraction.py --bgflood ./BG_Flood --outdir figures
```

Shoaling at normal incidence: the wave height follows the conservation of the energy flux, $H/H_0 = \sqrt{c_{g0}/c_g}$ (both engines within 1.5 %).

![Wave shoaling](../figure/Wave_shoaling.png)

Refraction of waves arriving at 30 degrees: the direction follows Snell's law ($\sin\theta / c$ constant) and the wave height includes the refraction coefficient, $H/H_0 = \sqrt{c_{g0}\cos\theta_0 / (c_g \cos\theta)}$. The wave height is within 1.4 %. The model slightly under-refracts in the shallowest part of the slope (2 degrees at 4 m depth, with 5-degree directional bins).

![Wave refraction](../figure/Wave_refraction.png)

Other validations done during the development:
* steady states of the implicit and explicit engines are the same
* Doppler shift and refraction by currents
* wind input, whitecapping and bottom friction against independent integrations of the source terms, and fetch-limited wind wave growth

# Beware
* The implicit engine solves the steady state (or a large implicit step) at each update: waves don't travel at their group velocity between updates. Use the nonstationary mode, a shorter `dtcouple` or the explicit engine when the travel time across the domain matters.
* With very narrow directional spectra and strong refraction, `wavecdd < 1` (less diffusive) can produce oscillations; keep the default (1) unless you need it.
* The explicit engine time step is limited by the group velocity of the lowest frequency in the deepest/finest cells. On refined meshes the wave model may sub-cycle many times per flow step.
* On a spherical grid the turning of the direction by the curvature of the parallels is applied to the group velocity but not to the currents (as in SWAN and WAVEWATCH III). The refraction by the current gradients is included.
