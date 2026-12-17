# Wave models
BG_Flood includes a wave model that runs on the same (adaptive) block mesh as the flow model. It can run on its own (wave only) or coupled with the flow. Four wave engines are available; they share the same inputs (spectral grid, boundaries, physics switches and outputs), so switching between them is mostly a matter of changing `wavemodel`.

This page covers what is common to all the engines. Details are in:

* [Spectral wave models (wavemodel 1 and 2)](WaveSpectral.md)
* [Wave group model (wavemodel 3)](WaveGroups.md)
* [SnapWave-like model (wavemodel 4)](WaveSnap.md)
* [Wave-flow coupling](WaveCoupling.md)

## Motivation
Waves matter for coastal inundation: wave set-up raises the mean water level at the shore, wave-driven currents move water along the coast, and infragravity (surf beat) waves drive runup and overtopping. Adding a wave model inside BG_Flood avoids nesting an external wave model (and interpolating its outputs on the adaptive mesh) and lets the waves feel the flow (water depth and currents) as it evolves.

## Which engine should I use?

| `wavemodel` | Engine | Similar to | Good for | Time step |
|---|---|---|---|---|
| 0 | off (default) | | flow only | |
| 1 | Implicit spectral solver (four-sweep Gauss-Seidel) | SWAN | Wave field / wave set-up / wave-driven currents over large domains. Run every `dtcouple` (e.g. 10-15 min to 1 h of model time) | unconditionally stable |
| 2 | Explicit spectral solver (second order upwind) | WAVEWATCH III | Fast changing conditions (e.g. waves on a rapidly changing water level or on strong tidal currents), tight coupling | CFL limited, sub-cycled within the flow step |
| 3 | Wave group resolving model (single representative period) | XBeach surf beat | Infragravity waves, runup, overtopping, dune/beach response | CFL limited, every flow step |
| 4 | SnapWave-like stationary solver (single representative period) | SnapWave | Fast nearshore wave transformation and wave set-up. Run every `dtcouple` | unconditionally stable |

`wavemodel = true` (or `implicit`) is the same as `wavemodel = 1` and `wavemodel = explicit` is the same as `wavemodel = 2`. `wavemodel = snapwave` is the same as `wavemodel = 4`.

A rough guide:
* Start with __wavemodel = 1__. It is the most robust of the spectral engines. With `dtcouple = 600` the wave model only runs every 10 min of model time.
* Use __wavemodel = 2__ when the wave field must follow the flow every step (or when the implicit solver struggles to converge, e.g. strong currents).
* Use __wavemodel = 4__ when a single wave period is enough (e.g. swell or a storm from one direction) and the speed or memory of a full spectrum matters.
* Use __wavemodel = 3__ when the infragravity waves matter (runup, overtopping, swash). It resolves the wave groups so it must run every flow step and is the most expensive.

# Usage
## Wave only or wave and flow
The wave model is turned on with `wavemodel`. By default the flow model also runs and the two are coupled. To run the waves only:

```
wavemodel = 1
flowmodel = false
```

The bathymetry, mesh refinement, spherical/cartesian coordinates, start and end times, and outputs are the same as for the flow model.

## Longitude/latitude grids
All the wave engines run on cartesian (metres) and on spherical (longitude/latitude, in degrees) grids. As for the flow, the spherical grid is turned on with:

```
spherical = 1
```

Nothing else changes: the wave directions are still nautical, relative to the local North. On a spherical grid:

* the size of the cells and the length of their faces vary with the latitude, so the wave energy is conserved when the meridians converge;
* the waves follow great circles: their direction relative to the North changes along the way. This is part of the refraction (`refraction = false` also turns it off);
* the gradients of the depth, currents and radiation stresses use the size of the cells in metres.

See [Spectral wave models](WaveSpectral.md) for the equations. The cells get narrower in x towards the poles, which reduces the time step of the explicit engines (wavemodel 2 and 3). The domain cannot include a pole and is not periodic in longitude.

## Spectral grid
The spectral grid is a set of frequencies and directions. The defaults follow WAVEWATCH III: 25 logarithmically spaced frequencies from 0.0418 Hz to 0.4117 Hz (factor 1.1) and 36 directions (10 degrees).

```
nfreq = 25
fmin = 0.0418
fmax = 0.4117
ndir = 36
```

For swell-dominated cases or quick tests a single frequency (`nfreq = 1`, `fmin = 1/T`) works well. The wave group and SnapWave-like models (wavemodel 3 and 4) always use a single frequency (the representative period) and ignore `nfreq`, `fmin` and `fmax`.

### Directional sector
By default the directions cover the full circle and `dirstart` only sets the direction of the first bin. When the waves only come from the sea it is a waste to resolve the directions pointing offshore. A directional sector concentrates the bins where the waves are (similar to SWAN `CGRID SECTOR`):

```
dirstart = 200
dirend = 300
ndir = 20
```

The sector goes clockwise from `dirstart` to `dirend` in nautical convention (direction waves are coming from, clockwise from North) and is divided in `ndir` bins, here 5-degree bins over 100 degrees. Energy refracted out of the sector is lost. With the wave group model, wave components drawn outside the sector are ignored (the log gives the percentage of energy that is lost).

>A sector is both faster and more accurate than the full circle at the same number of bins. Make sure it covers all the incoming directions, including the directional spreading and the refraction in the domain.

## Wave boundaries
Wave boundaries work like the flow boundaries (see [Boundaries](Boundaries.md)): a polygon selects the boundary blocks, a forcing file gives the wave conditions and a type sets the behaviour of the boundary.

`wavebndseg = polygonfile, forcingfile, type`

(note that the order is not the same as for the flow `bndseg`)

or, for the whole side of a rectangular domain:

`waveleft = forcingfile, type` (also `waveright`, `wavetop`, `wavebot`)

For the types that don't need a forcing (0 and 1), only the type is needed: `wavetop = 1`.

__type__ is:
* type 0: absorbing. No incoming waves, outgoing waves leave the domain (default)
* type 1: Neumann (zero gradient). The incoming waves are the same as the waves inside the domain. Use it on the lateral boundaries (it keeps a wave field uniform along the coast)
* type 2: JONSWAP spectrum from the forcing file (wavemodel 1, 2 and 4)
* type 3: JONSWAP wave groups from the forcing file (wavemodel 3, see [Wave group model](WaveGroups.md))

The type of the boundary blocks that are not in any wave boundary segment is set with `waveaoibnd` (0 absorbing by default, 1 Neumann).

>Unlike the flow boundaries, a side keyword (`waveleft`, `wavetop`...) only applies to its own side of the boundary blocks. With `waveleft` and `wavetop` the corner block keeps its left side in the `waveleft` segment.

### Forcing file
__Text file__ (spatially uniform, time series). One line per time with 5 or 6 columns:
```
# time(s) Hs(m) Tp(s) Dir(deg) Dspr(deg) [gamma]
0.0     1.5  10.0  250.0  20.0
3600.0  2.0  11.0  260.0  20.0
```
* `Hs` significant wave height (spectral, 4 sqrt(m0))
* `Tp` peak period
* `Dir` mean direction (nautical: coming from, clockwise from North)
* `Dspr` directional spreading in degrees (directional standard deviation). Typically 25-35 for wind sea and 10-20 for swell
* `gamma` JONSWAP peak enhancement factor (optional, `gammajsp = 3.3` is used if the column is missing)

The values are interpolated linearly in time (the direction as a vector). Before the first and after the last time the first/last values are used.

__NetCDF file__ (spatially varying, wavemodel 1, 2 and 4; wavemodel 4 also needs `wavetrep`). A file with time slices of 2D maps of the wave parameters (e.g. extracted from a regional wave model). The variables are found by their name: `Hs`/`hs`/`hm0`/`swh`/`VHM0`, `Tp`/`tp`/`tps`/`VTPK`, `Dir`/`dir`/`mwd`/`th1m`/`VMDR` and `Dspr`/`dspr`/`spr`/`sth1m`/`VSPR`. The maps are interpolated in space at each boundary face and in time. They must extend at least two grid points beyond the model domain on every side: the outermost points are overwritten (with `Hs` = 0) when the first time step is read.

```
waveleft = mywaves.nc, 2
```

### Tapering
`wavebndtaper = 600` ramps the incoming waves from 0 to their full value over the first 600 s (similar to `bndtaper` for the flow).

## Initial conditions
By default the simulation starts from a calm sea (`waveinit = 0`). A uniform JONSWAP spectrum can be used instead:
```
waveinit = 1
Hsinit = 1.0
Tpinit = 10.0
Dirinit = 270.0
Dsprinit = 20.0
```
With the implicit engine a calm start is not a problem (see `wavestationary` and `wavewarmstart` in [Spectral wave models](WaveSpectral.md)).

## Physics
The source terms are the same for wavemodel 1, 2 and 3 (with different defaults for wavemodel 3). wavemodel 4 has its own formulations, see [SnapWave-like model](WaveSnap.md):

| Process | Keyword | Formulation | Default |
|---|---|---|---|
| Wind input | `windinput` | Komen et al. (1984) / Snyder et al. (1981), with Cavaleri and Malanotte-Rizzoli (1981) linear growth (`lineargrowth`) | 1 (uses the `Wind` forcing of the flow model, turned off if there is no wind) |
| Whitecapping | `whitecapping` | Komen et al. (1984) (`cds`, `stpm`...) | 1 for wavemodel 1 and 2, 0 for wavemodel 3 |
| Depth induced breaking | `breaking` | 1: Battjes and Janssen (1978) (`alphabr`, `gammabr = 0.73`), 2: Roelvink (1993) (`gammaroe = 0.55`, `nroe = 10`) | 1 for wavemodel 1 and 2, 2 for wavemodel 3 |
| Bottom friction | `wavefriction` | 1: JONSWAP (`cfjon = 0.038`), 2: Collins (`cfw`) | 1 |

Quadruplet and triad wave-wave interactions are not implemented yet. The wave model ignores cells shallower than `wavedepthmin = 0.05` m.

## Outputs
The wave outputs are 2D fields (bulk parameters) requested with `outvars` like the flow variables:

| Name | Description | Units |
|---|---|---|
| `Hs` | Significant wave height (wavemodel 3: instantaneous, varies with the wave groups) | m |
| `Tm01`, `Tm02`, `Tmm10`, `Tp` | Mean, zero-crossing, energy and peak periods | s |
| `Dir`, `Dp` | Mean and peak wave direction (nautical, coming from) | deg |
| `Dspr` | Directional spreading | deg |
| `km` | Mean wave number | rad/m |
| `Urms` | rms bottom orbital velocity | m/s |
| `Qb` | Fraction of breaking waves | - |
| `Dbr`, `Dfr`, `Dwc` | Dissipation by breaking, bottom friction and whitecapping | W/m2 |
| `Sxx`, `Sxy`, `Syy` | Radiation stresses (including the roller with wavemodel 3) | N/m |
| `Fwx`, `Fwy` | Wave force on the flow | N/m2 |
| `Er`, `Dr` | Roller energy and roller dissipation (wavemodel 3) | J/m2, W/m2 |
| `Hig` | Infragravity wave height (wavemodel 4 with `snapig = true`) | m |

e.g.
```
outvars = zs,h,u,v,Hs,Tp,Dir,Qb,Fwx,Fwy
```

The output of the full spectra (4D) is not available yet.

# Test
The wave engines are part of the inbuilt tests (`test = 20` to `test = 25`, see `src/TestingWave.cu`), which run as part of the continuous testing. Each case is run on the CPU and, if a GPU is available, on the GPU (and the two are compared):

* `test = 20`: explicit engine: propagation front speed, uniformity with Neumann lateral boundaries, shoaling
* `test = 21`: implicit engine: refraction (Snell's law) and shoaling, Neumann lateral boundaries, depth induced breaking
* `test = 22`: wave group engine: bound wave, wave group boundary, coupled run on a beach
* `test = 23`: wave set-up momentum balance
* `test = 24`: SnapWave-like engine: refraction (uniform and refined mesh), Neumann lateral boundaries, breaking, infragravity energy, wind growth, coupled run
* `test = 25`: all the engines on a spherical grid: great circle propagation, convergence of the meridians (refined mesh), refraction and shoaling at 60 degrees North, wave groups and roller, wave set-up

# Beware
* The wave model uses the same mesh as the flow model: the wave length must be resolved by the mesh where you care about refraction and shoaling (at least 5-10 cells per wave length in the nearshore).
* Absorbing (type 0) lateral boundaries drain the oblique directions and create a "shadow" that grows from the sides. Use Neumann (type 1, or `waveaoibnd = 1`) on the lateral boundaries of a coastal domain.
* Without wind forcing the wind input is turned off automatically.
* The memory of the spectral engines scales with `nfreq * ndir` (one action density value per cell and per spectral bin). Large domains with the default 25 x 36 spectral grid can be heavy on the GPU memory. Use fewer frequencies or a directional sector.
