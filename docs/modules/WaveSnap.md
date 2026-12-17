# SnapWave-like wave model (wavemodel 4)
`wavemodel = 4` (or `wavemodel = snapwave`) is a fast stationary wave solver based on the formulations of [SnapWave](https://github.com/danoroelvink/SnapWave). It solves the directional energy balance of a single representative wave period:

cg dE/ds + d(cθ E)/dθ = −(Dw + Df) E/Etot − S_ig + S_wind

where E(x,y,θ) is the energy in the direction θ and s the distance along the wave ray. It resolves refraction, shoaling, breaking and bottom friction, and optionally the growth of infragravity energy and of wind waves.

See [Wave models](Waves.md) for what is common to all the engines (boundaries, outputs...).

## When to use it
* Nearshore wave transformation (waves from the boundary to the coast) when the shape of the spectrum does not matter: there is only one frequency, so it needs much less time and memory than `wavemodel = 1` with a full spectrum (about 10 times faster than 25 frequencies in a small CPU test). `wavemodel = 1` with `nfreq = 1` is faster per iteration, because it only updates a quarter of the directions in each sweep, but it does not have the SnapWave physics.
* Wave set-up in a flood simulation, with an update of the waves every `dtcouple` seconds.

Do not use it for mixed sea and swell with very different periods, for wave-current interaction (the currents are ignored, only the water level is used), or to get wave groups and runup (use `wavemodel = 3`).

## Usage
```
wavemodel = 4
dtcouple = 600
waveleft = mywaves.txt, 2
waveaoibnd = 1
```

The solution is always stationary: `wavestationary` and `wavewarmstart` are ignored. `nfreq`, `fmin` and `fmax` are ignored as well.

### Representative period
The period is the mean `Tp` of the JONSWAP boundaries (type 2) at the time of each wave update. `wavetrep` gives a fixed period instead. It is required when the boundary conditions come from netcdf maps.

### Directions
The default is the full circle with `ndir = 36` (10 degrees), up to 120 directions. A [directional sector](Waves.md) (`dirstart`, `dirend`) is cheaper. SnapWave uses a sector of 180 degrees around the mean direction.

Refraction narrows the directional spectrum towards the shore. When it gets narrower than the bins the mean direction is wrong: for waves with a directional spreading of 10 degrees and an incidence of 30 degrees, the direction in 3.4 m of water is 3.6 degrees off with 36 directions, 1.3 degrees with 72 and 0.6 degrees with 120. Use bins of 5 degrees or less for swell (a directional sector keeps the number of bins low).

## Numerics
* __Geographic space__: implicit, first order upwind along each wave ray. The ray is followed upstream to the line joining 2 neighbour cells (a side and a corner neighbour) and the energy is interpolated between them.
* __Directions__: central differences, gradually replaced by upwind where the waves turn by more than one direction bin within a cell (`snaprefrac = 0`, default), or upwind everywhere (`snaprefrac = 1`, more diffusive). All the directions of a cell are solved at once. The turning within a cell is limited to `snaprefmax` (0.5 rad): where the bed slope is too steep for the resolution, the refraction formula would turn the waves by several radians.
* __Iterations__: each iteration has 4 sweeps (one from each corner of the domain) and all the directions are updated in all the sweeps. The iterations stop with the same criterion as the implicit solver (`wavedrel`, `wavedhabs`, `wavenpnts`, `wavemaxiter`).

The solver uses the adaptive mesh of the flow model. The CPU and GPU versions update the cells in the same order.

On a spherical grid (`spherical = 1`, see [Wave models](Waves.md)) the rays are followed on cells with their real width at their latitude. cθ includes the turning along a great circle, −cg cos(θ) tan(φ)/R, and the term −cg sin(θ) tan(φ) E/R is added to the left side of the energy balance for the convergence of the meridians (φ is the latitude and R the radius of the Earth).

## Physics

| Process | Formulation | Parameters |
|---|---|---|
| Breaking | Baldock et al. (1998), `breaking = 0` to turn it off | `snapgamma = 0.7`, `alphabr = 1`, `snapgammax = 0.6` |
| Bottom friction | constant friction factor, `wavefriction = 0` to turn it off | `snapfw = 0.01`, `snapfwcutoff = 200` (m) |
| Infragravity energy | source from the shoaling of the incident waves, friction and breaking. Off by default | `snapig = true`, `snapalphaig = 0.8`, `snapfwig = 0.015` |
| Wind growth | fetch and depth limited growth curves; a second balance (wave action) gives the local period | on with a `Wind` forcing and `windinput > 0`, `snapmwind = 2` |

The infragravity energy (output `Hig`) is a diagnostic: it has no effect on the flow. It is not available together with the wind growth.

With wind growth the wave period varies in space (outputs `Tp`, `Tm01`...). The boundary of the domain upwind is then a coast with no waves unless it is a JONSWAP boundary.

## Wave force on the flow
`snapforce = 0` (default) is the SnapWave force: the breaking dissipation divided by the phase speed, in the mean wave direction. It is robust on coarse meshes but leaves out the wave set-down and the part of the radiation stress gradients that does not come from breaking.

`snapforce = 1` uses the radiation stress gradients, as the other engines. Use it to compare with `wavemodel = 1`.

## Differences with SnapWave
* The refraction within a cell is limited and central differences are blended with upwind on steep slopes (see Numerics). `snaprefmax = 0` removes the limit.
* With wind growth, the group velocity used for the energy that leaves a cell is also used for the energy that enters the next cells. In SnapWave it is updated in between, which can make the wave height and period oscillate from cell to cell.
* Works on the BG_Flood block mesh instead of an unstructured mesh.
* The directions cover the full circle by default.
* Central refraction can give small negative energies. They are removed without adding energy to the cell (SnapWave clips them).
* Cells keep being updated until the whole domain has converged (SnapWave freezes the converged cells).
* The infragravity wave number is calculated from the infragravity frequency. SnapWave uses the incident wave frequency in part of that formula.
* The directional distribution at the boundary is that of the other BG_Flood engines (cos^2s(θ/2)), not cos^m(θ).
* Vegetation is not included.

# Test
`test = 24` (see `src/TestingWave.cu`): refraction and shoaling on a uniform and on a refined mesh, Neumann lateral boundaries, breaking, friction and infragravity energy against a 1D energy balance, wind growth against the growth curves, and a coupled run on a beach.

`test = 25` includes this engine on a spherical grid (see the validation in [Spectral wave models](WaveSpectral.md)).
