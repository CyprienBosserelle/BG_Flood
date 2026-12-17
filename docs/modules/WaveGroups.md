# Wave group model (wavemodel 3)
The wave group model resolves the variation of the short wave energy on the time scale of the wave groups (tens of seconds to minutes) and the infragravity (surf beat) waves they force. It is similar to the XBeach surf beat model, with a few differences (see below).

## Motivation
In the surf zone the short waves arrive in groups. The groups force long waves (bound infragravity waves, a set-down under the high waves) and the variation of the breaking point with the groups releases free infragravity waves. On gentle beaches and reefs these infragravity waves dominate the runup, overtopping and inundation. A phase-averaged spectral model (wavemodel 1 and 2) only gives the mean wave set-up and misses them.

## How it works
### Short waves
The wave action balance is solved with the explicit engine of wavemodel 2 but with a single frequency, the representative period $T_{rep}$, and all the directions. The waves are updated at every flow time step, so the wave energy varies with the wave groups and the radiation stresses force the flow at the group time scale.

$T_{rep}$ is the energy period $T_{m-1,0}$ of the boundary spectrum (calculated from the first record of the first wave group boundary) unless it is given with `wavetrep`.

### Wave group boundary
At a wave group boundary (type 3) a random realisation of the JONSWAP spectrum of the forcing file is built from a set of wave components:

* frequencies $f_i = n_i / T_{rec}$ between `wavegroupflo`$\,f_p$ and `wavegroupfhi`$\,f_p$ (0.5 to 2.5 times the peak frequency by default), with $T_{rec}$ = `wavegrouptrec` (3600 s by default). The realisation repeats after $T_{rec}$;
* amplitudes $a_i = \sqrt{2 S(f_i)\Delta f}$ from the JONSWAP spectrum scaled to $H_s^2/16$;
* random phases;
* directions drawn from a normal (Gaussian) distribution around the mean direction with a standard deviation `Dspr` (the directional spreading of the forcing file, in degrees). The directions are stratified quantiles of the distribution randomly assigned to the frequencies, so every realisation has the same directional distribution.

>XBeach describes the directional spreading with the power `s` of a cos^2s distribution. BG_Flood uses the directional standard deviation `Dspr` directly, as for the other wave boundaries.

The components are sorted in the directional bins of the model. In each bin the energy entering the domain at each boundary face is the envelope of the surface elevation of its components:

$$
E_\theta(x,y,t) = \frac{1}{2}\left|\sum_{i \in \theta} a_i\, e^{i(\omega_i t - \mathbf{k}_i\cdot\mathbf{x} + \phi_i)}\right|^2
$$

Its time average is the variance of the bin and it varies with the wave groups. The envelope is evaluated every `wavedtbc` seconds (1 s) and interpolated in between. The seed of the random numbers is `waveseed`: the same seed gives the same wave groups. A new realisation is made for each record (line) of the forcing file.

### Bound infragravity wave
Each pair of components $(i,j)$ forces a bound long wave at their difference frequency (Herbers et al. 1994, as in XBeach):

$$
\eta_{ij} = D_{ij}\, a_i a_j \cos(\Delta\omega t - \Delta\mathbf{k}\cdot\mathbf{x} + \Delta\phi), \qquad
D_{ij} = -g\,\frac{n\,(\Delta\mathbf{k}\cdot\mathbf{e})^2 + (n-\frac{1}{2})|\Delta\mathbf{k}|^2}{g h |\Delta\mathbf{k}|^2 - \Delta\omega^2}
$$

where $\mathbf{e}$ is the mean direction of the pair and $n = c_g/c$. For two collinear components it reduces to the set-down of Longuet-Higgins and Stewart (1964), $-(2n-\frac{1}{2})\,g/(gh - c_g^2)$. Pairs with a difference frequency up to `wavegroupflo`$\,f_p$ are used.

This bound wave is added to the water level of the __flow__ boundaries (type 2 or 3) that are on the same side as the wave group boundary (`waveboundig = true`). On an absorbing flow boundary (type 3) it is imposed in absorbing-generating form, so the bound wave enters the domain at the group velocity while the free infragravity waves reflected from the shore leave the domain.

### Breaking and roller
The breaking dissipation follows Roelvink (1993), as in XBeach:

$$
Q_b = 1 - \exp\left(-\left(\frac{H_{rms}}{\gamma h}\right)^n\right), \qquad D_w = 2\,\alpha\, Q_b\, \frac{E}{T_{rep}}
$$

with $\gamma$ = `gammaroe` (0.55), $n$ = `nroe` (10) and $\alpha$ = `alphabr` (1). The energy lost by the breaking waves feeds a surface roller (Svendsen 1984, Reniers et al. 2004) that travels with the phase speed $c$ in the mean wave direction and dissipates further inshore:

$$
\frac{\partial E_r}{\partial t} + \nabla\cdot(\mathbf{c}\,E_r) = D_w - D_r, \qquad D_r = \frac{2\,\beta\, g\, E_r}{c}
$$

with $\beta$ = `rollerbeta` (0.1). The roller adds $E_r\cos^2\theta$, $E_r\cos\theta\sin\theta$ and $E_r\sin^2\theta$ to the radiation stresses. This moves the wave forcing (set-up, longshore current) shoreward of the breaking point. Turn it off with `roller = false`.

Whitecapping is off by default with this engine.

# Usage
A beach forced by a JONSWAP spectrum from the left (offshore) boundary. The flow boundary on the same side is absorbing (type 3) so it imposes the bound wave and lets the infragravity waves out. The lateral boundaries are Neumann.

```
topo = beach.nc?z
endtime = 3600
outputtimestep = 1
outtimestart = 600
outvars = zs,h,u,v,Hs,Qb,Er,Fwx

wavemodel = 3
dirstart = 220
dirend = 320
ndir = 20
waveleft = waves.txt, 3
waveaoibnd = 1

left = tide.txt, 3
aoibnd = 1
```

with `waves.txt` (time, Hs, Tp, Dir, Dspr[, gamma]):
```
0.0  2.0  12.0  270.0  15.0  3.3
```

and `tide.txt`:
```
0.0     0.0
36000.0 0.0
```

The wave group boundary needs a text forcing file (spatially uniform conditions).

## Settings

| Keyword | Default | Description |
|---|---|---|
| `wavetrep` | 0 ($T_{m-1,0}$) | Representative period (s) |
| `wavegrouptrec` | 3600 | Duration of the realisation (s). Also sets the frequency resolution $1/T_{rec}$ |
| `wavegroupflo`, `wavegroupfhi` | 0.5, 2.5 | Frequency range of the components (fraction of $f_p$) |
| `waveseed` | 1 | Seed of the random phases and directions |
| `wavedtbc` | 1.0 | Interval between two evaluations of the boundary envelope (s) |
| `waveboundig` | true | Bound infragravity wave on the flow boundaries |
| `breaking` | 2 | Roelvink (1993) breaking |
| `gammaroe`, `nroe`, `alphabr` | 0.55, 10, 1.0 | Breaking parameters |
| `roller`, `rollerbeta` | true, 0.1 | Roller model |

# Test and validation
These checks are part of the inbuilt test `test = 22`:

| Check | Model | Theory |
|---|---|---|
| Bound wave transfer at h = 10 m, T = 10 s (collinear pair) | -0.3710 1/m | -0.3710 1/m (Longuet-Higgins and Stewart) |
| Mean energy at the boundary over the realisation | 0.06250 m2 | $H_s^2/16$ = 0.06250 m2 |
| Bound wave at the boundary | in antiphase with the wave energy (correlation -0.66) | set-down under the groups |
| Coupled run on a beach | finite and bounded, breaking and roller in the surf zone | |

Other validations done during the development (flat bed and beach):
* the wave groups travel at the group velocity of $T_{rep}$ (7.78 m/s for 7.75 m/s in 10 m depth);
* away from the boundary the infragravity water level follows the forced bound wave (regression on the wave energy -0.30 1/m for -0.31 1/m in theory);
* on a 1:40 beach the infragravity wave height grows from 0.12 m offshore to 0.30 m near the shoreline, the wave set-up is 0.11 m at the shoreline, and the roller moves the set-up shoreward;
* without the bound wave at the offshore boundary the infragravity waves offshore are not related to the wave groups (correlation -0.17 instead of -0.63): the bound wave must be imposed for a consistent infragravity wave field.

The inbuilt test `test = 25` runs the same beach on a cartesian grid and on a spherical grid at the equator. The wave height, roller energy and water level are the same (maximum differences of 0.04 mm, 0.003 J/m2 and 0.06 mm).

# Beware
* On a spherical grid the phases of the wave components at the boundary are calculated on a plane, with the length of a degree of longitude at the middle latitude of the domain. This is accurate for the coastal domains this engine is made for, not for domains that cover several degrees of latitude.
* Use an absorbing flow boundary (type 3) on the wave group side. A Dirichlet boundary (type 2) imposes the bound wave but reflects the outgoing infragravity waves back into the domain.
* Use Neumann wave and flow boundaries (type 1) on the lateral sides. For the flow use `aoibnd = 1` rather than `top = 1` and `bot = 1`: a flow side segment claims the whole corner blocks, so `top`/`bot` would take the corner blocks away from the `left` flow boundary (and the bound wave would not be imposed there). With absorbing lateral wave boundaries the oblique directions leave the domain and the wave energy decreases away from the boundary in narrow domains.
* The flat bed to the first breaking should be resolved with enough cells per wave group length. The short waves themselves are not resolved: the mesh resolution is set by the wave groups, the infragravity waves and the beach profile (typically 2-10 m in the surf zone).
* On an absorbing boundary the bound wave is imposed as a water level (with the absorbing-generating correction); the incoming discharge of the bound wave is not prescribed separately.
* Near a downstream absorbing boundary (e.g. the far side of a flat bed test) the bound wave is partly reflected: the absorbing boundary assumes free long waves.
* The cost is similar to the explicit spectral engine with one frequency, but it runs at every flow step. A directional sector helps a lot (see [Wave models](Waves.md)).
* `wavemodel = 3` sets `dtcouple = 0` (update every flow step) and needs a wave group boundary (type 3) or a `wavetrep`.
