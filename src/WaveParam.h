#ifndef WAVEPARAM_H
#define WAVEPARAM_H

#include "General.h"

// Maximum number of direction bins in one sweep quadrant of the implicit solver (local arrays size)
#define WAVE_MAXQDIR 130

/**
 *  A class. A class for holding the wave (spectral action balance) model parameters.
 *
 *  This is the wave-side equivalent of the Param class (flow side).
 *  The wave model solves the action balance equation
 *
 *      dN/dt + d(cx N)/dx + d(cy N)/dy + d(csigma N)/dsigma + d(ctheta N)/dtheta = Stot/sigma
 *
 *  for the action density N(x,y,sigma,theta,t) = E(x,y,sigma,theta,t)/sigma
 *  on the same (adaptive) block mesh as the flow model.
 *
 *  Default values follow SWAN (41.x) and WAVEWATCH III (v6/v7) recommendations:
 *  - Spectral discretisation: logarithmic frequencies (WW3 default: f1=0.0418 Hz, factor 1.1, 25 freqs) and 36 directions (10deg)
 *  - Depth induced breaking: Battjes & Janssen (1978), alpha=1.0, gamma=0.73 (SWAN default)
 *  - Bottom friction: JONSWAP, Cfjon=0.038 m2/s3 (SWAN >= 41.31 default)
 *  - Whitecapping: Komen et al. (1984) Cds=2.36e-5, stpm=3.02e-3 (SWAN GEN3 KOMEN default)
 *  - Quadruplets: DIA, lambda=0.25, Cnl4=3.0e7 (SWAN/WW3 default)
 *  - Triads: LTA, trfac=0.8, cutfr=2.5 (SWAN default, off by default)
 *  - Minimum depth: 0.05 m (SWAN DEPMIN)
 *
 *  All keywords used in BG_param.txt for the wave model are listed in ReadInput.cu (readparamstr(line, WaveParam)).
 *  The class purposely only contains plain data so it can be passed by value to CUDA kernels (as Param is).
 */
class WaveParam {
public:

	//*Wave model switches
	int wavemodel = 0; // Spectral wave model (0: off, flow only [Default], 1: implicit SWAN-like solver (four-sweep Gauss-Seidel, unconditionally stable) run every dtcouple seconds (loose coupling, e.g. every 10 min to 1 h of model time), 2: explicit solver run every flow time step or every dtcouple (tight coupling), 3: wave group resolving model (XBeach surfbeat like): explicit solver with a single representative period, run every flow time step, wave groups and bound infragravity waves generated at the boundary (wave boundary type 3) and a roller model, 4: SnapWave-like solver: stationary directional energy balance with a single representative period, implicit along the wave rays, run every dtcouple seconds). "wavemodel = true" is the same as 1. The flow model can be turned off using "flowmodel = false"
	bool wavecurrent = true; // Include wave-current interaction (Doppler shift and current refraction) using the flow model velocities u,v
	bool wavewaterlevel = true; // Use the flow model water depth (h) for wave propagation. If false the depth is calculated using zsinit (or 0.0) and zb
	bool waveflowcoupling = true; // Feed the wave forces (radiation stress gradient) back to the flow model (only relevant when both models are running)
	int wavesolver = 2; // (wavemodel = 2 only) Explicit propagation scheme for the action balance equation (1: first order upwind with forward Euler time stepping, 2: second order upwind (MUSCL reconstruction with a limiter) with second order (Heun / SSP-RK2) time stepping [Default])
	double wavetheta = 1.0; // Slope limiter parameter for the second order upwind scheme, wavetheta in [1,2] (1: minmod, the most diffusive but most robust [Default], 2: superbee, the least diffusive)
	bool refraction = true; // Switch for depth and current induced refraction, and great circle turning on a spherical grid (propagation in theta-space, SWAN REFRAC)
	bool freqshift = true; // Switch for the frequency shift due to time varying depth and currents (propagation in sigma-space, SWAN FSHIFT)
	int wavebinchunk = 0; // Number of spectral bins propagated together in one batch (one kernel launch) in geographic space. 0 (default): ndir bins (one frequency). Larger values are faster on the GPU but need 4*wavebinchunk extra 2D arrays of memory (wavebinchunk = nspec is the fastest)
	int nchunk = 0; // Calculated in sanity check from wavebinchunk (number of bins per batch)
	bool staticmedium = false; // Calculated in sanity check: true when the depth and currents seen by the wave model do not change (no flow model, or no water level and current coupling) so k, cg, the medium gradients and the time step are only calculated once
	double ctmax = 0.5; // (wavemodel = 2 only) Maximum Courant number allowed for the refraction and frequency shift (cth*dt/dtheta and csig*dt/dsigma are clipped to this value, similar to the WW3 CTMAX refraction limiter)

	//*Spectral grid
	int nfreq = 25; // Number of (logarithmically distributed) frequency bins
	int ndir = 36; // Number of directional bins (over the full circle or over the directional sector dirstart-dirend). 36 bins on the full circle give a 10 degree resolution
	double fmin = 0.0418; // Lowest discrete frequency in Hz (WW3 default 0.0418 Hz)
	double fmax = 0.4117; // Highest discrete frequency in Hz (WW3 default 0.0418*1.1^24 = 0.4117 Hz)
	double dirstart = 0.0; // Full circle: direction of the first directional bin. Directional sector (dirend given): start of the sector. In degrees, nautical convention (direction waves are coming from, clockwise from North)
	double dirend = -1.0; // End of the directional sector (degrees nautical). The sector goes clockwise from dirstart to dirend and is divided in ndir bins of width (dirend-dirstart)/ndir (SWAN CGRID SECTOR). Energy refracted out of the sector is lost. Negative (default): full circle
	int nspec = 0; // Calculated in sanity check as nfreq*ndir (number of spectral bins)
	double freqfactor = 1.1; // Calculated in sanity check as (fmax/fmin)^(1/(nfreq-1))
	double dtheta = 0.0; // Calculated in sanity check as 2pi/ndir or sector width/ndir (in rad)
	bool dirsector = false; // Calculated in sanity check: true if the directional grid is a sector (dirend given)
	int specstride = 0; // Calculated when allocating memory: nblkmem*blksize i.e. the memory distance between 2 spectral bins in the action density array

	//*Time stepping
	double wavedt = 0.0; // Wave model time step in s. If 0.0 (default) the time step is calculated based on waveCFL
	double waveCFL = 0.5; // Courant-Friedrichs-Lewy criterium for the explicit wave propagation (between 0 and 1)
	double dtcouple = 0.0; // Coupling interval (s) between the wave and the flow model: the wave model is updated every dtcouple seconds of model time (with the flow depth and currents at that time) and the wave field is kept until the next update. For wavemodel = 2, 0.0 (default) means every flow time step. For wavemodel = 1 and 4, 0.0 means 600 s (10 min). In wave only simulations this is the wave time step of the implicit solver
	bool wavestationary = true; // (wavemodel = 1 only) true: stationary solution at each coupling time (SWAN MODE STATIONARY) [Default], false: nonstationary solution with an implicit (backward Euler) time step equal to the coupling interval (SWAN MODE NONSTATIONARY)
	double wavecdd = 1.0; // (wavemodel = 1 only) Blending of central (0) and first order upwind (1) differences for the refraction (SWAN CDD). 1 (first order upwind) [Default] is the most robust, the SWAN default is 0.5 (less diffusive but not suited to very narrow directional spectra)
	double wavecss = 1.0; // (wavemodel = 1 only) Blending of central (0) and first order upwind (1) differences for the frequency shift (SWAN CSS). 1 (first order upwind) [Default] is the most robust, the SWAN default is 0.5 (can slow down the convergence with strong currents)
	bool wavewarmstart = false; // (wavemodel = 1 only) Warm start: the first wave update (at the start of the simulation) is a stationary solution and all the following updates are nonstationary (implies wavestationary = false)
	int wavemaxiter = 50; // (wavemodel = 1 and 4) Maximum number of iterations (each iteration is 4 sweeps) of the implicit solver per coupling (SWAN MXITST)
	double wavedrel = 0.01; // (wavemodel = 1 and 4) Convergence criterion: relative change of Hs between 2 iterations (SWAN DREL)
	double wavedhabs = 0.005; // (wavemodel = 1 and 4) Convergence criterion: absolute change of Hs (m) between 2 iterations (SWAN DHABS)
	double wavenpnts = 99.5; // (wavemodel = 1 and 4) Convergence criterion: percentage of wet cells where the Hs criteria must be met to stop the iterations (SWAN NPNTS)
	int qstart[4] = { 0, 0, 0, 0 }; // Calculated at initialisation: first direction bin of each sweep quadrant (implicit solver)
	int qlen[4] = { 0, 0, 0, 0 }; // Calculated at initialisation: number of direction bins in each sweep quadrant (implicit solver)
	double wavedepthmin = 0.05; // Minimum water depth (m) for the wave model. Cells with h < wavedepthmin are considered dry for the wave model (SWAN DEPMIN)

	//*Physics (source terms)
	// Wind input (Uses the wind forcing given to the flow model: "Wind" keyword)
	int windinput = 1; // Wind input formulation (0: off, 1: Komen et al. (1984) / Snyder (1981) [Default]). Uses the flow model wind forcing ("Wind" keyword), turned off if no wind is given
	double rhoair = 1.225; // Air density (kg/m3) used by the wind input
	bool lineargrowth = true; // Cavaleri & Malanotte-Rizzoli (1981) linear growth term (SWAN AGROW). On by default so that waves can grow from a calm sea (the exponential wind input is proportional to the existing energy)

	// Whitecapping
	int whitecapping = -1; // Whitecapping formulation (0: off, 1: Komen et al. 1984). Default (-1): 1 for wavemodel 1 and 2, 0 for wavemodel 3 and 4
	double cds = 2.36e-5; // Komen whitecapping rate coefficient (SWAN cds2)
	double stpm = 3.02e-3; // Komen Pierson-Moskowitz steepness (SWAN stpm)
	double powst = 2.0; // Komen power of steepness normalized with PM steepness (SWAN powst)
	double wcdelta = 1.0; // Komen weighting between linear and quadratic wavenumber dependency (SWAN delta)
	double powk = 1.0; // Komen power of wavenumber normalized with the mean wave number (SWAN powk)

	// Quadruplet wave-wave interaction
	int quadruplets = 0; // Quadruplet formulation (0: off [Default], 1: Discrete Interaction Approximation (DIA) - not implemented yet)
	double dialambda = 0.25; // DIA lambda (SWAN lambda, WW3 LAMBDA)
	double diaCnl4 = 3.0e7; // DIA proportionality coefficient (SWAN Cnl4, WW3 NLPROP=2.78e7)

	// Triad wave-wave interaction
	int triads = 0; // Triad formulation (0: off [Default], 1: Lumped Triad Approximation (LTA) - not implemented yet)
	double trfac = 0.8; // LTA proportionality coefficient (SWAN trfac)
	double cutfr = 2.5; // LTA maximum frequency as a factor of the mean frequency (SWAN cutfr)

	// Depth induced breaking
	int breaking = -1; // Depth induced breaking formulation (0: off, 1: Battjes & Janssen (1978), 2: Roelvink (1993) for wave groups, 3: Baldock et al. (1998) (wavemodel = 4 only)). Default (-1): 1 for wavemodel 1 and 2, 2 for wavemodel 3, 3 for wavemodel 4
	double alphabr = 1.0; // Breaking dissipation proportionality coefficient (SWAN alpha)
	double gammabr = 0.73; // Breaker index Hmax/d (SWAN gamma) for breaking = 1
	double gammaroe = 0.55; // Breaker index Hmax/d for the Roelvink (1993) breaking (breaking = 2, XBeach gamma, with H = Hrms)
	double nroe = 10.0; // Power of the Roelvink (1993) breaking Qb = 1 - exp(-(Hrms/Hmax)^nroe) (XBeach n)

	// Bottom friction
	int wavefriction = -1; // Bottom friction formulation (0: off, 1: JONSWAP (Hasselmann et al. 1973), 2: Collins (1972), 3: constant friction factor snapfw (wavemodel = 4 only)). Default (-1): 1 for wavemodel 1, 2 and 3, 3 for wavemodel 4
	double cfjon = 0.038; // JONSWAP bottom friction coefficient in m2/s3 (SWAN default 0.038, WW3 SBT1 0.067)
	double cfw = 0.015; // Collins friction coefficient
	double kn = 0.05; // Madsen equivalent roughness length (m)

	// Action density limiter
	bool wavelimiter = true; // Limit the change of action density per time step / iteration when the wind input is active (SWAN/WW3 style limiter, Hersbach & Janssen 1999): |dN| <= limiterfac * Phillips level
	double limiterfac = 0.1; // Fraction of the Phillips (PM) level used by the limiter (SWAN qb=0.1)

	//*Wave groups and rollers (wavemodel = 3)
	bool roller = true; // Roller energy balance (Svendsen 1984, as in XBeach): the breaking dissipation feeds the roller, which adds to the radiation stresses (wavemodel = 3 only)
	double rollerbeta = 0.10; // Slope of the breaking wave front used for the roller dissipation (XBeach beta)
	double wavetrep = 0.0; // Representative wave period (s) of the single period models (wavemodel = 3 and 4). 0 (default): wavemodel 3: Tm-1,0 of the spectrum of the first wave group boundary (type 3), wavemodel 4: mean peak period of the JONSWAP boundaries (type 2) at the time of the wave update
	double wavegrouptrec = 3600.0; // Duration (s) of the random wave group realisation at the boundary (the frequency resolution of the components is 1/wavegrouptrec, the time series repeats after this time)
	double wavegroupflo = 0.5; // Lowest frequency of the wave components as a fraction of the peak frequency. It is also the highest frequency of the bound infragravity wave
	double wavegroupfhi = 2.5; // Highest frequency of the wave components as a fraction of the peak frequency
	int waveseed = 1; // Seed of the random phases and directions of the wave components (same seed: same wave groups)
	double wavedtbc = 1.0; // Interval (s) between two evaluations of the wave group envelope at the boundary (linear interpolation in between). 0: every wave time step
	bool waveboundig = true; // Add the bound infragravity wave to the flow boundary water level (flow boundaries of type 2 or 3, type 3 absorbing-generating recommended) along the wave group boundaries

	//*SnapWave-like solver (wavemodel = 4)
	double snapgamma = 0.7; // (wavemodel = 4 only) Breaker index Hmax/d of the Baldock et al. (1998) breaking (SnapWave gamma, with H = Hrms). The proportionality coefficient is alphabr
	double snapgammax = 0.6; // (wavemodel = 4 only) Maximum Hrms/d: the dissipation rate increases (and the wind waves are limited) above this value (SnapWave gammax)
	double snapfw = 0.01; // (wavemodel = 4 only) Bottom friction factor (SnapWave fw)
	double snapfwcutoff = 200.0; // (wavemodel = 4 only) Depth (m) above which the bottom friction is neglected (SnapWave fwcutoff)
	int snaprefrac = 0; // (wavemodel = 4 only) Refraction scheme (0: central differences, gradually replaced by upwind where the waves turn by more than one direction bin per cell [Default], 1: first order upwind everywhere (more diffusive))
	double snaprefmax = 0.5; // (wavemodel = 4 only) Maximum refraction (rad) over one cell. Where the bed slope is too steep for the resolution, the linear refraction formula turns the waves too much, even backwards. 0: no limit (as SnapWave)
	int snapforce = 0; // (wavemodel = 4 only) Wave force on the flow (0: from the breaking dissipation, Dbr k/sigma in the wave direction [Default] (as SnapWave), 1: radiation stress gradients (as the other engines))
	double snapdt = 36000.0; // (wavemodel = 4 only) Pseudo time step (s) of the stationary iterations (SnapWave dt)
	int snapmwind = 2; // (wavemodel = 4 only) Power of the cosine directional distribution of the wind input (SnapWave mwind)
	bool snapig = false; // (wavemodel = 4 only) Infragravity wave energy balance (SnapWave ig): the infragravity energy grows by shoaling of the incident waves and is dissipated by friction and breaking. Gives the output Hig. The infragravity waves have no effect on the flow
	double snapalphaig = 0.8; // (wavemodel = 4 only) Coefficient of the infragravity energy source (SnapWave shinc2ig)
	double snapfwig = 0.015; // (wavemodel = 4 only) Bottom friction factor of the infragravity waves (SnapWave fwig)

	//*Initial conditions
	int waveinit = 0; // Wave initial condition (0: calm sea, N=0 [Default], 1: uniform parametric JONSWAP spectrum using Hsinit, Tpinit, Dirinit, Dsprinit)
	double Hsinit = 0.0; // Initial significant wave height (m) for waveinit=1
	double Tpinit = 10.0; // Initial peak period (s) for waveinit=1
	double Dirinit = 0.0; // Initial mean wave direction (degrees nautical, coming from) for waveinit=1
	double Dsprinit = 30.0; // Initial directional spreading (degrees, directional standard deviation) for waveinit=1

	//*Boundaries
	// The wave boundaries are defined in the forcing (wavebndseg, waveleft, waveright, wavetop, wavebot keywords, see Forcing.h)
	int waveaoibnd = 0; // Wave boundary type for the boundary blocks that are not in any wave boundary segment (0: absorbing i.e. no incoming waves [Default], 1: Neumann i.e. zero gradient)
	double gammajsp = 3.3; // JONSWAP peak enhancement factor used for parametric spectra (initial condition, and boundary conditions when the forcing file does not provide gamma)
	double wavebndtaper = 0.0; // Number of seconds to taper the wave boundary from 0 to full value (similar to bndtaper for the flow)

};


/**
 * @brief List of the (2D) wave output variables that can be requested with the "outvars" keyword.
 * Hs: significant wave height; Tm01, Tm02: mean periods; Tmm10: energy period Tm-1,0; Tp: peak period; Dir: mean direction (nautical); Dp: peak direction;
 * Dspr: directional spreading; km: mean wave number; Urms: rms bottom orbital velocity; Qb: fraction of breakers;
 * Dbr, Dfr, Dwc: dissipation by breaking, bottom friction and whitecapping; Sxx, Sxy, Syy: radiation stresses;
 * Fwx, Fwy: wave forces; Er, Dr: roller energy and roller dissipation (wavemodel = 3). Hig: infragravity wave height (wavemodel = 4).
 * Keep in sync with the supported output names in readparamstr (ReadInput.cu).
 */
inline std::vector<std::string> WaveOutputVarNames()
{
	return { "Hs","Tm01","Tm02","Tmm10","Tp","Dir","Dp","Dspr","km","Urms","Qb","Dbr","Dfr","Dwc","Sxx","Sxy","Syy","Fwx","Fwy","Er","Dr","Hig" };
}

/**
 * @brief true for the engines that give one (implicit) solution per wave update, whatever the time step (wavemodel 1 and 4).
 */
inline bool WaveIsImplicit(const WaveParam& XWaveParam)
{
	return XWaveParam.wavemodel == 1 || XWaveParam.wavemodel == 4;
}


// End of global definition
#endif
