#ifndef WAVEGROUP_H
#define WAVEGROUP_H

#include "General.h"
#include "Param.h"
#include "WaveParam.h"
#include "Arrays.h"
#include "WaveArrays.h"
#include "Forcing.h"
#include "MemManagement.h"
#include "Halo.h"
#include "Util_CPU.h"
#include "WaveCPU.h"
#include "Setup_GPU.h"
#include "Write_txtlog.h"
#include <complex>
#include <random>

/**
 * Wave group generator of a wave group boundary (wave boundary type 3, wavemodel = 3).
 *
 * A random realisation of the JONSWAP spectrum of the boundary forcing is built from ncomp wave components
 * (frequencies f_i = n_i/wavegrouptrec between wavegroupflo*fp and wavegroupfhi*fp, random phases, directions drawn
 * from a wrapped normal distribution of standard deviation Dspr around the mean direction).
 * The components are sorted in the directional bins of the model. In each bin the complex envelope of the surface
 * elevation along the boundary is A(x,t) = sum_i a_i exp(i(omega_i t - k_i.x + phi_i)) and the incoming energy is
 * E(x,t) = |A|^2/2 (the time average is the variance of the bin). The envelope is evaluated every wavedtbc seconds
 * and interpolated linearly in between.
 * The same components give the bound infragravity wave (see WaveBoundIG).
 * A new realisation is made for each record of the boundary forcing file.
 */
class WaveGroupGen {
public:
	WaveParam wp;
	double g = 9.81;
	bool gpu = false;
	int iseg = 0;

	// Spectral grid of the model (the action density at the boundary is N = E/(sigma*dsigma*dtheta))
	int ndir = 0;
	std::vector<double> theta;
	double sigrep = 1.0, dsig = 1.0;

	// Boundary forcing records (time, Hs, Tp, Dir, Dspr, gamma)
	std::vector<WaveBndIn> data;

	// Phases are relative to (xref, yref) (m, see WaveGroupFaces for spherical grids) and the wave numbers are calculated at the reference depth h0
	double xref = 0.0, yref = 0.0, h0 = 10.0;

	// Wave components of the current record
	int irec = -1;
	double df = 1.0 / 3600.0;
	int ncomp = 0;
	std::vector<double> amp, freq, dir, kx, ky, phase, kn;
	std::vector<int> nidx, bin;

	// Boundary faces (sides left, right, top, bot, then blocks of each side, then cells along the side)
	int nface = 0;
	int sideoff[5] = { 0, 0, 0, 0, 0 };
	float* Nh[4] = { nullptr, nullptr, nullptr, nullptr };
	float* Ng[4] = { nullptr, nullptr, nullptr, nullptr };
	std::vector<double> fx, fy;
	std::vector<std::complex<double>> cf; // a_i exp(i(phi_i - k_i.x)) at each face (nface*ncomp)

	// Envelope frames
	double tf0 = -1.0e30, tf1 = -1.0e30, tlast = -1.0e30;
	std::vector<float> N0, N1;
};

/**
 * Bound infragravity wave on a flow boundary segment (wavemodel = 3, waveboundig = true).
 *
 * Each pair of wave components (i, j) forces a bound wave at the difference frequency with the transfer function
 * (generalisation of Longuet-Higgins and Stewart 1964 to directionally spread pairs, as in Herbers et al. 1994 and XBeach):
 *    zeta_ij = D_ij a_i a_j cos(dw t - dk.x + dphi),   D_ij = -g (n (dk.e)^2 + (n - 1/2) |dk|^2) / (g h |dk|^2 - dw^2)
 * where dk = k_j - k_i, dw = w_j - w_i, e the mean direction of the pair and n = cg/c. In one dimension it reduces to the
 * Longuet-Higgins and Stewart set-down -(2n - 1/2) g / (g h - cg^2). Pairs up to the frequency wavegroupflo*fp are used.
 * The water level is precalculated as zeta(x,t) = Re(sum_m B_m(x) exp(i m dw t)) at each face of the flow boundary.
 */
class WaveBoundIG {
public:
	WaveGroupGen* gen = nullptr;
	bool gpu = false;
	int irec = -1;
	int mmax = 0;
	int nface = 0;
	int sideoff[5] = { 0, 0, 0, 0, 0 };
	float* zh[4] = { nullptr, nullptr, nullptr, nullptr };
	float* zg[4] = { nullptr, nullptr, nullptr, nullptr };
	std::vector<double> fx, fy;
	std::vector<std::complex<double>> B; // nface*mmax
	// Factor applied to the bound wave level: 1 for a Dirichlet flow boundary (type 2), 1 + cg/sqrt(g h) for an
	// absorbing-generating boundary (type 3) so that the incoming flux is the flux of the bound wave (cg zeta) while
	// the outgoing long waves are radiated: outgoing flux = sqrt(g h) (zs - zsbnd) - cg zeta
	double fac = 1.0;
	double tlast = -1.0e30;
};

template <class T> void InitWaveGroups(Param XParam, WaveParam XWaveParam, Forcing<float>& XForcing, Model<T>& XModel, WaveModel<T>& XWave);
void SetupWaveGroupsGPU(Param XParam, WaveParam XWaveParam, Forcing<float>& XForcing);
void WaveGroupUpdate(WaveGroupGen* gen, double time);
void WaveBoundIGUpdate(WaveBoundIG* ig, double time);
double WaveBoundTransfer(double g, double h, double w1, double k1, double t1, double w2, double k2, double t2);

// Roller energy balance (wavemodel = 3)
template <class T> __host__ __device__ void WaveRollerVelCell(int ix, int iy, int ib, T dt, int halowidth, int blkmemwidth, int nspec, int ndir, int stride, T wavedepthmin, T delta, WaveMetric<T> wm, const T* sigma, const T* costh, const T* sinth, const T* N, const T* k, const T* h, const T* u, const T* v, T* cx, T* cy);
template <class T> __host__ __device__ void WaveRollerUpdateCell(int ix, int iy, int ib, T dt, int halowidth, int blkmemwidth, int stride, T wavedepthmin, T delta, WaveMetric<T> wm, T g, T rollerbeta, const T* sigma, const T* k, const T* h, const T* Dbr, const T* Er, const T* cx, const T* cy, T* Ern, T* Dr);
template <class T> __host__ __device__ void WaveRollerStressCell(int i, int nspec, int ndir, int stride, const T* costh, const T* sinth, const T* N, const T* Ern, T* Er, T* Sxx, T* Sxy, T* Syy);
template <class T> void WaveRollerCPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> void WaveRollerGPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave);

// End of global definition
#endif
