//////////////////////////////////////////////////////////////////////////////////
//                                                                              //
//Copyright (C) 2018 Bosserelle                                                 //
//                                                                              //
//This program is free software: you can redistribute it and/or modify          //
//it under the terms of the GNU General Public License as published by          //
//the Free Software Foundation.                                                 //
//                                                                              //
//This program is distributed in the hope that it will be useful,               //
//but WITHOUT ANY WARRANTY; without even the implied warranty of                //
//MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the                 //
//GNU General Public License for more details.                                  //
//                                                                              //
//You should have received a copy of the GNU General Public License             //
//along with this program.  If not, see <http://www.gnu.org/licenses/>.         //
//////////////////////////////////////////////////////////////////////////////////

#ifndef WAVECELL_CUH
#define WAVECELL_CUH

/*
* Wave model cell functions (shared by the CPU loops and the GPU kernels)
* =====================================================================
* These functions are defined here (header, __forceinline__) rather than in WaveCPU.cu / WaveSource.cu so that they are
* inlined in the GPU kernels of the other .cu files. With separate compilation (-rdc=true) and no device link time
* optimisation (-dlto), a device function defined in another .cu file is a real function call: the call overhead and the
* lost optimisations (load scheduling, index arithmetic, register allocation across the call) made the wave kernels ~4x
* slower than with -dlto.
*
* They also only take scalars and individual array pointers (or the small scalar-only WaveSrcCoef structure, by value):
* passing a kernel argument structure (Param, WaveParam, BlockP, WaveModel...) by reference to a function that is not
* inlined forces every thread to copy the whole structure to its local memory (~2.5 kB per thread).
*/

#include "General.h"
#include "MemManagement.h"
#include "Util_CPU.h"

/**
 * @brief Memory index of cell i of spectral bin ispec (each bin has the layout of a flow variable, specstride apart).
 */
__host__ __device__ __forceinline__ size_t specloc(int specstride, int ispec, int i)
{
	return size_t(ispec) * size_t(specstride) + size_t(i);
}


/**
 * @brief Metric terms of one cell of a spherical (longitude, latitude) grid (all neutral on a cartesian grid).
 *
 * Same convention as the flow solvers (see calcCM and calcFM in Spherical.cu): the cells are delta x delta (m) at the equator,
 * the length of the left and right faces is delta, the length of the bottom and top faces is fm*delta and the area is cm*delta^2.
 */
template <class T>
struct WaveMetric
{
	T cm;   // cell area / delta^2 (also the cell width in x / delta), 1 on a cartesian grid
	T fmb;  // length of the bottom face / delta (cos(latitude) of the face), 1 on a cartesian grid
	T fmt;  // length of the top face / delta, 1 on a cartesian grid
	T tanr; // tan(latitude) / Radius (1/m), 0 on a cartesian grid
};

/**
 * @brief Metric terms of the cells of row iy of a block. See WaveMetric.
 *
 * Inline version of calcCM and calcFM (Spherical.cu) for the wave kernels (see the note at the top of the file), with
 * the area factor written as cm = cos(phi) sin(dphi)/dphi. This is the same as (sin(phi + dphi) - sin(phi - dphi)) / (2 dphi)
 * without the loss of precision of the difference in single precision on fine grids.
 *
 * @tparam T Data type (float or double)
 * @param spherical Spherical grid (XParam.spherical)
 * @param Radius Radius of the sphere (m)
 * @param delta Cell size (m) at the level of the block (from XParam.delta)
 * @param ybo Latitude (degrees) of the centre of the first row of cells of the block (XParam.yo + XBlock.yo[ib])
 * @param iy Index in the y direction
 */
template <class T> __host__ __device__ __forceinline__ WaveMetric<T> WaveMetricCell(bool spherical, T Radius, T delta, T ybo, int iy)
{
	WaveMetric<T> wm;
	wm.cm = T(1.0);
	wm.fmb = T(1.0);
	wm.fmt = T(1.0);
	wm.tanr = T(0.0);
	if (spherical)
	{
		T dphi = T(0.5) * delta / Radius; // half of the cell height (rad)
		T phi = ybo * T(pi / 180.0) + T(2 * iy) * dphi;
		T cphi = cos(phi);
		wm.cm = cphi * sin(dphi) / dphi;
		wm.fmb = cos(phi - dphi);
		wm.fmt = cos(phi + dphi);
		wm.tanr = sin(phi) / (cphi * Radius);
	}
	return wm;
}

/**
 * @brief Convert the x gradients of the medium of one cell to a spherical grid (the gradient functions use the cell size at the equator).
 */
template <class T> __host__ __device__ __forceinline__ void WaveMetricGradCell(int i, T cm, T* __restrict__ dhdx, T* __restrict__ dudx, T* __restrict__ dvdx)
{
	dhdx[i] = dhdx[i] / cm;
	dudx[i] = dudx[i] / cm;
	dvdx[i] = dvdx[i] / cm;
}


/**
 * @brief Integral quantities of the spectrum of one cell needed by the source terms (computed from the current action density).
 */
template <class T>
struct WaveSrcCell
{
	bool wet;
	T h;
	T m0;     // variance (m2)
	T sigt;   // SWAN mean frequency sigma~ = m0 / m-1 (rad/s), whitecapping
	T kt;     // SWAN mean wave number k~ = (sum(k^-1/2 E)/m0)^-2 (rad/m), whitecapping
	T sigm;   // mean frequency m1/m0 (rad/s), breaking
	T Gw;     // whitecapping coefficient Cds (s~/s~PM)^p
	T Qb;     // fraction of breaking waves
	T Dbr;    // breaking dissipation rate (1/s), applied to all the bins (Battjes & Janssen)
	T Cfr;    // bottom friction coefficient (m2/s3)
	T ustar;  // wind friction velocity (m/s)
	T thw;    // wind direction (rad, cartesian, going to)
};

/**
 * @brief Scalar coefficients of the source terms (no pointers, ~100 bytes).
 *
 * Built once on the host from Param/WaveParam (WaveSrcCoefMake) and passed by value to the kernels and the source cell
 * functions, so that the large Param/WaveParam structures are never passed to a device function (a struct passed by
 * reference to a function that is not inlined is copied to the local memory of every thread).
 */
template <class T>
struct WaveSrcCoef
{
	int nfreq;
	int ndir;
	int specstride;
	T dtheta;
	T wavedepthmin;
	T g;
	T rho;

	int windinput;
	int whitecapping;
	int breaking;
	int wavefriction;
	bool lineargrowth;
	bool wavelimiter;

	T cds;       // Komen whitecapping
	T stpm;
	T powst;
	T powk;
	T wcdelta;
	T gammabr;   // Battjes & Janssen breaking
	T alphabr;
	T gammaroe;  // Roelvink breaking
	T nroe;
	T cfjon;     // bottom friction
	T cfw;
	T rhoa_rhow; // rhoair / rho (wind input)
	T limiterfac;
};

/**
 * @brief True if at least one source term is active.
 */
template <class T> __host__ __device__ __forceinline__ bool WaveAnySource(WaveSrcCoef<T> cf)
{
	return cf.windinput > 0 || cf.whitecapping > 0 || cf.breaking > 0 || cf.wavefriction > 0;
}


//==============================================================================
// Geographic / spectral propagation, bulk parameters, boundaries and forces (formerly in WaveCPU.cu)
//==============================================================================

/**
 * @brief Solve the linear dispersion relation sigma^2 = g k tanh(k h) for the wave number k.
 *
 * Uses the explicit approximation of Fenton & McKee (1990) followed by 2 Newton-Raphson iterations
 * (relative error < 1e-10 for all depths).
 *
 * @tparam T Data type (float or double)
 * @param sigma Radian frequency (rad/s)
 * @param h Water depth (m)
 * @param g Acceleration of gravity (m/s2)
 * @return Wave number k (rad/m). 0 if h<=0
 */
template <class T> __host__ __device__ __forceinline__ T WaveDispersion(T sigma, T h, T g)
{
	if (h <= T(0.0) || sigma <= T(0.0))
	{
		return T(0.0);
	}
	T kh0 = sigma * sigma * h / g; // deep water k0*h

	// Fenton & McKee (1990)
	T kh = kh0 * pow(T(1.0) / tanh(pow(kh0, T(0.75))), T(2.0 / 3.0));

	// Newton-Raphson iterations on f(kh) = kh*tanh(kh) - kh0
	for (int it = 0; it < 2; it++)
	{
		T th = tanh(kh);
		T f = kh * th - kh0;
		T df = th + kh * (T(1.0) - th * th);
		kh = kh - f / df;
	}

	return kh / h;
}


/**
 * @brief Linear wave group velocity cg = n*sigma/k with n = 0.5*(1 + 2kh/sinh(2kh)).
 *
 * @tparam T Data type (float or double)
 * @param sigma Radian frequency (rad/s)
 * @param k Wave number (rad/m)
 * @param h Water depth (m)
 * @return Group velocity (m/s)
 */
template <class T> __host__ __device__ __forceinline__ T WaveGroupVelocity(T sigma, T k, T h)
{
	if (k <= T(0.0))
	{
		return T(0.0);
	}
	T kh = k * h;
	T n = (kh > T(20.0)) ? T(0.5) : T(0.5) * (T(1.0) + T(2.0) * kh / sinh(T(2.0) * kh));
	return n * sigma / k;
}


/**
 * @brief Water depth seen by the wave model at cell i.
 *
 * If wavewaterlevel is true (default) the flow model water depth is used (two-way water level coupling),
 * otherwise the depth is calculated from the still water level zsinit and the bathymetry.
 *
 * @tparam T Data type (float or double)
 * @param i Cell memory index
 * @param wavewaterlevel Use the flow water depth (XWaveParam.wavewaterlevel)
 * @param zsinit Still water level (XParam.zsinit, NaN for 0)
 * @param evh Flow water depth (XModel.evolv.h)
 * @param zb Bed elevation
 * @return Water depth (m)
 */
template <class T> __host__ __device__ __forceinline__ T WaveDepth(int i, bool wavewaterlevel, double zsinit, const T* __restrict__ evh, const T* __restrict__ zb)
{
	T h;
	if (wavewaterlevel)
	{
		h = evh[i];
	}
	else
	{
		T zsref = (zsinit != zsinit) ? T(0.0) : T(zsinit); // (x != x) is true for NaN
		h = utils::max(zsref - zb[i], T(0.0));
	}
	return h;
}


/**
 * @brief Calculate the integrated (bulk) wave parameters and radiation stresses for a single cell.
 *
 * This function is shared between the CPU (CalcWaveBulkCPU) and the GPU (CalcWaveBulkGPU) versions.
 * With E(sigma,theta) = sigma*N(sigma,theta) and the moments m_n = sum(sigma^n E dsigma dtheta):
 * - Hs = 4 sqrt(m0)
 * - Tm01 = 2pi m0/m1 ; Tm02 = 2pi sqrt(m0/m2) ; Tm-1,0 = 2pi m-1/m0
 * - Tp = 2pi/sigma_p where sigma_p is the frequency of the peak of the 1D frequency spectrum
 * - Dp: peak direction, mean direction of the peak frequency band (as WW3 dp)
 * - Dir: mean direction (Kuik et al. 1988) in nautical convention (coming from)
 * - Dspr: directional spreading (Kuik et al. 1988)
 * - Urms = sqrt(sum(sigma^2/sinh^2(kh) E dsigma dtheta))
 * - Radiation stresses Sxx, Sxy, Syy (Longuet-Higgins & Stewart 1964)
 *
 * The dissipation diagnostics (Dbr, Dwc, Dfr, Qb) are calculated separately by WaveSourceDiagCell.
 * All the arrays are passed as individual pointers (no structure) so the function is cheap to call from a kernel
 * in another translation unit (see the note at the top of the file).
 *
 * @tparam T Data type (float or double)
 * @param i Cell memory index
 * @param h Water depth (m)
 * @param nfreq, ndir, stride Spectral grid size and memory stride between bins (XWaveParam.specstride)
 * @param g, rho Gravity and water density
 * @param dtheta, wavedepthmin Directional resolution (rad) and minimum wave depth
 * @param sigma, dsigma, costh, sinth Spectral grid (XWave.spec)
 * @param N, k, cg Action density and kinematics (XWave.action.N, XWave.kin.k, XWave.kin.cg)
 * @param Hs ... Urms Bulk parameter outputs (XWave.bulk)
 * @param Sxx, Sxy, Syy Radiation stress outputs (XWave.force)
 */
template <class T> __host__ __device__ __forceinline__ void CalcWaveBulkCell(int i, T h, int nfreq, int ndir, int stride, T g, T rho, T dtheta, T wavedepthmin, const T* __restrict__ sigma, const T* __restrict__ dsigma, const T* __restrict__ costh, const T* __restrict__ sinth, const T* __restrict__ N, const T* __restrict__ k, const T* __restrict__ cg, T* __restrict__ Hs, T* __restrict__ Tm01, T* __restrict__ Tm02, T* __restrict__ Tp, T* __restrict__ Tmm10, T* __restrict__ Dp, T* __restrict__ Dir, T* __restrict__ Dspr, T* __restrict__ km, T* __restrict__ Urms, T* __restrict__ Sxx, T* __restrict__ Sxy, T* __restrict__ Syy)
{
	const T dth = dtheta;
	const T twopi = T(2.0 * pi);

	T m0 = T(0.0), m1 = T(0.0), m2 = T(0.0), mm1 = T(0.0);
	T Exp = T(0.0), Eyp = T(0.0); // directional moments of the peak frequency band
	T Ex = T(0.0), Ey = T(0.0);
	T Efmax = T(0.0), sigp = T(0.0);
	T Uorb2 = T(0.0);
	T Sxxc = T(0.0), Sxyc = T(0.0), Syyc = T(0.0);

	if (h > wavedepthmin)
	{
		for (int ifreq = 0; ifreq < nfreq; ifreq++)
		{
			T sig = sigma[ifreq];
			T dsig = dsigma[ifreq];

			// k and cg are cached in XWave.kin (recalculated only when the medium changes), n = cg/c = cg k / sigma
			size_t ik = specloc(stride, ifreq, i);
			T kf = k[ik];
			T kh = kf * h;
			T n = (kf > T(0.0)) ? cg[ik] * kf / sig : T(0.5);

			T Ef = T(0.0);
			T Exf = T(0.0), Eyf = T(0.0);
			for (int idir = 0; idir < ndir; idir++)
			{
				int ispec = ifreq * ndir + idir;
				T E = N[specloc(stride, ispec, i)] * sig * dsig * dth;
				T c = costh[idir];
				T s = sinth[idir];

				Ef += E;
				Exf += E * c;
				Eyf += E * s;

				Sxxc += E * (n * (c * c + T(1.0)) - T(0.5));
				Sxyc += E * (n * c * s);
				Syyc += E * (n * (s * s + T(1.0)) - T(0.5));
			}

			Ex += Exf;
			Ey += Eyf;
			m0 += Ef;
			m1 += Ef * sig;
			m2 += Ef * sig * sig;
			mm1 += Ef / sig;

			if (kh < T(20.0))
			{
				T sh = sinh(kh);
				Uorb2 += sig * sig / (sh * sh) * Ef;
			}

			// Peak of the frequency spectrum (density, not bin energy, since bins are not uniform)
			if (Ef / dsig > Efmax)
			{
				Efmax = Ef / dsig;
				sigp = sig;
				Exp = Exf;
				Eyp = Eyf;
			}
		}
	}

	T Hsc = T(4.0) * sqrt(m0);
	T Tm01c = (m1 > T(0.0)) ? twopi * m0 / m1 : T(0.0);
	T Tm02c = (m2 > T(0.0)) ? twopi * sqrt(m0 / m2) : T(0.0);
	T Tpc = (sigp > T(0.0)) ? twopi / sigp : T(0.0);
	T Tmm10c = (m0 > T(0.0)) ? twopi * mm1 / m0 : T(0.0);

	T Dirc = T(0.0), Dsprc = T(0.0), Dpc = T(0.0);
	if (m0 > T(0.0))
	{
		// Cartesian "going to" direction to nautical "coming from" direction
		T thm = atan2(Ey, Ex) * T(180.0) / T(pi);
		Dirc = T(270.0) - thm;
		Dirc = Dirc - T(360.0) * floor(Dirc / T(360.0));

		T thp = atan2(Eyp, Exp) * T(180.0) / T(pi);
		Dpc = T(270.0) - thp;
		Dpc = Dpc - T(360.0) * floor(Dpc / T(360.0));

		T R = sqrt(Ex * Ex + Ey * Ey) / m0;
		Dsprc = sqrt(utils::max(T(2.0) * (T(1.0) - R), T(0.0))) * T(180.0) / T(pi);
	}

	Hs[i] = Hsc;
	Tm01[i] = Tm01c;
	Tm02[i] = Tm02c;
	Tp[i] = Tpc;
	Tmm10[i] = Tmm10c;
	Dp[i] = Dpc;
	Dir[i] = Dirc;
	Dspr[i] = Dsprc;
	km[i] = (Tm01c > T(0.0)) ? WaveDispersion(twopi / Tm01c, h, g) : T(0.0);
	Urms[i] = sqrt(Uorb2);

	Sxx[i] = rho * g * Sxxc;
	Sxy[i] = rho * g * Sxyc;
	Syy[i] = rho * g * Syyc;

	// Note: the dissipation diagnostics (Dbr, Dwc, Dfr, Qb) are calculated separately by WaveSourceDiagCell
}


/**
 * @brief Maximum stable explicit wave time step in a single cell.
 *
 * Based on the geographic propagation CFL: dt = CFL * cm * delta / (sqrt(2) * (cg_max + |U|))
 * where cg_max is the group velocity of the lowest frequency (the fastest component for a given depth)
 * and sqrt(2) accounts for the unsplit 2D upwind scheme (|cos|+|sin| <= sqrt(2)). cm*delta is the width of the cell in x
 * on a spherical grid (cm = 1 on a cartesian grid, see WaveMetric).
 *
 * The spectral space Courant numbers (refraction and frequency shift) are not included here: the spectral
 * propagation velocities are clipped so that their Courant number does not exceed ctmax (see WaveSpecPropCell).
 *
 * @tparam T Data type (float or double)
 * @return Time step (s). Huge value for dry cells
 */
template <class T> __host__ __device__ __forceinline__ T CalcWavedtCell(int i, int level, T h, T delta0, T cm, T g, T wavedepthmin, T waveCFL, bool wavecurrent, const T* __restrict__ evu, const T* __restrict__ evv, const T* __restrict__ sigma)
{
	T dt = T(1.0e30); // "infinite" time step for dry cells (fits in float)

	if (h > wavedepthmin)
	{
		T sigmin = sigma[0];
		T k = WaveDispersion(sigmin, h, g);
		T cg = WaveGroupVelocity(sigmin, k, h);
		T U = wavecurrent ? sqrt(evu[i] * evu[i] + evv[i] * evv[i]) : T(0.0);
		T delta = calcres(delta0, level);

		dt = waveCFL * cm * delta / (T(1.41421356) * (cg + U));
	}
	return dt;
}


/**
 * @brief Update the medium seen by the wave model in one cell (depth, rate of change of depth and currents).
 *
 * @param invtadv 1/(time since the last update) used to calculate dh/dt (0 for no time variation)
 */
template <class T> __host__ __device__ __forceinline__ void WaveMediumCell(int i, T invtadv, bool wavewaterlevel, double zsinit, T wavedepthmin, bool wavecurrent, const T* __restrict__ evh, const T* __restrict__ evu, const T* __restrict__ evv, const T* __restrict__ zb, T* __restrict__ h, T* __restrict__ ho, T* __restrict__ dhdt, T* __restrict__ u, T* __restrict__ v)
{
	T hc = WaveDepth(i, wavewaterlevel, zsinit, evh, zb);
	bool wet = hc > wavedepthmin;

	dhdt[i] = (hc - ho[i]) * invtadv;
	ho[i] = hc;
	h[i] = hc;
	u[i] = (wavecurrent && wet) ? evu[i] : T(0.0);
	v[i] = (wavecurrent && wet) ? evv[i] : T(0.0);
}


/**
 * @brief Wave number, group velocity and dsigma/dh of each frequency in one cell (from the wave depth medium.h).
 * These are only recalculated when the medium changes (see WavePrep).
 */
template <class T> __host__ __device__ __forceinline__ void WaveKinCell(int i, int nfreq, int stride, T g, const T* __restrict__ h, const T* __restrict__ sigma, T* __restrict__ k, T* __restrict__ cg, T* __restrict__ dsdd)
{
	T hc = h[i];
	for (int ifreq = 0; ifreq < nfreq; ifreq++)
	{
		size_t ik = specloc(stride, ifreq, i);
		T sig = sigma[ifreq];
		T kf = WaveDispersion(sig, hc, g);
		T kh = kf * hc;
		k[ik] = kf;
		cg[ik] = WaveGroupVelocity(sig, kf, hc);
		dsdd[ik] = (kh < T(20.0) && kf > T(0.0)) ? kf * sig / sinh(T(2.0) * kh) : T(0.0);
	}
}


/**
 * @brief Upwind (first or second order) flux of action density through a face of the geographic grid.
 *
 * The face is between the "minus" cell (left or bottom) and the "plus" cell (right or top).
 * The velocity at the face is the average of the cell velocities (or the velocity of the wet cell if one of the cells is dry).
 * Second order: the upwind cell value is extrapolated to the face using the limited gradient (MUSCL).
 * Dry cells hold no action density: waves propagating towards a dry cell are absorbed (as in SWAN).
 * The faces on the domain boundary are overwritten afterwards by the wave boundary conditions (WavebndFaceCell).
 *
 * @param cm, cp Propagation velocity normal to the face in the minus and plus cells
 * @param Nm, Np Action density in the minus and plus cells
 * @param sm, sp Half cell slope correction (0.5*delta*dN/dx) of the minus and plus cells (0 for first order)
 * @param wetm, wetp Wet flags of the minus and plus cells
 */
template <class T> __host__ __device__ __forceinline__ T WaveUpwindFaceFlux(T cm, T cp, T Nm, T Np, T sm, T sp, bool wetm, bool wetp)
{
	if (!wetm && !wetp)
	{
		return T(0.0);
	}
	T cf = (wetm && wetp) ? T(0.5) * (cm + cp) : (wetm ? cm : cp);
	T Nmf = wetm ? Nm + sm : T(0.0);
	T Npf = wetp ? Np - sp : T(0.0);

	return (cf > T(0.0)) ? cf * Nmf : cf * Npf;
}


/**
 * @brief Action density flux through the left face of cell (ix,iy) of block ib for spectral bin ispec.
 * ix goes from 0 to blkwidth (the face at ix=blkwidth is the right face of the block, stored in the right halo).
 */
template <class T> __host__ __device__ __forceinline__ T WaveFluxXFace(int ix, int iy, int ib, int ispec, int woff, int halowidth, int blkmemwidth, int ndir, int stride, int wavesolver, T wavedepthmin, T delta, const T* __restrict__ costh, const T* __restrict__ h, const T* __restrict__ u, const T* __restrict__ cg, const T* __restrict__ N, const T* __restrict__ dNdx)
{
	int ifreq = ispec / ndir;
	int idir = ispec - ifreq * ndir;
	T hmin = wavedepthmin;

	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);
	int il = memloc(halowidth, blkmemwidth, ix - 1, iy, ib);

	T cth = costh[idir];

	bool wetm = h[il] > hmin;
	bool wetp = h[i] > hmin;

	T cm = cg[specloc(stride, ifreq, il)] * cth + u[il];
	T cp = cg[specloc(stride, ifreq, i)] * cth + u[i];

	T Nm = N[specloc(stride, ispec, il)];
	T Np = N[specloc(stride, ispec, i)];

	T sm = T(0.0), sp = T(0.0);
	if (wavesolver == 2)
	{
		sm = T(0.5) * delta * dNdx[il + woff];
		sp = T(0.5) * delta * dNdx[i + woff];
	}

	return WaveUpwindFaceFlux(cm, cp, Nm, Np, sm, sp, wetm, wetp);
}


/**
 * @brief Store the flux through the left face of cell (ix,iy) of block ib in Fx (see WaveFluxXFace).
 */
template <class T> __host__ __device__ __forceinline__ void WaveFluxXCell(int ix, int iy, int ib, int ispec, int woff, int halowidth, int blkmemwidth, int ndir, int stride, int wavesolver, T wavedepthmin, T delta, const T* __restrict__ costh, const T* __restrict__ h, const T* __restrict__ u, const T* __restrict__ cg, const T* __restrict__ N, const T* __restrict__ dNdx, T* __restrict__ Fx)
{
	Fx[memloc(halowidth, blkmemwidth, ix, iy, ib) + woff] = WaveFluxXFace(ix, iy, ib, ispec, woff, halowidth, blkmemwidth, ndir, stride, wavesolver, wavedepthmin, delta, costh, h, u, cg, N, dNdx);
}


/**
 * @brief Action density flux through the bottom face of cell (ix,iy) of block ib for spectral bin ispec.
 * iy goes from 0 to blkwidth (the face at iy=blkwidth is the top face of the block, stored in the top halo).
 */
template <class T> __host__ __device__ __forceinline__ T WaveFluxYFace(int ix, int iy, int ib, int ispec, int woff, int halowidth, int blkmemwidth, int ndir, int stride, int wavesolver, T wavedepthmin, T delta, const T* __restrict__ sinth, const T* __restrict__ h, const T* __restrict__ v, const T* __restrict__ cg, const T* __restrict__ N, const T* __restrict__ dNdy)
{
	int ifreq = ispec / ndir;
	int idir = ispec - ifreq * ndir;
	T hmin = wavedepthmin;

	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);
	int ibot = memloc(halowidth, blkmemwidth, ix, iy - 1, ib);

	T sth = sinth[idir];

	bool wetm = h[ibot] > hmin;
	bool wetp = h[i] > hmin;

	T cm = cg[specloc(stride, ifreq, ibot)] * sth + v[ibot];
	T cp = cg[specloc(stride, ifreq, i)] * sth + v[i];

	T Nm = N[specloc(stride, ispec, ibot)];
	T Np = N[specloc(stride, ispec, i)];

	T sm = T(0.0), sp = T(0.0);
	if (wavesolver == 2)
	{
		sm = T(0.5) * delta * dNdy[ibot + woff];
		sp = T(0.5) * delta * dNdy[i + woff];
	}

	return WaveUpwindFaceFlux(cm, cp, Nm, Np, sm, sp, wetm, wetp);
}


/**
 * @brief Store the flux through the bottom face of cell (ix,iy) of block ib in Fy (see WaveFluxYFace).
 */
template <class T> __host__ __device__ __forceinline__ void WaveFluxYCell(int ix, int iy, int ib, int ispec, int woff, int halowidth, int blkmemwidth, int ndir, int stride, int wavesolver, T wavedepthmin, T delta, const T* __restrict__ sinth, const T* __restrict__ h, const T* __restrict__ v, const T* __restrict__ cg, const T* __restrict__ N, const T* __restrict__ dNdy, T* __restrict__ Fy)
{
	Fy[memloc(halowidth, blkmemwidth, ix, iy, ib) + woff] = WaveFluxYFace(ix, iy, ib, ispec, woff, halowidth, blkmemwidth, ndir, stride, wavesolver, wavedepthmin, delta, sinth, h, v, cg, N, dNdy);
}


/**
 * @brief Tendency of one cell from the divergence of its four face fluxes: -(Fxr - Fxl + fmt Fyt - fmb Fyb) / (cm delta)
 * (cm = fmb = fmt = 1 on a cartesian grid, see WaveMetric).
 * Written as 0 - (...) so the result is bit-identical to the former "dN = 0; dN -= (...)".
 */
template <class T> __host__ __device__ __forceinline__ T WaveGeoDiv(T Fxl, T Fxr, T Fyb, T Fyt, T delta, WaveMetric<T> wm)
{
	return T(0.0) - (Fxr - Fxl + wm.fmt * Fyt - wm.fmb * Fyb) / (wm.cm * delta);
}

/**
 * @brief Set the tendency dN of spectral bin ispec to the divergence of its geographic fluxes (interior cell).
 * Same convention as updateEVCPU for the flow: dN = -(Fx[right] - Fx[i] + Fy[top] - Fy[i]) / (cm delta), except that the length
 * of the bottom and top faces (fm) is applied here and not in Fy.
 * This is the first term written to dN at each stage (it replaces the former reset of dN to zero); the
 * spectral propagation then adds its terms.
 */
template <class T> __host__ __device__ __forceinline__ void WaveGeoDivCell(int ix, int iy, int ib, int ispec, int woff, int halowidth, int blkmemwidth, int stride, T delta, WaveMetric<T> wm, const T* __restrict__ Fx, const T* __restrict__ Fy, T* __restrict__ dN)
{
	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);
	int iright = memloc(halowidth, blkmemwidth, ix + 1, iy, ib);
	int itop = memloc(halowidth, blkmemwidth, ix, iy + 1, ib);

	dN[specloc(stride, ispec, i)] = WaveGeoDiv(Fx[i + woff], Fx[iright + woff], Fy[i + woff], Fy[itop + woff], delta, wm);
}


/**
 * @brief Upwind flux in spectral space (theta or sigma) through the face between bins a and b (b = a+1).
 * @param cf Propagation velocity at the face (positive from a to b)
 * @param Na, Nb Action density of bins a and b
 * @param Nam Action density of the bin before a (used for the second order slope of a)
 * @param Nbp Action density of the bin after b (used for the second order slope of b)
 * @param order2 Use the second order (limited, MUSCL) reconstruction
 * @param theta Limiter parameter (1: minmod, 2: superbee)
 * @param slopea, slopeb false to force a zero slope (first order) in bin a or b (e.g. first/last frequency)
 */
template <class T> __host__ __device__ __forceinline__ T WaveSpecFaceFlux(T cf, T Na, T Nb, T Nam, T Nbp, bool order2, T theta, bool slopea, bool slopeb)
{
	if (cf > T(0.0))
	{
		T sa = (order2 && slopea) ? minmod2(theta, Nam, Na, Nb) : T(0.0);
		return cf * (Na + T(0.5) * sa);
	}
	else
	{
		T sb = (order2 && slopeb) ? minmod2(theta, Na, Nb, Nbp) : T(0.0);
		return cf * (Nb - T(0.5) * sb);
	}
}


/**
 * @brief Clip a value to [-cmax, cmax].
 */
template <class T> __host__ __device__ __forceinline__ T WaveClip(T c, T cmax)
{
	return utils::min(utils::max(c, T(-1.0) * cmax), cmax);
}


/**
 * @brief Propagation in spectral space (refraction and frequency shift) for one cell. Adds to the tendency dN.
 *
 * Velocities in spectral space (relative frequency sigma, e.g. SWAN technical manual):
 *
 *   ctheta = sigma/sinh(2kh) (sin(theta) dh/dx - cos(theta) dh/dy)
 *          + cos(theta) (sin(theta) du/dx - cos(theta) du/dy) + sin(theta) (sin(theta) dv/dx - cos(theta) dv/dy)
 *          - cg cos(theta) tan(latitude) / Radius
 *
 *   csigma = k sigma/sinh(2kh) (dh/dt + u dh/dx + v dh/dy)
 *          - cg k (cos^2(theta) du/dx + cos(theta) sin(theta) (du/dy + dv/dx) + sin^2(theta) dv/dy)
 *
 * The last term of ctheta is the turning of the waves relative to the local East along a great circle (spherical grid only,
 * tanr = tan(latitude)/Radius is 0 on a cartesian grid).
 *
 * The fluxes are calculated at the faces between bins with an upwind scheme (second order MUSCL for wavesolver 2)
 * - theta is periodic
 * - sigma: no incoming flux through the lowest and highest frequency boundaries, outgoing flux is allowed (energy leaves the spectral domain)
 * The face velocities are clipped so that the spectral Courant number is <= ctmax (as the WW3 refraction limiter).
 *
 * @param dt Time step of the (stage of the) time integration, used by the Courant number clipping
 */
template <class T> __host__ __device__ __forceinline__ void WaveSpecPropCell(int i, T dt, int nfreq, int ndir, int stride, int wavesolver, bool refraction, bool freqshift, bool dirsector, T wavetheta, T dtheta, T ctmax, T wavedepthmin, T tanr, const T* __restrict__ costh, const T* __restrict__ sinth, const T* __restrict__ dsigma, const T* __restrict__ h, const T* __restrict__ u, const T* __restrict__ v, const T* __restrict__ dhdx, const T* __restrict__ dhdy, const T* __restrict__ dhdt, const T* __restrict__ dudx, const T* __restrict__ dudy, const T* __restrict__ dvdx, const T* __restrict__ dvdy, const T* __restrict__ k, const T* __restrict__ cg, const T* __restrict__ dsdd, const T* __restrict__ N, T* __restrict__ dN)
{
	T hc = h[i];
	if (hc <= wavedepthmin)
	{
		return;
	}

	const int nf = nfreq;
	const int nd = ndir;
	const bool order2 = (wavesolver == 2);
	const T theta = wavetheta;
	const T dth = dtheta;

	const bool dorefrac = refraction && (nd > 1);
	const bool dofshift = freqshift && (nf > 1);

	if (!dorefrac && !dofshift)
	{
		return;
	}

	T dhdxc = dhdx[i];
	T dhdyc = dhdy[i];
	T dhdtc = dhdt[i];
	T uc = u[i];
	T vc = v[i];
	T dudxc = dudx[i];
	T dudyc = dudy[i];
	T dvdxc = dvdx[i];
	T dvdyc = dvdy[i];

	//============================================
	// Refraction (theta space, periodic on the full circle, outgoing fluxes only at the ends of a directional sector)
	if (dorefrac)
	{
		T cthmax = ctmax * dth / dt;
		for (int ifreq = 0; ifreq < nf; ifreq++)
		{
			size_t ik = specloc(stride, ifreq, i);
			T kf = k[ik];
			if (kf <= T(0.0))
			{
				continue;
			}
			T sdh = dsdd[ik] / kf; // (dsigma/dh)/k = sigma/sinh(2kh)
			T cgt = cg[ik] * tanr; // great circle turning (spherical grid)

			int base = ifreq * nd;
			// ctheta of the first bin (the value of bin b is carried over to the next face)
			T c0 = costh[0], s0 = sinth[0];
			T cth0 = sdh * (s0 * dhdxc - c0 * dhdyc) + c0 * (s0 * dudxc - c0 * dudyc) + s0 * (s0 * dvdxc - c0 * dvdyc) - c0 * cgt;
			T ctha = cth0;
			const bool sector = dirsector;
			if (sector && cth0 < T(0.0))
			{
				// lower edge of the sector: outgoing flux only (the energy turned out of the sector is lost)
				size_t s0_i = specloc(stride, base, i);
				dN[s0_i] += WaveClip(cth0, cthmax) * N[s0_i] / dth;
			}
			const int nface = sector ? nd - 1 : nd;
			for (int ia = 0; ia < nface; ia++)
			{
				int ib = (ia + 1) % nd;
				int iam = (ia - 1 + nd) % nd;
				int ibp = (ib + 1) % nd;

				T cthb = cth0;
				if (ib != 0)
				{
					T cb = costh[ib], sb = sinth[ib];
					cthb = sdh * (sb * dhdxc - cb * dhdyc) + cb * (sb * dudxc - cb * dudyc) + sb * (sb * dvdxc - cb * dvdyc) - cb * cgt;
				}

				T cf = WaveClip(T(0.5) * (ctha + cthb), cthmax);

				size_t sa_i = specloc(stride, base + ia, i);
				size_t sb_i = specloc(stride, base + ib, i);

				bool slopea = !sector || ia > 0;
				bool slopeb = !sector || ib < nd - 1;
				T G = WaveSpecFaceFlux(cf, N[sa_i], N[sb_i], N[specloc(stride, base + iam, i)], N[specloc(stride, base + ibp, i)], order2, theta, slopea, slopeb);

				dN[sa_i] -= G / dth;
				dN[sb_i] += G / dth;

				ctha = cthb;
			}
			if (sector && nd > 1 && ctha > T(0.0))
			{
				// upper edge of the sector: outgoing flux only
				size_t sl_i = specloc(stride, base + nd - 1, i);
				dN[sl_i] -= WaveClip(ctha, cthmax) * N[sl_i] / dth;
			}
		}
	}

	//============================================
	// Frequency shift (sigma space)
	if (dofshift)
	{
		T depterm = dhdtc + uc * dhdxc + vc * dhdyc;
		for (int idir = 0; idir < nd; idir++)
		{
			T c = costh[idir];
			T s = sinth[idir];
			T curterm = c * c * dudxc + c * s * (dudyc + dvdxc) + s * s * dvdyc;

			// csigma in each frequency bin is calculated on the fly
			// lower boundary (below the first frequency): only outgoing flux
			{
				size_t ik = specloc(stride, 0, i);
				T cs = dsdd[ik] * depterm - cg[ik] * k[ik] * curterm;
				T dsig = dsigma[0];
				if (cs < T(0.0))
				{
					size_t is = specloc(stride, idir, i);
					T F = WaveClip(cs, ctmax * dsig / dt) * N[is];
					dN[is] += F / dsig;
				}
			}

			T csa = dsdd[specloc(stride, 0, i)] * depterm - cg[specloc(stride, 0, i)] * k[specloc(stride, 0, i)] * curterm;
			for (int ja = 0; ja < nf - 1; ja++)
			{
				int jb = ja + 1;
				size_t ikb = specloc(stride, jb, i);
				T csb = dsdd[ikb] * depterm - cg[ikb] * k[ikb] * curterm;

				T dsiga = dsigma[ja];
				T dsigb = dsigma[jb];
				T cf = WaveClip(T(0.5) * (csa + csb), ctmax * utils::min(dsiga, dsigb) / dt);

				size_t sa_i = specloc(stride, ja * nd + idir, i);
				size_t sb_i = specloc(stride, jb * nd + idir, i);
				T Nam = (ja > 0) ? N[specloc(stride, (ja - 1) * nd + idir, i)] : T(0.0);
				T Nbp = (jb < nf - 1) ? N[specloc(stride, (jb + 1) * nd + idir, i)] : T(0.0);

				T F = WaveSpecFaceFlux(cf, N[sa_i], N[sb_i], Nam, Nbp, order2, theta, ja > 0, jb < nf - 1);

				dN[sa_i] -= F / dsiga;
				dN[sb_i] += F / dsigb;

				csa = csb;
			}

			// upper boundary (above the last frequency): only outgoing flux
			{
				int jl = nf - 1;
				size_t ik = specloc(stride, jl, i);
				T cs = dsdd[ik] * depterm - cg[ik] * k[ik] * curterm;
				T dsig = dsigma[jl];
				if (cs > T(0.0))
				{
					size_t is = specloc(stride, jl * nd + idir, i);
					T F = WaveClip(cs, ctmax * dsig / dt) * N[is];
					dN[is] -= F / dsig;
				}
			}
		}
	}
}


/**
 * @brief Update of the action density for one cell: N = alpha*N_o + (1-alpha)*(N + dt*dN), N >= 0 and N = 0 in dry cells.
 * alpha = 0: forward Euler step (or first stage of Heun / SSP-RK2); alpha = 0.5: second stage of Heun / SSP-RK2.
 */
template <class T> __host__ __device__ __forceinline__ void WaveUpdateCell(int i, T dt, T alpha, int nspec, int stride, T wavedepthmin, const T* __restrict__ h, const T* __restrict__ No, const T* __restrict__ dN, T* __restrict__ N)
{
	bool wet = h[i] > wavedepthmin;
	for (int ispec = 0; ispec < nspec; ispec++)
	{
		size_t is = specloc(stride, ispec, i);
		T Nn = N[is] + dt * dN[is];
		Nn = alpha * No[is] + (T(1.0) - alpha) * Nn;
		N[is] = wet ? utils::max(Nn, T(0.0)) : T(0.0);
	}
}


/**
 * @brief Action density of one spectral bin of a discrete JONSWAP spectrum (shared CPU/GPU).
 *
 * E(f) ~ f^-5 exp(-5/4 (fp/f)^4) gamma^exp(-(f-fp)^2/(2 s^2 fp^2)) (s = 0.07 for f<=fp and 0.09 for f>fp)
 * D(theta) ~ cos^2s((theta-theta_m)/2) with s = 2/dspr^2 - 1 (dspr in rad, Kuik et al. 1988)
 * The discrete spectrum is scaled so that 4*sqrt(m0) = Hs exactly on the model spectral grid
 * (the normalisations are recalculated here so the function only needs the bulk parameters).
 *
 * @param ispec Spectral bin
 * @param Hs Significant wave height (m)
 * @param Tp Peak period (s)
 * @param Dir Mean direction (degrees nautical, coming from)
 * @param Dspr Directional spreading (degrees)
 * @param gamma JONSWAP peak enhancement factor
 * @return Action density N of the bin
 */
template <class T> __host__ __device__ __forceinline__ T WaveJonswapEf(int nfreq, T sigma, T fp, T gamma)
{
	// Unscaled JONSWAP frequency distribution E(sigma)
	if (nfreq == 1)
	{
		return T(1.0); // single representative frequency: all the energy in the only bin
	}
	const T twopi = T(2.0 * pi);
	T f = sigma / twopi;
	T sj = (f <= fp) ? T(0.07) : T(0.09);
	T r = exp(T(-1.0) * (f - fp) * (f - fp) / (T(2.0) * sj * sj * fp * fp));
	T fpf = fp / f;
	return pow(f, T(-5.0)) * exp(T(-1.25) * fpf * fpf * fpf * fpf) * pow(gamma, r) / twopi;
}


template <class T> __host__ __device__ __forceinline__ void WaveJonswapShape(T Dir, T Dspr, T& thm, T& spow)
{
	thm = (T(270.0) - Dir) * T(pi) / T(180.0);
	T dsprrad = Dspr * T(pi) / T(180.0);
	spow = utils::max(T(2.0) / (dsprrad * dsprrad) - T(1.0), T(0.0));
}


/**
 * @brief Normalisation integrals of the discrete JONSWAP spectrum: m0 = sum(E(sigma) dsigma) and Dsum = sum(D(theta) dtheta).
 * They only depend on Tp, gamma, Dir and Dspr, so for a spatially uniform boundary they are calculated once per time on the host.
 */
template <class T> __host__ __device__ __forceinline__ void WaveJonswapNorm(int nfreq, int ndir, bool dirsector, T dtheta, const T* __restrict__ sigma, const T* __restrict__ dsigma, const T* __restrict__ theta, T Tp, T Dir, T Dspr, T gamma, T& m0, T& Dsum)
{
	m0 = T(0.0);
	Dsum = T(0.0);
	if (Tp <= T(0.0))
	{
		return;
	}
	T fp = T(1.0) / Tp;
	for (int jf = 0; jf < nfreq; jf++)
	{
		m0 += WaveJonswapEf(nfreq, sigma[jf], fp, gamma) * dsigma[jf];
	}
	T thm, spow;
	WaveJonswapShape(Dir, Dspr, thm, spow);
	if (dirsector)
	{
		// directional sector: normalised over the full circle (the energy outside the sector is not in the model)
		// integral of cos^2s(theta/2) over the circle = 2 sqrt(pi) Gamma(s+1/2)/Gamma(s+1)
		Dsum = T(2.0) * sqrt(T(pi)) * exp(lgamma(spow + T(0.5)) - lgamma(spow + T(1.0)));
		return;
	}
	for (int jd = 0; jd < ndir; jd++)
	{
		Dsum += pow(fabs(cos(T(0.5) * (theta[jd] - thm))), T(2.0) * spow) * dtheta;
	}
}


/**
 * @brief Action density of one spectral bin of a discrete JONSWAP spectrum with known normalisation integrals (see WaveJonswapNorm).
 */
template <class T> __host__ __device__ __forceinline__ T WaveJonswapNbin(int nfreq, int ndir, const T* __restrict__ sigma, const T* __restrict__ theta, int ispec, T Hs, T Tp, T Dir, T Dspr, T gamma, T m0, T Dsum)
{
	if (Hs <= T(0.0) || Tp <= T(0.0) || m0 <= T(0.0) || Dsum <= T(0.0))
	{
		return T(0.0);
	}
	int ifreq = ispec / ndir;
	int idir = ispec - ifreq * ndir;
	T thm, spow;
	WaveJonswapShape(Dir, Dspr, thm, spow);
	T Ebin = WaveJonswapEf(nfreq, sigma[ifreq], T(1.0) / Tp, gamma);
	T Dbin = pow(fabs(cos(T(0.5) * (theta[idir] - thm))), T(2.0) * spow);
	return (Hs * Hs / T(16.0)) / m0 * Ebin * Dbin / Dsum / sigma[ifreq];
}


template <class T> __host__ __device__ __forceinline__ T WaveJonswapN(int nfreq, int ndir, bool dirsector, T dtheta, const T* __restrict__ sigma, const T* __restrict__ dsigma, const T* __restrict__ theta, int ispec, T Hs, T Tp, T Dir, T Dspr, T gamma)
{
	T m0, Dsum;
	WaveJonswapNorm(nfreq, ndir, dirsector, dtheta, sigma, dsigma, theta, Tp, Dir, Dspr, gamma, m0, Dsum);
	return WaveJonswapNbin(nfreq, ndir, sigma, theta, ispec, Hs, Tp, Dir, Dspr, gamma, m0, Dsum);
}


/**
 * @brief Overwrite the flux of action density through one boundary face (wave equivalent of the flow bndFluxGPUSide).
 *
 * The face is defined as in the flow boundary functions: side.isright/side.istop give the side, tx the cell along the side.
 * - outgoing waves (propagation towards the outside): upwind flux from the interior cell (all types)
 * - incoming waves: type 0 (absorbing): no flux; type 1 (Neumann): flux of the interior action density (zero gradient);
 *   type 2 (JONSWAP): flux of the JONSWAP spectrum given by Hs, Tp, Dir, Dspr, gamma (tapered by bndfac)
 *   type 3 (wave groups): flux of the action density Ngrp of the wave group envelope at this face (tapered by bndfac)
 * Faces of half-boundary blocks that are not on the boundary are left untouched.
 * woff is the offset of the bin in the batch work arrays (j*specstride for the j-th bin of the batch).
 */
template <class T> __host__ __device__ __forceinline__ void WavebndFaceCell(int isright, int istop, int ib, int tx, int ispec, int woff, int type, T Hs, T Tp, T Dir, T Dspr, T gamma, T m0n, T Dsumn, T Ngrp, T bndfac, int halowidth, int blkmemwidth, int blkwidth, int nfreq, int ndir, int stride, bool dirsector, T dtheta, T wavedepthmin, const int* __restrict__ nbrlo, const int* __restrict__ nbrhi, const T* __restrict__ sigma, const T* __restrict__ dsigma, const T* __restrict__ theta, const T* __restrict__ costh, const T* __restrict__ sinth, const T* __restrict__ h, const T* __restrict__ u, const T* __restrict__ v, const T* __restrict__ cg, const T* __restrict__ N, T* __restrict__ Fx, T* __restrict__ Fy)
{
	int bw = blkwidth;
	int ifreq = ispec / ndir;
	int idir = ispec - ifreq * ndir;

	// nbrlo/nbrhi: neighbours of the lower/left and upper/right half of the side (e.g. BotLeft/BotRight for the bottom side)
	int ix, iy, ixin, iyin;
	bool onbnd;
	if (isright == 0)
	{
		// bottom or top side
		ix = tx; ixin = tx;
		iy = (istop < 0) ? 0 : bw;
		iyin = (istop < 0) ? 0 : bw - 1;
		bool lefthalf = ix < (bw / 2);
		onbnd = (lefthalf ? nbrlo[ib] : nbrhi[ib]) == ib;
	}
	else
	{
		// left or right side
		iy = tx; iyin = tx;
		ix = (isright < 0) ? 0 : bw;
		ixin = (isright < 0) ? 0 : bw - 1;
		bool lowerhalf = iy < (bw / 2);
		onbnd = (lowerhalf ? nbrlo[ib] : nbrhi[ib]) == ib;
	}
	if (!onbnd)
	{
		return;
	}

	int i = memloc(halowidth, blkmemwidth, ix, iy, ib); // where the face flux is stored
	int iin = memloc(halowidth, blkmemwidth, ixin, iyin, ib); // interior cell next to the face

	T F = T(0.0);
	if (h[iin] > wavedepthmin)
	{
		T cgi = cg[specloc(stride, ifreq, iin)];
		T c = (isright == 0) ? cgi * sinth[idir] + v[iin] : cgi * costh[idir] + u[iin];
		T Nin = N[specloc(stride, ispec, iin)];

		bool incoming = (isright < 0 || istop < 0) ? (c > T(0.0)) : (c < T(0.0));
		if (incoming)
		{
			T Nbnd = T(0.0);
			if (type == 1)
			{
				Nbnd = Nin;
			}
			else if (type == 2)
			{
				// m0n, Dsumn: JONSWAP normalisation integrals (precalculated for uniform segments, <=0 to calculate them here)
				if (m0n <= T(0.0))
				{
					WaveJonswapNorm(nfreq, ndir, dirsector, dtheta, sigma, dsigma, theta, Tp, Dir, Dspr, gamma, m0n, Dsumn);
				}
				Nbnd = bndfac * WaveJonswapNbin(nfreq, ndir, sigma, theta, ispec, Hs, Tp, Dir, Dspr, gamma, m0n, Dsumn);
			}
			else if (type == 3)
			{
				// wave groups: action density of the envelope at this face (see WaveGroupUpdate)
				Nbnd = bndfac * Ngrp;
			}
			F = c * Nbnd;
		}
		else
		{
			F = c * Nin;
		}
	}

	if (isright == 0)
	{
		Fy[i + woff] = F;
	}
	else
	{
		Fx[i + woff] = F;
	}
}


/**
 * @brief Wave force on the flow in one cell (shared CPU/GPU): Fx = -(dSxx/dx + dSxy/dy), Fy = -(dSxy/dx + dSyy/dy) (N/m2).
 * Central differences, the halo of the radiation stresses must be filled. Dry cells: no force.
 * On a spherical grid x gradients are divided by cm and the divergence of the tensor has the additional terms
 * (tanr = tan(latitude)/Radius): Fx += 2 Sxy tanr, Fy += (Syy - Sxx) tanr.
 */
template <class T> __host__ __device__ __forceinline__ void WaveForceCell(int ix, int iy, int ib, int halowidth, int blkmemwidth, T delta, WaveMetric<T> wm, T wavedepthmin, const T* __restrict__ h, const T* __restrict__ Sxx, const T* __restrict__ Sxy, const T* __restrict__ Syy, T* __restrict__ Fx, T* __restrict__ Fy)
{
	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);
	if (h[i] <= wavedepthmin)
	{
		Fx[i] = T(0.0);
		Fy[i] = T(0.0);
		return;
	}
	int il = memloc(halowidth, blkmemwidth, ix - 1, iy, ib);
	int ir = memloc(halowidth, blkmemwidth, ix + 1, iy, ib);
	int ibo = memloc(halowidth, blkmemwidth, ix, iy - 1, ib);
	int it = memloc(halowidth, blkmemwidth, ix, iy + 1, ib);
	T inv2d = T(0.5) / delta;
	Fx[i] = T(-1.0) * ((Sxx[ir] - Sxx[il]) / wm.cm + (Sxy[it] - Sxy[ibo])) * inv2d + T(2.0) * Sxy[i] * wm.tanr;
	Fy[i] = T(-1.0) * ((Sxy[ir] - Sxy[il]) / wm.cm + (Syy[it] - Syy[ibo])) * inv2d + (Syy[i] - Sxx[i]) * wm.tanr;
}


//==============================================================================
// Source terms (formerly in WaveSource.cu)
//==============================================================================

/**
 * @brief Integral quantities of the spectrum of cell i used by the source terms.
 *
 * @param h Wave depth (medium.h); sigma, dsigma: spectral grid; N: action density; k: wave number (kin.k);
 * uwind, vwind: 10 m wind (medium.uwind, medium.vwind)
 */
template <class T> __host__ __device__ __forceinline__ void WaveSourceIntegrals(int i, WaveSrcCoef<T> cf, const T* __restrict__ h, const T* __restrict__ sigma, const T* __restrict__ dsigma, const T* __restrict__ N, const T* __restrict__ k, const T* __restrict__ uwind, const T* __restrict__ vwind, WaveSrcCell<T>& sc)
{
	const int nf = cf.nfreq;
	const int nd = cf.ndir;
	const int stride = cf.specstride;
	const T g = cf.g;
	const T dth = cf.dtheta;

	sc.h = h[i];
	sc.wet = sc.h > cf.wavedepthmin;
	sc.m0 = T(0.0); sc.sigt = T(0.0); sc.kt = T(0.0); sc.sigm = T(0.0);
	sc.Gw = T(0.0); sc.Qb = T(0.0); sc.Dbr = T(0.0); sc.Cfr = T(0.0);
	sc.ustar = T(0.0); sc.thw = T(0.0);
	if (!sc.wet)
	{
		return;
	}

	T m0 = T(0.0), m1 = T(0.0), mm1 = T(0.0), mk = T(0.0), ub = T(0.0);
	for (int ifreq = 0; ifreq < nf; ifreq++)
	{
		T sig = sigma[ifreq];
		T sd = sig * dsigma[ifreq] * dth;
		T Ef = T(0.0);
		for (int idir = 0; idir < nd; idir++)
		{
			Ef += N[specloc(stride, ifreq * nd + idir, i)] * sd;
		}
		T kf = k[specloc(stride, ifreq, i)];
		T kh = kf * sc.h;
		m0 += Ef;
		m1 += Ef * sig;
		mm1 += Ef / sig;
		if (kf > T(0.0))
		{
			mk += Ef / sqrt(kf);
		}
		if (kf > T(0.0) && kh < T(20.0))
		{
			T sh = sinh(kh);
			ub += sig * sig / (sh * sh) * Ef;
		}
	}
	sc.m0 = m0;
	if (m0 > T(0.0))
	{
		sc.sigt = (mm1 > T(0.0)) ? m0 / mm1 : T(0.0);
		sc.kt = (mk > T(0.0)) ? (m0 / mk) * (m0 / mk) : T(0.0);
		sc.sigm = m1 / m0;
	}

	// Wind (friction velocity from U10, Wu 1982 drag coefficient)
	if (cf.windinput > 0)
	{
		T uw = uwind[i], vw = vwind[i];
		T U10 = sqrt(uw * uw + vw * vw);
		T Cd = (U10 < T(7.5)) ? T(1.2875e-3) : (T(0.8) + T(0.065) * U10) * T(1.0e-3);
		sc.ustar = sqrt(Cd) * U10;
		sc.thw = (U10 > T(0.0)) ? atan2(vw, uw) : T(0.0);
	}

	// Whitecapping (Komen et al. 1984)
	if (cf.whitecapping > 0 && m0 > T(0.0) && sc.kt > T(0.0))
	{
		T st2 = sc.kt * sc.kt * m0; // s~^2
		sc.Gw = cf.cds * pow(st2 / cf.stpm, cf.powst);
	}

	// Depth induced breaking (Battjes & Janssen 1978, SWAN approximation of Qb)
	if (cf.breaking == 1 && m0 > T(0.0))
	{
		T Hmax = cf.gammabr * sc.h;
		T beta = sqrt(T(8.0) * m0) / Hmax;
		T Qb;
		if (beta < T(0.2))
		{
			Qb = T(0.0);
		}
		else if (beta >= T(1.0))
		{
			Qb = T(1.0);
		}
		else
		{
			T b2 = beta * beta;
			T Q0 = (beta <= T(0.5)) ? T(0.0) : (T(2.0) * beta - T(1.0)) * (T(2.0) * beta - T(1.0));
			T ex = exp((Q0 - T(1.0)) / b2);
			Qb = Q0 - b2 * (Q0 - ex) / (b2 - ex);
			Qb = utils::min(utils::max(Qb, T(0.0)), T(1.0));
		}
		sc.Qb = Qb;
		T Dtot = T(0.25) * cf.alphabr * Qb * (sc.sigm / T(2.0 * pi)) * Hmax * Hmax;
		sc.Dbr = Dtot / m0;
	}
	else if (cf.breaking == 2 && m0 > T(0.0))
	{
		// Roelvink (1993) as in XBeach: Qb = 1 - exp(-(Hrms/Hmax)^n), D = 2 alpha Qb E / Trep
		T Hmax = cf.gammaroe * sc.h;
		T Hrms = sqrt(T(8.0) * m0);
		T Qb = T(1.0) - exp(-pow(Hrms / Hmax, cf.nroe));
		sc.Qb = Qb;
		sc.Dbr = T(2.0) * cf.alphabr * Qb * (sc.sigm / T(2.0 * pi));
	}

	// Bottom friction
	if (cf.wavefriction == 1)
	{
		sc.Cfr = cf.cfjon;
	}
	else if (cf.wavefriction == 2)
	{
		sc.Cfr = cf.cfw * g * sqrt(ub);
	}
}


/**
 * @brief Source term coefficients of one bin: S/sigma = Alin + (Bgrow - Dsink) N.
 *
 * @param sigma, theta Spectral grid; k Wave number (kin.k)
 */
template <class T> __host__ __device__ __forceinline__ void WaveSourceBin(WaveSrcCoef<T> cf, const T* __restrict__ sigma, const T* __restrict__ theta, const T* __restrict__ k, const WaveSrcCell<T>& sc, int i, int ifreq, int idir, T& Dsink, T& Bgrow, T& Alin)
{
	Dsink = T(0.0); Bgrow = T(0.0); Alin = T(0.0);
	if (!sc.wet)
	{
		return;
	}
	const T g = cf.g;
	T sig = sigma[ifreq];
	T kf = k[specloc(cf.specstride, ifreq, i)];
	if (kf <= T(0.0))
	{
		return;
	}
	T kh = kf * sc.h;

	// Whitecapping
	if (cf.whitecapping > 0 && sc.kt > T(0.0))
	{
		T kk = kf / sc.kt;
		T dl = cf.wcdelta;
		Dsink += sc.Gw * ((T(1.0) - dl) + dl * kk) * sc.sigt * pow(kk, cf.powk);
	}

	// Depth induced breaking
	Dsink += sc.Dbr;

	// Bottom friction
	if (cf.wavefriction > 0 && kh < T(20.0))
	{
		T sh = sinh(kh);
		Dsink += sc.Cfr * sig * sig / (g * g * sh * sh);
	}

	// Wind input
	if (cf.windinput > 0 && sc.ustar > T(0.0))
	{
		T c = sig / kf;
		T cosd = cos(theta[idir] - sc.thw);
		Bgrow = utils::max(T(0.0), T(0.25) * cf.rhoa_rhow * (T(28.0) * sc.ustar / c * cosd - T(1.0))) * sig;
		if (cf.lineargrowth)
		{
			T sigpm = T(2.0 * pi) * T(0.13) * g / (T(28.0) * sc.ustar);
			T r = sigpm / sig;
			T H = exp(T(-1.0) * r * r * r * r);
			T uc = sc.ustar * utils::max(cosd, T(0.0));
			T A = T(1.5e-3) / (T(2.0 * pi) * g * g) * uc * uc * uc * uc * H;
			Alin = A / sig;
		}
	}
}


/**
 * @brief Maximum change of action density allowed by the limiter: limiterfac * Phillips level N = 0.0081/(2 sigma k^3 cg).
 * Returns a negative value when the limiter is not active.
 */
template <class T> __host__ __device__ __forceinline__ T WaveLimiterN(WaveSrcCoef<T> cf, const T* __restrict__ sigma, const T* __restrict__ k, const T* __restrict__ cg, int i, int ifreq)
{
	if (!cf.wavelimiter || cf.windinput <= 0)
	{
		return T(-1.0);
	}
	size_t ik = specloc(cf.specstride, ifreq, i);
	T kf = k[ik];
	T cgf = cg[ik];
	if (kf <= T(0.0) || cgf <= T(0.0))
	{
		return T(-1.0);
	}
	return cf.limiterfac * T(0.0081) / (T(2.0) * sigma[ifreq] * kf * kf * kf * cgf);
}


/**
 * @brief Source term step of the explicit solver for one cell (operator splitting after the propagation):
 * N = (N + dt (Alin + Bgrow N)) / (1 + dt Dsink), sinks implicit (unconditionally stable), wind growth explicit, with limiter.
 */
template <class T> __host__ __device__ __forceinline__ void WaveSourceStepCell(int i, T dt, WaveSrcCoef<T> cf, const T* __restrict__ h, const T* __restrict__ sigma, const T* __restrict__ dsigma, const T* __restrict__ theta, const T* __restrict__ k, const T* __restrict__ cg, const T* __restrict__ uwind, const T* __restrict__ vwind, T* __restrict__ N)
{
	WaveSrcCell<T> sc;
	WaveSourceIntegrals(i, cf, h, sigma, dsigma, N, k, uwind, vwind, sc);
	if (!sc.wet)
	{
		return;
	}
	for (int ifreq = 0; ifreq < cf.nfreq; ifreq++)
	{
		T lim = WaveLimiterN(cf, sigma, k, cg, i, ifreq);
		for (int idir = 0; idir < cf.ndir; idir++)
		{
			size_t is = specloc(cf.specstride, ifreq * cf.ndir + idir, i);
			T Dsink, Bgrow, Alin;
			WaveSourceBin(cf, sigma, theta, k, sc, i, ifreq, idir, Dsink, Bgrow, Alin);
			T N0 = N[is];
			T Nn = (N0 + dt * (Alin + Bgrow * N0)) / (T(1.0) + dt * Dsink);
			if (lim > T(0.0))
			{
				Nn = utils::min(utils::max(Nn, N0 - lim), N0 + lim);
			}
			N[is] = utils::max(Nn, T(0.0));
		}
	}
}


/**
 * @brief Dissipation diagnostics of one cell (W/m2): Dbr (breaking), Dwc (whitecapping), Dfr (bottom friction), and Qb.
 */
template <class T> __host__ __device__ __forceinline__ void WaveSourceDiagCell(int i, WaveSrcCoef<T> cf, const T* __restrict__ h, const T* __restrict__ sigma, const T* __restrict__ dsigma, const T* __restrict__ N, const T* __restrict__ k, const T* __restrict__ uwind, const T* __restrict__ vwind, T* __restrict__ Dbr, T* __restrict__ Dwc, T* __restrict__ Dfr, T* __restrict__ Qb)
{
	WaveSrcCell<T> sc;
	WaveSourceIntegrals(i, cf, h, sigma, dsigma, N, k, uwind, vwind, sc);
	T Dwcc = T(0.0), Dfrc = T(0.0);
	if (sc.wet && sc.m0 > T(0.0))
	{
		const T g = cf.g;
		for (int ifreq = 0; ifreq < cf.nfreq; ifreq++)
		{
			T sig = sigma[ifreq];
			T sd = sig * dsigma[ifreq] * cf.dtheta;
			T kf = k[specloc(cf.specstride, ifreq, i)];
			T kh = kf * sc.h;
			T wc = T(0.0), fr = T(0.0);
			if (cf.whitecapping > 0 && sc.kt > T(0.0) && kf > T(0.0))
			{
				T kk = kf / sc.kt;
				T dl = cf.wcdelta;
				wc = sc.Gw * ((T(1.0) - dl) + dl * kk) * sc.sigt * pow(kk, cf.powk);
			}
			if (cf.wavefriction > 0 && kf > T(0.0) && kh < T(20.0))
			{
				T sh = sinh(kh);
				fr = sc.Cfr * sig * sig / (g * g * sh * sh);
			}
			T Ef = T(0.0);
			for (int idir = 0; idir < cf.ndir; idir++)
			{
				Ef += N[specloc(cf.specstride, ifreq * cf.ndir + idir, i)] * sd;
			}
			Dwcc += wc * Ef;
			Dfrc += fr * Ef;
		}
	}
	T rg = cf.rho * cf.g;
	Dbr[i] = rg * sc.Dbr * sc.m0;
	Dwc[i] = rg * Dwcc;
	Dfr[i] = rg * Dfrc;
	Qb[i] = sc.Qb;
}

#endif
