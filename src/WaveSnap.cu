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

/*
* SnapWave-like wave solver (wavemodel = 4)
* =========================================
* Stationary, single representative frequency, directionally resolved wave energy balance. The formulations are those of
* SnapWave (Deltares, GPL; module snapwave_solver and snapwave_windsource), rewritten for the BG_Flood adaptive block mesh:
*
*     cg dE/ds (along the ray) + d(ctheta E)/dtheta = - (Dw + Df) E/Etot - Ssh + Swind
*
* - Geographic space: implicit first order upwind along each wave ray. The upwind value is interpolated between the 2
*   cells that the ray crosses upstream (a side and a corner neighbour), so there is no splitting in x and y.
* - Directional space: central differences, blended with upwind where the waves turn by more than one direction bin per
*   cell, or upwind everywhere (snaprefrac = 1). All the directions of a cell are solved at once (tridiagonal, periodic over
*   the full circle). The turning per cell is limited (snaprefmax).
* - 4 sweeps per iteration; each sweep updates all the directions of all the cells (Gauss-Seidel).
* - Breaking: Baldock et al. (1998); friction: constant fw; both based on the energy upwind of the cell, as in SnapWave.
* - Optional infragravity wave energy (snapig): source from the shoaling of the incident waves, friction and breaking.
* - Optional wind growth (wind forcing and windinput > 0): a second balance for the wave action gives the local period;
*   the source terms follow the fetch and depth limited growth curves (Kahma and Calkoen).
*
* Differences with SnapWave: full circle of directions by default, no energy added when the negative lobes of the central
* refraction scheme are removed, cells are not frozen once converged, the convergence criterion is that of the implicit
* solver (Hs), infragravity wave number from the infragravity frequency, no vegetation.
*
* Spherical grid: the rays are followed on cells that are cm*delta wide and delta high (see WaveMetric), the waves turn relative to
* the local East along a great circle (- cg cos(theta) tan(latitude)/Radius in ctheta) and the convergence of the meridians adds
* - cg sin(theta) tan(latitude)/Radius E to the left hand side of the balance.
*
* Units: the energy is variance based (m2), i.e. the SnapWave energy (J/m2) divided by rho g. Storage:
*   action.N: E(theta)/sigma0; action_o.N: wave action A(theta) (wind growth only); adv.dN: infragravity energy (snapig only);
*   kin.k, kin.cg: local wave number and group velocity.
*
* Block mesh / GPU: the block levels, boundary faces and convergence check are those of the implicit solver
* (WaveImplicit.cu). Inside a block the cells are processed row by row; on the GPU the cells with the same ix + 2 iy (sweep
* frame) are processed at once, which gives exactly the row by row result (each cell sees 8 neighbours).
*/

#include "WaveSnap.h"

// Sweep directions: s=0 (+x,+y), s=1 (-x,+y), s=2 (-x,-y), s=3 (+x,-y) (as the implicit solver)
__host__ __device__ __forceinline__ int WaveSnapSx(int s) { return (s == 0 || s == 3) ? 1 : -1; }
__host__ __device__ __forceinline__ int WaveSnapSy(int s) { return (s < 2) ? 1 : -1; }


//==============================================================================
// Setup
//==============================================================================

/**
 * @brief Representative wave period (s): wavetrep if given, otherwise the mean Tp of the uniform JONSWAP boundaries
 * (type 2) at this time. Returns 0 if there is none.
 */
double WaveSnapPeriod(const WaveParam& XWaveParam, const Forcing<float>& XForcing, double time)
{
	if (XWaveParam.wavetrep > 0.0)
	{
		return XWaveParam.wavetrep;
	}
	double sum = 0.0;
	int n = 0;
	for (int iseg = 0; iseg < XForcing.wavebndseg.size(); iseg++)
	{
		const wavebndsegment& seg = XForcing.wavebndseg[iseg];
		if (seg.type == 2 && seg.on && seg.uniform && seg.data.size() > 0)
		{
			double Hs = 0.0, Tp = 0.0, Dir = 0.0, Dspr = 30.0, gamma = XWaveParam.gammajsp;
			WaveBndValues(seg, time, XWaveParam.gammajsp, Hs, Tp, Dir, Dspr, gamma);
			if (Tp > 0.0)
			{
				sum += Tp;
				n++;
			}
		}
	}
	return (n > 0) ? sum / double(n) : 0.0;
}


/**
 * @brief Cells that fill the 4 corner halo cells of each block (the flow halo functions only fill the sides).
 *
 * cornersrc[4*ib + c] (c = 0: bottom-left, 1: bottom-right, 2: top-left, 3: top-right) is the index of the cell that
 * contains the centre of the corner halo cell (any resolution level), -1 if it is outside the mesh.
 */
template <class T> void InitWaveSnap(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T>& XWave)
{
	int nb = XParam.nblkmem;
	int bw = XParam.blkwidth;
	AllocateCPU(4 * nb, 1, XWave.imp.cornersrc);
	for (int n = 0; n < 4 * nb; n++)
	{
		XWave.imp.cornersrc[n] = -1;
	}
	const int* nbr[8] = { XBlock.LeftBot, XBlock.LeftTop, XBlock.RightBot, XBlock.RightTop, XBlock.BotLeft, XBlock.BotRight, XBlock.TopLeft, XBlock.TopRight };
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		double delta = calcres(XParam.dx, XBlock.level[ib]);
		for (int c = 0; c < 4; c++)
		{
			// centre of the corner halo cell, moved slightly towards the block (finer neighbours: one of the 4 cells)
			double sx = (c % 2 == 0) ? -1.0 : double(bw);
			double sy = (c < 2) ? -1.0 : double(bw);
			double px = double(XBlock.xo[ib]) + (sx + ((c % 2 == 0) ? 0.2 : -0.2)) * delta;
			double py = double(XBlock.yo[ib]) + (sy + ((c < 2) ? 0.2 : -0.2)) * delta;
			for (int n1 = 0; n1 < 8 && XWave.imp.cornersrc[4 * ib + c] < 0; n1++)
			{
				int i1 = nbr[n1][ib];
				for (int n2 = 0; n2 < 8; n2++)
				{
					int i2 = nbr[n2][i1];
					double d2 = calcres(XParam.dx, XBlock.level[i2]);
					int ix = int(floor((px - double(XBlock.xo[i2])) / d2 + 0.5));
					int iy = int(floor((py - double(XBlock.yo[i2])) / d2 + 0.5));
					if (i2 != ib && ix >= 0 && ix < bw && iy >= 0 && iy < bw)
					{
						XWave.imp.cornersrc[4 * ib + c] = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, i2);
						break;
					}
				}
			}
		}
	}
}
template void InitWaveSnap<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, WaveModel<float>& XWave);
template void InitWaveSnap<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, WaveModel<double>& XWave);


template <class T> void SetupWaveSnapGPU(Param XParam, WaveModel<T>& XWave, WaveModel<T>& XWave_g)
{
	AllocateGPU(4 * XParam.nblkmem, 1, XWave_g.imp.cornersrc);
	CopytoGPU(4 * XParam.nblkmem, 1, XWave.imp.cornersrc, XWave_g.imp.cornersrc);
}
template void SetupWaveSnapGPU<float>(Param XParam, WaveModel<float>& XWave, WaveModel<float>& XWave_g);
template void SetupWaveSnapGPU<double>(Param XParam, WaveModel<double>& XWave, WaveModel<double>& XWave_g);


template <class T> WaveSnapCoef<T> WaveSnapCoefMake(const Param& XParam, const WaveParam& XWaveParam, double sig0)
{
	WaveSnapCoef<T> sc;
	sc.halowidth = XParam.halowidth;
	sc.blkmemwidth = XParam.blkmemwidth;
	sc.blkwidth = XParam.blkwidth;
	sc.nblkmem = XParam.nblkmem;
	sc.ndir = XWaveParam.ndir;
	sc.stride = XWaveParam.specstride;
	sc.periodic = !XWaveParam.dirsector;
	sc.refraction = XWaveParam.refraction && XWaveParam.ndir > 2;
	sc.upwindtheta = XWaveParam.snaprefrac == 1;
	sc.refmax = T(XWaveParam.snaprefmax);
	sc.breaking = XWaveParam.breaking > 0;
	sc.friction = XWaveParam.wavefriction > 0;
	sc.wind = XWaveParam.windinput > 0;
	sc.ig = XWaveParam.snapig;
	sc.dissipforce = XWaveParam.snapforce == 0;
	sc.mwind = XWaveParam.snapmwind;
	sc.delta0 = T(XParam.delta);
	sc.spherical = XParam.spherical;
	sc.Radius = T(XParam.Radius);
	sc.yo = T(XParam.yo);
	sc.wavedepthmin = T(XWaveParam.wavedepthmin);
	sc.dtheta = T(XWaveParam.dtheta);
	sc.g = T(XParam.g);
	sc.rho = T(XParam.rho);
	sc.sig0 = T(sig0);
	sc.invdt = T(1.0 / XWaveParam.snapdt);
	sc.alpha = T(XWaveParam.alphabr);
	sc.gamma = T(XWaveParam.snapgamma);
	sc.gammax = T(XWaveParam.snapgammax);
	sc.fw = T(XWaveParam.snapfw);
	sc.fwcutoff = T(XWaveParam.snapfwcutoff);
	sc.sigmin = T(2.0 * pi / 25.0);
	sc.sigmax = T(2.0 * pi / 1.0);
	sc.fwig = T(XWaveParam.snapfwig);
	sc.alphaig = T(XWaveParam.snapalphaig);
	sc.emin = T(1.0e-4 / (XParam.rho * XParam.g)); // SnapWave waveps = 1e-4 J/m2
	return sc;
}
template WaveSnapCoef<float> WaveSnapCoefMake<float>(const Param& XParam, const WaveParam& XWaveParam, double sig0);
template WaveSnapCoef<double> WaveSnapCoefMake<double>(const Param& XParam, const WaveParam& XWaveParam, double sig0);


//==============================================================================
// Cell functions (shared CPU/GPU)
//==============================================================================

/**
 * @brief Baldock et al. (1998) breaking dissipation divided by rho g (m2/s), as in SnapWave. H is the rms wave height.
 */
template <class T> __host__ __device__ __forceinline__ T WaveSnapBaldock(T alpha, T period, T H, T Hmax)
{
	if (H <= T(1.0e-6) || Hmax <= T(0.0))
	{
		return T(0.0);
	}
	T r = Hmax / H;
	return T(0.28) * alpha / period * exp(T(-1.0) * r * r) * (Hmax * Hmax + H * H);
}

/**
 * @brief Bottom friction dissipation divided by rho g (m2/s): 0.28 fw uorb^3 / g, uorb = sigma H / (2 sinh kh).
 */
template <class T> __host__ __device__ __forceinline__ T WaveSnapFriction(T fw, T g, T sig, T kh, T H)
{
	if (kh > T(20.0))
	{
		return T(0.0);
	}
	T uorb = T(0.5) * sig * H / sinh(kh);
	return T(0.28) * fw * uorb * uorb * uorb / g;
}

/** @brief Depth factor of the refraction velocity: sigma / sinh(2kh) */
template <class T> __host__ __device__ __forceinline__ T WaveSnapRefrac(T sig, T kh)
{
	return sig / sinh(utils::min(T(2.0) * kh, T(50.0)));
}


/**
 * @brief Refraction velocity (rad/s) in all the directions of one cell. Returns the weight of the upwind scheme (0 to 1).
 *
 * cth/cg * delta is the angle by which the waves turn while crossing the cell. The refraction formula is linear in the bed
 * slope: where the depth changes a lot within a cell the angle can be several radians (backward waves), so it is limited
 * to refmax. Central differences are only used alone up to one direction bin per cell. Above that the weight of the upwind
 * scheme increases gradually (so that the scheme does not switch from one cell, or one iteration, to the next).
 *
 * @param tanr tan(latitude)/Radius: turning along a great circle on a spherical grid (0 on a cartesian grid)
 */
template <class T> __host__ __device__ __forceinline__ T WaveSnapCtheta(int nd, T cr, T ctmax, T cg, T delta, T dth, T refmax, bool upwind, T tanr, T dhdx, T dhdy, const T* costh, const T* sinth, T* ct)
{
	T slope = sqrt(dhdx * dhdx + dhdy * dhdy);
	T lim = ctmax;
	if (refmax > T(0.0))
	{
		lim = utils::min(lim, refmax * cg / delta);
	}
	T cmax = cr * slope + cg * T(fabs(tanr)); // maximum over the directions
	T f = (cmax > lim) ? lim / cmax : T(1.0);
	for (int d = 0; d < nd; d++)
	{
		ct[d] = f * cr * (dhdx * sinth[d] - dhdy * costh[d]) - f * cg * costh[d] * tanr;
	}
	T nbins = f * cmax * delta / (cg * dth); // direction bins crossed per cell
	return upwind ? T(1.0) : ((nbins > T(1.0)) ? T(1.0) - T(1.0) / nbins : T(0.0));
}


/**
 * @brief Implicit directional system of one cell: dg x + d(ct x)/dtheta = rh.
 *
 * Central differences blended with first order upwind (weight of upwind: wup). Thomas algorithm; over the full circle the 2
 * corner terms are added with the Sherman-Morrison formula. Falls back to upwind (diagonally dominant) if a pivot is too small.
 *
 * @param x Solution; cp, z: work arrays
 */
template <class T> __host__ __device__ __forceinline__ void WaveSnapTheta(int nd, bool periodic, bool refrac, T wup, T dth, const T* ct, const T* dg, const T* rh, T* x, T* cp, T* z)
{
	if (!refrac)
	{
		for (int m = 0; m < nd; m++)
		{
			x[m] = rh[m] / dg[m];
		}
		return;
	}
	for (int attempt = (wup >= T(1.0)) ? 1 : 0; attempt < 2; attempt++)
	{
		const bool up = (attempt == 1);
		const T fu = (up ? T(1.0) : wup) / dth; // upwind part
		const T fc = (up ? T(0.0) : T(0.5) * (T(1.0) - wup)) / dth; // central part
		bool ok = true;
		T gam = T(1.0), low0 = T(0.0), uppl = T(0.0);

		for (int m = 0; m < nd; m++)
		{
			const bool first = (m == 0), last = (m == nd - 1);
			T ctm = first ? ct[nd - 1] : ct[m - 1];
			T ctp = last ? ct[0] : ct[m + 1];
			T low = T(-1.0) * (fu * utils::max(ctm, T(0.0)) + fc * ctm); // coefficient of x[m-1]
			T upp = fu * utils::min(ctp, T(0.0)) + fc * ctp; // coefficient of x[m+1]
			T b = dg[m] + fu * T(fabs(ct[m]));
			const T b0 = b;
			T zr = T(0.0);
			if (first)
			{
				low0 = periodic ? low : T(0.0);
				gam = T(-1.0) * b;
				if (periodic)
				{
					b = b - gam;
					zr = gam;
				}
				low = T(0.0);
			}
			if (last)
			{
				uppl = periodic ? upp : T(0.0);
				if (periodic)
				{
					b = b - low0 * uppl / gam;
					zr = uppl;
				}
				upp = T(0.0);
			}
			T piv = b - (first ? T(0.0) : low * cp[m - 1]);
			if (!(piv > T(0.05) * b0))
			{
				ok = false;
				if (!up)
				{
					break;
				}
			}
			cp[m] = upp / piv;
			x[m] = (rh[m] - (first ? T(0.0) : low * x[m - 1])) / piv;
			z[m] = (zr - (first ? T(0.0) : low * z[m - 1])) / piv;
		}
		if (!ok && !up)
		{
			continue;
		}
		for (int m = nd - 2; m >= 0; m--)
		{
			x[m] = x[m] - cp[m] * x[m + 1];
			z[m] = z[m] - cp[m] * z[m + 1];
		}
		if (periodic)
		{
			T den = T(1.0) + z[0] + low0 * z[nd - 1] / gam;
			if (fabs(den) < T(1.0e-3) && !up)
			{
				continue;
			}
			T fac = (x[0] + low0 * x[nd - 1] / gam) / den;
			for (int m = 0; m < nd; m++)
			{
				x[m] = x[m] - fac * z[m];
			}
		}
		return;
	}
}


/**
 * @brief Remove the negative values (over/undershoots of the central refraction scheme) without changing the sum.
 */
template <class T> __host__ __device__ __forceinline__ void WaveSnapPositive(int nd, T* x)
{
	T sum = T(0.0), pos = T(0.0);
	for (int m = 0; m < nd; m++)
	{
		sum += x[m];
		pos += utils::max(x[m], T(0.0));
	}
	T f = (sum > T(0.0) && pos > T(0.0)) ? sum / pos : T(0.0);
	for (int m = 0; m < nd; m++)
	{
		x[m] = utils::max(x[m], T(0.0)) * f;
	}
}


/**
 * @brief Wind input of wave energy and wave action (SnapWave windinput: fetch and depth limited growth curves of
 * Kahma and Calkoen, formulated as local growth rates). Energy source divided by rho g (m2/s/rad).
 *
 * @param e, a Total energy (m2) and action (m2 s) upwind of the cell
 * @param spr Directional distribution of the wind input for this direction (1/rad)
 * @param Tprev Upwind wave period in this direction (s)
 * @param ds Distance to the upwind point (m)
 */
template <class T> __host__ __device__ __forceinline__ void WaveSnapWind(T g, T u10, T h, T cg, T e, T a, T spr, T Tprev, T ds, T& SE, T& SA)
{
	const T Eful = T(0.0036), Tful = T(7.69);
	const T aa1 = T(0.00288), bb1 = T(0.45), aa2 = T(0.459), bb2 = T(0.27);
	const T aa3 = T(0.13), bb3 = T(0.65), aa4 = T(5.0), bb4 = T(0.375);
	const T twopi = T(2.0 * pi);

	SE = T(0.0);
	SA = T(0.0);
	if (spr <= T(0.0))
	{
		return;
	}
	T u2 = u10 * u10;
	T dd = g * h / u2;
	T Emaxd = utils::min(aa3 * aa3 / T(16.0) * pow(dd, T(2.0) * bb3), Eful);
	T Tmaxd = utils::min(aa4 * pow(dd, bb4), Tful);
	T cgd = cg / u10;
	T Ed = utils::min(e * g * g / (u2 * u2), Emaxd);
	T Tper = twopi * a / e;
	T Td = utils::min(g * Tper / u10, Tmaxd);

	T fE = T(16.0) / (T(2.0) * bb1 * aa1 * aa1) * pow(T(16.0) * Ed / (aa1 * aa1), T(0.5) / bb1 - T(1.0));
	T dE = cgd / fE;
	T fT = T(1.0) / (aa2 * bb2) * pow(Td / aa2, T(1.0) / bb2 - T(1.0));
	T dT = cgd / fT * utils::max(tanh(T(1000.0) * (Tful - Td) / Tful), T(0.0));

	// Change of the group velocity with the increase of the period along the ray
	T dcgdx = T(0.0);
	T dper = Tper - Tprev;
	if (dper > T(1.0e-3))
	{
		T s1 = twopi / Tper, s0 = twopi / Tprev;
		T dcg = WaveGroupVelocity(s1, WaveDispersion(s1, h, g), h) - WaveGroupVelocity(s0, WaveDispersion(s0, h, g), h);
		dcgdx = utils::min(dE, T(fabs(e * g * dcg / ds / (u2 * u10))));
	}
	T dEt = (dE + dcgdx) * utils::max(tanh(T(2.0) * (Eful - Ed) / Eful), T(0.0));

	SE = utils::max(u2 * u10 / g * spr * dEt, T(0.0));
	SA = utils::max(u2 * u2 / (g * g) * spr / twopi * (Td * dEt + Ed * dT), T(0.0));
}


/**
 * @brief Position of a neighbour cell of cell (ix, iy).
 * type 0: no energy comes from there (dry, absorbing boundary or outside the mesh), 1: cell idx, 2: boundary values
 * (first value at bidx in Nbf), 3: the cell itself (zero gradient boundary)
 */
struct WaveSnapNbr
{
	int type;
	int idx;
	size_t bidx;
};

__host__ __device__ __forceinline__ WaveSnapNbr WaveSnapFind(int ix, int iy, int dx, int dy, int ib, int bw, int nb, int nspec, int halowidth, int blkmemwidth, const int* LeftBot, const int* LeftTop, const int* RightBot, const int* RightTop, const int* BotLeft, const int* BotRight, const int* TopLeft, const int* TopRight, const int* bslot, const int* slottype)
{
	WaveSnapNbr n;
	n.type = 1;
	n.bidx = 0;
	int jx = ix + dx, jy = iy + dy;
	int cx = utils::min(utils::max(jx, 0), bw - 1), cy = utils::min(utils::max(jy, 0), bw - 1);
	int tx = -1, ty = -1; // boundary types in x and y (-1: not a domain boundary)
	int slx = -1, sly = -1;
	if (jx < 0 || jx >= bw)
	{
		bool lo = cy < bw / 2;
		int in = (jx < 0) ? (lo ? LeftBot[ib] : LeftTop[ib]) : (lo ? RightBot[ib] : RightTop[ib]);
		if (in == ib)
		{
			slx = bslot[((jx < 0) ? 0 : 1) * nb + ib];
			tx = (slx >= 0) ? slottype[slx] : 0;
		}
	}
	if (jy < 0 || jy >= bw)
	{
		bool lo = cx < bw / 2;
		int in = (jy < 0) ? (lo ? BotLeft[ib] : BotRight[ib]) : (lo ? TopLeft[ib] : TopRight[ib]);
		if (in == ib)
		{
			sly = bslot[((jy < 0) ? 2 : 3) * nb + ib];
			ty = (sly >= 0) ? slottype[sly] : 0;
		}
	}
	if (tx == 2 || ty == 2)
	{
		n.type = 2;
		n.idx = -1;
		n.bidx = (tx == 2) ? (size_t(slx) * size_t(bw) + size_t(cy)) * size_t(nspec) : (size_t(sly) * size_t(bw) + size_t(cx)) * size_t(nspec);
		return n;
	}
	if ((tx >= 0 && tx != 1) || (ty >= 0 && ty != 1))
	{
		n.type = 0;
		n.idx = -1;
		return n;
	}
	if (tx == 1) { jx = ix; }
	if (ty == 1) { jy = iy; }
	if (jx == ix && jy == iy)
	{
		n.type = 3;
	}
	n.idx = memloc(halowidth, blkmemwidth, jx, jy, ib);
	return n;
}


/**
 * @brief Update of all the directions of one cell (shared CPU/GPU).
 *
 * For each direction d, with the upwind energy flux (sum of w cg E over the 2 upwind cells) at the distance ds:
 *
 *   (1/dt + cg/ds + D/E + Ssh) E + d(ctheta E)/dtheta = E_old/dt + (sum w cg E)/ds + Swind
 *
 * D/E is calculated from the energy interpolated at the upwind points (SnapWave), which makes the update of a cell
 * explicit in its nonlinear terms. The weight of a zero gradient boundary (the cell itself) goes to the left hand side.
 *
 * @param wm Metric terms of the cell on a spherical grid (WaveMetricCell)
 */
template <class T> __host__ __device__ __forceinline__ void WaveSnapCell(int ix, int iy, int ib, T delta, WaveMetric<T> wm, WaveSnapCoef<T> sc, const int* LeftBot, const int* LeftTop, const int* RightBot, const int* RightTop, const int* BotLeft, const int* BotRight, const int* TopLeft, const int* TopRight, const int* bslot, const int* slottype, const T* Nbf, const T* costh, const T* sinth, const T* h, const T* dhdx, const T* dhdy, const T* uwind, const T* vwind, T* k, T* cg, T* N, T* A, T* Eig)
{
	const int nd = sc.ndir;
	const int stride = sc.stride;
	const T dth = sc.dtheta;
	const T twopi = T(2.0 * pi);
	const int i = memloc(sc.halowidth, sc.blkmemwidth, ix, iy, ib);
	const T hc = h[i];

	if (hc <= sc.wavedepthmin)
	{
		for (int d = 0; d < nd; d++)
		{
			size_t is = specloc(stride, d, i);
			N[is] = T(0.0);
			if (sc.wind) { A[is] = T(0.0); }
			if (sc.ig) { Eig[is] = T(0.0); }
		}
		return;
	}

	// Local arrays (per direction): upwind energy, refraction velocity, diagonal, right hand side, solution, work
	T Ep[WAVE_SNAPMAXDIR], ct[WAVE_SNAPMAXDIR], dg[WAVE_SNAPMAXDIR], rh[WAVE_SNAPMAXDIR];
	T En[WAVE_SNAPMAXDIR], w1[WAVE_SNAPMAXDIR], w2[WAVE_SNAPMAXDIR];
	T Aa[WAVE_SNAPMAXDIR]; // wind: upwind action then wind direction distribution; infragravity: shoaling source
	T Ra[WAVE_SNAPMAXDIR]; // wind: right hand side of the action; infragravity: upwind energy

	// Neighbours
	WaveSnapNbr nbr[9];
	for (int dy = -1; dy <= 1; dy++)
	{
		for (int dx = -1; dx <= 1; dx++)
		{
			int n = (dy + 1) * 3 + dx + 1;
			nbr[n] = WaveSnapFind(ix, iy, dx, dy, ib, sc.blkwidth, sc.nblkmem, nd, sc.halowidth, sc.blkmemwidth, LeftBot, LeftTop, RightBot, RightTop, BotLeft, BotRight, TopLeft, TopRight, bslot, slottype);
			if (nbr[n].type == 1 && h[nbr[n].idx] <= sc.wavedepthmin)
			{
				nbr[n].type = 0;
			}
		}
	}

	const T sig0 = sc.sig0;
	T sig = sig0;
	T cgc = cg[i], kc = k[i];
	const T cgb = sc.wind ? WaveGroupVelocity(sig0, WaveDispersion(sig0, hc, sc.g), hc) : cgc; // boundary waves

	//==============================
	// Upwind energy, action, fluxes
	T Ek = T(0.0), Ak = T(0.0), Ekig = T(0.0);
	for (int d = 0; d < nd; d++)
	{
		T c = costh[d], s = sinth[d];
		T ac = fabs(c) / wm.cm, as = fabs(s); // number of cells crossed in x and y over a distance delta
		int sx = (c > T(0.0)) ? -1 : 1, sy = (s > T(0.0)) ? -1 : 1;
		bool xdom = ac >= as;
		T wd = xdom ? as / ac : ac / as; // weight of the corner neighbour
		wd = (wd < T(1.0e-4)) ? T(0.0) : wd;
		T ids = (xdom ? ac : as) / delta; // 1/ds
		int nn[2];
		nn[0] = xdom ? (3 + sx + 1) : ((sy + 1) * 3 + 1);
		nn[1] = (sy + 1) * 3 + sx + 1;

		T ep = T(0.0), ap = T(0.0), eigp = T(0.0); // interpolated upwind energy, action and infragravity energy
		T fe = T(0.0), fa = T(0.0), fig = T(0.0); // incoming fluxes
		T wown = T(0.0);
		T cgp = T(0.0), hp = T(0.0);
		bool cgok = true;
		for (int n = 0; n < 2; n++)
		{
			T w = (n == 0) ? T(1.0) - wd : wd;
			if (w <= T(0.0))
			{
				continue;
			}
			const WaveSnapNbr& nb = nbr[nn[n]];
			T e = T(0.0), a = T(0.0), eig = T(0.0), cgn = cgc, hn = hc;
			if (nb.type == 1 || nb.type == 3)
			{
				size_t is = specloc(stride, d, nb.idx);
				e = N[is] * sig0;
				if (sc.wind) { a = A[is]; }
				if (sc.ig) { eig = Eig[is]; }
				cgn = cg[nb.idx];
				hn = h[nb.idx];
			}
			else if (nb.type == 2)
			{
				e = Nbf[nb.bidx + d] * sig0;
				cgn = cgb;
				a = e / sig0;
				eig = T(0.01) * e;
			}
			else
			{
				cgok = false;
			}
			ep += w * e;
			ap += w * a;
			eigp += w * eig;
			cgp += w * cgn;
			hp += w * hn;
			if (nb.type == 3)
			{
				wown += w;
			}
			else
			{
				fe += w * cgn * e;
				fa += w * cgn * a;
				fig += w * cgn * eig;
			}
		}

		if (sc.wind)
		{
			ep = utils::max(ep, sc.emin);
			ap = utils::min(utils::max(ap, ep / sc.sigmax), ep / sc.sigmin);
			Aa[d] = ap;
			Ra[d] = fa * ids;
			Ak += ap * dth;
		}
		Ep[d] = ep;
		Ek += ep * dth;
		dg[d] = sc.invdt + utils::max((T(1.0) - wown) * cgc * ids - cgc * s * wm.tanr, T(0.0)); // last term: convergence of the meridians
		rh[d] = fe * ids;

		if (sc.ig)
		{
			// Source of infragravity energy from the shoaling of the incident waves (and sink for the incident waves)
			T sh = T(0.0);
			if (cgok)
			{
				T beta = utils::max((hp - hc) * ids, T(0.0));
				T betan = beta / (sig0 / T(9.0)) * sqrt(sc.g / utils::max(hc, T(0.1)));
				sh = utils::max(sc.alphaig * exp(T(-4.0) * sqrt(betan)) * (cgp - cgc) * ids, T(0.0));
			}
			Aa[d] = sh;
			Ra[d] = fig * ids;
			Ekig += eigp * dth;
		}
	}

	//==============================
	// Dissipation (rms wave height), from the upwind energy
	T Hrms = sqrt(T(8.0) * Ek);
	T limf = T(1.0);
	{
		T r = Hrms / (sc.gammax * hc);
		limf = utils::max(r * r, T(1.0));
	}
	T Hk = utils::min(Hrms, sc.gamma * hc);
	Ek = Ek / limf;

	if (sc.wind)
	{
		// Local frequency and kinematics
		Ak = Ak / limf;
		sig = utils::min(utils::max(Ek / Ak, sc.sigmin), sc.sigmax);
		Ak = Ek / sig;
		kc = WaveDispersion(sig, hc, sc.g);
		T cgo = cgc;
		cgc = WaveGroupVelocity(sig, kc, hc);
		for (int d = 0; d < nd; d++)
		{
			dg[d] = sc.invdt + (dg[d] - sc.invdt) * cgc / cgo;
		}
	}

	T DoverE = T(0.0);
	T kh = kc * hc;
	T Elow = T(1.0e-2) * sc.emin; // 1e-6 J/m2
	if (sc.breaking)
	{
		DoverE += WaveSnapBaldock(sc.alpha, twopi / sig, Hk, sc.gamma * hc);
	}
	if (sc.friction && hc < sc.fwcutoff)
	{
		DoverE += WaveSnapFriction(sc.fw, sc.g, sig, kh, Hk);
	}
	DoverE = DoverE / utils::max(Ek, Elow);

	//==============================
	// Refraction velocity
	T wup = T(1.0);
	if (sc.refraction)
	{
		wup = WaveSnapCtheta(nd, WaveSnapRefrac(sig, kh), T(0.25) * sig, cgc, delta, dth, sc.refmax, sc.upwindtheta, wm.tanr, dhdx[i], dhdy[i], costh, sinth, ct);
	}

	if (sc.wind)
	{
		//==============================
		// Energy and action balances with wind growth
		T uw = uwind[i], vw = vwind[i];
		T u10 = sqrt(uw * uw + vw * vw);
		bool dowind = u10 >= T(0.1);
		T sprsum = T(0.0);
		for (int d = 0; d < nd && dowind; d++)
		{
			T cw = (uw * costh[d] + vw * sinth[d]) / u10;
			sprsum += (cw > T(0.0)) ? pow(cw, T(sc.mwind)) * dth : T(0.0);
		}

		// Increase of the period (decrease of the frequency) by dissipation
		T DwT = T(0.5) * twopi / (sig * sig) * cgc * kc * DoverE;
		T DwA = (Ek * DwT + twopi * Ak * DoverE) / twopi;
		T DoverA = DwA / utils::max(Ak, Elow);

		for (int d = 0; d < nd; d++)
		{
			T SE = T(0.0), SA = T(0.0);
			if (dowind && sprsum > T(0.0))
			{
				T cw = (uw * costh[d] + vw * sinth[d]) / u10;
				T spr = (cw > T(0.0)) ? pow(cw, T(sc.mwind)) / sprsum : T(0.0);
				T ds = delta / utils::max(T(fabs(costh[d])) / wm.cm, T(fabs(sinth[d])));
				WaveSnapWind(sc.g, u10, hc, cgc, Ek, Ak, spr, utils::max(twopi * Aa[d] / Ep[d], T(1.0)), ds, SE, SA);
			}
			size_t is = specloc(stride, d, i);
			rh[d] += N[is] * sig0 * sc.invdt + SE;
			Ra[d] += A[is] * sc.invdt + SA;
			T b = dg[d];
			dg[d] = b + DoverE;
			Aa[d] = b + DoverA; // diagonal of the action balance
		}
		WaveSnapTheta(nd, sc.periodic, sc.refraction, wup, dth, ct, dg, rh, En, w1, w2);
		WaveSnapPositive(nd, En);
		WaveSnapTheta(nd, sc.periodic, sc.refraction, wup, dth, ct, Aa, Ra, Ep, w1, w2); // Ep: new action
		WaveSnapPositive(nd, Ep);

		T sumE = T(0.0), sumA = T(0.0);
		for (int d = 0; d < nd; d++)
		{
			En[d] = utils::max(En[d], sc.emin);
			Ep[d] = utils::min(utils::max(Ep[d], En[d] / sc.sigmax), En[d] / sc.sigmin);
			sumE += En[d] * dth;
			sumA += Ep[d] * dth;
		}
		T r = sqrt(T(8.0) * sumE) / (sc.gammax * hc);
		limf = utils::max(r * r, T(1.0));
		for (int d = 0; d < nd; d++)
		{
			size_t is = specloc(stride, d, i);
			N[is] = En[d] / limf / sig0;
			A[is] = Ep[d] / limf;
		}
		// Group velocity used above for the energy that leaves the cell: the next cells must receive the same flux (with the
		// group velocity of the updated frequency, energy is created or lost between the cells)
		k[i] = kc;
		cg[i] = cgc;
		return;
	}

	//==============================
	// Energy balance
	for (int d = 0; d < nd; d++)
	{
		rh[d] += N[specloc(stride, d, i)] * sig0 * sc.invdt;
		Ep[d] = dg[d] + DoverE + (sc.ig ? Aa[d] : T(0.0));
	}
	WaveSnapTheta(nd, sc.periodic, sc.refraction, wup, dth, ct, Ep, rh, En, w1, w2);
	WaveSnapPositive(nd, En);
	for (int d = 0; d < nd; d++)
	{
		N[specloc(stride, d, i)] = En[d] / sig0;
	}

	//==============================
	// Infragravity energy balance
	if (sc.ig)
	{
		T sigig = sig0 / T(9.0);
		T kig = WaveDispersion(sigig, hc, sc.g);
		T Hkig = sqrt(T(8.0) * Ekig);
		T Hmig = T(0.88) / kig * tanh(sc.gamma * kig * hc / T(0.88));
		// Friction (Henderson and Bowen 2002): D/E = fwig (g/h)^3/2 Hrms / (2 sqrt(2) g)
		T DoEig = sc.fwig * T(0.35355339) / sc.g * pow(sc.g / hc, T(1.5)) * Hk;
		if (Hkig > T(0.2) * Hmig)
		{
			DoEig += WaveSnapBaldock(sc.alpha, T(7.0) * twopi / sig0, Hkig, Hmig) / utils::max(Ekig, Elow);
		}
		if (sc.refraction)
		{
			wup = WaveSnapCtheta(nd, WaveSnapRefrac(sigig, kig * hc), T(0.25) * sigig, cgc, delta, dth, sc.refmax, sc.upwindtheta, wm.tanr, dhdx[i], dhdy[i], costh, sinth, ct);
		}
		for (int d = 0; d < nd; d++)
		{
			rh[d] = Ra[d] + Eig[specloc(stride, d, i)] * sc.invdt + Aa[d] * En[d];
			dg[d] = dg[d] + DoEig;
		}
		WaveSnapTheta(nd, sc.periodic, sc.refraction, wup, dth, ct, dg, rh, En, w1, w2);
		WaveSnapPositive(nd, En);
		for (int d = 0; d < nd; d++)
		{
			Eig[specloc(stride, d, i)] = En[d];
		}
	}
}


/**
 * @brief Local frequency of a cell: energy / action with wind growth, otherwise the representative frequency.
 */
template <class T> __host__ __device__ __forceinline__ T WaveSnapSigma(int i, WaveSnapCoef<T> sc, const T* N, const T* A)
{
	if (!sc.wind)
	{
		return sc.sig0;
	}
	T e = T(0.0), a = T(0.0);
	for (int d = 0; d < sc.ndir; d++)
	{
		size_t is = specloc(sc.stride, d, i);
		e += N[is] * sc.sig0;
		a += A[is];
	}
	return (a > T(0.0) && e > T(0.0)) ? utils::min(utils::max(e / a, sc.sigmin), sc.sigmax) : sc.sig0;
}


/**
 * @brief Wave number and group velocity of one cell.
 */
template <class T> __host__ __device__ __forceinline__ void WaveSnapKinCell(int i, WaveSnapCoef<T> sc, const T* h, const T* N, const T* A, T* k, T* cg)
{
	if (h[i] > sc.wavedepthmin)
	{
		T sig = WaveSnapSigma(i, sc, N, A);
		k[i] = WaveDispersion(sig, h[i], sc.g);
		cg[i] = WaveGroupVelocity(sig, k[i], h[i]);
	}
	else
	{
		k[i] = T(0.0);
		cg[i] = T(0.0);
	}
}


/**
 * @brief Bulk parameters, dissipation, radiation stresses and (SnapWave) dissipation based force of one cell.
 */
template <class T> __host__ __device__ __forceinline__ void WaveSnapBulkCell(int i, WaveSnapCoef<T> sc, const T* costh, const T* sinth, const T* h, const T* k, const T* cg, const T* N, const T* A, const T* Eig, WaveBulkP<T> bulk, WaveDissipP<T> dissip, WaveFlowForcingP<T> force)
{
	const T twopi = T(2.0 * pi);
	const T hc = h[i];
	T m0 = T(0.0), mig = T(0.0), Ex = T(0.0), Ey = T(0.0), Exx = T(0.0), Exy = T(0.0);
	bool wet = hc > sc.wavedepthmin;
	if (wet)
	{
		for (int d = 0; d < sc.ndir; d++)
		{
			size_t is = specloc(sc.stride, d, i);
			T e = N[is] * sc.sig0 * sc.dtheta;
			m0 += e;
			Ex += e * costh[d];
			Ey += e * sinth[d];
			Exx += e * costh[d] * costh[d];
			Exy += e * costh[d] * sinth[d];
			if (sc.ig) { mig += Eig[is] * sc.dtheta; }
		}
	}
	T per = T(0.0), dir = T(0.0), dspr = T(0.0), kc = T(0.0), urms = T(0.0), qb = T(0.0), dw = T(0.0), df = T(0.0);
	T sxx = T(0.0), sxy = T(0.0), syy = T(0.0), fx = T(0.0), fy = T(0.0);
	if (wet && m0 > T(0.0))
	{
		T rg = sc.rho * sc.g;
		T sig = WaveSnapSigma(i, sc, N, A);
		per = twopi / sig;
		kc = sc.wind ? WaveDispersion(sig, hc, sc.g) : k[i];
		T kh = kc * hc;
		T nn = (sc.wind ? WaveGroupVelocity(sig, kc, hc) : cg[i]) * kc / sig;

		T E1 = sqrt(Ex * Ex + Ey * Ey);
		dir = T(270.0) - atan2(Ey, Ex) * T(180.0) / T(pi);
		dir = dir - T(360.0) * floor(dir / T(360.0));
		dspr = sqrt(utils::max(T(2.0) * (T(1.0) - E1 / m0), T(0.0))) * T(180.0) / T(pi);
		urms = (kh < T(20.0)) ? sig / sinh(kh) * sqrt(m0) : T(0.0);

		T Hrms = sqrt(T(8.0) * m0);
		T Hmax = sc.gamma * hc;
		if (sc.breaking)
		{
			T r = Hmax / utils::max(Hrms, T(1.0e-6));
			qb = exp(T(-1.0) * r * r);
			dw = rg * WaveSnapBaldock(sc.alpha, per, Hrms, Hmax);
		}
		if (sc.friction && hc < sc.fwcutoff)
		{
			df = rg * WaveSnapFriction(sc.fw, sc.g, sig, kh, Hrms);
		}

		sxx = rg * (nn * (Exx + m0) - T(0.5) * m0);
		sxy = rg * nn * Exy;
		syy = rg * (nn * (T(2.0) * m0 - Exx) - T(0.5) * m0);
		if (E1 > T(0.0))
		{
			fx = dw * kc / sig * Ex / E1;
			fy = dw * kc / sig * Ey / E1;
		}
	}
	bulk.Hs[i] = T(4.0) * sqrt(m0);
	bulk.Hig[i] = T(4.0) * sqrt(mig);
	bulk.Tm01[i] = per;
	bulk.Tm02[i] = per;
	bulk.Tmm10[i] = per;
	bulk.Tp[i] = per;
	bulk.Dir[i] = dir;
	bulk.Dp[i] = dir;
	bulk.Dspr[i] = dspr;
	bulk.km[i] = kc;
	bulk.Urms[i] = urms;
	bulk.Qb[i] = qb;
	dissip.Dbr[i] = dw;
	dissip.Dfr[i] = df;
	dissip.Dwc[i] = T(0.0);
	force.Sxx[i] = sxx;
	force.Sxy[i] = sxy;
	force.Syy[i] = syy;
	if (sc.dissipforce)
	{
		force.Fx[i] = fx;
		force.Fy[i] = fy;
	}
}


/** @brief Fill one corner halo cell (c: see InitWaveSnap) of one variable stored at z */
template <class T> __host__ __device__ __forceinline__ void WaveSnapCorner(int ib, int c, int halowidth, int blkmemwidth, int bw, const int* cornersrc, T* z)
{
	int src = cornersrc[4 * ib + c];
	int i = memloc(halowidth, blkmemwidth, (c % 2 == 0) ? -1 : bw, (c < 2) ? -1 : bw, ib);
	z[i] = (src >= 0) ? z[src] : T(0.0);
}


//==============================================================================
// CPU
//==============================================================================

/**
 * @brief Fill the halo (sides and corners) of nvar consecutive variables for a list of blocks (CPU).
 * @param vblks Same blocks for the virtual blocks of the variables (nvar x nblk entries, see WaveImplicitP::vorder)
 */
template <class T> static void WaveSnapHaloCPU(Param XParam, BlockP<T> vblocks, int nbl, int* blks, int* vblks, int nvar, int stride, int* cornersrc, T* z)
{
	XParam.nblk = nbl * nvar;
	vblocks.active = vblks;
	fillHaloC(XParam, vblocks, z);
	for (int n = 0; n < nvar; n++)
	{
		for (int l = 0; l < nbl; l++)
		{
			for (int c = 0; c < 4; c++)
			{
				WaveSnapCorner(blks[l], c, XParam.halowidth, XParam.blkmemwidth, XParam.blkwidth, cornersrc, z + size_t(n) * size_t(stride));
			}
		}
	}
}

/**
 * @brief Update the representative frequency at this time (host side) and return it.
 */
template <class T> static double WaveSnapUpdateSigma(const WaveParam& XWaveParam, const Forcing<float>& XForcing, double time, T* sigma)
{
	double Trep = WaveSnapPeriod(XWaveParam, XForcing, time);
	if (Trep > 0.0)
	{
		sigma[0] = T(2.0 * pi / Trep);
	}
	return double(sigma[0]);
}


/**
 * @brief SnapWave-like solver (CPU): iterations of 4 sweeps until convergence.
 *
 * @param time Time of the solution (boundary conditions)
 * @param convpct Percentage of converged wet cells at the end
 * @return Number of iterations
 */
template <class T> int WaveSnapCPU(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave, double& convpct)
{
	int bw = XParam.blkwidth;
	int nd = XWaveParam.ndir;
	int stride = XWaveParam.specstride;
	BlockP<T>& B = XModel.blocks;

	double sig0 = WaveSnapUpdateSigma(XWaveParam, XForcing, time, XWave.spec.sigma);
	WaveSnapCoef<T> sc = WaveSnapCoefMake<T>(XParam, XWaveParam, sig0);

	WaveImplicitBndCPU(XParam, XWaveParam, time, XForcing, B, XWave);

	// Depth in the corner halo cells (the sides are filled by WavePrepCPU), wave number and group velocity
	WaveSnapHaloCPU(XParam, B, XParam.nblk, B.active, B.active, 1, stride, XWave.imp.cornersrc, XWave.medium.h);
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		for (int iy = 0; iy < bw; iy++)
		{
			for (int ix = 0; ix < bw; ix++)
			{
				WaveSnapKinCell(memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, B.active[ibl]), sc, XWave.medium.h, XWave.action.N, XWave.action_o.N, XWave.kin.k, XWave.kin.cg);
			}
		}
	}
	WaveSnapHaloCPU(XParam, B, XParam.nblk, B.active, B.active, 1, stride, XWave.imp.cornersrc, XWave.kin.cg);

	auto convcheck = [&]() {
		size_t nwet = 0, nconv = 0;
		for (int ibl = 0; ibl < XParam.nblk; ibl++)
		{
			for (int iy = 0; iy < bw; iy++)
			{
				for (int ix = 0; ix < bw; ix++)
				{
					int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, B.active[ibl]);
					WaveImplicitConvCell(i, 1, nd, stride, T(XWaveParam.dtheta), T(XWaveParam.wavedepthmin), T(XWaveParam.wavedrel), T(XWaveParam.wavedhabs), XWave.medium.h, XWave.spec.sigma, XWave.spec.dsigma, XWave.action.N, XWave.imp.conv, XWave.imp.Hsold);
					nwet += (XWave.imp.conv[i] >= T(0.0)) ? 1 : 0;
					nconv += (XWave.imp.conv[i] > T(0.5)) ? 1 : 0;
				}
			}
		}
		return (nwet > 0) ? 100.0 * double(nconv) / double(nwet) : 100.0;
	};
	convcheck(); // initialise Hsold

	int it;
	convpct = 0.0;
	for (it = 1; it <= XWaveParam.wavemaxiter; it++)
	{
		for (int s = 0; s < 4; s++)
		{
			int sx = WaveSnapSx(s), sy = WaveSnapSy(s);
			for (int l = 0; l < XWave.imp.nlevels[s]; l++)
			{
				int l0 = XWave.imp.levelstart[s][l];
				int nbl = XWave.imp.levelstart[s][l + 1] - l0;
				int* blks = XWave.imp.order[s] + l0;
				int* vblks = XWave.imp.vorder[s] + size_t(l0) * nd;

				WaveSnapHaloCPU(XParam, XWave.vblocks, nbl, blks, vblks, nd, stride, XWave.imp.cornersrc, XWave.action.N);
				if (sc.wind)
				{
					WaveSnapHaloCPU(XParam, XWave.vblocks, nbl, blks, vblks, nd, stride, XWave.imp.cornersrc, XWave.action_o.N);
					WaveSnapHaloCPU(XParam, B, nbl, blks, blks, 1, stride, XWave.imp.cornersrc, XWave.kin.cg);
				}
				if (sc.ig)
				{
					WaveSnapHaloCPU(XParam, XWave.vblocks, nbl, blks, vblks, nd, stride, XWave.imp.cornersrc, XWave.adv.dN);
				}

				for (int n = 0; n < nbl; n++)
				{
					int ib = blks[n];
					T delta = calcres(sc.delta0, B.level[ib]);
					for (int jy = 0; jy < bw; jy++)
					{
						int iy = (sy > 0) ? jy : bw - 1 - jy;
						WaveMetric<T> wm = WaveMetricCell(sc.spherical, sc.Radius, delta, sc.yo + B.yo[ib], iy);
						for (int jx = 0; jx < bw; jx++)
						{
							int ix = (sx > 0) ? jx : bw - 1 - jx;
							WaveSnapCell(ix, iy, ib, delta, wm, sc, B.LeftBot, B.LeftTop, B.RightBot, B.RightTop, B.BotLeft, B.BotRight, B.TopLeft, B.TopRight, XWave.imp.bslot, XWave.imp.slottype, XWave.imp.Nbf, XWave.spec.costh, XWave.spec.sinth, XWave.medium.h, XWave.medium.dhdx, XWave.medium.dhdy, XWave.medium.uwind, XWave.medium.vwind, XWave.kin.k, XWave.kin.cg, XWave.action.N, XWave.action_o.N, XWave.adv.dN);
						}
					}
				}
			}
		}
		convpct = convcheck();
		if (convpct >= XWaveParam.wavenpnts)
		{
			break;
		}
	}
	return utils::min(it, XWaveParam.wavemaxiter);
}
template int WaveSnapCPU<float>(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, Model<float> XModel, WaveModel<float> XWave, double& convpct);
template int WaveSnapCPU<double>(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, Model<double> XModel, WaveModel<double> XWave, double& convpct);


/**
 * @brief Bulk parameters (CPU). See WaveSnapBulkCell.
 */
template <class T> void WaveSnapBulkCPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave)
{
	WaveSnapCoef<T> sc = WaveSnapCoefMake<T>(XParam, XWaveParam, double(XWave.spec.sigma[0]));
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				WaveSnapBulkCell(memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, XBlock.active[ibl]), sc, XWave.spec.costh, XWave.spec.sinth, XWave.medium.h, XWave.kin.k, XWave.kin.cg, XWave.action.N, XWave.action_o.N, XWave.adv.dN, XWave.bulk, XWave.dissip, XWave.force);
			}
		}
	}
}
template void WaveSnapBulkCPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveSnapBulkCPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, WaveModel<double> XWave);


//==============================================================================
// GPU
//==============================================================================

/**
 * @brief Update of all the blocks of one level for one sweep (GPU). One thread block (blkwidth threads) per model block.
 *
 * A cell reads its 8 neighbours. With t = p + 2q (p, q: position in the sweep frame), the neighbours that come before
 * the cell in the row by row order have a lower t and those that come after have a higher t, so the cells with the same t
 * are independent and the result is the row by row one (CPU). Each thread processes one row q.
 */
template <class T> __global__ void WaveSnapLevelGPU(WaveSnapCoef<T> sc, int sweep, int* blks, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib = blks[blockIdx.x];
	int bw = sc.blkwidth;
	int q = threadIdx.x;
	T delta = calcres(sc.delta0, XBlock.level[ib]);
	int iy = (WaveSnapSy(sweep) > 0) ? q : bw - 1 - q;
	WaveMetric<T> wm = WaveMetricCell(sc.spherical, sc.Radius, delta, sc.yo + XBlock.yo[ib], iy);

	for (int t = 0; t < 3 * bw - 2; t++)
	{
		int p = t - 2 * q;
		if (p >= 0 && p < bw)
		{
			int ix = (WaveSnapSx(sweep) > 0) ? p : bw - 1 - p;
			WaveSnapCell(ix, iy, ib, delta, wm, sc, XBlock.LeftBot, XBlock.LeftTop, XBlock.RightBot, XBlock.RightTop, XBlock.BotLeft, XBlock.BotRight, XBlock.TopLeft, XBlock.TopRight, XWave.imp.bslot, XWave.imp.slottype, XWave.imp.Nbf, XWave.spec.costh, XWave.spec.sinth, XWave.medium.h, XWave.medium.dhdx, XWave.medium.dhdy, XWave.medium.uwind, XWave.medium.vwind, XWave.kin.k, XWave.kin.cg, XWave.action.N, XWave.action_o.N, XWave.adv.dN);
		}
		__syncthreads();
	}
}
template __global__ void WaveSnapLevelGPU<float>(WaveSnapCoef<float> sc, int sweep, int* blks, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveSnapLevelGPU<double>(WaveSnapCoef<double> sc, int sweep, int* blks, BlockP<double> XBlock, WaveModel<double> XWave);


template <class T> __global__ void WaveSnapKinGPU(WaveSnapCoef<T> sc, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int i = memloc(sc.halowidth, sc.blkmemwidth, threadIdx.x, threadIdx.y, XBlock.active[blockIdx.x]);
	WaveSnapKinCell(i, sc, XWave.medium.h, XWave.action.N, XWave.action_o.N, XWave.kin.k, XWave.kin.cg);
}
template __global__ void WaveSnapKinGPU<float>(WaveSnapCoef<float> sc, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveSnapKinGPU<double>(WaveSnapCoef<double> sc, BlockP<double> XBlock, WaveModel<double> XWave);


/** @brief Corner halo cells (GPU): gridDim = number of blocks, blockDim = (4 corners, rows of variables) */
template <class T> __global__ void WaveSnapCornerGPU(int halowidth, int blkmemwidth, int blkwidth, int nblkmem, int stride, int nvar, int* blks, int* cornersrc, T* z)
{
	int ib = blks[blockIdx.x];
	for (int n = threadIdx.y; n < nvar; n += blockDim.y)
	{
		WaveSnapCorner(ib, int(threadIdx.x), halowidth, blkmemwidth, blkwidth, cornersrc, z + size_t(n) * size_t(stride));
	}
}
template __global__ void WaveSnapCornerGPU<float>(int halowidth, int blkmemwidth, int blkwidth, int nblkmem, int stride, int nvar, int* blks, int* cornersrc, float* z);
template __global__ void WaveSnapCornerGPU<double>(int halowidth, int blkmemwidth, int blkwidth, int nblkmem, int stride, int nvar, int* blks, int* cornersrc, double* z);


template <class T> __global__ void WaveSnapBulkGPU(WaveSnapCoef<T> sc, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int i = memloc(sc.halowidth, sc.blkmemwidth, threadIdx.x, threadIdx.y, XBlock.active[blockIdx.x]);
	WaveSnapBulkCell(i, sc, XWave.spec.costh, XWave.spec.sinth, XWave.medium.h, XWave.kin.k, XWave.kin.cg, XWave.action.N, XWave.action_o.N, XWave.adv.dN, XWave.bulk, XWave.dissip, XWave.force);
}
template __global__ void WaveSnapBulkGPU<float>(WaveSnapCoef<float> sc, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveSnapBulkGPU<double>(WaveSnapCoef<double> sc, BlockP<double> XBlock, WaveModel<double> XWave);


/** @brief Fill the halo (sides and corners) of nvar consecutive variables for a list of blocks (GPU). See WaveSnapHaloCPU. */
template <class T> static void WaveSnapHaloGPU(Param XParam, BlockP<T> vblocks, int nbl, int* blks, int* vblks, int nvar, int stride, int* cornersrc, T* z)
{
	XParam.nblk = nbl * nvar;
	vblocks.active = vblks;
	fillHaloGPU(XParam, vblocks, z);
	dim3 blockDim(4, utils::min(nvar, 32), 1);
	dim3 gridDim(nbl, 1, 1);
	WaveSnapCornerGPU <<< gridDim, blockDim, 0 >>> (XParam.halowidth, XParam.blkmemwidth, XParam.blkwidth, XParam.nblkmem, stride, nvar, blks, cornersrc, z);
}


/**
 * @brief SnapWave-like solver (GPU), including the bulk parameters. Same algorithm as WaveSnapCPU.
 */
template <class T> int WaveSnapGPU(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave, double& convpct)
{
	int bw = XParam.blkwidth;
	int nd = XWaveParam.ndir;
	int stride = XWaveParam.specstride;
	BlockP<T>& B = XModel.blocks;
	dim3 blockDim(bw, bw, 1);
	dim3 blockDimL(bw, 1, 1);
	dim3 gridDim(XParam.nblk, 1, 1);

	double sig0 = WaveSnapUpdateSigma(XWaveParam, XForcing, time, XWave.spec_h.sigma);
	CUDA_CHECK(cudaMemcpy(XWave.spec.sigma, XWave.spec_h.sigma, sizeof(T), cudaMemcpyHostToDevice));
	WaveSnapCoef<T> sc = WaveSnapCoefMake<T>(XParam, XWaveParam, sig0);

	WaveImplicitBndAllGPU(XParam, XWaveParam, time, XForcing, B, XWave);

	WaveSnapHaloGPU(XParam, B, XParam.nblk, B.active, B.active, 1, stride, XWave.imp.cornersrc, XWave.medium.h);
	WaveSnapKinGPU <<< gridDim, blockDim, 0 >>> (sc, B, XWave);
	WaveSnapHaloGPU(XParam, B, XParam.nblk, B.active, B.active, 1, stride, XWave.imp.cornersrc, XWave.kin.cg);
	CUDA_CHECK(cudaGetLastError());

	auto convcheck = [&]() {
		CUDA_CHECK(cudaMemset(XWave.imp.convcount, 0, 2 * sizeof(int)));
		WaveImplicitConvGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, B, XWave);
		CUDA_CHECK(cudaGetLastError());
		int cnt[2];
		CUDA_CHECK(cudaMemcpy(cnt, XWave.imp.convcount, 2 * sizeof(int), cudaMemcpyDeviceToHost));
		return (cnt[0] > 0) ? 100.0 * double(cnt[1]) / double(cnt[0]) : 100.0;
	};
	convcheck();

	int it;
	convpct = 0.0;
	for (it = 1; it <= XWaveParam.wavemaxiter; it++)
	{
		for (int s = 0; s < 4; s++)
		{
			for (int l = 0; l < XWave.imp.nlevels[s]; l++)
			{
				int l0 = XWave.imp.levelstart[s][l];
				int nbl = XWave.imp.levelstart[s][l + 1] - l0;
				int* blks = XWave.imp.order[s] + l0;
				int* vblks = XWave.imp.vorder[s] + size_t(l0) * nd;

				WaveSnapHaloGPU(XParam, XWave.vblocks, nbl, blks, vblks, nd, stride, XWave.imp.cornersrc, XWave.action.N);
				if (sc.wind)
				{
					WaveSnapHaloGPU(XParam, XWave.vblocks, nbl, blks, vblks, nd, stride, XWave.imp.cornersrc, XWave.action_o.N);
					WaveSnapHaloGPU(XParam, B, nbl, blks, blks, 1, stride, XWave.imp.cornersrc, XWave.kin.cg);
				}
				if (sc.ig)
				{
					WaveSnapHaloGPU(XParam, XWave.vblocks, nbl, blks, vblks, nd, stride, XWave.imp.cornersrc, XWave.adv.dN);
				}
				dim3 gridDimL(nbl, 1, 1);
				WaveSnapLevelGPU <<< gridDimL, blockDimL, 0 >>> (sc, s, blks, B, XWave);
			}
		}
		CUDA_CHECK(cudaGetLastError());
		convpct = convcheck();
		if (convpct >= XWaveParam.wavenpnts)
		{
			break;
		}
	}

	WaveSnapBulkGPU <<< gridDim, blockDim, 0 >>> (sc, B, XWave);
	CUDA_CHECK(cudaDeviceSynchronize());
	return utils::min(it, XWaveParam.wavemaxiter);
}
template int WaveSnapGPU<float>(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, Model<float> XModel, WaveModel<float> XWave, double& convpct);
template int WaveSnapGPU<double>(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, Model<double> XModel, WaveModel<double> XWave, double& convpct);
