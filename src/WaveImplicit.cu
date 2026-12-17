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
* Implicit wave solver (wavemodel = 1)
* ====================================
* SWAN-like implicit solver of the action balance equation for loose coupling (the wave model is updated every
* dtcouple seconds, typically 10 min to 1 h, with the flow depth and currents at that time).
*
* - Geographic space: first order upwind (SWAN BSBT), implicit, solved with the four-sweep Gauss-Seidel technique
*   (Zijlema & van der Westhuysen 2005). In sweep s only the directions of the quadrant s are updated
*   (s=0: 0-90deg, s=1: 90-180deg, s=2: 180-270deg, s=3: 270-360deg, cartesian) so that, for each of these directions,
*   the upwind cells have already been updated in the same sweep.
* - Spectral space (in each cell): implicit first order upwind refraction in theta solved with a tridiagonal (Thomas)
*   algorithm over the directions of the quadrant (as in SWAN) and implicit first order upwind frequency shift
*   (Gauss-Seidel in sigma from the low to the high frequencies).
* - Time: stationary (no time derivative, SWAN default) or nonstationary (backward Euler, dt = coupling interval).
* - The sweeps (4 per iteration) are repeated until the SWAN convergence criterion on Hs is met (wavedrel, wavedhabs,
*   wavenpnts) or wavemaxiter iterations.
*
* Adaptive block mesh / GPU: in each sweep the blocks are processed by "levels" (a block only depends on its upwind
* neighbour blocks, so all the blocks of a level are independent); the halo of the blocks of a level is filled
* (reusing the flow halo functions on the virtual blocks of all the spectral bins) just before the level is processed.
* Inside a block the cells are processed in upwind order (on the GPU: diagonal wavefront, one thread per cell).
*/

#include "WaveImplicit.h"
#include "WaveSource.h"


// Sweep directions: s=0 (+x,+y), s=1 (-x,+y), s=2 (-x,-y), s=3 (+x,-y)
__host__ __device__ inline int WaveSweepSx(int s) { return (s == 0 || s == 3) ? 1 : -1; }
__host__ __device__ inline int WaveSweepSy(int s) { return (s < 2) ? 1 : -1; }


/**
 * @brief Set up the implicit solver: sweep quadrants, block levels of each sweep, boundary face slots.
 *
 * Must be called after the mesh is final (after the adaptation) and after the wave boundary segments block lists are known.
 */
template <class T> void InitWaveImplicit(Param XParam, WaveParam& XWaveParam, Forcing<float>& XForcing, Model<T>& XModel, WaveModel<T>& XWave)
{
	int nd = XWaveParam.ndir;
	int nb = XParam.nblkmem;
	int nspec = XWaveParam.nspec;
	WaveImplicitP<T>& imp = XWave.imp;

	//==============================
	// Direction bins of each sweep quadrant (contiguous in theta, the directions on the axes belong to 2 quadrants)
	for (int s = 0; s < 4; s++)
	{
		if (XWaveParam.wavemodel == 4)
		{
			// SnapWave-like solver (WaveSnap.cu): all the directions are updated in each sweep
			XWaveParam.qstart[s] = 0;
			XWaveParam.qlen[s] = nd;
			continue;
		}
		double sx = WaveSweepSx(s), sy = WaveSweepSy(s);
		std::vector<bool> inq(nd);
		int n = 0;
		for (int d = 0; d < nd; d++)
		{
			inq[d] = (XWave.spec.costh[d] * sx > -1e-6) && (XWave.spec.sinth[d] * sy > -1e-6);
			n += inq[d] ? 1 : 0;
		}
		int d0 = 0;
		if (n > 0 && n < nd)
		{
			int nstart = 0;
			for (int d = 0; d < nd; d++)
			{
				// start of a contiguous run of quadrant directions (no wrap around at the ends of a directional sector)
				bool previn = XWaveParam.dirsector ? (d > 0 && inq[d - 1]) : inq[(d - 1 + nd) % nd];
				if (inq[d] && !previn)
				{
					if (nstart == 0)
					{
						d0 = d;
					}
					nstart++;
				}
			}
			if (nstart > 1)
			{
				log("ERROR: the directional sector covers the sweep quadrant " + std::to_string(s) + " of the implicit wave solver in 2 separate parts. Use a sector narrower than 270 degrees or the full circle");
				exit(1);
			}
		}
		XWaveParam.qstart[s] = d0;
		XWaveParam.qlen[s] = n;
		if (n + 2 > WAVE_MAXQDIR)
		{
			log("ERROR: too many directions in a sweep quadrant of the implicit wave solver");
			exit(1);
		}
	}

	//==============================
	// Block levels for each sweep: a block only depends on its upwind neighbours
	std::vector<int> lev(nb, 0);
	for (int s = 0; s < 4; s++)
	{
		int sx = WaveSweepSx(s), sy = WaveSweepSy(s);
		for (int ibl = 0; ibl < XParam.nblk; ibl++)
		{
			lev[XModel.blocks.active[ibl]] = 0;
		}
		bool changed = true;
		int npass = 0;
		while (changed)
		{
			changed = false;
			npass++;
			for (int ibl = 0; ibl < XParam.nblk; ibl++)
			{
				int ib = XModel.blocks.active[ibl];
				int up[4];
				up[0] = sx > 0 ? XModel.blocks.LeftBot[ib] : XModel.blocks.RightBot[ib];
				up[1] = sx > 0 ? XModel.blocks.LeftTop[ib] : XModel.blocks.RightTop[ib];
				up[2] = sy > 0 ? XModel.blocks.BotLeft[ib] : XModel.blocks.TopLeft[ib];
				up[3] = sy > 0 ? XModel.blocks.BotRight[ib] : XModel.blocks.TopRight[ib];
				int l = 0;
				for (int u = 0; u < 4; u++)
				{
					if (up[u] != ib)
					{
						l = utils::max(l, lev[up[u]] + 1);
					}
				}
				if (l != lev[ib])
				{
					lev[ib] = l;
					changed = true;
				}
			}
			if (npass > XParam.nblk + 1)
			{
				log("ERROR: could not order the blocks for the implicit wave solver sweeps");
				exit(1);
			}
		}

		int nlev = 0;
		for (int ibl = 0; ibl < XParam.nblk; ibl++)
		{
			nlev = utils::max(nlev, lev[XModel.blocks.active[ibl]] + 1);
		}
		imp.nlevels[s] = nlev;
		AllocateCPU(nlev + 1, 1, imp.levelstart[s]);
		AllocateCPU(XParam.nblk, 1, imp.order[s]);
		int nqb = utils::max(XWaveParam.nfreq * XWaveParam.qlen[s], 1); // bins of the sweep quadrant
		AllocateCPU(XParam.nblk * nqb, 1, imp.vorder[s]);

		int pos = 0;
		for (int l = 0; l < nlev; l++)
		{
			imp.levelstart[s][l] = pos;
			for (int ibl = 0; ibl < XParam.nblk; ibl++)
			{
				int ib = XModel.blocks.active[ibl];
				if (lev[ib] == l)
				{
					imp.order[s][pos] = ib;
					pos++;
				}
			}
			// virtual blocks of the bins of the sweep quadrant for the blocks of this level (only these bins are updated
			// in the sweep, and only their halo is read: the halo functions read the interior cells of the neighbours)
			int nbl = pos - imp.levelstart[s][l];
			int ql = XWaveParam.qlen[s];
			for (int q = 0; q < XWaveParam.nfreq * ql; q++)
			{
				int ispec = (q / ql) * nd + (XWaveParam.qstart[s] + q % ql) % nd;
				for (int k = 0; k < nbl; k++)
				{
					imp.vorder[s][imp.levelstart[s][l] * nqb + q * nbl + k] = imp.order[s][imp.levelstart[s][l] + k] + ispec * nb;
				}
			}
		}
		imp.levelstart[s][nlev] = pos;
	}
	log("\tImplicit wave solver: " + std::to_string(imp.nlevels[0]) + "/" + std::to_string(imp.nlevels[1]) + "/" + std::to_string(imp.nlevels[2]) + "/" + std::to_string(imp.nlevels[3]) + " block levels in the 4 sweeps");

	//==============================
	// Boundary face slots (one per block side on the domain boundary, ordered by wave boundary segment)
	AllocateCPU(4 * nb, 1, imp.bslot);
	for (int n = 0; n < 4 * nb; n++)
	{
		imp.bslot[n] = -1;
	}
	int nseg = XForcing.wavebndseg.size();
	AllocateCPU(nseg + 1, 1, imp.segslot);
	int nslot = 0;
	for (int iseg = 0; iseg < nseg; iseg++)
	{
		const wavebndsegment& seg = XForcing.wavebndseg[iseg];
		nslot += seg.left.nblk + seg.right.nblk + seg.bot.nblk + seg.top.nblk;
	}
	imp.nslot = nslot;
	AllocateCPU(utils::max(nslot, 1), 1, imp.slottype);
	AllocateCPU(utils::max(nslot, 1), 1, imp.slotblk);
	AllocateCPU(utils::max(nslot, 1), 1, imp.slotside);
	AllocateCPU(utils::max(nslot, 1) * nspec, XParam.blkwidth, imp.Nbf);
	FillCPU(utils::max(nslot, 1) * nspec, XParam.blkwidth, T(0.0), imp.Nbf);

	int slot = 0;
	for (int iseg = 0; iseg < nseg; iseg++)
	{
		const wavebndsegment& seg = XForcing.wavebndseg[iseg];
		imp.segslot[iseg] = slot;
		const bndsegmentside* sides[4] = { &seg.left, &seg.right, &seg.bot, &seg.top };
		for (int is = 0; is < 4; is++)
		{
			for (int ibl = 0; ibl < sides[is]->nblk; ibl++)
			{
				int ib = sides[is]->blk[ibl];
				imp.bslot[is * nb + ib] = slot;
				imp.slottype[slot] = seg.type;
				imp.slotblk[slot] = ib;
				imp.slotside[slot] = is;
				slot++;
			}
		}
	}
	imp.segslot[nseg] = slot;

	//==============================
	// Convergence arrays
	AllocateCPU(nb, XParam.blksize, imp.Hsold);
	AllocateCPU(nb, XParam.blksize, imp.conv);
	FillCPU(nb, XParam.blksize, T(0.0), imp.Hsold);
	FillCPU(nb, XParam.blksize, T(-1.0), imp.conv);
}
template void InitWaveImplicit<float>(Param XParam, WaveParam& XWaveParam, Forcing<float>& XForcing, Model<float>& XModel, WaveModel<float>& XWave);
template void InitWaveImplicit<double>(Param XParam, WaveParam& XWaveParam, Forcing<float>& XForcing, Model<double>& XModel, WaveModel<double>& XWave);


/**
 * @brief Copy the implicit solver arrays to the GPU (the level start indices stay on the host).
 */
template <class T> void SetupWaveImplicitGPU(Param XParam, WaveParam XWaveParam, WaveModel<T>& XWave, WaveModel<T>& XWave_g)
{
	int nb = XParam.nblkmem;
	int nspec = XWaveParam.nspec;
	WaveImplicitP<T>& h = XWave.imp;
	WaveImplicitP<T>& g = XWave_g.imp;

	for (int s = 0; s < 4; s++)
	{
		AllocateGPU(XParam.nblk, 1, g.order[s]);
		CopytoGPU(XParam.nblk, 1, h.order[s], g.order[s]);
		int nqb = utils::max(XWaveParam.nfreq * XWaveParam.qlen[s], 1);
		AllocateGPU(XParam.nblk * nqb, 1, g.vorder[s]);
		CopytoGPU(XParam.nblk * nqb, 1, h.vorder[s], g.vorder[s]);
		g.levelstart[s] = h.levelstart[s]; // host memory
		g.nlevels[s] = h.nlevels[s];
	}
	int ns = utils::max(h.nslot, 1);
	AllocateGPU(4 * nb, 1, g.bslot);
	CopytoGPU(4 * nb, 1, h.bslot, g.bslot);
	AllocateGPU(ns, 1, g.slottype);
	CopytoGPU(ns, 1, h.slottype, g.slottype);
	AllocateGPU(ns, 1, g.slotblk);
	CopytoGPU(ns, 1, h.slotblk, g.slotblk);
	AllocateGPU(ns, 1, g.slotside);
	CopytoGPU(ns, 1, h.slotside, g.slotside);
	AllocateGPU(ns * nspec, XParam.blkwidth, g.Nbf);
	CopytoGPU(ns * nspec, XParam.blkwidth, h.Nbf, g.Nbf);
	g.segslot = h.segslot; // host memory
	g.nslot = h.nslot;

	AllocateGPU(nb, XParam.blksize, g.Hsold);
	CopytoGPU(nb, XParam.blksize, h.Hsold, g.Hsold);
	AllocateGPU(nb, XParam.blksize, g.conv);
	CopytoGPU(nb, XParam.blksize, h.conv, g.conv);
	AllocateGPU(2, 1, g.convcount);
}
template void SetupWaveImplicitGPU<float>(Param XParam, WaveParam XWaveParam, WaveModel<float>& XWave, WaveModel<float>& XWave_g);
template void SetupWaveImplicitGPU<double>(Param XParam, WaveParam XWaveParam, WaveModel<double>& XWave, WaveModel<double>& XWave_g);


/**
 * @brief Scalar parameters of the implicit cell solver from the model parameters (host). See WaveImpCoef.
 */
template <class T> WaveImpCoef<T> WaveImpCoefMake(const Param& XParam, const WaveParam& XWaveParam)
{
	WaveImpCoef<T> ic;
	ic.halowidth = XParam.halowidth;
	ic.blkmemwidth = XParam.blkmemwidth;
	ic.blkwidth = XParam.blkwidth;
	ic.nblkmem = XParam.nblkmem;
	ic.nfreq = XWaveParam.nfreq;
	ic.ndir = XWaveParam.ndir;
	ic.nspec = XWaveParam.nspec;
	ic.specstride = XWaveParam.specstride;
	ic.refraction = XWaveParam.refraction;
	ic.freqshift = XWaveParam.freqshift;
	ic.dirsector = XWaveParam.dirsector;
	ic.wavedepthmin = T(XWaveParam.wavedepthmin);
	ic.dtheta = T(XWaveParam.dtheta);
	ic.wavecdd = T(XWaveParam.wavecdd);
	ic.wavecss = T(XWaveParam.wavecss);
	return ic;
}
template WaveImpCoef<float> WaveImpCoefMake<float>(const Param& XParam, const WaveParam& XWaveParam);
template WaveImpCoef<double> WaveImpCoefMake<double>(const Param& XParam, const WaveParam& XWaveParam);


/**
 * @brief Incoming action density of all the bins on one boundary face (slot, tx), stored in XWave.imp.Nbf[(slot*blkwidth + tx)*nspec + ispec].
 * Type 2 (JONSWAP): spectrum from the bulk parameters (tapered by bndfac); type 0 (absorbing): 0;
 * type 1 (Neumann) is handled directly in the cell solver (incoming action density = interior action density).
 */
template <class T> __host__ __device__ void WaveImplicitBndFace(int bw, int slot, int tx, int type, T Hs, T Tp, T Dir, T Dspr, T gamma, T m0n, T Dsumn, T bndfac, int nspec, int nfreq, int ndir, bool dirsector, T dtheta, const T* sigma, const T* dsigma, const T* theta, T* Nbf)
{
	size_t base = (size_t(slot) * size_t(bw) + size_t(tx)) * size_t(nspec);
	if (type == 2 && m0n <= T(0.0))
	{
		WaveJonswapNorm(nfreq, ndir, dirsector, dtheta, sigma, dsigma, theta, Tp, Dir, Dspr, gamma, m0n, Dsumn);
	}
	for (int ispec = 0; ispec < nspec; ispec++)
	{
		Nbf[base + ispec] = (type == 2) ? bndfac * WaveJonswapNbin(nfreq, ndir, sigma, theta, ispec, Hs, Tp, Dir, Dspr, gamma, m0n, Dsumn) : T(0.0);
	}
}
template __host__ __device__ void WaveImplicitBndFace<float>(int bw, int slot, int tx, int type, float Hs, float Tp, float Dir, float Dspr, float gamma, float m0n, float Dsumn, float bndfac, int nspec, int nfreq, int ndir, bool dirsector, float dtheta, const float* sigma, const float* dsigma, const float* theta, float* Nbf);
template __host__ __device__ void WaveImplicitBndFace<double>(int bw, int slot, int tx, int type, double Hs, double Tp, double Dir, double Dspr, double gamma, double m0n, double Dsumn, double bndfac, int nspec, int nfreq, int ndir, bool dirsector, double dtheta, const double* sigma, const double* dsigma, const double* theta, double* Nbf);


/**
 * @brief Implicit update of the action density of one frequency of one cell for the directions of sweep quadrant "sweep"
 * (shared CPU/GPU). See WaveImplicitCell for the discretisation.
 *
 * The update of frequency ifreq of a cell only uses frequency ifreq-1 of the same cell (already updated in this sweep),
 * frequency ifreq+1 of the same cell and the directions outside the quadrant (lagged values), and frequency ifreq of the
 * neighbouring cells. On the GPU the frequencies of the cells of one block are therefore pipelined: frequency j of the
 * cells of diagonal d is updated at step d + j (WaveImplicitLevelGPU), with the same result as the sequential order.
 *
 * @param wm Metric terms of the cell on a spherical grid (WaveMetricCell)
 * @param sc Source integrals of the cell (WaveImplicitCellSrc), calculated before the update of its first frequency
 */
template <class T> __host__ __device__ __forceinline__ void WaveImplicitFreq(int ix, int iy, int ib, int ifreq, int qs, int ql, T invdt, T delta, WaveMetric<T> wm, WaveImpCoef<T> ic, WaveSrcCoef<T> cf, const WaveSrcCell<T>& sc, const int* LeftBot, const int* LeftTop, const int* RightBot, const int* RightTop, const int* BotLeft, const int* BotRight, const int* TopLeft, const int* TopRight, const int* bslot, const int* slottype, const T* Nbf, const T* sigma, const T* dsigma, const T* theta, const T* costh, const T* sinth, const T* h, const T* u, const T* v, const T* dhdx, const T* dhdy, const T* dhdt, const T* dudx, const T* dudy, const T* dvdx, const T* dvdy, const T* uwind, const T* vwind, const T* k, const T* cg, const T* dsdd, const T* No, T* N)
{
	const int halowidth = ic.halowidth;
	const int blkmemwidth = ic.blkmemwidth;
	const int bw = ic.blkwidth;
	const int nb = ic.nblkmem;
	const int stride = ic.specstride;
	const int nf = ic.nfreq;
	const int nd = ic.ndir;
	const int nspec = ic.nspec;
	const T hmin = ic.wavedepthmin;
	const T dth = ic.dtheta;
	const bool dorefrac = ic.refraction && (nd > 1);
	const bool dofshift = ic.freqshift && (nf > 1);

	if (ql <= 0)
	{
		return;
	}

	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);

	if (h[i] <= hmin)
	{
		for (int m = 0; m < ql; m++)
		{
			N[specloc(stride, ifreq * nd + (qs + m) % nd, i)] = T(0.0);
		}
		return;
	}

	T invdelta = T(1.0) / (wm.cm * delta); // face length / cell area (the length of the bottom and top faces is in their velocity)

	// Source terms: sc holds the integral quantities of the cell, calculated from its spectrum before the update of its
	// first frequency in this sweep (WaveImplicitCellSrc; Picard linearisation, as in SWAN)
	const bool dosrc = WaveAnySource(cf);

	int inb[4];
	inb[0] = memloc(halowidth, blkmemwidth, ix - 1, iy, ib); // left
	inb[1] = memloc(halowidth, blkmemwidth, ix + 1, iy, ib); // right
	inb[2] = memloc(halowidth, blkmemwidth, ix, iy - 1, ib); // bottom
	inb[3] = memloc(halowidth, blkmemwidth, ix, iy + 1, ib); // top

	// Domain boundary faces
	bool lowerhalf = iy < (bw / 2);
	bool lefthalf = ix < (bw / 2);
	bool bnd[4];
	bnd[0] = (ix == 0) && ((lowerhalf ? LeftBot[ib] : LeftTop[ib]) == ib);
	bnd[1] = (ix == bw - 1) && ((lowerhalf ? RightBot[ib] : RightTop[ib]) == ib);
	bnd[2] = (iy == 0) && ((lefthalf ? BotLeft[ib] : BotRight[ib]) == ib);
	bnd[3] = (iy == bw - 1) && ((lefthalf ? TopLeft[ib] : TopRight[ib]) == ib);
	int slot[4], btype[4], tx[4];
	tx[0] = iy; tx[1] = iy; tx[2] = ix; tx[3] = ix;
	bool wetn[4];
	for (int f = 0; f < 4; f++)
	{
		slot[f] = bnd[f] ? bslot[f * nb + ib] : -1;
		btype[f] = (slot[f] >= 0) ? slottype[slot[f]] : 0;
		wetn[f] = h[inb[f]] > hmin;
	}

	T uc = u[i], vc = v[i];
	T un[4], vn[4];
	for (int f = 0; f < 4; f++)
	{
		un[f] = u[inb[f]];
		vn[f] = v[inb[f]];
	}
	T dhdxc = dhdx[i], dhdyc = dhdy[i], dhdtc = dhdt[i];
	T dudxc = dudx[i], dudyc = dudy[i];
	T dvdxc = dvdx[i], dvdyc = dvdy[i];
	T depterm = dhdtc + uc * dhdxc + vc * dhdyc;

	T Dg[WAVE_MAXQDIR], Lg[WAVE_MAXQDIR], Ug[WAVE_MAXQDIR], Rg[WAVE_MAXQDIR];
	T cth[WAVE_MAXQDIR + 2];

	size_t ik = specloc(stride, ifreq, i);
	T kf = k[ik];
	T cgf = cg[ik];
	T dsddf = dsdd[ik];
	T sdh = (kf > T(0.0)) ? dsddf / kf : T(0.0);
	T dsig = dsigma[ifreq];

	T cgn[4];
	for (int f = 0; f < 4; f++)
	{
		cgn[f] = cg[specloc(stride, ifreq, inb[f])];
	}

	// sigma velocity ingredients of the neighbouring frequencies (same cell)
	T kjm = T(0.0), cgjm = T(0.0), dsddjm = T(0.0), kjp = T(0.0), cgjp = T(0.0), dsddjp = T(0.0);
	if (dofshift && ifreq > 0)
	{
		size_t ikm = specloc(stride, ifreq - 1, i);
		kjm = k[ikm]; cgjm = cg[ikm]; dsddjm = dsdd[ikm];
	}
	if (dofshift && ifreq < nf - 1)
	{
		size_t ikp = specloc(stride, ifreq + 1, i);
		kjp = k[ikp]; cgjp = cg[ikp]; dsddjp = dsdd[ikp];
	}

	// theta velocity of the quadrant directions and of the 2 directions just outside the quadrant
	// (at the ends of a directional sector the missing direction takes the velocity of the edge direction). The last term is the
	// great circle turning on a spherical grid (see WaveSpecPropCell)
	const bool lowedge = ic.dirsector && (qs == 0);
	const bool highedge = ic.dirsector && (qs + ql == nd);
	for (int m = -1; m <= ql; m++)
	{
		int mm = (m < 0 && lowedge) ? 0 : ((m == ql && highedge) ? ql - 1 : m);
		int d = (qs + mm + nd) % nd;
		T c = costh[d], s = sinth[d];
		cth[m + 1] = dorefrac ? sdh * (s * dhdxc - c * dhdyc) + c * (s * dudxc - c * dudyc) + s * (s * dvdxc - c * dvdyc) - cgf * c * wm.tanr : T(0.0);
	}

	// Two passes: with the SWAN central/upwind blending (wavecdd, wavecss) and, if the system is not diagonally
	// dominant in this cell/frequency, with pure first order upwind (always stable)
	for (int pass = 0; pass < 2; pass++)
	{
		const T wth = (pass == 0) ? ic.wavecdd : T(1.0);
		const T wsg = (pass == 0) ? ic.wavecss : T(1.0);

		for (int m = 0; m < ql; m++)
		{
			int d = (qs + m) % nd;
			int ispec = ifreq * nd + d;
			size_t is = specloc(stride, ispec, i);
			T c = costh[d], s = sinth[d];

			//===========================
			// Geographic space (first order upwind, SWAN BSBT). Bottom and top faces: velocity times the relative length of the
			// face (fmb, fmt: 1 on a cartesian grid)
			T cxi = cgf * c + uc;
			T cyi = cgf * s + vc;
			T cface[4];
			cface[0] = wetn[0] ? T(0.5) * (cxi + cgn[0] * c + un[0]) : cxi; // left face (positive towards +x)
			cface[1] = wetn[1] ? T(0.5) * (cxi + cgn[1] * c + un[1]) : cxi; // right face
			cface[2] = wm.fmb * (wetn[2] ? T(0.5) * (cyi + cgn[2] * s + vn[2]) : cyi); // bottom face (positive towards +y)
			cface[3] = wm.fmt * (wetn[3] ? T(0.5) * (cyi + cgn[3] * s + vn[3]) : cyi); // top face

			// inflow coefficient of each face (left, right, bottom, top)
			T cin[4];
			cin[0] = utils::max(cface[0], T(0.0));
			cin[1] = T(-1.0) * utils::min(cface[1], T(0.0));
			cin[2] = utils::max(cface[2], T(0.0));
			cin[3] = T(-1.0) * utils::min(cface[3], T(0.0));

			T outgeo = (utils::max(cface[1], T(0.0)) - utils::min(cface[0], T(0.0)) + utils::max(cface[3], T(0.0)) - utils::min(cface[2], T(0.0))) * invdelta;

			// Neumann boundary faces (zero gradient: the incoming action density is the value of the cell itself) are
			// solved implicitly (on the diagonal), unless the system would lose its diagonal dominance
			T cneu = T(0.0);
			for (int f = 0; f < 4; f++)
			{
				if (bnd[f] && btype[f] == 1)
				{
					cneu += cin[f] * invdelta;
				}
			}
			bool neuimp = (invdt + outgeo - cneu) > T(0.01) * (invdt + outgeo);

			T ingeo = T(0.0);
			for (int f = 0; f < 4; f++)
			{
				T Nn;
				if (bnd[f])
				{
					// boundary condition: 0 absorbing, 1 Neumann, 2 JONSWAP
					if (btype[f] == 1)
					{
						Nn = neuimp ? T(0.0) : N[is];
					}
					else
					{
						Nn = (btype[f] == 2) ? Nbf[(size_t(slot[f]) * size_t(bw) + size_t(tx[f])) * size_t(nspec) + ispec] : T(0.0);
					}
				}
				else
				{
					Nn = wetn[f] ? N[specloc(stride, ispec, inb[f])] : T(0.0);
				}
				ingeo += cin[f] * Nn;
			}
			ingeo = ingeo * invdelta;

			Dg[m] = invdt + outgeo - (neuimp ? cneu : T(0.0));
			Rg[m] = invdt * No[is] + ingeo;
			Lg[m] = T(0.0);
			Ug[m] = T(0.0);

			//===========================
			// Source terms: sinks on the diagonal (implicit), wind growth on the right hand side (latest value)
			if (dosrc)
			{
				T Dsink, Bgrow, Alin;
				WaveSourceBin(cf, sigma, theta, k, sc, i, ifreq, d, Dsink, Bgrow, Alin);
				Dg[m] += Dsink;
				Rg[m] += Bgrow * N[is] + Alin;
			}

			//===========================
			// Spectral space: sigma (Gauss-Seidel: lower frequency already updated, higher frequency lagged)
			if (dofshift)
			{
				T cur = c * c * dudxc + c * s * (dudyc + dvdxc) + s * s * dvdyc;
				T csj = dsddf * depterm - cgf * kf * cur;
				// face value of a face between bins a (lower) and b (upper) with velocity cfs: Nf = am*Na + ap*Nb
				// lower face of bin j
				if (ifreq > 0)
				{
					T cfl = T(0.5) * (csj + dsddjm * depterm - cgjm * kjm * cur);
					T am = (cfl > T(0.0)) ? wsg + T(0.5) * (T(1.0) - wsg) : T(0.5) * (T(1.0) - wsg);
					T ap = T(1.0) - am;
					Dg[m] += T(-1.0) * cfl * ap / dsig;
					Rg[m] += cfl * am * N[specloc(stride, ispec - nd, i)] / dsig;
				}
				else if (csj < T(0.0))
				{
					Dg[m] += T(-1.0) * csj / dsig; // outgoing flux through the lowest frequency
				}
				// upper face of bin j
				if (ifreq < nf - 1)
				{
					T cfu = T(0.5) * (csj + dsddjp * depterm - cgjp * kjp * cur);
					T am = (cfu > T(0.0)) ? wsg + T(0.5) * (T(1.0) - wsg) : T(0.5) * (T(1.0) - wsg);
					T ap = T(1.0) - am;
					Dg[m] += cfu * am / dsig;
					Rg[m] += T(-1.0) * cfu * ap * N[specloc(stride, ispec + nd, i)] / dsig;
				}
				else if (csj > T(0.0))
				{
					Dg[m] += csj / dsig; // outgoing flux through the highest frequency
				}
			}
		}

		//===========================
		// Spectral space: theta (implicit, faces between the directions m and m+1, m = -1 ... ql-1)
		for (int m = -1; m < ql; m++)
		{
			T cfa = T(0.5) * (cth[m + 1] + cth[m + 2]);
			T am = (cfa > T(0.0)) ? wth + T(0.5) * (T(1.0) - wth) : T(0.5) * (T(1.0) - wth);
			T ap = T(1.0) - am;
			if ((m < 0 && lowedge) || (m + 1 == ql && highedge))
			{
				// edge of the directional sector: outgoing flux only (upwind, no incoming energy)
				bool outlow = (m < 0) && (cfa < T(0.0));
				bool outhigh = (m >= 0) && (cfa > T(0.0));
				if (!(outlow || outhigh))
				{
					continue;
				}
				am = (m >= 0) ? T(1.0) : T(0.0);
				ap = T(1.0) - am;
			}
			// flux F = cfa*(am*N[m] + ap*N[m+1]) leaves m and enters m+1
			if (m >= 0)
			{
				Dg[m] += cfa * am / dth;
				Ug[m] += T(-1.0) * cfa * ap / dth;
			}
			else
			{
				// direction m = -1 is outside the quadrant: lagged value
				Rg[0] += cfa * am * N[specloc(stride, ifreq * nd + (qs - 1 + nd) % nd, i)] / dth;
			}
			if (m + 1 < ql)
			{
				Dg[m + 1] += T(-1.0) * cfa * ap / dth;
				Lg[m + 1] += cfa * am / dth;
			}
			else
			{
				// direction m + 1 = ql is outside the quadrant: lagged value
				Rg[ql - 1] += T(-1.0) * cfa * ap * N[specloc(stride, ifreq * nd + (qs + ql) % nd, i)] / dth;
			}
		}

		// Check the diagonal dominance (M-matrix) of the blended system, otherwise use the upwind system
		bool ok = true;
		for (int m = 0; m < ql; m++)
		{
			T offd = ((Lg[m] < T(0.0)) ? T(-1.0) * Lg[m] : Lg[m]) + ((Ug[m] < T(0.0)) ? T(-1.0) * Ug[m] : Ug[m]);
			if (Dg[m] <= T(1.0e-20) || Dg[m] < offd || Rg[m] < T(0.0))
			{
				ok = false;
			}
		}
		if (!ok && pass == 0)
		{
			continue;
		}
		if (!ok)
		{
			break; // no outgoing flux at all (should not happen in a wet cell): keep the values
		}

		// Thomas algorithm: Dg[m] x[m] - Lg[m] x[m-1] - Ug[m] x[m+1] = Rg[m]
		for (int m = 1; m < ql; m++)
		{
			T w = Lg[m] / Dg[m - 1];
			Dg[m] = Dg[m] - w * Ug[m - 1];
			Rg[m] = Rg[m] + w * Rg[m - 1];
		}
		// Limiter of the change of action density per iteration (with wind input, as SWAN)
		T lim = WaveLimiterN(cf, sigma, k, cg, i, ifreq);
		T x = Rg[ql - 1] / Dg[ql - 1];
		for (int m = ql - 1; m >= 0; m--)
		{
			if (m < ql - 1)
			{
				x = (Rg[m] + Ug[m] * x) / Dg[m];
			}
			size_t isn = specloc(stride, ifreq * nd + (qs + m) % nd, i);
			T Nn = x;
			if (lim > T(0.0))
			{
				Nn = utils::min(utils::max(Nn, N[isn] - lim), N[isn] + lim);
			}
			N[isn] = utils::max(Nn, T(0.0));
		}
		break;
	}
}

/**
 * @brief Source integrals of a wet cell from its current spectrum (before the update of its first frequency in a sweep).
 */
template <class T> __host__ __device__ __forceinline__ void WaveImplicitCellSrc(int i, WaveImpCoef<T> ic, WaveSrcCoef<T> cf, const T* h, const T* sigma, const T* dsigma, const T* N, const T* k, const T* uwind, const T* vwind, WaveSrcCell<T>& sc)
{
	if (h[i] > ic.wavedepthmin && WaveAnySource(cf))
	{
		WaveSourceIntegrals(i, cf, h, sigma, dsigma, N, k, uwind, vwind, sc);
	}
}

/**
 * @brief Implicit update of the action density of one cell for the directions of sweep quadrant "sweep" (shared CPU/GPU).
 *
 * For each bin (frequency j, direction d of the quadrant), first order upwind implicit discretisation:
 *
 *   (1/dt + Out_geo + Out_theta + Out_sigma) N = N_old/dt + In_geo + In_sigma + (theta coupling with the neighbouring directions)
 *
 * - Out_geo/In_geo: outgoing/incoming fluxes through the 4 faces (face velocity = mean of the two cells, the incoming action
 *   density is the latest value of the upwind neighbour, boundary faces use the boundary condition)
 * - theta: implicit tridiagonal system over the directions of the quadrant (Thomas algorithm), the directions just outside
 *   the quadrant are taken at their latest value (as in SWAN)
 * - sigma: Gauss-Seidel from the low to the high frequencies (the lower frequency is already updated)
 * - theta and sigma face values blend first order upwind and central differences (SWAN CDD and CSS: wavecdd, wavecss;
 *   1 = upwind). If the blended system is not diagonally dominant in a cell/frequency, pure upwind is used there.
 * Dry cells hold no action density.
 *
 * @param invdt 1/dt for the nonstationary mode, 0 for the stationary mode
 */
template <class T> __host__ __device__ void WaveImplicitCell(int ix, int iy, int ib, int qs, int ql, T invdt, T delta, WaveMetric<T> wm, WaveImpCoef<T> ic, WaveSrcCoef<T> cf, const int* LeftBot, const int* LeftTop, const int* RightBot, const int* RightTop, const int* BotLeft, const int* BotRight, const int* TopLeft, const int* TopRight, const int* bslot, const int* slottype, const T* Nbf, const T* sigma, const T* dsigma, const T* theta, const T* costh, const T* sinth, const T* h, const T* u, const T* v, const T* dhdx, const T* dhdy, const T* dhdt, const T* dudx, const T* dudy, const T* dvdx, const T* dvdy, const T* uwind, const T* vwind, const T* k, const T* cg, const T* dsdd, const T* No, T* N)
{
	if (ql <= 0)
	{
		return;
	}
	int i = memloc(ic.halowidth, ic.blkmemwidth, ix, iy, ib);
	WaveSrcCell<T> sc;
	WaveImplicitCellSrc(i, ic, cf, h, sigma, dsigma, N, k, uwind, vwind, sc);
	for (int ifreq = 0; ifreq < ic.nfreq; ifreq++)
	{
		WaveImplicitFreq(ix, iy, ib, ifreq, qs, ql, invdt, delta, wm, ic, cf, sc, LeftBot, LeftTop, RightBot, RightTop, BotLeft, BotRight, TopLeft, TopRight, bslot, slottype, Nbf, sigma, dsigma, theta, costh, sinth, h, u, v, dhdx, dhdy, dhdt, dudx, dudy, dvdx, dvdy, uwind, vwind, k, cg, dsdd, No, N);
	}
}
template __host__ __device__ void WaveImplicitCell<float>(int ix, int iy, int ib, int qs, int ql, float invdt, float delta, WaveMetric<float> wm, WaveImpCoef<float> ic, WaveSrcCoef<float> cf, const int* LeftBot, const int* LeftTop, const int* RightBot, const int* RightTop, const int* BotLeft, const int* BotRight, const int* TopLeft, const int* TopRight, const int* bslot, const int* slottype, const float* Nbf, const float* sigma, const float* dsigma, const float* theta, const float* costh, const float* sinth, const float* h, const float* u, const float* v, const float* dhdx, const float* dhdy, const float* dhdt, const float* dudx, const float* dudy, const float* dvdx, const float* dvdy, const float* uwind, const float* vwind, const float* k, const float* cg, const float* dsdd, const float* No, float* N);
template __host__ __device__ void WaveImplicitCell<double>(int ix, int iy, int ib, int qs, int ql, double invdt, double delta, WaveMetric<double> wm, WaveImpCoef<double> ic, WaveSrcCoef<double> cf, const int* LeftBot, const int* LeftTop, const int* RightBot, const int* RightTop, const int* BotLeft, const int* BotRight, const int* TopLeft, const int* TopRight, const int* bslot, const int* slottype, const double* Nbf, const double* sigma, const double* dsigma, const double* theta, const double* costh, const double* sinth, const double* h, const double* u, const double* v, const double* dhdx, const double* dhdy, const double* dhdt, const double* dudx, const double* dudy, const double* dvdx, const double* dvdy, const double* uwind, const double* vwind, const double* k, const double* cg, const double* dsdd, const double* No, double* N);


/**
 * @brief Convergence check of one cell (SWAN criterion): |Hs - Hs_previous| <= max(drel*Hs, dhabs).
 * conv = 1 (converged), 0 (not converged), -1 (dry). Hsold is updated.
 */
template <class T> __host__ __device__ void WaveImplicitConvCell(int i, int nfreq, int ndir, int stride, T dtheta, T wavedepthmin, T wavedrel, T wavedhabs, const T* h, const T* sigma, const T* dsigma, const T* N, T* conv, T* Hsold)
{
	if (h[i] <= wavedepthmin)
	{
		conv[i] = T(-1.0);
		Hsold[i] = T(0.0);
		return;
	}
	T m0 = T(0.0);
	for (int ifreq = 0; ifreq < nfreq; ifreq++)
	{
		T sd = sigma[ifreq] * dsigma[ifreq] * dtheta;
		for (int idir = 0; idir < ndir; idir++)
		{
			m0 += N[specloc(stride, ifreq * ndir + idir, i)] * sd;
		}
	}
	T Hs = T(4.0) * sqrt(m0);
	T dH = Hs - Hsold[i];
	dH = dH < T(0.0) ? T(-1.0) * dH : dH;
	conv[i] = (dH <= utils::max(wavedrel * Hs, wavedhabs)) ? T(1.0) : T(0.0);
	Hsold[i] = Hs;
}
template __host__ __device__ void WaveImplicitConvCell<float>(int i, int nfreq, int ndir, int stride, float dtheta, float wavedepthmin, float wavedrel, float wavedhabs, const float* h, const float* sigma, const float* dsigma, const float* N, float* conv, float* Hsold);
template __host__ __device__ void WaveImplicitConvCell<double>(int i, int nfreq, int ndir, int stride, double dtheta, double wavedepthmin, double wavedrel, double wavedhabs, const double* h, const double* sigma, const double* dsigma, const double* N, double* conv, double* Hsold);


/**
 * @brief Percentage of converged wet cells (from the conv array on the CPU).
 * The halo, unused blocks and dry cells hold -1 and are ignored.
 */
template <class T> double WaveConvPercent(size_t n, T* conv)
{
	size_t nwet = 0, nconv = 0;
	for (size_t i = 0; i < n; i++)
	{
		if (conv[i] >= T(0.0))
		{
			nwet++;
			nconv += (conv[i] > T(0.5)) ? 1 : 0;
		}
	}
	return (nwet > 0) ? 100.0 * double(nconv) / double(nwet) : 100.0;
}


/**
 * @brief Boundary values (incoming action density on the boundary faces) at a given time (CPU).
 */
template <class T> void WaveImplicitBndCPU(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, BlockP<T> XBlock, WaveModel<T> XWave)
{
	T bndfac = T(WaveBndTaper(XParam, XWaveParam, time));
	for (int iseg = 0; iseg < XForcing.wavebndseg.size(); iseg++)
	{
		const wavebndsegment& seg = XForcing.wavebndseg[iseg];
		if (seg.type != 2)
		{
			continue;
		}
		double Hs = 0.0, Tp = 10.0, Dir = 0.0, Dspr = 30.0, gamma = XWaveParam.gammajsp;
		bool interpmaps = seg.on && !seg.uniform;
		T m0n = T(-1.0), Dsumn = T(-1.0);
		if (!interpmaps)
		{
			WaveBndValues(seg, time, XWaveParam.gammajsp, Hs, Tp, Dir, Dspr, gamma);
			WaveJonswapNorm(XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.dirsector, T(XWaveParam.dtheta), XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, T(Tp), T(Dir), T(Dspr), T(gamma), m0n, Dsumn);
		}
		for (int sl = XWave.imp.segslot[iseg]; sl < XWave.imp.segslot[iseg + 1]; sl++)
		{
			int ib = XWave.imp.slotblk[sl];
			int side = XWave.imp.slotside[sl];
			T delta = calcres(T(XParam.dx), XBlock.level[ib]);
			for (int tx = 0; tx < XParam.blkwidth; tx++)
			{
				T Hsf = T(Hs), Tpf = T(Tp), Dirf = T(Dir), Dsprf = T(Dspr);
				if (interpmaps)
				{
					int ix = (side < 2) ? ((side == 0) ? -1 : XParam.blkwidth) : tx;
					int iy = (side < 2) ? tx : ((side == 2) ? -1 : XParam.blkwidth);
					T xx = T(XParam.xo) + XBlock.xo[ib] + ix * delta;
					T yy = T(XParam.yo) + XBlock.yo[ib] + iy * delta;
					Hsf = interp2BUQ(xx, yy, seg.Hs);
					Tpf = interp2BUQ(xx, yy, seg.Tp);
					Dirf = interp2BUQ(xx, yy, seg.Dir);
					Dsprf = interp2BUQ(xx, yy, seg.Dspr);
				}
				WaveImplicitBndFace(XParam.blkwidth, sl, tx, seg.type, Hsf, Tpf, Dirf, Dsprf, T(gamma), m0n, Dsumn, bndfac, XWaveParam.nspec, XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.dirsector, T(XWaveParam.dtheta), XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, XWave.imp.Nbf);
			}
		}
	}
}
template void WaveImplicitBndCPU<float>(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveImplicitBndCPU<double>(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Implicit solver (CPU): four-sweep Gauss-Seidel iterations until convergence.
 *
 * @param XParam Light copy of the flow model parameters
 * @param tadv Time since the previous wave update (used as the implicit time step in the nonstationary mode)
 * @param time Time of the solution (boundary conditions)
 * @param convpct Percentage of converged wet cells at the end
 * @return Number of iterations
 */
template <class T> int WaveImplicitCPU(Param XParam, WaveParam XWaveParam, double tadv, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave, double& convpct)
{
	int bw = XParam.blkwidth;
	int nspec = XWaveParam.nspec;
	T invdt = (XWaveParam.wavestationary || tadv <= 0.0) ? T(0.0) : T(1.0 / tadv);

	memcpy(XWave.action_o.N, XWave.action.N, size_t(nspec) * size_t(XWaveParam.specstride) * sizeof(T));

	WaveImpCoef<T> ic = WaveImpCoefMake<T>(XParam, XWaveParam);
	WaveSrcCoef<T> cf = WaveSrcCoefMake<T>(XParam, XWaveParam);

	WaveImplicitBndCPU(XParam, XWaveParam, time, XForcing, XModel.blocks, XWave);

	auto convcheck = [&]() {
		for (int ibl = 0; ibl < XParam.nblk; ibl++)
		{
			int ib = XModel.blocks.active[ibl];
			for (int iy = 0; iy < bw; iy++)
			{
				for (int ix = 0; ix < bw; ix++)
				{
					WaveImplicitConvCell(memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib), XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.specstride, T(XWaveParam.dtheta), T(XWaveParam.wavedepthmin), T(XWaveParam.wavedrel), T(XWaveParam.wavedhabs), XWave.medium.h, XWave.spec.sigma, XWave.spec.dsigma, XWave.action.N, XWave.imp.conv, XWave.imp.Hsold);
				}
			}
		}
		return WaveConvPercent(size_t(XParam.nblkmem) * XParam.blksize, XWave.imp.conv);
	};
	convcheck(); // initialise Hsold

	int it;
	convpct = 0.0;
	for (it = 1; it <= XWaveParam.wavemaxiter; it++)
	{
		for (int s = 0; s < 4; s++)
		{
			if (XWaveParam.qlen[s] <= 0)
			{
				continue;
			}
			int sx = WaveSweepSx(s), sy = WaveSweepSy(s);
			for (int l = 0; l < XWave.imp.nlevels[s]; l++)
			{
				int l0 = XWave.imp.levelstart[s][l];
				int nbl = XWave.imp.levelstart[s][l + 1] - l0;

				// Halo of the blocks of the level (bins of the sweep quadrant, reusing the flow halo function on the virtual blocks)
				int nqb = XWaveParam.nfreq * XWaveParam.qlen[s];
				Param XParamL = XParam;
				XParamL.nblk = nbl * nqb;
				BlockP<T> XBlockL = XWave.vblocks;
				XBlockL.active = XWave.imp.vorder[s] + size_t(l0) * nqb;
				fillHaloC(XParamL, XBlockL, XWave.action.N);

				for (int k = 0; k < nbl; k++)
				{
					int ib = XWave.imp.order[s][l0 + k];
					T delta = calcres(T(XParam.delta), XModel.blocks.level[ib]);
					T ybo = T(XParam.yo + XModel.blocks.yo[ib]);
					for (int jy = 0; jy < bw; jy++)
					{
						int iy = (sy > 0) ? jy : bw - 1 - jy;
						WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, ybo, iy);
						for (int jx = 0; jx < bw; jx++)
						{
							int ix = (sx > 0) ? jx : bw - 1 - jx;
							WaveImplicitCell(ix, iy, ib, XWaveParam.qstart[s], XWaveParam.qlen[s], invdt, delta, wm, ic, cf, XModel.blocks.LeftBot, XModel.blocks.LeftTop, XModel.blocks.RightBot, XModel.blocks.RightTop, XModel.blocks.BotLeft, XModel.blocks.BotRight, XModel.blocks.TopLeft, XModel.blocks.TopRight, XWave.imp.bslot, XWave.imp.slottype, XWave.imp.Nbf, XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, XWave.spec.costh, XWave.spec.sinth, XWave.medium.h, XWave.medium.u, XWave.medium.v, XWave.medium.dhdx, XWave.medium.dhdy, XWave.medium.dhdt, XWave.medium.dudx, XWave.medium.dudy, XWave.medium.dvdx, XWave.medium.dvdy, XWave.medium.uwind, XWave.medium.vwind, XWave.kin.k, XWave.kin.cg, XWave.kin.dsdd, XWave.action_o.N, XWave.action.N);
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
template int WaveImplicitCPU<float>(Param XParam, WaveParam XWaveParam, double tadv, double time, Forcing<float> XForcing, Model<float> XModel, WaveModel<float> XWave, double& convpct);
template int WaveImplicitCPU<double>(Param XParam, WaveParam XWaveParam, double tadv, double time, Forcing<float> XForcing, Model<double> XModel, WaveModel<double> XWave, double& convpct);


//==============================================================================
// GPU
//==============================================================================

/** Largest thread block of WaveImplicitLevelGPU (its __launch_bounds__: sets the register cap, 65536 / 512 = 128) */
#define WAVEIMP_MAXTHREADS 512

/**
 * @brief Number of frequency rows (blockDim.y) of WaveImplicitLevelGPU for a level of nbl blocks.
 *
 * - more blocks than multiprocessors: 256/blkwidth rows (256 threads: two blocks per multiprocessor with 128 registers,
 *   so up to 2 x nsm blocks run at once);
 * - otherwise every block has its own multiprocessor: one frequency per row (nfreq rows, at most
 *   WAVEIMP_MAXTHREADS/blkwidth) for the shortest pipeline (2*blkwidth - 1 + nfreq - 1 steps of one frequency).
 * forced > 0 (environment variable BG_WAVEIMP_ROWS, for benchmarks) imposes the number of rows.
 * The result does not depend on the number of rows (same update order, see WaveImplicitLevelGPU).
 */
static int WaveImplicitLevelRows(int nbl, int nsm, int bw, int nfreq, int forced)
{
	int maxrows = utils::max(1, WAVEIMP_MAXTHREADS / bw);
	if (forced > 0)
	{
		return utils::min(forced, maxrows);
	}
	if (nbl > nsm)
	{
		return utils::max(1, utils::min(nfreq, 256 / bw));
	}
	return utils::max(1, utils::min(nfreq, maxrows));
}

/**
 * @brief Implicit update of all the blocks of one level for one sweep (GPU).
 *
 * One thread block per model block, blockDim = (blkwidth, R) with R frequency rows (any R >= 1, see
 * WaveImplicitLevelRows; blkwidth*R <= WAVEIMP_MAXTHREADS) and blkwidth*blkwidth WaveSrcCell<T> of dynamic shared memory.
 * __launch_bounds__(WAVEIMP_MAXTHREADS) caps the registers at 65536/512 = 128 per thread (the compiler otherwise uses
 * about 150, which leaves room for only one 256 thread block per multiprocessor; 128 fit two, without spills). The cells are processed in upwind order by diagonals
 * (wavefront) and the frequencies are pipelined: at step t, thread (p, r) updates the frequencies j = r, r + R, ...
 * of the cell at position p of the diagonal d = t - j (WaveImplicitFreq). Frequency j of a cell only depends on
 * frequency j - 1 of the same cell (step t - 1) and on frequency j of its upwind neighbours (diagonal d - 1, step t - 1),
 * so the result is the same as the sequential order (WaveImplicitCell, CPU) with 2*blkwidth - 1 + nfreq - 1 steps
 * instead of (2*blkwidth - 1) * nfreq. The source integrals of a cell are calculated at its first step (frequency 0)
 * and kept in shared memory for its other frequencies.
 */
template <class T> __global__ void __launch_bounds__(WAVEIMP_MAXTHREADS) WaveImplicitLevelGPU(Param XParam, WaveImpCoef<T> ic, WaveSrcCoef<T> cf, int sweep, int qs, int ql, T invdt, int* blks, BlockP<T> XBlock, WaveModel<T> XWave)
{
	extern __shared__ __align__(16) unsigned char wimpsmem[];
	WaveSrcCell<T>* ssc = reinterpret_cast<WaveSrcCell<T>*>(wimpsmem);

	int ib = blks[blockIdx.x];
	T delta = calcres(T(XParam.delta), XBlock.level[ib]);
	T ybo = T(XParam.yo + XBlock.yo[ib]);
	int bw = XParam.blkwidth;
	int p = threadIdx.x;
	int nf = ic.nfreq;
	bool fx = WaveSweepSx(sweep) > 0;
	bool fy = WaveSweepSy(sweep) > 0;
	int ndiag = 2 * bw - 1;

	for (int t = 0; t < ndiag + nf - 1; t++)
	{
		for (int j = threadIdx.y; j < nf; j += blockDim.y)
		{
			int d = t - j;
			int q = d - p; // position across the diagonal: the cell is (p, q) in the sweep frame
			if (d >= 0 && d < ndiag && q >= 0 && q < bw)
			{
				int ix = fx ? p : bw - 1 - p;
				int iy = fy ? q : bw - 1 - q;
				WaveSrcCell<T>& sc = ssc[q * bw + p];
				if (j == 0)
				{
					WaveImplicitCellSrc(memloc(ic.halowidth, ic.blkmemwidth, ix, iy, ib), ic, cf, XWave.medium.h, XWave.spec.sigma, XWave.spec.dsigma, XWave.action.N, XWave.kin.k, XWave.medium.uwind, XWave.medium.vwind, sc);
				}
				WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, ybo, iy);
				WaveImplicitFreq(ix, iy, ib, j, qs, ql, invdt, delta, wm, ic, cf, sc, XBlock.LeftBot, XBlock.LeftTop, XBlock.RightBot, XBlock.RightTop, XBlock.BotLeft, XBlock.BotRight, XBlock.TopLeft, XBlock.TopRight, XWave.imp.bslot, XWave.imp.slottype, XWave.imp.Nbf, XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, XWave.spec.costh, XWave.spec.sinth, XWave.medium.h, XWave.medium.u, XWave.medium.v, XWave.medium.dhdx, XWave.medium.dhdy, XWave.medium.dhdt, XWave.medium.dudx, XWave.medium.dudy, XWave.medium.dvdx, XWave.medium.dvdy, XWave.medium.uwind, XWave.medium.vwind, XWave.kin.k, XWave.kin.cg, XWave.kin.dsdd, XWave.action_o.N, XWave.action.N);
			}
		}
		__syncthreads();
	}
}
template __global__ void WaveImplicitLevelGPU<float>(Param XParam, WaveImpCoef<float> ic, WaveSrcCoef<float> cf, int sweep, int qs, int ql, float invdt, int* blks, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveImplicitLevelGPU<double>(Param XParam, WaveImpCoef<double> ic, WaveSrcCoef<double> cf, int sweep, int qs, int ql, double invdt, int* blks, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Convergence check (GPU). See WaveImplicitConvCell. Adds the numbers of wet and converged cells to
 * XWave.imp.convcount[0] and [1] (set to 0 before the launch).
 */
template <class T> __global__ void WaveImplicitConvGPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib = XBlock.active[blockIdx.x];
	int i = memloc(XParam.halowidth, XParam.blkmemwidth, threadIdx.x, threadIdx.y, ib);
	WaveImplicitConvCell(i, XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.specstride, T(XWaveParam.dtheta), T(XWaveParam.wavedepthmin), T(XWaveParam.wavedrel), T(XWaveParam.wavedhabs), XWave.medium.h, XWave.spec.sigma, XWave.spec.dsigma, XWave.action.N, XWave.imp.conv, XWave.imp.Hsold);

	// Number of wet and of converged cells (as WaveConvPercent): block counts, then one atomic per block
	T c = XWave.imp.conv[i];
	int nwet = __syncthreads_count(c >= T(0.0));
	int nconv = __syncthreads_count(c > T(0.5));
	if (threadIdx.x == 0 && threadIdx.y == 0)
	{
		atomicAdd(&XWave.imp.convcount[0], nwet);
		atomicAdd(&XWave.imp.convcount[1], nconv);
	}
}
template __global__ void WaveImplicitConvGPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveImplicitConvGPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Boundary values on the faces of the slots of one wave boundary segment (GPU). gridDim = number of slots, blockDim = blkwidth.
 */
template <class T> __global__ void WaveImplicitBndGPU(Param XParam, WaveParam XWaveParam, int slot0, int type, bool interpmaps, T Hs, T Tp, T Dir, T Dspr, T gamma, T m0n, T Dsumn, TexSetP texHs, TexSetP texTp, TexSetP texDir, TexSetP texDspr, T bndfac, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int sl = slot0 + blockIdx.x;
	int tx = threadIdx.x;
	if (interpmaps)
	{
		int ib = XWave.imp.slotblk[sl];
		int side = XWave.imp.slotside[sl];
		T delta = calcres(T(XParam.dx), XBlock.level[ib]);
		int ix = (side < 2) ? ((side == 0) ? -1 : XParam.blkwidth) : tx;
		int iy = (side < 2) ? tx : ((side == 2) ? -1 : XParam.blkwidth);
		T xx = T(XParam.xo) + XBlock.xo[ib] + ix * delta;
		T yy = T(XParam.yo) + XBlock.yo[ib] + iy * delta;
		Hs = interpDyn2BUQ(xx, yy, texHs);
		Tp = interpDyn2BUQ(xx, yy, texTp);
		Dir = interpDyn2BUQ(xx, yy, texDir);
		Dspr = interpDyn2BUQ(xx, yy, texDspr);
		m0n = T(-1.0);
	}
	WaveImplicitBndFace(XParam.blkwidth, sl, tx, type, Hs, Tp, Dir, Dspr, gamma, m0n, Dsumn, bndfac, XWaveParam.nspec, XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.dirsector, T(XWaveParam.dtheta), XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, XWave.imp.Nbf);
}
template __global__ void WaveImplicitBndGPU<float>(Param XParam, WaveParam XWaveParam, int slot0, int type, bool interpmaps, float Hs, float Tp, float Dir, float Dspr, float gamma, float m0n, float Dsumn, TexSetP texHs, TexSetP texTp, TexSetP texDir, TexSetP texDspr, float bndfac, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveImplicitBndGPU<double>(Param XParam, WaveParam XWaveParam, int slot0, int type, bool interpmaps, double Hs, double Tp, double Dir, double Dspr, double gamma, double m0n, double Dsumn, TexSetP texHs, TexSetP texTp, TexSetP texDir, TexSetP texDspr, double bndfac, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Boundary values (incoming action density on the boundary faces) at a given time (GPU).
 */
template <class T> void WaveImplicitBndAllGPU(Param XParam, WaveParam XWaveParam, double time, const Forcing<float>& XForcing, BlockP<T> XBlock, WaveModel<T> XWave)
{
	T bndfac = T(WaveBndTaper(XParam, XWaveParam, time));
	dim3 blockDimB(XParam.blkwidth, 1, 1);
	for (int iseg = 0; iseg < XForcing.wavebndseg.size(); iseg++)
	{
		const wavebndsegment& seg = XForcing.wavebndseg[iseg];
		int nsl = XWave.imp.segslot[iseg + 1] - XWave.imp.segslot[iseg];
		if (seg.type != 2 || nsl <= 0)
		{
			continue;
		}
		double Hs = 0.0, Tp = 10.0, Dir = 0.0, Dspr = 30.0, gamma = XWaveParam.gammajsp;
		bool interpmaps = seg.on && !seg.uniform;
		T m0n = T(-1.0), Dsumn = T(-1.0);
		if (!interpmaps)
		{
			WaveBndValues(seg, time, XWaveParam.gammajsp, Hs, Tp, Dir, Dspr, gamma);
			WaveJonswapNorm(XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.dirsector, T(XWaveParam.dtheta), XWave.spec_h.sigma, XWave.spec_h.dsigma, XWave.spec_h.theta, T(Tp), T(Dir), T(Dspr), T(gamma), m0n, Dsumn);
		}
		dim3 gridDimB(nsl, 1, 1);
		WaveImplicitBndGPU <<< gridDimB, blockDimB, 0 >>> (XParam, XWaveParam, XWave.imp.segslot[iseg], seg.type, interpmaps, T(Hs), T(Tp), T(Dir), T(Dspr), T(gamma), m0n, Dsumn, seg.Hs.GPU, seg.Tp.GPU, seg.Dir.GPU, seg.Dspr.GPU, bndfac, XBlock, XWave);
	}
	CUDA_CHECK(cudaDeviceSynchronize());
}
template void WaveImplicitBndAllGPU<float>(Param XParam, WaveParam XWaveParam, double time, const Forcing<float>& XForcing, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveImplicitBndAllGPU<double>(Param XParam, WaveParam XWaveParam, double time, const Forcing<float>& XForcing, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Implicit solver (GPU). Same algorithm as WaveImplicitCPU.
 */
template <class T> int WaveImplicitGPU(Param XParam, WaveParam XWaveParam, double tadv, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave, double& convpct)
{
	int bw = XParam.blkwidth;
	int nspec = XWaveParam.nspec;
	T invdt = (XWaveParam.wavestationary || tadv <= 0.0) ? T(0.0) : T(1.0 / tadv);
	dim3 blockDim(bw, bw, 1);
	dim3 gridDim(XParam.nblk, 1, 1);

	CUDA_CHECK(cudaMemcpy(XWave.action_o.N, XWave.action.N, size_t(nspec) * size_t(XWaveParam.specstride) * sizeof(T), cudaMemcpyDeviceToDevice));

	WaveImpCoef<T> ic = WaveImpCoefMake<T>(XParam, XWaveParam);
	WaveSrcCoef<T> cf = WaveSrcCoefMake<T>(XParam, XWaveParam);

	// Boundary values
	WaveImplicitBndAllGPU(XParam, XWaveParam, time, XForcing, XModel.blocks, XWave);

	// Convergence: the numbers of wet and converged cells are counted on the GPU (2 integers copied back)
	auto convcheck = [&]() {
		CUDA_CHECK(cudaMemset(XWave.imp.convcount, 0, 2 * sizeof(int)));
		WaveImplicitConvGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, XModel.blocks, XWave);
		CUDA_CHECK(cudaGetLastError());
		int cnt[2];
		CUDA_CHECK(cudaMemcpy(cnt, XWave.imp.convcount, 2 * sizeof(int), cudaMemcpyDeviceToHost));
		return (cnt[0] > 0) ? 100.0 * double(cnt[1]) / double(cnt[0]) : 100.0;
	};
	convcheck();

	// Level kernel: blkwidth threads along the cell diagonal x R frequency rows, R chosen per level from its number of
	// blocks and the number of multiprocessors (WaveImplicitLevelRows)
	int dev = 0, nsm = 1;
	CUDA_CHECK(cudaGetDevice(&dev));
	CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
	const char* rowsenv = getenv("BG_WAVEIMP_ROWS");
	int forcedrows = (rowsenv != nullptr) ? atoi(rowsenv) : 0;
	size_t smemL = size_t(bw) * size_t(bw) * sizeof(WaveSrcCell<T>);

	int it;
	convpct = 0.0;
	for (it = 1; it <= XWaveParam.wavemaxiter; it++)
	{
		for (int s = 0; s < 4; s++)
		{
			if (XWaveParam.qlen[s] <= 0)
			{
				continue;
			}
			for (int l = 0; l < XWave.imp.nlevels[s]; l++)
			{
				int l0 = XWave.imp.levelstart[s][l];
				int nbl = XWave.imp.levelstart[s][l + 1] - l0;

				// Halo of the blocks of the level (bins of the sweep quadrant only)
				int nqb = XWaveParam.nfreq * XWaveParam.qlen[s];
				Param XParamL = XParam;
				XParamL.nblk = nbl * nqb;
				BlockP<T> XBlockL = XWave.vblocks;
				XBlockL.active = XWave.imp.vorder[s] + size_t(l0) * nqb;
				fillHaloGPU(XParamL, XBlockL, XWave.action.N);

				dim3 gridDimL(nbl, 1, 1);
				dim3 blockDimL(bw, WaveImplicitLevelRows(nbl, nsm, bw, XWaveParam.nfreq, forcedrows), 1);
				WaveImplicitLevelGPU <<< gridDimL, blockDimL, smemL >>> (XParam, ic, cf, s, XWaveParam.qstart[s], XWaveParam.qlen[s], invdt, XWave.imp.order[s] + l0, XModel.blocks, XWave);
			}
		}
		CUDA_CHECK(cudaGetLastError());
		convpct = convcheck();
		if (convpct >= XWaveParam.wavenpnts)
		{
			break;
		}
	}
	return utils::min(it, XWaveParam.wavemaxiter);
}
template int WaveImplicitGPU<float>(Param XParam, WaveParam XWaveParam, double tadv, double time, Forcing<float> XForcing, Model<float> XModel, WaveModel<float> XWave, double& convpct);
template int WaveImplicitGPU<double>(Param XParam, WaveParam XWaveParam, double tadv, double time, Forcing<float> XForcing, Model<double> XModel, WaveModel<double> XWave, double& convpct);
