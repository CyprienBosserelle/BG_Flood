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

#include "WaveGPU.h"
#include "WaveGroup.h"
#include "WaveSource.h"


/**
 * @brief Fill the halo of every spectral bin of the action density (GPU).
 *
 * Each spectral bin has the same layout as a flow variable so the flow halo function (fillHaloGPU) is reused.
 */
template <class T> void fillHaloWaveGPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveSpectrumP<T> XAction)
{
	for (int ispec = 0; ispec < XWaveParam.nspec; ispec++)
	{
		fillHaloGPU(XParam, XBlock, XAction.N + specloc(XWaveParam.specstride, ispec, 0));
	}
}
template void fillHaloWaveGPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, WaveSpectrumP<float> XAction);
template void fillHaloWaveGPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, WaveSpectrumP<double> XAction);


/**
 * @brief Explicit update N = alpha*N_o + (1-alpha)*(N + dt*dN) (GPU). See WaveUpdateCell.
 */
template <class T> __global__ void UpdateWaveActionGPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, T dt, T alpha, WaveModel<T> XWave)
{
	unsigned int ix = threadIdx.x;
	unsigned int iy = threadIdx.y;
	unsigned int ibl = blockIdx.x;
	unsigned int ib = XBlock.active[ibl];

	int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);

	WaveUpdateCell(i, dt, alpha, XWaveParam.nspec, XWaveParam.specstride, T(XWaveParam.wavedepthmin), XWave.medium.h, XWave.action_o.N, XWave.adv.dN, XWave.action.N);
}
template __global__ void UpdateWaveActionGPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, float dt, float alpha, WaveModel<float> XWave);
template __global__ void UpdateWaveActionGPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, double dt, double alpha, WaveModel<double> XWave);


/**
 * @brief Update the medium seen by the wave model (interior cells) (GPU). See WaveMediumCell.
 */
template <class T> __global__ void WaveMediumGPU(Param XParam, WaveParam XWaveParam, T invtadv, BlockP<T> XBlock, EvolvingP<T> XEv, T* zb, WaveModel<T> XWave)
{
	unsigned int ix = threadIdx.x;
	unsigned int iy = threadIdx.y;
	unsigned int ibl = blockIdx.x;
	unsigned int ib = XBlock.active[ibl];

	int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);

	WaveMediumCell(i, invtadv, XWaveParam.wavewaterlevel, XParam.zsinit, T(XWaveParam.wavedepthmin), XWaveParam.wavecurrent, XEv.h, XEv.u, XEv.v, zb, XWave.medium.h, XWave.medium.ho, XWave.medium.dhdt, XWave.medium.u, XWave.medium.v);
}
template __global__ void WaveMediumGPU<float>(Param XParam, WaveParam XWaveParam, float invtadv, BlockP<float> XBlock, EvolvingP<float> XEv, float* zb, WaveModel<float> XWave);
template __global__ void WaveMediumGPU<double>(Param XParam, WaveParam XWaveParam, double invtadv, BlockP<double> XBlock, EvolvingP<double> XEv, double* zb, WaveModel<double> XWave);


/**
 * @brief Wave number and group velocity in all the cells of the blocks including the halo (GPU).
 * Launched with blockDim = (blkmemwidth, blkmemwidth). See WaveKinCell.
 */
template <class T> __global__ void WaveKinGPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave)
{
	unsigned int ix = threadIdx.x;
	unsigned int iy = threadIdx.y;
	unsigned int ibl = blockIdx.x;
	unsigned int ib = XBlock.active[ibl];

	int i = ix + iy * XParam.blkmemwidth + ib * XParam.blksize;

	WaveKinCell(i, XWaveParam.nfreq, XWaveParam.specstride, T(XParam.g), XWave.medium.h, XWave.spec.sigma, XWave.kin.k, XWave.kin.cg, XWave.kin.dsdd);
}
template __global__ void WaveKinGPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveKinGPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Neighbour of block ib along one edge, at position t (0 to blkwidth-1) along that edge.
 * side: 0 left, 1 right, 2 bottom, 3 top. Each half of an edge can have a different neighbour (finer neighbours).
 */
template <class T> __device__ __forceinline__ int WaveEdgeNeighbour(const BlockP<T>& XBlock, int ib, int side, int t, int bw)
{
	bool lo = t < (bw / 2);
	if (side == 0) return lo ? XBlock.LeftBot[ib] : XBlock.LeftTop[ib];
	if (side == 1) return lo ? XBlock.RightBot[ib] : XBlock.RightTop[ib];
	if (side == 2) return lo ? XBlock.BotLeft[ib] : XBlock.BotRight[ib];
	return lo ? XBlock.TopLeft[ib] : XBlock.TopRight[ib];
}

/**
 * @brief True if the flux through this edge face is set from outside the block after WaveFluxEdgeGPU: domain boundary
 * (neighbour is the block itself, wave boundary conditions) or finer neighbour (refinement flux correction,
 * HaloFluxGPULRnew / HaloFluxGPUBTnew). These faces are read from XWave.work.Fx/Fy by WaveGeoFluxDivGPU.
 */
__device__ __forceinline__ bool WaveEdgeIsSet(int nbr, int ib, const int* level)
{
	return nbr == ib || level[nbr] > level[ib];
}

/**
 * @brief Action density fluxes through the block edges that are needed outside the block, for a batch of bins (GPU).
 * Launched on the virtual blocks (gridDim = nblk*nbins, see InitWaveVirtualBlocks) with blockDim = (blkwidth, 4):
 * threadIdx.y = 0/1: left/right edge (Fx at ix = 0 / blkwidth), 2/3: bottom/top edge (Fy at iy = 0 / blkwidth).
 *
 * Only two kinds of edge faces are calculated here and stored in XWave.work.Fx/Fy (the other threads return at once):
 * - faces set from outside the block afterwards (WaveEdgeIsSet: domain boundary or finer neighbour): stored so the faces
 *   not overwritten by the boundary conditions keep their upwind value;
 * - faces of a fine block next to a coarser block: read by the coarse block in the refinement flux correction.
 * All the other edge faces (same level neighbour, the usual case) are calculated directly in WaveGeoFluxDivGPU, as are
 * the interior faces. The vertical edges are read column-wise (uncoalesced), so computing every edge here was slow.
 */
template <class T> __global__ void WaveFluxEdgeGPU(Param XParam, WaveParam XWaveParam, int ispec0, BlockP<T> XBlock, BlockP<T> vblocks, WaveModel<T> XWave)
{
	int t = threadIdx.x;
	int side = threadIdx.y;
	int bw = XParam.blkwidth;
	int ibv = vblocks.active[blockIdx.x];
	int ib = ibv % XParam.nblkmem;
	int j = ibv / XParam.nblkmem;

	int nbr = WaveEdgeNeighbour(XBlock, ib, side, t, bw);
	if (nbr != ib && XBlock.level[nbr] == XBlock.level[ib])
	{
		return; // same level neighbour: calculated in WaveGeoFluxDivGPU
	}

	T delta = calcres(T(XParam.delta), XBlock.level[ib]);
	if (side < 2)
	{
		WaveFluxXCell((side == 0) ? 0 : bw, t, ib, ispec0 + j, j * XWaveParam.specstride, XParam.halowidth, XParam.blkmemwidth, XWaveParam.ndir, XWaveParam.specstride, XWaveParam.wavesolver, T(XWaveParam.wavedepthmin), delta, XWave.spec.costh, XWave.medium.h, XWave.medium.u, XWave.kin.cg, XWave.action.N, XWave.work.dNdx, XWave.work.Fx);
	}
	else
	{
		WaveFluxYCell(t, (side == 2) ? 0 : bw, ib, ispec0 + j, j * XWaveParam.specstride, XParam.halowidth, XParam.blkmemwidth, XWaveParam.ndir, XWaveParam.specstride, XWaveParam.wavesolver, T(XWaveParam.wavedepthmin), delta, XWave.spec.sinth, XWave.medium.h, XWave.medium.v, XWave.kin.cg, XWave.action.N, XWave.work.dNdy, XWave.work.Fy);
	}
}
template __global__ void WaveFluxEdgeGPU<float>(Param XParam, WaveParam XWaveParam, int ispec0, BlockP<float> XBlock, BlockP<float> vblocks, WaveModel<float> XWave);
template __global__ void WaveFluxEdgeGPU<double>(Param XParam, WaveParam XWaveParam, int ispec0, BlockP<double> XBlock, BlockP<double> vblocks, WaveModel<double> XWave);


/**
 * @brief Wave boundary conditions on one side of one segment for a batch of spectral bins (GPU). Wave equivalent of bndFluxGPUSide.
 * Launched with gridDim = (side.nblk, nbins) and blockDim = blkwidth. See WavebndFaceCell.
 * For spatially varying segments the bulk parameters are interpolated from the forcing maps (textures) at each face.
 */
template <class T> __global__ void WavebndFluxGPU(Param XParam, WaveParam XWaveParam, bndsegmentside side, int type, bool interpmaps, T Hs, T Tp, T Dir, T Dspr, T gamma, T m0n, T Dsumn, TexSetP texHs, TexSetP texTp, TexSetP texDir, TexSetP texDspr, T bndfac, int ispec0, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ibl = blockIdx.x;
	int j = blockIdx.y;
	int tx = threadIdx.x;
	int ib = side.blk_g[ibl];

	if (interpmaps)
	{
		T delta = calcres(T(XParam.dx), XBlock.level[ib]);
		int ix = (side.isright == 0) ? tx : ((side.isright < 0) ? 0 : XParam.blkwidth);
		int iy = (side.isright == 0) ? ((side.istop < 0) ? 0 : XParam.blkwidth) : tx;
		T xx = T(XParam.xo) + XBlock.xo[ib] + ix * delta;
		T yy = T(XParam.yo) + XBlock.yo[ib] + iy * delta;
		Hs = interpDyn2BUQ(xx, yy, texHs);
		Tp = interpDyn2BUQ(xx, yy, texTp);
		Dir = interpDyn2BUQ(xx, yy, texDir);
		Dspr = interpDyn2BUQ(xx, yy, texDspr);
		m0n = T(-1.0); // the JONSWAP normalisation is calculated for each face
	}

	int idir = (ispec0 + j) % XWaveParam.ndir;
	T Ngrp = (type == 3) ? T(side.Nbnd_g[(ibl * XParam.blkwidth + tx) * XWaveParam.ndir + idir]) : T(0.0);
	// neighbours of the two halves of this side (see WaveBndSideNeighbours)
	const int* nbrlo = (side.isright == 0) ? ((side.istop < 0) ? XBlock.BotLeft : XBlock.TopLeft) : ((side.isright < 0) ? XBlock.LeftBot : XBlock.RightBot);
	const int* nbrhi = (side.isright == 0) ? ((side.istop < 0) ? XBlock.BotRight : XBlock.TopRight) : ((side.isright < 0) ? XBlock.LeftTop : XBlock.RightTop);
	WavebndFaceCell(side.isright, side.istop, ib, tx, ispec0 + j, j * XWaveParam.specstride, type, Hs, Tp, Dir, Dspr, gamma, m0n, Dsumn, Ngrp, bndfac,
		XParam.halowidth, XParam.blkmemwidth, XParam.blkwidth, XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.specstride, XWaveParam.dirsector, T(XWaveParam.dtheta), T(XWaveParam.wavedepthmin),
		nbrlo, nbrhi, XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, XWave.spec.costh, XWave.spec.sinth, XWave.medium.h, XWave.medium.u, XWave.medium.v, XWave.kin.cg, XWave.action.N, XWave.work.Fx, XWave.work.Fy);
}
template __global__ void WavebndFluxGPU<float>(Param XParam, WaveParam XWaveParam, bndsegmentside side, int type, bool interpmaps, float Hs, float Tp, float Dir, float Dspr, float gamma, float m0n, float Dsumn, TexSetP texHs, TexSetP texTp, TexSetP texDir, TexSetP texDspr, float bndfac, int ispec0, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WavebndFluxGPU<double>(Param XParam, WaveParam XWaveParam, bndsegmentside side, int type, bool interpmaps, double Hs, double Tp, double Dir, double Dspr, double gamma, double m0n, double Dsumn, TexSetP texHs, TexSetP texTp, TexSetP texDir, TexSetP texDspr, double bndfac, int ispec0, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Wave boundary conditions for one segment and a batch of spectral bins (GPU). Wave equivalent of FlowbndFlux.
 */
template <class T> void WavebndFluxGPUseg(Param XParam, WaveParam XWaveParam, const wavebndsegment& seg, double time, T bndfac, int ispec0, int nbins, BlockP<T> XBlock, WaveModel<T> XWave)
{
	double Hs = 0.0, Tp = 10.0, Dir = 0.0, Dspr = 30.0, gamma = XWaveParam.gammajsp;
	if (seg.type == 2 && seg.on && seg.uniform)
	{
		WaveBndValues(seg, time, XWaveParam.gammajsp, Hs, Tp, Dir, Dspr, gamma);
	}
	bool interpmaps = (seg.type == 2 && seg.on && !seg.uniform);
	if (seg.type == 3)
	{
		WaveGroupUpdate(seg.grp, time); // also copies the boundary values to the GPU
	}

	// JONSWAP normalisation for a uniform segment (calculated once here on the host)
	T m0n = T(-1.0), Dsumn = T(-1.0);
	if (seg.type == 2 && !interpmaps)
	{
		// XWave.spec holds device pointers: use the host copy of the spectral grid
		WaveJonswapNorm(XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.dirsector, T(XWaveParam.dtheta), XWave.spec_h.sigma, XWave.spec_h.dsigma, XWave.spec_h.theta, T(Tp), T(Dir), T(Dspr), T(gamma), m0n, Dsumn);
	}

	dim3 blockDim(XParam.blkwidth, 1, 1);
	const bndsegmentside* sides[4] = { &seg.left, &seg.right, &seg.top, &seg.bot };
	for (int is = 0; is < 4; is++)
	{
		if (sides[is]->nblk > 0)
		{
			dim3 gridDim(sides[is]->nblk, nbins, 1);
			WavebndFluxGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, *sides[is], seg.type, interpmaps, T(Hs), T(Tp), T(Dir), T(Dspr), T(gamma), m0n, Dsumn, seg.Hs.GPU, seg.Tp.GPU, seg.Dir.GPU, seg.Dspr.GPU, bndfac, ispec0, XBlock, XWave);
		}
	}
}
template void WavebndFluxGPUseg<float>(Param XParam, WaveParam XWaveParam, const wavebndsegment& seg, double time, float bndfac, int ispec0, int nbins, BlockP<float> XBlock, WaveModel<float> XWave);
template void WavebndFluxGPUseg<double>(Param XParam, WaveParam XWaveParam, const wavebndsegment& seg, double time, double bndfac, int ispec0, int nbins, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Geographic propagation of a batch of spectral bins in one kernel (GPU): fluxes through the interior faces
 * and divergence, dN = -(Fx[right] - Fx[left] + Fy[top] - Fy[bottom]) / delta, with the metric terms of a spherical
 * grid (see WaveGeoDiv).
 *
 * Launched on the virtual blocks with blockDim = (blkwidth, blkwidth) and (2 * blkwidth * (blkwidth + 1)) values of
 * dynamic shared memory. Each thread calculates the left and bottom faces of its cell into shared memory (instead of
 * writing them to XWave.work.Fx/Fy and reading them back in a separate divergence kernel); the last column / row also
 * calculate the right / top edge. Edge faces that are set from outside the block (domain boundary, finer neighbour)
 * are read from XWave.work.Fx/Fy, where WaveFluxEdgeGPU, the boundary conditions and the refinement flux correction
 * have put them. The result is identical to WaveFluxXCell / WaveFluxYCell followed by WaveGeoDivCell (CPU version).
 *
 * This is the first term written to dN at each stage (no reset of dN is needed); WaveSpecPropGPU then adds its terms.
 */
template <class T> __global__ void WaveGeoFluxDivGPU(Param XParam, WaveParam XWaveParam, int ispec0, BlockP<T> XBlock, BlockP<T> vblocks, WaveModel<T> XWave)
{
	extern __shared__ unsigned char wavegeosmem[];
	const int bw = XParam.blkwidth;
	T* sFx = reinterpret_cast<T*>(wavegeosmem); // bw rows of (bw + 1) x faces
	T* sFy = sFx + bw * (bw + 1);               // (bw + 1) rows of bw y faces

	int ix = threadIdx.x;
	int iy = threadIdx.y;
	int ibv = vblocks.active[blockIdx.x];
	int ib = ibv % XParam.nblkmem;
	int j = ibv / XParam.nblkmem;

	const int hw = XParam.halowidth;
	const int mw = XParam.blkmemwidth;
	const int stride = XWaveParam.specstride;
	const int ispec = ispec0 + j;
	const int woff = j * stride;
	const T hmin = T(XWaveParam.wavedepthmin);
	T delta = calcres(T(XParam.delta), XBlock.level[ib]);

	// x faces: left face of this cell, plus the right edge for the last column. Edge faces set from outside the block
	// (domain boundary, finer neighbour: see WaveEdgeIsSet) are read from Fx, the others are calculated here.
	int rx = iy * (bw + 1);
	if (ix == 0 && WaveEdgeIsSet(WaveEdgeNeighbour(XBlock, ib, 0, iy, bw), ib, XBlock.level))
	{
		sFx[rx] = XWave.work.Fx[memloc(hw, mw, 0, iy, ib) + woff];
	}
	else
	{
		sFx[rx + ix] = WaveFluxXFace(ix, iy, ib, ispec, woff, hw, mw, XWaveParam.ndir, stride, XWaveParam.wavesolver, hmin, delta, XWave.spec.costh, XWave.medium.h, XWave.medium.u, XWave.kin.cg, XWave.action.N, XWave.work.dNdx);
	}
	if (ix == bw - 1)
	{
		sFx[rx + bw] = WaveEdgeIsSet(WaveEdgeNeighbour(XBlock, ib, 1, iy, bw), ib, XBlock.level) ? XWave.work.Fx[memloc(hw, mw, bw, iy, ib) + woff]
			: WaveFluxXFace(bw, iy, ib, ispec, woff, hw, mw, XWaveParam.ndir, stride, XWaveParam.wavesolver, hmin, delta, XWave.spec.costh, XWave.medium.h, XWave.medium.u, XWave.kin.cg, XWave.action.N, XWave.work.dNdx);
	}

	// y faces: bottom face of this cell, plus the top edge for the last row (same rule for the edge faces)
	if (iy == 0 && WaveEdgeIsSet(WaveEdgeNeighbour(XBlock, ib, 2, ix, bw), ib, XBlock.level))
	{
		sFy[ix] = XWave.work.Fy[memloc(hw, mw, ix, 0, ib) + woff];
	}
	else
	{
		sFy[iy * bw + ix] = WaveFluxYFace(ix, iy, ib, ispec, woff, hw, mw, XWaveParam.ndir, stride, XWaveParam.wavesolver, hmin, delta, XWave.spec.sinth, XWave.medium.h, XWave.medium.v, XWave.kin.cg, XWave.action.N, XWave.work.dNdy);
	}
	if (iy == bw - 1)
	{
		sFy[bw * bw + ix] = WaveEdgeIsSet(WaveEdgeNeighbour(XBlock, ib, 3, ix, bw), ib, XBlock.level) ? XWave.work.Fy[memloc(hw, mw, ix, bw, ib) + woff]
			: WaveFluxYFace(ix, bw, ib, ispec, woff, hw, mw, XWaveParam.ndir, stride, XWaveParam.wavesolver, hmin, delta, XWave.spec.sinth, XWave.medium.h, XWave.medium.v, XWave.kin.cg, XWave.action.N, XWave.work.dNdy);
	}

	__syncthreads();

	int i = memloc(hw, mw, ix, iy, ib);
	WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, T(XParam.yo + XBlock.yo[ib]), iy);
	XWave.adv.dN[specloc(stride, ispec, i)] = WaveGeoDiv(sFx[rx + ix], sFx[rx + ix + 1], sFy[iy * bw + ix], sFy[(iy + 1) * bw + ix], delta, wm);
}
template __global__ void WaveGeoFluxDivGPU<float>(Param XParam, WaveParam XWaveParam, int ispec0, BlockP<float> XBlock, BlockP<float> vblocks, WaveModel<float> XWave);
template __global__ void WaveGeoFluxDivGPU<double>(Param XParam, WaveParam XWaveParam, int ispec0, BlockP<double> XBlock, BlockP<double> vblocks, WaveModel<double> XWave);


/**
 * @brief Spectral propagation (refraction and frequency shift) (GPU). One thread per cell. See WaveSpecPropCell.
 */
// __launch_bounds__: launched with 16x16 threads (blkwidth = 16); asking for 4 blocks per SM caps the registers at 64
// (72 without it, i.e. only 3 blocks per SM). This kernel waits on memory latency, so more resident warps help.
template <class T> __global__ void __launch_bounds__(256, 4) WaveSpecPropGPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave)
{
	unsigned int ix = threadIdx.x;
	unsigned int iy = threadIdx.y;
	unsigned int ibl = blockIdx.x;
	unsigned int ib = XBlock.active[ibl];

	int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);

	WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), calcres(T(XParam.delta), XBlock.level[ib]), T(XParam.yo + XBlock.yo[ib]), int(iy));

	WaveSpecPropCell(i, dt, XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.specstride, XWaveParam.wavesolver, XWaveParam.refraction, XWaveParam.freqshift, XWaveParam.dirsector, T(XWaveParam.wavetheta), T(XWaveParam.dtheta), T(XWaveParam.ctmax), T(XWaveParam.wavedepthmin), wm.tanr,
		XWave.spec.costh, XWave.spec.sinth, XWave.spec.dsigma, XWave.medium.h, XWave.medium.u, XWave.medium.v, XWave.medium.dhdx, XWave.medium.dhdy, XWave.medium.dhdt, XWave.medium.dudx, XWave.medium.dudy, XWave.medium.dvdx, XWave.medium.dvdy, XWave.kin.k, XWave.kin.cg, XWave.kin.dsdd, XWave.action.N, XWave.adv.dN);
}
template __global__ void __launch_bounds__(256, 4) WaveSpecPropGPU<float>(Param XParam, WaveParam XWaveParam, float dt, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void __launch_bounds__(256, 4) WaveSpecPropGPU<double>(Param XParam, WaveParam XWaveParam, double dt, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Calculate the bulk wave parameters and radiation stresses (GPU). Uses the same cell function as the CPU version.
 */
template <class T> __global__ void CalcWaveBulkGPU(Param XParam, WaveParam XWaveParam, WaveSrcCoef<T> cf, BlockP<T> XBlock, EvolvingP<T> XEv, T* zb, WaveModel<T> XWave)
{
	unsigned int halowidth = XParam.halowidth;
	unsigned int blkmemwidth = blockDim.x + halowidth * 2;
	unsigned int ix = threadIdx.x;
	unsigned int iy = threadIdx.y;
	unsigned int ibl = blockIdx.x;
	unsigned int ib = XBlock.active[ibl];

	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);

	T h = WaveDepth(i, XWaveParam.wavewaterlevel, XParam.zsinit, XEv.h, zb);
	CalcWaveBulkCell(i, h, XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.specstride, T(XParam.g), T(XParam.rho), T(XWaveParam.dtheta), T(XWaveParam.wavedepthmin),
		XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.costh, XWave.spec.sinth, XWave.action.N, XWave.kin.k, XWave.kin.cg,
		XWave.bulk.Hs, XWave.bulk.Tm01, XWave.bulk.Tm02, XWave.bulk.Tp, XWave.bulk.Tmm10, XWave.bulk.Dp, XWave.bulk.Dir, XWave.bulk.Dspr, XWave.bulk.km, XWave.bulk.Urms,
		XWave.force.Sxx, XWave.force.Sxy, XWave.force.Syy);

	// Dissipation diagnostics (Dbr, Dwc, Dfr) and fraction of breaking waves (Qb)
	if (WaveAnySource(cf))
	{
		WaveSourceDiagCell(i, cf, XWave.medium.h, XWave.spec.sigma, XWave.spec.dsigma, XWave.action.N, XWave.kin.k, XWave.medium.uwind, XWave.medium.vwind, XWave.dissip.Dbr, XWave.dissip.Dwc, XWave.dissip.Dfr, XWave.bulk.Qb);
	}
}
template __global__ void CalcWaveBulkGPU<float>(Param XParam, WaveParam XWaveParam, WaveSrcCoef<float> cf, BlockP<float> XBlock, EvolvingP<float> XEv, float* zb, WaveModel<float> XWave);
template __global__ void CalcWaveBulkGPU<double>(Param XParam, WaveParam XWaveParam, WaveSrcCoef<double> cf, BlockP<double> XBlock, EvolvingP<double> XEv, double* zb, WaveModel<double> XWave);


/**
 * @brief Calculate the maximum stable wave time step in each cell (GPU). Uses the same cell function as the CPU version.
 */
template <class T> __global__ void CalcWavedtGPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, EvolvingP<T> XEv, T* zb, WaveModel<T> XWave)
{
	unsigned int halowidth = XParam.halowidth;
	unsigned int blkmemwidth = blockDim.x + halowidth * 2;
	unsigned int ix = threadIdx.x;
	unsigned int iy = threadIdx.y;
	unsigned int ibl = blockIdx.x;
	unsigned int ib = XBlock.active[ibl];

	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);

	T h = WaveDepth(i, XWaveParam.wavewaterlevel, XParam.zsinit, XEv.h, zb);
	WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), calcres(T(XParam.delta), XBlock.level[ib]), T(XParam.yo + XBlock.yo[ib]), int(iy));
	XWave.time.dtmax[i] = CalcWavedtCell(i, XBlock.level[ib], h, T(XParam.delta), wm.cm, T(XParam.g), T(XWaveParam.wavedepthmin), T(XWaveParam.waveCFL), XWaveParam.wavecurrent, XEv.u, XEv.v, XWave.spec.sigma);
}
template __global__ void CalcWavedtGPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, EvolvingP<float> XEv, float* zb, WaveModel<float> XWave);
template __global__ void CalcWavedtGPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, EvolvingP<double> XEv, double* zb, WaveModel<double> XWave);


/**
 * @brief Calculate the maximum stable wave time step over the whole domain on the GPU.
 *
 * The per cell time step is stored in XWave.time.dtmax and reduced using the flow GPU reduction (CalctimestepGPU).
 *
 * @return Maximum wave time step (s)
 */
template <class T> double CalcWavedtmaxGPU(Param XParam, WaveParam XWaveParam, Model<T> XModel, WaveModel<T> XWave)
{
	if (XWaveParam.wavedt > 0.0)
	{
		return XWaveParam.wavedt;
	}

	dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
	dim3 gridDim(XParam.nblk, 1, 1);

	CalcWavedtGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, XModel.blocks, XModel.evolv, XModel.zb, XWave);
	CUDA_CHECK(cudaDeviceSynchronize());

	Loop<T> XLoopdummy = WaveDummyLoop<T>();
	return double(CalctimestepGPU(XParam, XLoopdummy, XModel.blocks, XWave.time));
}
template double CalcWavedtmaxGPU<float>(Param XParam, WaveParam XWaveParam, Model<float> XModel, WaveModel<float> XWave);
template double CalcWavedtmaxGPU<double>(Param XParam, WaveParam XWaveParam, Model<double> XModel, WaveModel<double> XWave);


/**
 * @brief Wave force on the flow (GPU kernel). See WaveForceCell.
 */
template <class T> __global__ void WaveForceKernelGPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib = XBlock.active[blockIdx.x];
	T delta = calcres(T(XParam.delta), XBlock.level[ib]);
	WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, T(XParam.yo + XBlock.yo[ib]), int(threadIdx.y));
	WaveForceCell(int(threadIdx.x), int(threadIdx.y), ib, XParam.halowidth, XParam.blkmemwidth, delta, wm, T(XWaveParam.wavedepthmin), XWave.medium.h, XWave.force.Sxx, XWave.force.Sxy, XWave.force.Syy, XWave.force.Fx, XWave.force.Fy);
}
template __global__ void WaveForceKernelGPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveForceKernelGPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, WaveModel<double> XWave);

/**
 * @brief Wave force on the flow from the radiation stresses (GPU). The radiation stresses must be up to date.
 */
template <class T> void WaveForceGPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave)
{
	dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
	dim3 gridDim(XParam.nblk, 1, 1);
	fillHaloGPU(XParam, XBlock, XWave.force.Sxx);
	fillHaloGPU(XParam, XBlock, XWave.force.Sxy);
	fillHaloGPU(XParam, XBlock, XWave.force.Syy);
	WaveForceKernelGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, XBlock, XWave);
	CUDA_CHECK(cudaGetLastError());
}
template void WaveForceGPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveForceGPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Convert the x gradients of the medium to a spherical grid (GPU). See WaveMetricGradCell.
 */
template <class T> __global__ void WaveMetricGradGPU(Param XParam, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib = XBlock.active[blockIdx.x];
	WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), calcres(T(XParam.delta), XBlock.level[ib]), T(XParam.yo + XBlock.yo[ib]), int(threadIdx.y));
	WaveMetricGradCell(memloc(XParam.halowidth, XParam.blkmemwidth, int(threadIdx.x), int(threadIdx.y), ib), wm.cm, XWave.medium.dhdx, XWave.medium.dudx, XWave.medium.dvdx);
}
template __global__ void WaveMetricGradGPU<float>(Param XParam, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveMetricGradGPU<double>(Param XParam, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Prepare the medium (depth, currents and gradients) and the kinematics (k, cg) for the wave model (GPU).
 * See WavePrepCPU.
 */
template <class T> void WavePrepGPU(Param XParam, WaveParam XWaveParam, double tadv, Model<T> XModel, WaveModel<T> XWave)
{
	dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
	dim3 blockDimFull(XParam.blkmemwidth, XParam.blkmemwidth, 1);
	dim3 gridDim(XParam.nblk, 1, 1);

	T invtadv = (tadv > 0.0) ? T(1.0 / tadv) : T(0.0);

	WaveMediumGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, invtadv, XModel.blocks, XModel.evolv, XModel.zb, XWave);
	CUDA_CHECK(cudaGetLastError());

	fillHaloGPU(XParam, XModel.blocks, XWave.medium.h);
	fillHaloGPU(XParam, XModel.blocks, XWave.medium.u);
	fillHaloGPU(XParam, XModel.blocks, XWave.medium.v);
	CUDA_CHECK(cudaGetLastError());

	gradient <<< gridDim, blockDim, 0 >>> (XParam.halowidth, XModel.blocks.active, XModel.blocks.level, (T)XParam.theta, (T)XParam.delta, XWave.medium.h, XWave.medium.dhdx, XWave.medium.dhdy);
	gradient <<< gridDim, blockDim, 0 >>> (XParam.halowidth, XModel.blocks.active, XModel.blocks.level, (T)XParam.theta, (T)XParam.delta, XWave.medium.u, XWave.medium.dudx, XWave.medium.dudy);
	gradient <<< gridDim, blockDim, 0 >>> (XParam.halowidth, XModel.blocks.active, XModel.blocks.level, (T)XParam.theta, (T)XParam.delta, XWave.medium.v, XWave.medium.dvdx, XWave.medium.dvdy);
	CUDA_CHECK(cudaGetLastError());

	// Spherical grid: the gradient functions use the cell size at the equator
	if (XParam.spherical)
	{
		WaveMetricGradGPU <<< gridDim, blockDim, 0 >>> (XParam, XModel.blocks, XWave);
		CUDA_CHECK(cudaGetLastError());
	}

	WaveKinGPU <<< gridDim, blockDimFull, 0 >>> (XParam, XWaveParam, XModel.blocks, XWave);
	CUDA_CHECK(cudaGetLastError());
}
template void WavePrepGPU<float>(Param XParam, WaveParam XWaveParam, double tadv, Model<float> XModel, WaveModel<float> XWave);
template void WavePrepGPU<double>(Param XParam, WaveParam XWaveParam, double tadv, Model<double> XModel, WaveModel<double> XWave);


/**
 * @brief Geographic propagation (GPU), by batches of nchunk spectral bins. See WaveGeoPropCPU for the steps.
 *
 * Each step processes the whole batch in one call / kernel launch using the virtual blocks (XWave.vblocks),
 * so the number of kernel launches per wave step is divided by nchunk compared to a bin by bin loop.
 * All the kernels are launched on the default stream, so they run in order without host synchronisation.
 *
 * @param XParamN Light copy of XParam with theta = wavetheta (used for the limited gradients of N)
 */
template <class T> void WaveGeoPropGPU(Param XParam, Param XParamN, WaveParam XWaveParam, const std::vector<wavebndsegment>& segs, double time, T bndfac, BlockP<T> XBlock, WaveModel<T> XWave)
{
	dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
	dim3 blockDimEdge(XParam.blkwidth, 4, 1);
	size_t geosmem = size_t(2 * XParam.blkwidth * (XParam.blkwidth + 1)) * sizeof(T);

	int stride = XWaveParam.specstride;
	Param XParamV = XParam;
	Param XParamNV = XParamN;

	for (int ispec0 = 0; ispec0 < XWaveParam.nspec; ispec0 += XWaveParam.nchunk)
	{
		int nbins = utils::min(XWaveParam.nchunk, XWaveParam.nspec - ispec0);
		T* Nchunk = XWave.action.N + specloc(stride, ispec0, 0);
		XParamV.nblk = XParam.nblk * nbins;
		XParamNV.nblk = XParam.nblk * nbins;
		dim3 gridDimV(XParamV.nblk, 1, 1);

		fillHaloGPU(XParamV, XWave.vblocks, Nchunk);

		if (XWaveParam.wavesolver == 2)
		{
			gradient <<< gridDimV, blockDim, 0 >>> (XParam.halowidth, XWave.vblocks.active, XWave.vblocks.level, (T)XWaveParam.wavetheta, (T)XParam.delta, Nchunk, XWave.work.dNdx, XWave.work.dNdy);
			gradientHaloGPU(XParamNV, XWave.vblocks, Nchunk, XWave.work.dNdx, XWave.work.dNdy);
		}

		// Fluxes through the block edges needed outside the block (boundaries, refinement); all others are in WaveGeoFluxDivGPU
		WaveFluxEdgeGPU <<< gridDimV, blockDimEdge, 0 >>> (XParam, XWaveParam, ispec0, XBlock, XWave.vblocks, XWave);

		// Boundary conditions: overwrite the fluxes through the faces on the domain boundary
		for (int iseg = 0; iseg < segs.size(); iseg++)
		{
			WavebndFluxGPUseg(XParam, XWaveParam, segs[iseg], time, bndfac, ispec0, nbins, XBlock, XWave);
		}

		// Refinement: edge fluxes of coarse blocks next to finer blocks from the fine fluxes (conservation)
		fillHaloLeftRightGPUnew(XParamV, XWave.vblocks, 0, XWave.work.Fx);
		fillHaloBotTopGPUnew(XParamV, XWave.vblocks, 0, XWave.work.Fy);

		// Interior fluxes and divergence: sets dN (first term of dN at this stage)
		WaveGeoFluxDivGPU <<< gridDimV, blockDim, geosmem >>> (XParam, XWaveParam, ispec0, XBlock, XWave.vblocks, XWave);
	}
	CUDA_CHECK(cudaGetLastError());
}
template void WaveGeoPropGPU<float>(Param XParam, Param XParamN, WaveParam XWaveParam, const std::vector<wavebndsegment>& segs, double time, float bndfac, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveGeoPropGPU<double>(Param XParam, Param XParamN, WaveParam XWaveParam, const std::vector<wavebndsegment>& segs, double time, double bndfac, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Right hand side of the action balance equation dN = L(N) (GPU): propagation (+ sources, to be implemented).
 */
template <class T> void WaveRHSGPU(Param XParam, Param XParamN, WaveParam XWaveParam, T dt, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave)
{
	T bndfac = T(WaveBndTaper(XParam, XWaveParam, time));

	dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
	dim3 gridDim(XParam.nblk, 1, 1);

	// Geographic propagation (sets dN, no reset needed)
	WaveGeoPropGPU(XParam, XParamN, XWaveParam, XForcing.wavebndseg, time, bndfac, XModel.blocks, XWave);

	// Spectral propagation
	WaveSpecPropGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, dt, XModel.blocks, XWave);
	CUDA_CHECK(cudaGetLastError());

	// Source terms
	// TODO
}
template void WaveRHSGPU<float>(Param XParam, Param XParamN, WaveParam XWaveParam, float dt, double time, Forcing<float> XForcing, Model<float> XModel, WaveModel<float> XWave);
template void WaveRHSGPU<double>(Param XParam, Param XParamN, WaveParam XWaveParam, double dt, double time, Forcing<float> XForcing, Model<double> XModel, WaveModel<double> XWave);


/**
 * @brief Main GPU wave solver: advance the action density by one explicit wave time step dt.
 *
 * This is the wave equivalent of FlowGPU. See WaveCPU for the description of the time integration.
 *
 * @tparam T Data type (float or double)
 * @param XParam Light copy of the flow model parameters (see WaveLightParam)
 * @param XWaveParam Wave model parameters
 * @param dt Wave time step (s)
 * @param time Wave model time at the start of the step (s), used for the boundary conditions
 * @param dobulk Calculate the bulk parameters at the end of the step
 * @param XForcing Forcing (wind is used by the wave model)
 * @param XModel Flow model GPU structure (mesh, bathy, water depth and currents)
 * @param XWave Wave model GPU structure
 */
template <class T> void WaveGPU(Param XParam, WaveParam XWaveParam, T dt, double time, bool dobulk, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave)
{
	dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
	dim3 gridDim(XParam.nblk, 1, 1);

	Param XParamN = WaveLightParam(XParam, XWaveParam.wavetheta);

	//============================================
	// Keep a copy of the action density at the start of the step
	CUDA_CHECK(cudaMemcpy(XWave.action_o.N, XWave.action.N, size_t(XWaveParam.nspec) * size_t(XWaveParam.specstride) * sizeof(T), cudaMemcpyDeviceToDevice));

	//============================================
	// First stage (forward Euler)
	WaveRHSGPU(XParam, XParamN, XWaveParam, dt, time, XForcing, XModel, XWave);
	UpdateWaveActionGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, XModel.blocks, dt, T(0.0), XWave);
	CUDA_CHECK(cudaGetLastError());

	//============================================
	// Second stage (Heun / SSP-RK2)
	if (XWaveParam.wavesolver == 2)
	{
		WaveRHSGPU(XParam, XParamN, XWaveParam, dt, time + double(dt), XForcing, XModel, XWave);
		UpdateWaveActionGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, XModel.blocks, dt, T(0.5), XWave);
		CUDA_CHECK(cudaGetLastError());
	}

	//============================================
	// Bulk parameters and radiation stresses
	// Source terms (operator splitting: sinks implicit, wind growth explicit)
	WaveSrcCoef<T> cf = WaveSrcCoefMake<T>(XParam, XWaveParam);
	if (WaveAnySource(cf))
	{
		WaveSourceStepGPU <<< gridDim, blockDim, 0 >>> (XParam, cf, dt, XModel.blocks, XWave);
		CUDA_CHECK(cudaGetLastError());
	}

	if (dobulk)
	{
		CalcWaveBulkGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, cf, XModel.blocks, XModel.evolv, XModel.zb, XWave);
		CUDA_CHECK(cudaGetLastError());
		if (XWaveParam.roller)
		{
			WaveRollerGPU(XParam, XWaveParam, dt, XModel.blocks, XWave);
		}
		CUDA_CHECK(cudaGetLastError());
	}

	//============================================
	// Wave forces on the flow (Fx, Fy) from radiation stress gradients
	if (dobulk && XParam.flowmodel && XWaveParam.waveflowcoupling)
	{
		WaveForceGPU(XParam, XWaveParam, XModel.blocks, XWave);
	}
}
template void WaveGPU<float>(Param XParam, WaveParam XWaveParam, float dt, double time, bool dobulk, Forcing<float> XForcing, Model<float> XModel, WaveModel<float> XWave);
template void WaveGPU<double>(Param XParam, WaveParam XWaveParam, double dt, double time, bool dobulk, Forcing<float> XForcing, Model<double> XModel, WaveModel<double> XWave);
