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

#include "WaveCPU.h"
#include "WaveGroup.h"
#include "WaveSource.h"

/*
* The __host__ __device__ cell functions used by the loops below (and by the GPU kernels in WaveGPU.cu) are defined in
* WaveCell.cuh so that they can be inlined in the kernels of the other .cu files (see the note at the top of that file).
*/

/**
 * @brief Create a dummy Loop structure so the flow time step reduction (CalctimestepGPU) can be reused
 * without its output time and 1.5*dtmax clamping.
 */
template <class T> Loop<T> WaveDummyLoop()
{
	Loop<T> XLoop;
	XLoop.totaltime = 0.0;
	XLoop.nextoutputtime = 0.0;
	XLoop.dtmax = std::numeric_limits<double>::max();
	return XLoop;
}
template Loop<float> WaveDummyLoop<float>();
template Loop<double> WaveDummyLoop<double>();


/**
 * @brief Calculate the maximum stable wave time step over the whole domain on the CPU.
 *
 * If the user prescribed a wave time step (wavedt > 0) it is used instead.
 * The per cell time step is stored in XWave.time.dtmax and reduced using the flow reduction function (timestepreductionCPU).
 *
 * @return Maximum wave time step (s)
 */
template <class T> double CalcWavedtmaxCPU(Param XParam, WaveParam XWaveParam, Model<T> XModel, WaveModel<T> XWave)
{
	if (XWaveParam.wavedt > 0.0)
	{
		return XWaveParam.wavedt;
	}

	int ib;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XModel.blocks.active[ibl];
		T delta = calcres(T(XParam.delta), XModel.blocks.level[ib]);
		T ybo = T(XParam.yo + XModel.blocks.yo[ib]);
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, ybo, iy);
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);
				T h = WaveDepth(i, XWaveParam.wavewaterlevel, XParam.zsinit, XModel.evolv.h, XModel.zb);
				XWave.time.dtmax[i] = CalcWavedtCell(i, XModel.blocks.level[ib], h, T(XParam.delta), wm.cm, T(XParam.g), T(XWaveParam.wavedepthmin), T(XWaveParam.waveCFL), XWaveParam.wavecurrent, XModel.evolv.u, XModel.evolv.v, XWave.spec.sigma);
			}
		}
	}

	Loop<T> XLoopdummy = WaveDummyLoop<T>();
	return double(timestepreductionCPU(XParam, XLoopdummy, XModel.blocks, XWave.time));
}
template double CalcWavedtmaxCPU<float>(Param XParam, WaveParam XWaveParam, Model<float> XModel, WaveModel<float> XWave);
template double CalcWavedtmaxCPU<double>(Param XParam, WaveParam XWaveParam, Model<double> XModel, WaveModel<double> XWave);


/**
 * @brief Time step for the main loop when the flow model is turned off (wave only simulation).
 *
 * Uses the maximum stable wave time step (XWave.clock.dtmax) and adjusts it so that the next output time is reached exactly
 * (same approach as CalctimestepCPU for the flow).
 *
 * @return Main loop time step (s)
 */
template <class T> double CalcWavetimestep(Param XParam, Loop<T> XLoop, WaveModel<T> XWave)
{
	double dt = XWave.clock.dtmax;

	double remain = XLoop.nextoutputtime - XLoop.totaltime;
	if (remain > 0.0 && ceil(remain / dt) > 0.0)
	{
		dt = remain / ceil(remain / dt);
	}
	// Don't overshoot the end of the simulation
	if ((XParam.endtime - XLoop.totaltime) > 0.0 && dt > (XParam.endtime - XLoop.totaltime))
	{
		dt = XParam.endtime - XLoop.totaltime;
	}
	return dt;
}
template double CalcWavetimestep<float>(Param XParam, Loop<float> XLoop, WaveModel<float> XWave);
template double CalcWavetimestep<double>(Param XParam, Loop<double> XLoop, WaveModel<double> XWave);


/**
 * @brief Make a light copy of the flow parameters for the wave model.
 *
 * Param is passed by value to (nearly) all the block functions (halo, gradients, ...) and holds strings and vectors
 * (output variables, time series, zones...) that are deep copied each time. The wave model calls these functions for each
 * spectral bin so the copies become very expensive (on the CPU). This light copy keeps all the numerical parameters
 * and drops the containers that are not needed by the mesh functions.
 *
 * @param XParam Flow model parameters
 * @param theta Slope limiter parameter to use in the copy (used by the gradient functions)
 * @return Light copy of XParam
 */
Param WaveLightParam(Param XParam, double theta)
{
	Param P = XParam;
	P.theta = theta;
	P.reftime.clear(); P.reftime.shrink_to_fit();
	P.crs_ref.clear(); P.crs_ref.shrink_to_fit();
	P.hotstartfile.clear(); P.hotstartfile.shrink_to_fit();
	P.outfile.clear(); P.outfile.shrink_to_fit();
	P.AdaptCrit.clear(); P.AdaptCrit.shrink_to_fit();
	P.Adapt_arg1.clear(); P.Adapt_arg2.clear(); P.Adapt_arg3.clear(); P.Adapt_arg4.clear(); P.Adapt_arg5.clear();
	P.Adapt_arg1.shrink_to_fit(); P.Adapt_arg2.shrink_to_fit(); P.Adapt_arg3.shrink_to_fit(); P.Adapt_arg4.shrink_to_fit(); P.Adapt_arg5.shrink_to_fit();
	std::vector<TSoutnode>().swap(P.TSnodesout);
	std::vector<std::string>().swap(P.outvars);
	std::vector<outzoneP>().swap(P.outzone);
	std::vector<std::string>().swap(P.Toutput.inputstr);
	std::vector<double>().swap(P.Toutput.val);
#ifdef USE_CATALYST
	P.vtk_outputfile_root.clear(); P.vtk_outputfile_root.shrink_to_fit();
	P.python_pipeline.clear(); P.python_pipeline.shrink_to_fit();
#endif
	return P;
}


/**
 * @brief Make a light copy of the flow model structure for the wave model.
 *
 * Same reason as WaveLightParam: the block structure (BlockP) holds the output zones (with strings and vectors)
 * and is passed by value to the block functions. The light copy shares all the array pointers with XModel but
 * drops the output containers.
 */
template <class T> Model<T> WaveLightModel(Model<T> XModel)
{
	Model<T> M = XModel;
	std::vector<outzoneB>().swap(M.blocks.outZone);
	std::map<std::string, T*>().swap(M.OutputVarMap);
	std::map<std::string, std::string>().swap(M.Outvarlongname);
	std::map<std::string, std::string>().swap(M.Outvarstdname);
	std::map<std::string, std::string>().swap(M.Outvarunits);
	std::vector<double>().swap(M.OutputT);
	return M;
}
template Model<float> WaveLightModel<float>(Model<float> XModel);
template Model<double> WaveLightModel<double>(Model<double> XModel);

/**
 * @brief Boundary taper factor (0 to 1 over wavebndtaper seconds from the start of the simulation).
 */
double WaveBndTaper(Param XParam, WaveParam XWaveParam, double time)
{
	if (XWaveParam.wavebndtaper <= 0.0)
	{
		return 1.0;
	}
	return utils::min(utils::max((time - XParam.inittime) / XWaveParam.wavebndtaper, 0.0), 1.0);
}

/**
 * @brief Neighbour arrays of the two halves of a boundary side: (BotLeft, BotRight), (TopLeft, TopRight), (LeftBot, LeftTop) or (RightBot, RightTop).
 * Used to pass only the two needed pointers to WavebndFaceCell.
 */
template <class T> void WaveBndSideNeighbours(int isright, int istop, const BlockP<T>& XBlock, const int*& nbrlo, const int*& nbrhi)
{
	if (isright == 0)
	{
		nbrlo = (istop < 0) ? XBlock.BotLeft : XBlock.TopLeft;
		nbrhi = (istop < 0) ? XBlock.BotRight : XBlock.TopRight;
	}
	else
	{
		nbrlo = (isright < 0) ? XBlock.LeftBot : XBlock.RightBot;
		nbrhi = (isright < 0) ? XBlock.LeftTop : XBlock.RightTop;
	}
}
template void WaveBndSideNeighbours<float>(int isright, int istop, const BlockP<float>& XBlock, const int*& nbrlo, const int*& nbrhi);
template void WaveBndSideNeighbours<double>(int isright, int istop, const BlockP<double>& XBlock, const int*& nbrlo, const int*& nbrhi);


/**
 * @brief Bulk wave parameters of a spatially uniform wave boundary segment at a given time (linear interpolation in time).
 * The direction is interpolated as a vector to avoid the 0/360 discontinuity. Outside the time range of the file the
 * first/last values are used. If the file has no gamma column, gammadefault (gammajsp) is used.
 */
void WaveBndValues(const wavebndsegment& seg, double time, double gammadefault, double& Hs, double& Tp, double& Dir, double& Dspr, double& gamma)
{
	const std::vector<WaveBndIn>& d = seg.data;
	int n = int(d.size());
	int ib = 0;
	double w = 0.0;
	if (n == 1 || time <= d[0].time)
	{
		ib = 0; w = 0.0;
	}
	else if (time >= d[n - 1].time)
	{
		ib = n - 2; w = 1.0;
	}
	else
	{
		while (ib < n - 2 && d[ib + 1].time < time)
		{
			ib++;
		}
		w = (time - d[ib].time) / (d[ib + 1].time - d[ib].time);
	}
	const WaveBndIn& a = d[ib];
	const WaveBndIn& b = d[utils::min(ib + 1, n - 1)];

	Hs = a.Hs + w * (b.Hs - a.Hs);
	Tp = a.Tp + w * (b.Tp - a.Tp);
	Dspr = a.Dspr + w * (b.Dspr - a.Dspr);
	double ga = a.gamma < 0.0 ? gammadefault : a.gamma;
	double gb = b.gamma < 0.0 ? gammadefault : b.gamma;
	gamma = ga + w * (gb - ga);

	double xa = cos(a.Dir * pi / 180.0), ya = sin(a.Dir * pi / 180.0);
	double xb = cos(b.Dir * pi / 180.0), yb = sin(b.Dir * pi / 180.0);
	Dir = atan2(ya + w * (yb - ya), xa + w * (xb - xa)) * 180.0 / pi;
}

//==============================================================================
// CPU functions
//==============================================================================


/**
 * @brief Fill the halo of every spectral bin of the action density (CPU).
 *
 * Each spectral bin has the same layout as a flow variable so the flow halo function (fillHaloC) is reused.
 */
template <class T> void fillHaloWave(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveSpectrumP<T> XAction)
{
	for (int ispec = 0; ispec < XWaveParam.nspec; ispec++)
	{
		fillHaloC(XParam, XBlock, XAction.N + specloc(XWaveParam.specstride, ispec, 0));
	}
}
template void fillHaloWave<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, WaveSpectrumP<float> XAction);
template void fillHaloWave<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, WaveSpectrumP<double> XAction);


/**
 * @brief Prepare the medium (depth, currents and gradients) and the kinematics (k, cg) for the wave model (CPU).
 *
 * Called every time the wave model is advanced (the flow may have changed the water depth and the currents).
 *
 * @param tadv Time since the last call (used to calculate dh/dt), 0 for no time variation
 */
template <class T> void WavePrepCPU(Param XParam, WaveParam XWaveParam, double tadv, Model<T> XModel, WaveModel<T> XWave)
{
	T invtadv = (tadv > 0.0) ? T(1.0 / tadv) : T(0.0);
	int ib;

	// Medium in the interior cells
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XModel.blocks.active[ibl];
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);
				WaveMediumCell(i, invtadv, XWaveParam.wavewaterlevel, XParam.zsinit, T(XWaveParam.wavedepthmin), XWaveParam.wavecurrent, XModel.evolv.h, XModel.evolv.u, XModel.evolv.v, XModel.zb, XWave.medium.h, XWave.medium.ho, XWave.medium.dhdt, XWave.medium.u, XWave.medium.v);
			}
		}
	}

	// Halo (reusing the flow functions)
	fillHaloC(XParam, XModel.blocks, XWave.medium.h);
	fillHaloC(XParam, XModel.blocks, XWave.medium.u);
	fillHaloC(XParam, XModel.blocks, XWave.medium.v);

	// Gradients (reusing the flow functions)
	gradientC(XParam, XModel.blocks, XWave.medium.h, XWave.medium.dhdx, XWave.medium.dhdy);
	gradientC(XParam, XModel.blocks, XWave.medium.u, XWave.medium.dudx, XWave.medium.dudy);
	gradientC(XParam, XModel.blocks, XWave.medium.v, XWave.medium.dvdx, XWave.medium.dvdy);

	// Spherical grid: the gradient functions use the cell size at the equator
	if (XParam.spherical)
	{
		for (int ibl = 0; ibl < XParam.nblk; ibl++)
		{
			ib = XModel.blocks.active[ibl];
			T delta = calcres(T(XParam.delta), XModel.blocks.level[ib]);
			T ybo = T(XParam.yo + XModel.blocks.yo[ib]);
			for (int iy = 0; iy < XParam.blkwidth; iy++)
			{
				WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, ybo, iy);
				for (int ix = 0; ix < XParam.blkwidth; ix++)
				{
					WaveMetricGradCell(memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib), wm.cm, XWave.medium.dhdx, XWave.medium.dudx, XWave.medium.dvdx);
				}
			}
		}
	}

	// Kinematics in all cells including the halo (needed for the face velocities)
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XModel.blocks.active[ibl];
		for (int iy = -XParam.halowidth; iy < XParam.blkwidth + XParam.halowidth; iy++)
		{
			for (int ix = -XParam.halowidth; ix < XParam.blkwidth + XParam.halowidth; ix++)
			{
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);
				WaveKinCell(i, XWaveParam.nfreq, XWaveParam.specstride, T(XParam.g), XWave.medium.h, XWave.spec.sigma, XWave.kin.k, XWave.kin.cg, XWave.kin.dsdd);
			}
		}
	}
}
template void WavePrepCPU<float>(Param XParam, WaveParam XWaveParam, double tadv, Model<float> XModel, WaveModel<float> XWave);
template void WavePrepCPU<double>(Param XParam, WaveParam XWaveParam, double tadv, Model<double> XModel, WaveModel<double> XWave);


/**
 * @brief Geographic propagation (CPU): add -d(cx N)/dx - d(cy N)/dy to dN, by batches of nchunk spectral bins.
 *
 * For each batch, using the virtual blocks (XWave.vblocks, see InitWaveVirtualBlocks) so the flow block functions
 * process all the bins of the batch in a single call:
 * 1. fill the halo of the bins (fillHaloC, as for any flow variable)
 * 2. second order: limited gradients of the bins and their halo (gradientC / gradientHalo, as for the flow)
 * 3. upwind fluxes through the left (ix = 0..blkwidth) and bottom (iy = 0..blkwidth) faces of the cells
 * 3b. boundary conditions: the fluxes through the faces on the domain boundary are overwritten for each wave boundary segment (WavebndFluxCPU)
 * 4. coarse/fine flux correction in the halo (fillHaloLRFluxC / fillHaloBTFluxC, as for the flow fluxes) so the scheme is conservative across resolution changes
 * 5. flux divergence (with the metric terms of a spherical grid, see WaveMetric)
 *
 * @param XParamN Light copy of XParam with theta = wavetheta (used for the limited gradients of N)
 */
template <class T> void WaveGeoPropCPU(Param XParam, Param XParamN, WaveParam XWaveParam, const std::vector<wavebndsegment>& segs, double time, T bndfac, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int bw = XParam.blkwidth;
	int nb = XParam.nblkmem;
	int stride = XWaveParam.specstride;

	Param XParamV = XParam;
	Param XParamNV = XParamN;

	for (int ispec0 = 0; ispec0 < XWaveParam.nspec; ispec0 += XWaveParam.nchunk)
	{
		int nbins = utils::min(XWaveParam.nchunk, XWaveParam.nspec - ispec0);
		T* Nchunk = XWave.action.N + specloc(stride, ispec0, 0);
		XParamV.nblk = XParam.nblk * nbins;
		XParamNV.nblk = XParam.nblk * nbins;

		fillHaloC(XParamV, XWave.vblocks, Nchunk);

		if (XWaveParam.wavesolver == 2)
		{
			gradientC(XParamNV, XWave.vblocks, Nchunk, XWave.work.dNdx, XWave.work.dNdy);
			gradientHalo(XParamNV, XWave.vblocks, Nchunk, XWave.work.dNdx, XWave.work.dNdy);
		}

		for (int ibl = 0; ibl < XParamV.nblk; ibl++)
		{
			int ibv = XWave.vblocks.active[ibl];
			int ib = ibv % nb;
			int j = ibv / nb;
			int ispec = ispec0 + j;
			int woff = j * stride;
			T delta = calcres(T(XParam.delta), XBlock.level[ib]);
			for (int iy = 0; iy < bw; iy++)
			{
				for (int ix = 0; ix < (bw + XParam.halowidth); ix++)
				{
					WaveFluxXCell(ix, iy, ib, ispec, woff, XParam.halowidth, XParam.blkmemwidth, XWaveParam.ndir, stride, XWaveParam.wavesolver, T(XWaveParam.wavedepthmin), delta, XWave.spec.costh, XWave.medium.h, XWave.medium.u, XWave.kin.cg, XWave.action.N, XWave.work.dNdx, XWave.work.Fx);
				}
			}
			for (int iy = 0; iy < (bw + XParam.halowidth); iy++)
			{
				for (int ix = 0; ix < bw; ix++)
				{
					WaveFluxYCell(ix, iy, ib, ispec, woff, XParam.halowidth, XParam.blkmemwidth, XWaveParam.ndir, stride, XWaveParam.wavesolver, T(XWaveParam.wavedepthmin), delta, XWave.spec.sinth, XWave.medium.h, XWave.medium.v, XWave.kin.cg, XWave.action.N, XWave.work.dNdy, XWave.work.Fy);
				}
			}
		}

		// Boundary conditions: overwrite the fluxes through the faces on the domain boundary (as FlowbndFlux for the flow)
		for (int iseg = 0; iseg < segs.size(); iseg++)
		{
			WavebndFluxCPU(XParam, XWaveParam, segs[iseg], time, bndfac, ispec0, nbins, XBlock, XWave);
		}

		fillHaloLRFluxC(XParamV, XWave.vblocks, XWave.work.Fx);
		fillHaloBTFluxC(XParamV, XWave.vblocks, XWave.work.Fy);

		for (int ibl = 0; ibl < XParamV.nblk; ibl++)
		{
			int ibv = XWave.vblocks.active[ibl];
			int ib = ibv % nb;
			int j = ibv / nb;
			T delta = calcres(T(XParam.delta), XBlock.level[ib]);
			T ybo = T(XParam.yo + XBlock.yo[ib]);
			for (int iy = 0; iy < bw; iy++)
			{
				WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, ybo, iy);
				for (int ix = 0; ix < bw; ix++)
				{
					WaveGeoDivCell(ix, iy, ib, ispec0 + j, j * stride, XParam.halowidth, XParam.blkmemwidth, stride, delta, wm, XWave.work.Fx, XWave.work.Fy, XWave.adv.dN);
				}
			}
		}
	}
}
template void WaveGeoPropCPU<float>(Param XParam, Param XParamN, WaveParam XWaveParam, const std::vector<wavebndsegment>& segs, double time, float bndfac, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveGeoPropCPU<double>(Param XParam, Param XParamN, WaveParam XWaveParam, const std::vector<wavebndsegment>& segs, double time, double bndfac, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Wave boundary conditions for one segment and a batch of spectral bins (CPU). Wave equivalent of FlowbndFlux.
 *
 * Uniform segments (text file): the bulk parameters are interpolated in time (WaveBndValues).
 * Spatially varying segments (netcdf file): the bulk parameters are interpolated from the forcing maps at each face (interp2BUQ),
 * once per face for the whole batch.
 *
 * @param ispec0 First spectral bin of the batch
 * @param nbins Number of bins in the batch
 */
template <class T> void WavebndFluxCPU(Param XParam, WaveParam XWaveParam, const wavebndsegment& seg, double time, T bndfac, int ispec0, int nbins, BlockP<T> XBlock, WaveModel<T> XWave)
{
	double Hs = 0.0, Tp = 10.0, Dir = 0.0, Dspr = 30.0, gamma = XWaveParam.gammajsp;
	if (seg.type == 2 && seg.on && seg.uniform)
	{
		WaveBndValues(seg, time, XWaveParam.gammajsp, Hs, Tp, Dir, Dspr, gamma);
	}
	bool interpmaps = (seg.type == 2 && seg.on && !seg.uniform);
	if (seg.type == 3)
	{
		WaveGroupUpdate(seg.grp, time);
	}

	// JONSWAP normalisation: once per call for a uniform segment, at each face for maps
	T m0n = T(-1.0), Dsumn = T(-1.0);
	if (seg.type == 2 && !interpmaps)
	{
		WaveJonswapNorm(XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.dirsector, T(XWaveParam.dtheta), XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, T(Tp), T(Dir), T(Dspr), T(gamma), m0n, Dsumn);
	}

	const bndsegmentside* sides[4] = { &seg.left, &seg.right, &seg.top, &seg.bot };
	for (int is = 0; is < 4; is++)
	{
		const bndsegmentside& side = *sides[is];
		const int* nbrlo;
		const int* nbrhi;
		WaveBndSideNeighbours(side.isright, side.istop, XBlock, nbrlo, nbrhi);
		for (int ibl = 0; ibl < side.nblk; ibl++)
		{
			int ib = side.blk[ibl];
			T delta = calcres(T(XParam.dx), XBlock.level[ib]);
			for (int tx = 0; tx < XParam.blkwidth; tx++)
			{
				if (interpmaps)
				{
					int ix = (side.isright == 0) ? tx : ((side.isright < 0) ? 0 : XParam.blkwidth);
					int iy = (side.isright == 0) ? ((side.istop < 0) ? 0 : XParam.blkwidth) : tx;
					T xx = T(XParam.xo) + XBlock.xo[ib] + ix * delta;
					T yy = T(XParam.yo) + XBlock.yo[ib] + iy * delta;
					Hs = interp2BUQ(xx, yy, seg.Hs);
					Tp = interp2BUQ(xx, yy, seg.Tp);
					Dir = interp2BUQ(xx, yy, seg.Dir);
					Dspr = interp2BUQ(xx, yy, seg.Dspr);
				}
				T m0f = m0n, Dsumf = Dsumn;
				if (interpmaps)
				{
					WaveJonswapNorm(XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.dirsector, T(XWaveParam.dtheta), XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, T(Tp), T(Dir), T(Dspr), T(gamma), m0f, Dsumf);
				}
				for (int j = 0; j < nbins; j++)
				{
					int idir = (ispec0 + j) % XWaveParam.ndir;
					T Ngrp = (seg.type == 3) ? T(side.Nbnd[(size_t(ibl) * XParam.blkwidth + tx) * XWaveParam.ndir + idir]) : T(0.0);
					WavebndFaceCell(side.isright, side.istop, ib, tx, ispec0 + j, j * XWaveParam.specstride, seg.type, T(Hs), T(Tp), T(Dir), T(Dspr), T(gamma), m0f, Dsumf, Ngrp, bndfac, XParam.halowidth, XParam.blkmemwidth, XParam.blkwidth, XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.specstride, XWaveParam.dirsector, T(XWaveParam.dtheta), T(XWaveParam.wavedepthmin), nbrlo, nbrhi, XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, XWave.spec.costh, XWave.spec.sinth, XWave.medium.h, XWave.medium.u, XWave.medium.v, XWave.kin.cg, XWave.action.N, XWave.work.Fx, XWave.work.Fy);
				}
			}
		}
	}
}
template void WavebndFluxCPU<float>(Param XParam, WaveParam XWaveParam, const wavebndsegment& seg, double time, float bndfac, int ispec0, int nbins, BlockP<float> XBlock, WaveModel<float> XWave);
template void WavebndFluxCPU<double>(Param XParam, WaveParam XWaveParam, const wavebndsegment& seg, double time, double bndfac, int ispec0, int nbins, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Spectral propagation (refraction and frequency shift) for all active cells (CPU).
 */
template <class T> void WaveSpecPropCPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XBlock.active[ibl];
		T delta = calcres(T(XParam.delta), XBlock.level[ib]);
		T ybo = T(XParam.yo + XBlock.yo[ib]);
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, ybo, iy);
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);
				WaveSpecPropCell(i, dt, XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.specstride, XWaveParam.wavesolver, XWaveParam.refraction, XWaveParam.freqshift, XWaveParam.dirsector, T(XWaveParam.wavetheta), T(XWaveParam.dtheta), T(XWaveParam.ctmax), T(XWaveParam.wavedepthmin), wm.tanr, XWave.spec.costh, XWave.spec.sinth, XWave.spec.dsigma, XWave.medium.h, XWave.medium.u, XWave.medium.v, XWave.medium.dhdx, XWave.medium.dhdy, XWave.medium.dhdt, XWave.medium.dudx, XWave.medium.dudy, XWave.medium.dvdx, XWave.medium.dvdy, XWave.kin.k, XWave.kin.cg, XWave.kin.dsdd, XWave.action.N, XWave.adv.dN);
			}
		}
	}
}
template void WaveSpecPropCPU<float>(Param XParam, WaveParam XWaveParam, float dt, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveSpecPropCPU<double>(Param XParam, WaveParam XWaveParam, double dt, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Explicit update N = alpha*N_o + (1-alpha)*(N + dt*dN) on the CPU.
 */
template <class T> void UpdateWaveActionCPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, T dt, T alpha, WaveModel<T> XWave)
{
	int ib;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XBlock.active[ibl];
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);
				WaveUpdateCell(i, dt, alpha, XWaveParam.nspec, XWaveParam.specstride, T(XWaveParam.wavedepthmin), XWave.medium.h, XWave.action_o.N, XWave.adv.dN, XWave.action.N);
			}
		}
	}
}
template void UpdateWaveActionCPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, float dt, float alpha, WaveModel<float> XWave);
template void UpdateWaveActionCPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, double dt, double alpha, WaveModel<double> XWave);


/**
 * @brief Calculate the bulk wave parameters and radiation stresses for all active cells on the CPU.
 */
template <class T> void CalcWaveBulkCPU(Param XParam, WaveParam XWaveParam, Model<T> XModel, WaveModel<T> XWave)
{
	WaveSrcCoef<T> cf = WaveSrcCoefMake<T>(XParam, XWaveParam);
	bool dodiag = WaveAnySource(cf);
	int ib;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XModel.blocks.active[ibl];
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);
				T h = WaveDepth(i, XWaveParam.wavewaterlevel, XParam.zsinit, XModel.evolv.h, XModel.zb);
				CalcWaveBulkCell(i, h, XWaveParam.nfreq, XWaveParam.ndir, XWaveParam.specstride, T(XParam.g), T(XParam.rho), T(XWaveParam.dtheta), T(XWaveParam.wavedepthmin),
					XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.costh, XWave.spec.sinth, XWave.action.N, XWave.kin.k, XWave.kin.cg,
					XWave.bulk.Hs, XWave.bulk.Tm01, XWave.bulk.Tm02, XWave.bulk.Tp, XWave.bulk.Tmm10, XWave.bulk.Dp, XWave.bulk.Dir, XWave.bulk.Dspr, XWave.bulk.km, XWave.bulk.Urms,
					XWave.force.Sxx, XWave.force.Sxy, XWave.force.Syy);
				// Dissipation diagnostics (Dbr, Dwc, Dfr) and fraction of breaking waves (Qb)
				if (dodiag)
				{
					WaveSourceDiagCell(i, cf, XWave.medium.h, XWave.spec.sigma, XWave.spec.dsigma, XWave.action.N, XWave.kin.k, XWave.medium.uwind, XWave.medium.vwind, XWave.dissip.Dbr, XWave.dissip.Dwc, XWave.dissip.Dfr, XWave.bulk.Qb);
				}
			}
		}
	}
}
template void CalcWaveBulkCPU<float>(Param XParam, WaveParam XWaveParam, Model<float> XModel, WaveModel<float> XWave);
template void CalcWaveBulkCPU<double>(Param XParam, WaveParam XWaveParam, Model<double> XModel, WaveModel<double> XWave);


/**
 * @brief Wave force on the flow from the radiation stresses (CPU). The radiation stresses must be up to date (bulk parameters).
 */
template <class T> void WaveForceCPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave)
{
	fillHaloC(XParam, XBlock, XWave.force.Sxx);
	fillHaloC(XParam, XBlock, XWave.force.Sxy);
	fillHaloC(XParam, XBlock, XWave.force.Syy);
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		T delta = calcres(T(XParam.delta), XBlock.level[ib]);
		T ybo = T(XParam.yo + XBlock.yo[ib]);
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, ybo, iy);
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				WaveForceCell(ix, iy, ib, XParam.halowidth, XParam.blkmemwidth, delta, wm, T(XWaveParam.wavedepthmin), XWave.medium.h, XWave.force.Sxx, XWave.force.Sxy, XWave.force.Syy, XWave.force.Fx, XWave.force.Fy);
			}
		}
	}
}
template void WaveForceCPU<float>(Param XParam, WaveParam XWaveParam, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveForceCPU<double>(Param XParam, WaveParam XWaveParam, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Right hand side of the action balance equation dN = L(N) (CPU): propagation (+ sources, to be implemented).
 */
template <class T> void WaveRHSCPU(Param XParam, Param XParamN, WaveParam XWaveParam, T dt, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave)
{
	T bndfac = T(WaveBndTaper(XParam, XWaveParam, time));

	// Geographic propagation: dN = -(d(cx N)/dx + d(cy N)/dy) (sets dN, no reset needed)
	WaveGeoPropCPU(XParam, XParamN, XWaveParam, XForcing.wavebndseg, time, bndfac, XModel.blocks, XWave);

	// Spectral propagation: dN -= d(csigma N)/dsigma + d(ctheta N)/dtheta
	WaveSpecPropCPU(XParam, XWaveParam, dt, XModel.blocks, XWave);

	// Source terms: applied after the propagation step (see WaveCPU)
}
template void WaveRHSCPU<float>(Param XParam, Param XParamN, WaveParam XWaveParam, float dt, double time, Forcing<float> XForcing, Model<float> XModel, WaveModel<float> XWave);
template void WaveRHSCPU<double>(Param XParam, Param XParamN, WaveParam XWaveParam, double dt, double time, Forcing<float> XForcing, Model<double> XModel, WaveModel<double> XWave);


/**
 * @brief Main CPU wave solver: advance the action density by one explicit wave time step dt.
 *
 * This is the wave equivalent of FlowCPU. The medium (depth, currents, k, cg) must have been prepared (WavePrepCPU).
 * - wavesolver = 1: first order upwind in space, forward Euler in time
 * - wavesolver = 2: second order upwind (MUSCL with limiter) in space, Heun (SSP-RK2) in time:
 *       N* = N^n + dt L(N^n) ;  N^{n+1} = 0.5 N^n + 0.5 (N* + dt L(N*))
 * Then the source terms are applied (operator splitting, see WaveSourceStepCell) and the bulk parameters and
 * radiation stresses are updated.
 *
 * @tparam T Data type (float or double)
 * @param XParam Light copy of the flow model parameters (see WaveLightParam)
 * @param XWaveParam Wave model parameters
 * @param dt Wave time step (s)
 * @param time Wave model time at the start of the step (s), used for the boundary conditions
 * @param dobulk Calculate the bulk parameters at the end of the step
 * @param XForcing Forcing (wind is used by the wave model)
 * @param XModel Flow model (mesh, bathy, water depth and currents)
 * @param XWave Wave model
 */
template <class T> void WaveCPU(Param XParam, WaveParam XWaveParam, T dt, double time, bool dobulk, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave)
{
	Param XParamN = WaveLightParam(XParam, XWaveParam.wavetheta);

	//============================================
	// Keep a copy of the action density at the start of the step
	memcpy(XWave.action_o.N, XWave.action.N, size_t(XWaveParam.nspec) * size_t(XWaveParam.specstride) * sizeof(T));

	//============================================
	// First stage (forward Euler)
	WaveRHSCPU(XParam, XParamN, XWaveParam, dt, time, XForcing, XModel, XWave);
	UpdateWaveActionCPU(XParam, XWaveParam, XModel.blocks, dt, T(0.0), XWave);

	//============================================
	// Second stage (Heun / SSP-RK2)
	if (XWaveParam.wavesolver == 2)
	{
		WaveRHSCPU(XParam, XParamN, XWaveParam, dt, time + double(dt), XForcing, XModel, XWave);
		UpdateWaveActionCPU(XParam, XWaveParam, XModel.blocks, dt, T(0.5), XWave);
	}

	//============================================
	// Source terms (operator splitting: sinks implicit, wind growth explicit)
	if (WaveAnySource<T>(XWaveParam))
	{
		WaveSourceStepCPU(XParam, XWaveParam, dt, XModel.blocks, XWave);
	}

	//============================================
	// Bulk parameters and radiation stresses (only when needed: output or coupling)
	if (dobulk)
	{
		CalcWaveBulkCPU(XParam, XWaveParam, XModel, XWave);
	}

	//============================================
	// Roller energy balance (wavemodel = 3), fed by the breaking dissipation, adds the roller stresses
	if (dobulk && XWaveParam.roller)
	{
		WaveRollerCPU(XParam, XWaveParam, dt, XModel.blocks, XWave);
	}

	//============================================
	// Wave forces on the flow (Fx, Fy) from radiation stress gradients
	if (dobulk && XParam.flowmodel && XWaveParam.waveflowcoupling)
	{
		WaveForceCPU(XParam, XWaveParam, XModel.blocks, XWave);
	}
}
template void WaveCPU<float>(Param XParam, WaveParam XWaveParam, float dt, double time, bool dobulk, Forcing<float> XForcing, Model<float> XModel, WaveModel<float> XWave);
template void WaveCPU<double>(Param XParam, WaveParam XWaveParam, double dt, double time, bool dobulk, Forcing<float> XForcing, Model<double> XModel, WaveModel<double> XWave);
