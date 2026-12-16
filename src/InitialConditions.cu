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


#include "InitialConditions.h"


/**
 * @brief Initializes model parameters, bathymetry, friction, initial conditions, and output variables.
 *
 * Sets up the initial state of the simulation, including bathymetry, friction maps, evolving variables, river forcing, boundary blocks, active cells, and output arrays.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XForcing Forcing data (float)
 * @param XModel Model data
 */
template <class T> void InitialConditions(Param &XParam, Forcing<float> &XForcing, Model<T> &XModel)
{
	//=====================================
	// Initialise Bathy data

	interp2BUQ(XParam, XModel.blocks, XForcing.Bathy, XModel.zb);

	// Set edges
	setedges(XParam, XModel.blocks, XModel.zb);

	
	//=====================================
	// Initialise Friction map

	if (!XForcing.cf.empty())
	{
		interp2BUQ(XParam, XModel.blocks, XForcing.cf, XModel.cf);
	}
	else
	{
		InitArrayBUQ(XParam, XModel.blocks, (T)XParam.cf, XModel.cf);
	}
	// Set edges of friction map
	setedges(XParam, XModel.blocks, XModel.cf);


	

	//=====================================
	// Initial Condition
	
	log("\nInitial condition:");
	// First calculate the initial values for Evolving parameters (i.e. zs, h, u and v)
	initevolv(XParam, XModel.blocks,XForcing, XModel.evolv, XModel.zb);
	CopyArrayBUQ(XParam, XModel.blocks, XModel.evolv, XModel.evolv_o);

	// Initialise the topography slope and halo
	InitzbgradientCPU(XParam, XModel);

	//=====================================
	// Initial forcing
	InitRivers(XParam, XForcing, XModel);

	InitCulverts(XParam, XForcing, XModel);

	//=====================================
	// Initial bndinfo
	//Calcbndblks(XParam, XForcing, XModel.blocks);
	//Findbndblks(XParam, XModel, XForcing);
	Initbndblks(XParam, XForcing, XModel.blocks);


	//=====================================
	// Calculate Active cells
	calcactiveCellCPU(XParam, XModel.blocks, XForcing, XModel.zb);

	//=====================================
	// Initialise the rain losses map

	if (XParam.infiltration)
	{
		if (!XForcing.il.inputfile.empty())
		{
			interp2BUQ(XParam, XModel.blocks, XForcing.il, XModel.il);
		}
		else
		{
			InitArrayBUQ(XParam, XModel.blocks, (T)XParam.il, XModel.il);
		}
		if (!XForcing.cl.inputfile.empty())
		{
			interp2BUQ(XParam, XModel.blocks, XForcing.cl, XModel.cl);
		}
		else
		{
			InitArrayBUQ(XParam, XModel.blocks, (T)XParam.cl, XModel.cl);
		}
		// Set edges of friction map
		setedges(XParam, XModel.blocks, XModel.il);
		setedges(XParam, XModel.blocks, XModel.cl);
		InitArrayBUQ(XParam, XModel.blocks, T(0.0), XModel.hgw);

		// Initialise infiltration to IL where h is already wet
		initinfiltration(XParam, XModel.blocks, XModel.evolv.h, XModel.il, XModel.hgw);
	}

	//=====================================
	// Initialize output variables
	initoutput(XParam, XModel);

	// Initialise Output times' vector
	initOutputTimes(XParam, XModel.OutputT, XModel.blocks);
}
template void InitialConditions<float>(Param &XParam, Forcing<float> &XForcing, Model<float> &XModel);
template void InitialConditions<double>(Param &XParam, Forcing<float> &XForcing, Model<double> &XModel);

/**
 * @brief Initializes bathymetry gradient and halo on CPU.
 *
 * Computes gradients and refines bathymetry for the model blocks on the CPU.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XModel Model data
 */
template <class T> void InitzbgradientCPU(Param XParam, Model<T> XModel)
{
	

	fillHaloC(XParam, XModel.blocks, XModel.zb);
	gradientC(XParam, XModel.blocks, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);
	gradientHalo(XParam, XModel.blocks, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);

	refine_linear(XParam, XModel.blocks, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);
	gradientHalo(XParam, XModel.blocks, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);

	
}
template void InitzbgradientCPU<double>(Param XParam, Model<double> XModel);
template void InitzbgradientCPU<float>(Param XParam, Model<float> XModel);

/**
 * @brief Initializes bathymetry gradient and halo on GPU.
 *
 * Computes gradients and refines bathymetry for the model blocks using CUDA streams and kernels.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XModel Model data
 */
template <class T> void InitzbgradientGPU(Param XParam, Model<T> XModel)
{
	const int num_streams = 4;
	dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
	dim3 gridDim(XParam.nblk, 1, 1);


	cudaStream_t streams[num_streams];


	CUDA_CHECK(cudaStreamCreate(&streams[0]));

	fillHaloGPU(XParam, XModel.blocks, streams[0], XModel.zb);

	cudaStreamDestroy(streams[0]);

	gradient <<< gridDim, blockDim, 0 >>> (XParam.halowidth, XModel.blocks.active, XModel.blocks.level, (T)XParam.theta, (T)XParam.delta, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);
	CUDA_CHECK(cudaDeviceSynchronize());

	gradientHaloGPU(XParam, XModel.blocks, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);

	refine_linearGPU(XParam, XModel.blocks, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);

	gradient <<< gridDim, blockDim, 0 >>> (XParam.halowidth, XModel.blocks.active, XModel.blocks.level, (T)XParam.theta, (T)XParam.delta, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);
	CUDA_CHECK(cudaDeviceSynchronize());

	gradientHaloGPU(XParam, XModel.blocks, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);
}
template void InitzbgradientGPU<double>(Param XParam, Model<double> XModel);
template void InitzbgradientGPU<float>(Param XParam, Model<float> XModel);

/**
 * @brief Initializes output arrays and maps for the simulation.
 *
 * Sets up storage for evolving parameters, output zones, and output files.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XModel Model data
 */
template <class T> void initoutput(Param &XParam, Model<T> &XModel)
{
	

	//FILE* fsSLTS;
	// Initialise all storage involving parameters
	//CopyArrayBUQ(XParam, XModel.blocks, XModel.evolv, XModel.evolv_o);
	if (XParam.outmax)
	{
		CopyArrayBUQ(XParam, XModel.blocks, XModel.evolv, XModel.evmax);
	}
	if (XParam.outmean)
	{
		CopyArrayBUQ(XParam, XModel.blocks, XModel.evolv, XModel.evmean);
	}
	if (XParam.outtwet)
	{
		InitArrayBUQ(XParam, XModel.blocks, T(0.0), XModel.wettime);
	}

	if (XParam.TSnodesout.size() > 0)
	{
		FindTSoutNodes(XParam, XModel.blocks, XModel.bndblk);
	}
	

	//==============================
	// Init. map array
	Initmaparray(XModel);
	// Init. zones for output
	Initoutzone(XParam, XModel.blocks);
	
	//==============================
	// Setup output netcdf file
	//XParam = creatncfileBUQ(XParam, XModel.blocks.active, XModel.blocks.level, XModel.blocks.xo, XModel.blocks.yo);


}

/**
 * @brief Initializes time series output files for specified nodes.
 *
 * Creates and overwrites output files for each node in the time series output list.
 *
 * @param XParam Simulation parameters
 */
void InitTSOutput(Param XParam)
{
	for (int o = 0; o < XParam.TSnodesout.size(); o++)
	{
		FILE* fsSLTS;

		//Overwrite existing files
		fsSLTS = fopen(XParam.TSnodesout[o].outname.c_str(), "w");
		fprintf(fsSLTS, "# x=%f\ty=%f\ti=%d\tj=%d\tblock=%d\t%s\n", XParam.TSnodesout[o].x, XParam.TSnodesout[o].y, XParam.TSnodesout[o].i, XParam.TSnodesout[o].j, XParam.TSnodesout[o].block, XParam.TSnodesout[o].outname.c_str());

		fprintf(fsSLTS, "# time[s]\tzs[m]\th[m]\tu[m/s]\tv[m/s]\n");

		fclose(fsSLTS);
		

	}
}

/**
 * @brief Finds and assigns output nodes to blocks for time series output.
 *
 * Determines which block each output node belongs to and updates the boundary block structure.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param bnd Boundary block structure
 */
template <class T> void FindTSoutNodes(Param& XParam, BlockP<T> XBlock, BndblockP<T> & bnd)
{
	int ib;
	T levdx,x,y,blkxmin,blkxmax,blkymin,blkymax,dxblk;
	bnd.nblkTs = int(XParam.TSnodesout.size());

	AllocateCPU(bnd.nblkTs, 1, bnd.Tsout);

	// Initialise all storage involving parameters
	
	
	for (int o = 0; o < XParam.TSnodesout.size(); o++)
	{


		//find the block where point belongs
		for (int blk = 0; blk < XParam.nblk; blk++)
		{

			ib = XBlock.active[blk];
			levdx = T(calcres(XParam.dx,XBlock.level[ib]));

			x = (T)XParam.TSnodesout[o].x;
			y = (T)XParam.TSnodesout[o].y;

			dxblk = (T)(XParam.blkwidth) * levdx;

			blkxmin = ((T)XParam.xo + XBlock.xo[ib] - T(0.5) * levdx);
			blkymin = ((T)XParam.yo + XBlock.yo[ib] - T(0.5) * levdx);

			blkxmax = (blkxmin + dxblk);
			blkymax = (blkymin + dxblk);


			if (x > blkxmin && x <= blkxmax && y > blkymin && y <= blkymax)
			{
				XParam.TSnodesout[o].block = ib;
				XParam.TSnodesout[o].i = min(max((int)round((XParam.TSnodesout[o].x - (XParam.xo + XBlock.xo[ib])) / levdx), 0), XParam.blkwidth - 1);
				XParam.TSnodesout[o].j = min(max((int)round((XParam.TSnodesout[o].y - (XParam.yo + XBlock.yo[ib])) / levdx), 0), XParam.blkwidth - 1);
				break;
			}
		}
		bnd.Tsout[o] = ib;
	}
	

}
template void FindTSoutNodes<float>(Param& XParam, BlockP<float> XBlock, BndblockP<float>& bnd);
template void FindTSoutNodes<double>(Param& XParam, BlockP<double> XBlock, BndblockP<double>& bnd);



/**
 * @brief Initializes river discharge areas and assigns river information to model blocks.
 *
 * Identifies grid cells affected by river discharge, calculates discharge areas, and sets up river-block relationships.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XForcing Forcing data (float)
 * @param XModel Model data
 */
template <class T> void InitRivers(Param XParam, Forcing<float> &XForcing, Model<T> &XModel)
{
	//========================
	// River discharge

	if (XForcing.rivers.size() > 0)
	{
		//
		double xl, yb, xr, yt, xi,yi ;
		int ib;
		double levdx, levdelta;
		double dischargeArea;
		log("\tInitializing rivers");
		//For each rivers
		for (int Rin = 0; Rin < XForcing.rivers.size(); Rin++)
		{
			dischargeArea = 0.0;
			// find the cells where the river discharge will be applied
			std::vector<int> idis, jdis, blockdis;
			for (int ibl = 0; ibl < XParam.nblk; ibl++)
			{
				ib = XModel.blocks.active[ibl];
				levdx = calcres(XParam.dx, XModel.blocks.level[ib]);
				levdelta = calcres(XParam.delta, XModel.blocks.level[ib]);
				for (int j = 0; j < XParam.blkwidth; j++)
				{
					for (int i = 0; i < XParam.blkwidth; i++)
					{
						//int n = (i + XParam.halowidth) + (j + XParam.halowidth) * XParam.blkmemwidth + ib * XParam.blksize;
						xi = XParam.xo + XModel.blocks.xo[ib] + i * levdx;
						yi = XParam.yo + XModel.blocks.yo[ib] + j * levdx;


						
						xl = xi - 0.5 * levdx;
						yb = yi - 0.5 * levdx;

						xr = xi + 0.5 * levdx;
						yt = yi + 0.5 * levdx;
						// the conditions are that the discharge area as defined by the user have to include at least a model grid node
						// This could be really annoying and there should be a better way to deal wiith this like polygon intersection
						//if (xx >= XForcing.rivers[Rin].xstart && xx <= XForcing.rivers[Rin].xend && yy >= XForcing.rivers[Rin].ystart && yy <= XForcing.rivers[Rin].yend)
						if (OBBdetect(xl, xr, yb, yt, XForcing.rivers[Rin].xstart, XForcing.rivers[Rin].xend, XForcing.rivers[Rin].ystart, XForcing.rivers[Rin].yend))
						{

							// This cell belongs to the river discharge area
							idis.push_back(i);
							jdis.push_back(j);
							blockdis.push_back(ib);
							if (XParam.spherical)
							{
								dischargeArea = dischargeArea + spharea(XParam.Radius, xi, yi, levdx);
							}
							else
							{
								dischargeArea = dischargeArea + levdelta * levdelta;
							}
						}
					}
				}

			}


			
				XForcing.rivers[Rin].i = idis;
				XForcing.rivers[Rin].j = jdis;
				XForcing.rivers[Rin].block = blockdis;
				XForcing.rivers[Rin].disarea = dischargeArea; // That is valid for spherical grids
			

			
		}

		for (auto it = XForcing.rivers.begin(); it != XForcing.rivers.end(); it++)
		{

			if (it->disarea == 0.0)
			{
				log("Warning river outside active model domain found. This river has been removed!\n");
				XForcing.rivers.erase(it--);
			}
		}

		
		//Now identify sort and unique blocks where rivers are being inserted
		std::vector<int> activeRiverBlk;

		for (int Rin = 0; Rin < XForcing.rivers.size(); Rin++)
		{

			activeRiverBlk.insert(std::end(activeRiverBlk), std::begin(XForcing.rivers[Rin].block), std::end(XForcing.rivers[Rin].block));
		}
		std::sort(activeRiverBlk.begin(), activeRiverBlk.end());
		activeRiverBlk.erase(std::unique(activeRiverBlk.begin(), activeRiverBlk.end()), activeRiverBlk.end());
		if (activeRiverBlk.size() > size_t(XModel.bndblk.nblkriver))
		{
			ReallocArray(activeRiverBlk.size(), 1, XModel.bndblk.river);
			XModel.bndblk.nblkriver = int(activeRiverBlk.size());
		}

		

		for (int b = 0; b < activeRiverBlk.size(); b++)
		{
			XModel.bndblk.river[b] = activeRiverBlk[b];
		}

		// Setup the river info

		int nburmax = activeRiverBlk.size();
		int nribmax = 0;
		for (int b = 0; b < activeRiverBlk.size(); b++)
		{
			int bur = activeRiverBlk[b];
			int nriverinblock = 0;
			for (int Rin = 0; Rin < XForcing.rivers.size(); Rin++)
			{
				std::vector<int> uniqblockforriver = XForcing.rivers[Rin].block;

				std::sort(uniqblockforriver.begin(), uniqblockforriver.end());
				uniqblockforriver.erase(std::unique(uniqblockforriver.begin(), uniqblockforriver.end()), uniqblockforriver.end());

				for (int bir = 0; bir < uniqblockforriver.size(); bir++)
				{
					if (uniqblockforriver[bir] == bur)
					{
						nriverinblock = nriverinblock + 1;
					}
				}

			}
			nribmax = max(nribmax, nriverinblock);
		}

		// Allocate Qnow as pinned memory
		AllocateMappedMemCPU(XForcing.rivers.size(), 1, XParam.GPUDEVICE,XModel.bndblk.Riverinfo.qnow);
		AllocateCPU(nribmax, nburmax, XModel.bndblk.Riverinfo.xstart, XModel.bndblk.Riverinfo.xend, XModel.bndblk.Riverinfo.ystart, XModel.bndblk.Riverinfo.yend);
		FillCPU(nribmax, nburmax, T(-1.0), XModel.bndblk.Riverinfo.xstart);
		FillCPU(nribmax, nburmax, T(-1.0), XModel.bndblk.Riverinfo.xend);
		FillCPU(nribmax, nburmax, T(-1.0), XModel.bndblk.Riverinfo.ystart);
		FillCPU(nribmax, nburmax, T(-1.0), XModel.bndblk.Riverinfo.yend);



		// Allocate XXbidir and Xridib
		ReallocArray(nribmax, nburmax, XModel.bndblk.Riverinfo.Xbidir);
		ReallocArray(nribmax, nburmax, XModel.bndblk.Riverinfo.Xridib);

		// Fill them with a flag value 
		FillCPU(nribmax, nburmax, -1, XModel.bndblk.Riverinfo.Xbidir);
		FillCPU(nribmax, nburmax, -1, XModel.bndblk.Riverinfo.Xridib);

		//Xbidir is an array that stores block id where n rivers apply
		//along the row of Xbidir block id is unique. meaning that a block id ith two river injection will appear on two seperate row of Xbidir
		//The number of column (size of row 1) in xbidir is nburmax = length(uniq(blockwith river injected))
		//

		//Xridib is an array that stores River id that a river is injected for the corresponding block id in Xbidir


		XModel.bndblk.Riverinfo.nribmax = nribmax;
		XModel.bndblk.Riverinfo.nburmax = nburmax;

		std::vector<RiverBlk> blocksalreadyin;
		RiverBlk emptyvec;
		for (int iblk = 0; iblk < nribmax; iblk++)
		{

			blocksalreadyin.push_back(emptyvec);
			
		}
		
		//(n, 10)
		// 
		std::vector<int> iriv(nribmax,0);
		for (int Rin = 0; Rin < XForcing.rivers.size(); Rin++)
		{
			std::vector<int> uniqblockforriver = XForcing.rivers[Rin].block;

			std::sort(uniqblockforriver.begin(), uniqblockforriver.end());
			uniqblockforriver.erase(std::unique(uniqblockforriver.begin(), uniqblockforriver.end()), uniqblockforriver.end());

			

			for (int bir = 0; bir < uniqblockforriver.size(); bir++)
			{

				for (int iribm = 0; iribm < nribmax; iribm++)
				{

					if (std::find(blocksalreadyin[iribm].block.begin(), blocksalreadyin[iribm].block.end(), uniqblockforriver[bir]) != blocksalreadyin[iribm].block.end())
					{
						//block found already listed in that line;

						continue;
					}
					else
					{
						//not found;
						// write to the array
						XModel.bndblk.Riverinfo.Xbidir[iriv[iribm] + iribm * nburmax] = uniqblockforriver[bir];
						XModel.bndblk.Riverinfo.Xridib[iriv[iribm] + iribm * nburmax] = Rin;

						iriv[iribm] = iriv[iribm] + 1;

						// add it to the list 
						blocksalreadyin[iribm].block.push_back(uniqblockforriver[bir]);

						

						break;
					}
				}
					
			}

		}
		for (int iribm = 0; iribm < nribmax; iribm++)
		{
			for (int ibur = 0; ibur < nburmax; ibur++)
			{
				int indx = ibur + iribm * nburmax;
				int Rin = XModel.bndblk.Riverinfo.Xridib[indx];
				if (Rin > -1)
				{
					XModel.bndblk.Riverinfo.xstart[indx] = XForcing.rivers[Rin].xstart;
					XModel.bndblk.Riverinfo.xend[indx] = XForcing.rivers[Rin].xend;
					XModel.bndblk.Riverinfo.ystart[indx] = XForcing.rivers[Rin].ystart;
					XModel.bndblk.Riverinfo.yend[indx] = XForcing.rivers[Rin].yend;
				}
			}
		}


		
		
	}


}

template void InitRivers<float>(Param XParam, Forcing<float> &XForcing, Model<float> &XModel);
template void InitRivers<double>(Param XParam, Forcing<float> &XForcing, Model<double> &XModel);


template <class T> void InitCulverts(Param XParam, Forcing<float>& XForcing, Model<T>& XModel)
{
	//========================
	// Culvert set-up

	if (XForcing.culverts.size() > 0)
	{
		//
		double x1,x2,y1,y2,zb1,zb2;
		int ib;
		double levdx, dxblk;
		double blkxmin, blkxmax, blkymin, blkymax;

		log("\tInitializing culverts");
		//For each culvert
		for (int cc = 0; cc < XForcing.culverts.size(); cc++)
		{
			// find the cell where the culvert well / source will be applied

			x1 = (T)XForcing.culverts[cc].x1;
			x2 = (T)XForcing.culverts[cc].x2;
			y1 = (T)XForcing.culverts[cc].y1;
			y2 = (T)XForcing.culverts[cc].y2;


			for (int ibl = 0; ibl < XParam.nblk; ibl++)
			{
				ib = XModel.blocks.active[ibl];
				levdx = calcres(XParam.dx, XModel.blocks.level[ib]);

				dxblk = (T)(XParam.blkwidth) * levdx;

				blkxmin = ((T)XParam.xo + XModel.blocks.xo[ib] - T(0.5) * levdx);
				blkymin = ((T)XParam.yo + XModel.blocks.yo[ib] - T(0.5) * levdx);

				blkxmax = (blkxmin + dxblk);
				blkymax = (blkymin + dxblk);
				

				if (x1 > blkxmin && x1 <= blkxmax && y1 > blkymin && y1 <= blkymax)
				{
					XForcing.culverts[cc].block1 = ib;
					//XForcing.culverts[cc].i1 = i;
					XForcing.culverts[cc].ix1 = min(max((int)round((x1 - (XParam.xo + XModel.blocks.xo[ib])) / levdx), 0), XParam.blkwidth - 1);
					XForcing.culverts[cc].iy1 = min(max((int)round((y1 - (XParam.yo + XModel.blocks.yo[ib])) / levdx), 0), XParam.blkwidth - 1);
					XForcing.culverts[cc].dx1 = levdx;
				}

				if (x2 > blkxmin && x2 <= blkxmax && y2 > blkymin && y2 <= blkymax)
				{
					XForcing.culverts[cc].block2 = ib;
					XForcing.culverts[cc].ix2 = min(max((int)round((x2 - (XParam.xo + XModel.blocks.xo[ib])) / levdx), 0), XParam.blkwidth - 1);
					XForcing.culverts[cc].iy2 = min(max((int)round((y2 - (XParam.yo + XModel.blocks.yo[ib])) / levdx), 0), XParam.blkwidth - 1);
					XForcing.culverts[cc].dx2 = levdx;
				}
			}

			//Calculate the bottom elevation of the culvert
			if (XForcing.culverts[cc].zb1 < -998.0) // i.e. not set by user so use the ground elevation
			{
				XForcing.culverts[cc].zb1 = XModel.zb[memloc(XParam, XForcing.culverts[cc].ix1, XForcing.culverts[cc].iy1, XForcing.culverts[cc].block1)];
			}
			else
			{
				if (XModel.zb[memloc(XParam, XForcing.culverts[cc].ix1, XForcing.culverts[cc].iy1, XForcing.culverts[cc].block1)] > XForcing.culverts[cc].zb1)
				{
					// Make sure ground elevation is at least zb
					XModel.zb[memloc(XParam, XForcing.culverts[cc].ix1, XForcing.culverts[cc].iy1, XForcing.culverts[cc].block1)] = XForcing.culverts[cc].zb1;
				}
			}
			if (XForcing.culverts[cc].zb2 < -998.0) // i.e. not set by user so use the ground elevation
			{
				XForcing.culverts[cc].zb2 = XModel.zb[memloc(XParam, XForcing.culverts[cc].ix2, XForcing.culverts[cc].iy2, XForcing.culverts[cc].block2)];
			}
			else
			{
				if (XModel.zb[memloc(XParam, XForcing.culverts[cc].ix2, XForcing.culverts[cc].iy2, XForcing.culverts[cc].block2)] > XForcing.culverts[cc].zb2)
				{
					// Make sure ground elevation is at least zb
					XModel.zb[memloc(XParam, XForcing.culverts[cc].ix2, XForcing.culverts[cc].iy2, XForcing.culverts[cc].block2)] = XForcing.culverts[cc].zb2;
				}
			}

			//Calculate the length of the culvert
			if (XForcing.culverts[cc].type > 0)
			{
				zb1 = XForcing.culverts[cc].zb1;
				zb2 = XForcing.culverts[cc].zb2;
				XForcing.culverts[cc].length = sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (zb2 - zb1) * (zb2 - zb1));
			}
			//initialise the height if not set (circulare or square culvert)
			if (XForcing.culverts[cc].type > 0)
			{
				if (XForcing.culverts[cc].height == 0.0)
				{
					XForcing.culverts[cc].height = XForcing.culverts[cc].width;
				}
			}
			//Adjust the Discharge coefficient for submerged inlet based on the shape if not user defined
			if (XForcing.culverts[cc].C_d < -998.0)
			{
				if (XForcing.culverts[cc].shape == 1) //circular
				{
					XForcing.culverts[cc].C_d = 1.0;
				}
				if (XForcing.culverts[cc].shape == 0) //rectangular
				{
					XForcing.culverts[cc].C_d = 0.62;
				}
			}
		}

		//Now identify sort and unique blocks where culverts are being inserted
		/*
		std::vector<int> activeCulvertBlk;

		for (int cc = 0; cc < XForcing.culverts.size(); cc++)
		{
			activeCulvertBlk.push_back(XForcing.culverts[cc].block1);
			activeCulvertBlk.push_back(XForcing.culverts[cc].block2);
		}

		std::sort(activeCulvertBlk.begin(), activeCulvertBlk.end());
		activeCulvertBlk.erase(std::unique(activeCulvertBlk.begin(), activeCulvertBlk.end()), activeCulvertBlk.end());
		
		if (activeCulvertBlk.size() > size_t(XModel.bndblk.nblkculvert))
		{
			ReallocArray(activeCulvertBlk.size(), 1, XModel.bndblk.culvert);
			XModel.bndblk.nblkculvert = int(activeCulvertBlk.size());

			ReallocArray(XForcing.culverts.size(), 1, XModel.culvertsF.dq);
			ReallocArray(XForcing.culverts.size(), 1, XModel.culvertsF.h1);
			ReallocArray(XForcing.culverts.size(), 1, XModel.culvertsF.h2);
			ReallocArray(XForcing.culverts.size(), 1, XModel.culvertsF.zs1);
			ReallocArray(XForcing.culverts.size(), 1, XModel.culvertsF.zs2);
		}
		for (int b = 0; b < activeCulvertBlk.size(); b++)
		{
			XModel.bndblk.culvert[b] = activeCulvertBlk[b];
		}
		*/


		//Initialisation of the culvert states variables (and other needed on the GPUs)
		for (int cc = 0; cc < XForcing.culverts.size(); cc++)
		{
			XModel.culvertsF.dq[cc] = 0.0;
			XModel.culvertsF.h1[cc] = 0.0;
			XModel.culvertsF.h2[cc] = 0.0;
			XModel.culvertsF.zs1[cc] = 0.0;
			XModel.culvertsF.zs2[cc] = 0.0;
			XModel.culvertsF.u1[cc] = 0.0;
			XModel.culvertsF.u2[cc] = 0.0;
			XModel.culvertsF.v1[cc] = 0.0;
			XModel.culvertsF.v2[cc] = 0.0;
			XModel.culvertsF.type[cc] = XForcing.culverts[cc].type;
			XModel.culvertsF.Qmax[cc] = XForcing.culverts[cc].Qmax;
			XModel.culvertsF.dx1[cc] = XForcing.culverts[cc].dx1;

			//printf("Culvert_init =%f \n", XModel.culvertsF.h1[0]);
		}
		
	}

}


template void InitCulverts<float>(Param XParam, Forcing<float>& XForcing, Model<float>& XModel);
template void InitCulverts<double>(Param XParam, Forcing<float>& XForcing, Model<double>& XModel);



/**
 * @brief Initializes output variable maps and metadata for the simulation.
 *
 * Sets up output variable names, units, and long names for all tracked quantities in the model.
 *
 * @tparam T Data type
 * @param XModel Model data
 */
template<class T> void Initmaparray(Model<T>& XModel)
{
	//Main Parameters
	XModel.OutputVarMap["zb"] = XModel.zb;
	XModel.Outvarlongname["zb"] = "Ground elevation above datum";
	XModel.Outvarstdname["zb"] = "ground_elevation_above_datum";
	XModel.Outvarunits["zb"] = "m";


	XModel.OutputVarMap["u"] = XModel.evolv.u;
	XModel.Outvarlongname["u"] = "Water velocity in x-direction";// zonal
	XModel.Outvarstdname["u"] = "u_velocity";
	XModel.Outvarunits["u"] = "m s-1";

	XModel.OutputVarMap["v"] = XModel.evolv.v;
	XModel.Outvarlongname["v"] = "Water velocity in y-direction";// meridional
	XModel.Outvarstdname["v"] = "v_velocity";
	XModel.Outvarunits["v"] = "m s-1";

	XModel.OutputVarMap["zs"] = XModel.evolv.zs;
	XModel.Outvarlongname["zs"] = "Water surface elevation above datum";
	XModel.Outvarstdname["zs"] = "water_surface_elevation";
	XModel.Outvarunits["zs"] = "m";

	XModel.OutputVarMap["h"] = XModel.evolv.h;
	XModel.Outvarlongname["h"] = "Water depth";
	XModel.Outvarstdname["h"] = "water_depth";
	XModel.Outvarunits["h"] = "m";

	//Mean Max parameters
	XModel.OutputVarMap["hmean"] = XModel.evmean.h;
	XModel.Outvarlongname["hmean"] = "Mean water depth since last output";
	XModel.Outvarstdname["hmean"] = "mean_water_depth";
	XModel.Outvarunits["hmean"] = "m";

	XModel.OutputVarMap["hmax"] = XModel.evmax.h;
	XModel.Outvarlongname["hmax"] = "Maximum water depth since simulation start";
	XModel.Outvarstdname["hmax"] = "maximum_water_depth";
	XModel.Outvarunits["hmax"] = "m";

	XModel.OutputVarMap["zsmean"] = XModel.evmean.zs;
	XModel.Outvarlongname["zsmean"] = "Mean water elevation above datum since last output";
	XModel.Outvarstdname["zsmean"] = "mean_water_elevation";
	XModel.Outvarunits["zsmean"] = "m";

	XModel.OutputVarMap["zsmax"] = XModel.evmax.zs;
	XModel.Outvarlongname["zsmax"] = "Maximum water elevation above datum since simulation start";
	XModel.Outvarstdname["zsmax"] = "maximum_water_elevation";
	XModel.Outvarunits["zsmax"] = "m";

	XModel.OutputVarMap["umean"] = XModel.evmean.u;
	XModel.Outvarlongname["umean"] = "Mean velocity in x-direction since last output";
	XModel.Outvarstdname["umean"] = "mean_u_velocity";
	XModel.Outvarunits["umean"] = "m s-1";

	XModel.OutputVarMap["umax"] = XModel.evmax.u;
	XModel.Outvarlongname["umax"] = "Maximum velocity in x-direction since simulation start";
	XModel.Outvarstdname["umax"] = "maximum_u_velocity";
	XModel.Outvarunits["umax"] = "m s-1";

	XModel.OutputVarMap["vmean"] = XModel.evmean.v;
	XModel.Outvarlongname["vmean"] = "Mean velocity in y-direction since last output";
	XModel.Outvarstdname["vmean"] = "mean_v_velocity";
	XModel.Outvarunits["vmean"] = "m s-1";

	XModel.OutputVarMap["vmax"] = XModel.evmax.v;
	XModel.Outvarlongname["vmax"] = "Maximum velocity in y-direction since simulation start";
	XModel.Outvarstdname["vmax"] = "maximum_v_velocity";
	XModel.Outvarunits["vmax"] = "m s-1";

	XModel.OutputVarMap["Umean"] = XModel.evmean.U;
	XModel.Outvarlongname["Umean"] = "Mean velocity magnitude since last output";
	XModel.Outvarstdname["Umean"] = "mean_velocity";
	XModel.Outvarunits["Umean"] = "m s-1";

	XModel.OutputVarMap["Umax"] = XModel.evmax.U;
	XModel.Outvarlongname["Umax"] = "Maximum velocity magnitude since simulation start";
	XModel.Outvarstdname["Umax"] = "maximum_velocity";
	XModel.Outvarunits["Umax"] = "m s-1";

	XModel.OutputVarMap["hUmean"] = XModel.evmean.hU;
	XModel.Outvarlongname["hUmean"] = "Mean depth times velocity since last output";
	XModel.Outvarstdname["hUmean"] = "mean_depth_velocity";
	XModel.Outvarunits["hUmean"] = "m2 s-1";

	XModel.OutputVarMap["hUmax"] = XModel.evmax.hU;
	XModel.Outvarlongname["hUmax"] = "Maximum depth times velocity since simulation start";
	XModel.Outvarstdname["hUmax"] = "maximum_depth_velocity";
	XModel.Outvarunits["hUmax"] = "m2 s-1";

	//others

	XModel.OutputVarMap["uo"] = XModel.evolv_o.u;
	XModel.Outvarlongname["uo"] = "Velocity in x-direction from previous half-step";
	XModel.Outvarstdname["uo"] = "previous_u_velocity";
	XModel.Outvarunits["uo"] = "m s-1";

	XModel.OutputVarMap["vo"] = XModel.evolv_o.v;
	XModel.Outvarlongname["vo"] = "Velocity in y-direction from previous half-step";
	XModel.Outvarstdname["vo"] = "previous_v_velocity";
	XModel.Outvarunits["vo"] = "m s-1";

	XModel.OutputVarMap["zso"] = XModel.evolv_o.zs;
	XModel.Outvarlongname["zso"] = "Water elevation above datum from previous half-step";
	XModel.Outvarstdname["zso"] = "previous_water_elevation";
	XModel.Outvarunits["zso"] = "m";

	XModel.OutputVarMap["ho"] = XModel.evolv_o.h;
	XModel.Outvarlongname["ho"] = "Water depth from previous half-step";
	XModel.Outvarstdname["ho"] = "previous_water_depth";
	XModel.Outvarunits["ho"] = "m";

	// Gradients

	XModel.OutputVarMap["dhdx"] = XModel.grad.dhdx;
	XModel.Outvarlongname["dhdx"] = "Water depth gradient in x-direction";
	XModel.Outvarstdname["dhdx"] = "water_depth_gradient_x_direction";
	XModel.Outvarunits["dhdx"] = "m/m";

	XModel.OutputVarMap["dhdy"] = XModel.grad.dhdy;
	XModel.Outvarlongname["dhdy"] = "Water depth gradient in y-direction";
	XModel.Outvarstdname["dhdy"] = "water_depth_gradient_y_direction";
	XModel.Outvarunits["dhdy"] = "m/m";

	XModel.OutputVarMap["dudx"] = XModel.grad.dudx;
	XModel.Outvarlongname["dudx"] = "u-velocity gradient in x-direction";
	XModel.Outvarstdname["dudx"] = "u_velocity_gradient_x_direction";
	XModel.Outvarunits["dudx"] = "m s-1/m";

	XModel.OutputVarMap["dudy"] = XModel.grad.dudy;
	XModel.Outvarlongname["dudy"] = "u-velocity gradient in y-direction";
	XModel.Outvarstdname["dudy"] = "u_velocity_gradient_y_direction";
	XModel.Outvarunits["dudy"] = "m s-1/m";

	XModel.OutputVarMap["dvdx"] = XModel.grad.dvdx;
	XModel.Outvarlongname["dvdx"] = "v-velocity gradient in x-direction";
	XModel.Outvarstdname["dvdx"] = "v_velocity_gradient_x_direction";
	XModel.Outvarunits["dvdx"] = "m s-1/m";

	XModel.OutputVarMap["dvdy"] = XModel.grad.dvdy;
	XModel.Outvarlongname["dvdy"] = "v-velocity gradient in y-direction";
	XModel.Outvarstdname["dvdy"] = "v_velocity_gradient_y_direction";
	XModel.Outvarunits["dvdy"] = "m s-1/m";

	XModel.OutputVarMap["dzsdx"] = XModel.grad.dzsdx;
	XModel.Outvarlongname["dzsdx"] = "Water surface gradient in x-direction";
	XModel.Outvarstdname["dzsdx"] = "water_surface_gradient_x_direction";
	XModel.Outvarunits["dzsdx"] = "m/m";

	XModel.OutputVarMap["dzsdy"] = XModel.grad.dzsdy;
	XModel.Outvarlongname["dzsdy"] = "Water surface gradient in y-direction";
	XModel.Outvarstdname["dzsdy"] = "water_surface_gradient_y_direction";
	XModel.Outvarunits["dzsdy"] = "m/m";

	XModel.OutputVarMap["dzbdx"] = XModel.grad.dzbdx;
	XModel.Outvarlongname["dzbdx"] = "ground elevation gradient in x-direction";
	XModel.Outvarstdname["dzbdx"] = "ground_surface_gradient_x_direction";
	XModel.Outvarunits["dzbdx"] = "m/m";

	XModel.OutputVarMap["dzbdy"] = XModel.grad.dzbdy;
	XModel.Outvarlongname["dzbdy"] = "ground slope in y-direction";
	XModel.Outvarstdname["dzbdy"] = "ground_surface_gradient_y_direction";
	XModel.Outvarunits["dzbdy"] = "m/m";

	//Flux
	XModel.OutputVarMap["Fhu"] = XModel.flux.Fhu;
	XModel.Outvarlongname["Fhu"] = "Fhu flux term in x-direction";
	XModel.Outvarstdname["Fhu"] = "Fh_x_direction";
	XModel.Outvarunits["Fhu"] = "m2 s-1";

	XModel.OutputVarMap["Fhv"] = XModel.flux.Fhv;
	XModel.Outvarlongname["Fhv"] = "Fhv flux term in y-direction";
	XModel.Outvarstdname["Fhv"] = "Fh_y_direction";
	XModel.Outvarunits["Fhv"] = "m2 s-1";

	XModel.OutputVarMap["Fqux"] = XModel.flux.Fqux;
	XModel.Outvarlongname["Fqux"] = "Fqux flux term in x-direction";
	XModel.Outvarstdname["Fqux"] = "Fqu_x_direction";
	XModel.Outvarunits["Fqux"] = "m2 s-1";

	XModel.OutputVarMap["Fqvy"] = XModel.flux.Fqvy;
	XModel.Outvarlongname["Fqvy"] = "Fqvy flux term in y-direction";
	XModel.Outvarstdname["Fqvy"] = "Fqv_y_direction";
	XModel.Outvarunits["Fqvy"] = "m2 s-1";

	XModel.OutputVarMap["Fquy"] = XModel.flux.Fquy;
	XModel.Outvarlongname["Fquy"] = "Fquy flux term in y-direction";
	XModel.Outvarstdname["Fquy"] = "Fqu_y_direction";
	XModel.Outvarunits["Fquy"] = "m2 s-1";

	XModel.OutputVarMap["Fqvx"] = XModel.flux.Fqvx;
	XModel.Outvarlongname["Fqvx"] = "Fqvx flux term in x-direction";
	XModel.Outvarstdname["Fqvx"] = "Fqv_x_direction";
	XModel.Outvarunits["Fqvx"] = "m2 s-1";

	XModel.OutputVarMap["Su"] = XModel.flux.Su;
	XModel.Outvarlongname["Su"] = "Topography source term un x-direction";
	XModel.Outvarstdname["Su"] = "Topo_source_x_direction";
	XModel.Outvarunits["Su"] = "m2 s-1";

	XModel.OutputVarMap["Sv"] = XModel.flux.Sv;
	XModel.Outvarlongname["Sv"] = "Topography source term un y-direction";
	XModel.Outvarstdname["Sv"] = "Topo_source_y_direction";
	XModel.Outvarunits["Sv"] = "m2 s-1";

	XModel.OutputVarMap["Fux"] = XModel.fluxml.Fux;
	XModel.Outvarlongname["Fux"] = "Flux term Fu x-direction";
	XModel.Outvarstdname["Fux"] = "Flux_term_Fu_x_direction";
	XModel.Outvarunits["Fux"] = "m3 s-1";

	XModel.OutputVarMap["Fuy"] = XModel.fluxml.Fuy;
	XModel.Outvarlongname["Fuy"] = "Flux term Fu y-direction";
	XModel.Outvarstdname["Fuy"] = "Flux_term_Fu_y_direction";
	XModel.Outvarunits["Fuy"] = "m3 s-1";

	XModel.OutputVarMap["Fvx"] = XModel.fluxml.Fvx;
	XModel.Outvarlongname["Fvx"] = "Flux term Fv x-direction";
	XModel.Outvarstdname["Fvx"] = "Flux_term_Fv_x_direction";
	XModel.Outvarunits["Fvx"] = "m3 s-1";

	XModel.OutputVarMap["Fvy"] = XModel.fluxml.Fvy;
	XModel.Outvarlongname["Fvy"] = "Flux term Fv y-direction";
	XModel.Outvarstdname["Fvy"] = "Flux_term_Fv_y_direction";
	XModel.Outvarunits["Fvy"] = "m3 s-1";

	XModel.OutputVarMap["hau"] = XModel.fluxml.hau;
	XModel.Outvarlongname["hau"] = "Acceleration term hau x-direction";
	XModel.Outvarstdname["hau"] = "Acceleration_term_hau_x_direction";
	XModel.Outvarunits["hau"] = "m2 s-2";

	XModel.OutputVarMap["hav"] = XModel.fluxml.hav;
	XModel.Outvarlongname["hav"] = "Acceleration term hav y-direction";
	XModel.Outvarstdname["hav"] = "Acceleration_term_hav_y_direction";
	XModel.Outvarunits["hav"] = "m2 s-2";

	XModel.OutputVarMap["hfu"] = XModel.fluxml.hfu;
	XModel.Outvarlongname["hfu"] = "Flux term hfu x-direction";
	XModel.Outvarstdname["hfu"] = "Flux_term_hfu_x_direction";
	XModel.Outvarunits["hfu"] = "m3 s-1";

	XModel.OutputVarMap["hfv"] = XModel.fluxml.hfv;
	XModel.Outvarlongname["hfv"] = "Flux term hfv y-direction";
	XModel.Outvarstdname["hfv"] = "Flux_term_hfv_y_direction";
	XModel.Outvarunits["hfv"] = "m3 s-1";

	XModel.OutputVarMap["hu"] = XModel.fluxml.hu;
	XModel.Outvarlongname["hu"] = "Flux term hu x-direction";
	XModel.Outvarstdname["hu"] = "Flux_term_hu_x_direction";
	XModel.Outvarunits["hu"] = "m3 s-1";

	XModel.OutputVarMap["hv"] = XModel.fluxml.hv;
	XModel.Outvarlongname["hv"] = "Flux term hv y-direction";
	XModel.Outvarstdname["hv"] = "Flux_term_hv_y_direction";
	XModel.Outvarunits["hv"] = "m3 s-1";

	//Advance
	XModel.OutputVarMap["dh"] = XModel.adv.dh;
	XModel.Outvarlongname["dh"] = "rate of change in water depth";
	XModel.Outvarstdname["dh"] = "rate_change_water_depth";
	XModel.Outvarunits["dh"] = "m s-1";

	XModel.OutputVarMap["dhu"] = XModel.adv.dhu;
	XModel.Outvarlongname["dhu"] = "changes in flux n x-direction";
	XModel.Outvarstdname["dhu"] = "rate_change_flux_x_direction";
	XModel.Outvarunits["dhu"] = "m3 s-1/s";

	XModel.OutputVarMap["dhv"] = XModel.adv.dhv;
	XModel.Outvarlongname["dhv"] = "changes in flux n y-direction";
	XModel.Outvarstdname["dhv"] = "rate_change_flux_y_direction";
	XModel.Outvarunits["dhv"] = "m3 s-1/s";

	XModel.OutputVarMap["cf"] = XModel.cf;
	XModel.Outvarlongname["cf"] = "Roughness";
	XModel.Outvarunits["cf"] = "m";

	XModel.OutputVarMap["il"] = XModel.il;
	XModel.Outvarlongname["il"] = "Initial loss water from inflitration";
	XModel.Outvarunits["il"] = "mm";

	XModel.OutputVarMap["cl"] = XModel.cl;
	XModel.Outvarlongname["cl"] = "Continung loss water from inflitration";
	XModel.Outvarunits["cl"] = "mm h-1";

	XModel.OutputVarMap["hgw"] = XModel.hgw;
	XModel.Outvarlongname["hgw"] = "Groundwater height";
	XModel.Outvarunits["hgw"] = "m";

	XModel.OutputVarMap["Patm"] = XModel.Patm;
	XModel.Outvarlongname["Patm"] = "Atmospheric pressure";
	XModel.Outvarunits["Patm"] = "m";

	XModel.OutputVarMap["datmpdx"] = XModel.datmpdx;
	XModel.Outvarlongname["datmpdx"] = "Atmospheric pressure gradient in x-direction";
	XModel.Outvarunits["datmpdx"] = "m/m";

	XModel.OutputVarMap["datmpdy"] = XModel.datmpdy;
	XModel.Outvarlongname["datmpdy"] = "Atmospheric pressure gradient in y-direction";
	XModel.Outvarunits["datmpdy"] = "m/m";

	//XModel.OutputVarMap["U"] = XModel.U;

	XModel.OutputVarMap["twet"] = XModel.wettime;
	XModel.Outvarlongname["twet"] = "time since the cell has been wet";
	XModel.Outvarunits["twet"] = "s";
	//XModel.OutputVarMap["vort"] = XModel.vort;
}

template void Initmaparray<float>(Model<float>& XModel);
template void Initmaparray<double>(Model<double>& XModel);


/**
 * @brief Initializes the output variable maps for the flow and the wave model.
 *
 * Registers the flow variables (Initmaparray(XModel)) and the wave (2D) bulk parameters in the flow output maps
 * so the existing netcdf output machinery is used for the wave outputs.
 * The wave arrays only exist once the wave model is initialised, so this is called by InitWaveModel (CPU) and SetupWaveGPU (GPU).
 * Must be called again if the flow or wave arrays are reallocated.
 *
 * @tparam T Data type (float or double)
 * @param XModel Flow model (CPU or GPU) holding the output maps
 * @param XWave Wave model (CPU or GPU)
 */
template <class T> void Initmaparray(Model<T>& XModel, WaveModel<T> XWave)
{
	// Flow variables
	Initmaparray(XModel);

	// Wave variables (bulk parameters calculated from the action density in CalcWaveBulkCell)
	XModel.OutputVarMap["Hs"] = XWave.bulk.Hs;
	XModel.Outvarlongname["Hs"] = "Significant wave height";
	XModel.Outvarstdname["Hs"] = "sea_surface_wave_significant_height";
	XModel.Outvarunits["Hs"] = "m";

	XModel.OutputVarMap["Tm01"] = XWave.bulk.Tm01;
	XModel.Outvarlongname["Tm01"] = "Mean wave period Tm01";
	XModel.Outvarstdname["Tm01"] = "sea_surface_wave_mean_period_from_variance_spectral_density_first_frequency_moment";
	XModel.Outvarunits["Tm01"] = "s";

	XModel.OutputVarMap["Tm02"] = XWave.bulk.Tm02;
	XModel.Outvarlongname["Tm02"] = "Mean wave period Tm02";
	XModel.Outvarstdname["Tm02"] = "sea_surface_wave_mean_period_from_variance_spectral_density_second_frequency_moment";
	XModel.Outvarunits["Tm02"] = "s";

	XModel.OutputVarMap["Tp"] = XWave.bulk.Tp;
	XModel.Outvarlongname["Tp"] = "Peak wave period";
	XModel.Outvarstdname["Tp"] = "sea_surface_wave_period_at_variance_spectral_density_maximum";
	XModel.Outvarunits["Tp"] = "s";

	XModel.OutputVarMap["Tmm10"] = XWave.bulk.Tmm10;
	XModel.Outvarlongname["Tmm10"] = "Energy wave period Tm-1,0";
	XModel.Outvarstdname["Tmm10"] = "sea_surface_wave_mean_period_from_variance_spectral_density_inverse_frequency_moment";
	XModel.Outvarunits["Tmm10"] = "s";

	XModel.OutputVarMap["Dir"] = XWave.bulk.Dir;
	XModel.Outvarlongname["Dir"] = "Mean wave direction (nautical, coming from)";
	XModel.Outvarstdname["Dir"] = "sea_surface_wave_from_direction";
	XModel.Outvarunits["Dir"] = "degree";

	XModel.OutputVarMap["Dspr"] = XWave.bulk.Dspr;
	XModel.Outvarlongname["Dspr"] = "Directional spreading";
	XModel.Outvarstdname["Dspr"] = "sea_surface_wave_directional_spread";
	XModel.Outvarunits["Dspr"] = "degree";

	XModel.OutputVarMap["Dp"] = XWave.bulk.Dp;
	XModel.Outvarlongname["Dp"] = "Peak wave direction (nautical, coming from)";
	XModel.Outvarstdname["Dp"] = "sea_surface_wave_from_direction_at_variance_spectral_density_maximum";
	XModel.Outvarunits["Dp"] = "degree";

	XModel.OutputVarMap["km"] = XWave.bulk.km;
	XModel.Outvarlongname["km"] = "Mean wave number (based on Tm01)";
	XModel.Outvarstdname["km"] = "mean_wave_number";
	XModel.Outvarunits["km"] = "rad/m";

	XModel.OutputVarMap["Urms"] = XWave.bulk.Urms;
	XModel.Outvarlongname["Urms"] = "Root mean square near bottom orbital velocity";
	XModel.Outvarstdname["Urms"] = "rms_bottom_orbital_velocity";
	XModel.Outvarunits["Urms"] = "m/s";

	XModel.OutputVarMap["Qb"] = XWave.bulk.Qb;
	XModel.Outvarlongname["Qb"] = "Fraction of breaking waves";
	XModel.Outvarstdname["Qb"] = "fraction_of_breaking_waves";
	XModel.Outvarunits["Qb"] = "-";

	XModel.OutputVarMap["Dbr"] = XWave.dissip.Dbr;
	XModel.Outvarlongname["Dbr"] = "Wave energy dissipation by depth induced breaking";
	XModel.Outvarstdname["Dbr"] = "wave_dissipation_breaking";
	XModel.Outvarunits["Dbr"] = "W/m2";

	XModel.OutputVarMap["Dfr"] = XWave.dissip.Dfr;
	XModel.Outvarlongname["Dfr"] = "Wave energy dissipation by bottom friction";
	XModel.Outvarstdname["Dfr"] = "wave_dissipation_bottom_friction";
	XModel.Outvarunits["Dfr"] = "W/m2";

	XModel.OutputVarMap["Dwc"] = XWave.dissip.Dwc;
	XModel.Outvarlongname["Dwc"] = "Wave energy dissipation by whitecapping";
	XModel.Outvarstdname["Dwc"] = "wave_dissipation_whitecapping";
	XModel.Outvarunits["Dwc"] = "W/m2";

	XModel.OutputVarMap["Sxx"] = XWave.force.Sxx;
	XModel.Outvarlongname["Sxx"] = "Radiation stress component Sxx";
	XModel.Outvarstdname["Sxx"] = "radiation_stress_xx";
	XModel.Outvarunits["Sxx"] = "N/m";

	XModel.OutputVarMap["Sxy"] = XWave.force.Sxy;
	XModel.Outvarlongname["Sxy"] = "Radiation stress component Sxy";
	XModel.Outvarstdname["Sxy"] = "radiation_stress_xy";
	XModel.Outvarunits["Sxy"] = "N/m";

	XModel.OutputVarMap["Syy"] = XWave.force.Syy;
	XModel.Outvarlongname["Syy"] = "Radiation stress component Syy";
	XModel.Outvarstdname["Syy"] = "radiation_stress_yy";
	XModel.Outvarunits["Syy"] = "N/m";

	XModel.OutputVarMap["Fwx"] = XWave.force.Fx;
	XModel.Outvarlongname["Fwx"] = "Wave force in x-direction";
	XModel.Outvarstdname["Fwx"] = "wave_force_x";
	XModel.Outvarunits["Fwx"] = "N/m2";

	XModel.OutputVarMap["Fwy"] = XWave.force.Fy;
	XModel.Outvarlongname["Fwy"] = "Wave force in y-direction";
	XModel.Outvarstdname["Fwy"] = "wave_force_y";
	XModel.Outvarunits["Fwy"] = "N/m2";

	XModel.OutputVarMap["Er"] = XWave.roller.Er;
	XModel.Outvarlongname["Er"] = "Roller energy";
	XModel.Outvarstdname["Er"] = "wave_roller_energy";
	XModel.Outvarunits["Er"] = "J/m2";

	XModel.OutputVarMap["Dr"] = XWave.roller.Dr;
	XModel.Outvarlongname["Dr"] = "Roller energy dissipation";
	XModel.Outvarstdname["Dr"] = "wave_roller_dissipation";
	XModel.Outvarunits["Dr"] = "W/m2";

	XModel.OutputVarMap["Hig"] = XWave.bulk.Hig;
	XModel.Outvarlongname["Hig"] = "Infragravity wave height";
	XModel.Outvarstdname["Hig"] = "wave_infragravity_height";
	XModel.Outvarunits["Hig"] = "m";

}
template void Initmaparray<float>(Model<float>& XModel, WaveModel<float> XWave);
template void Initmaparray<double>(Model<double>& XModel, WaveModel<double> XWave);


/**
 * @brief Finds and assigns blocks to output zones based on user-defined rectangular areas.
 *
 * Determines which blocks belong to each output zone, computes zone boundaries, and updates the block structure.
 * Initialise all storage involving parameters of the outzone objects
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 */
// Initialise all storage involving parameters of the outzone objects
template <class T> void Findoutzoneblks(Param& XParam, BlockP<T>& XBlock)
{
	int ib, i;
	T levdx;
	std::vector<int> cornerblk; //index of the blocks at the corner of the zone 
	outzoneP Xzone; //info on outzone given by the user
	outzoneB XzoneB; //info on outzone computed and used actually for writing nc files
	//double eps;

	// Find the blocks to output and the corners of this area for each zone
	for (int o = 0; o < XParam.outzone.size(); o++)
	{

		Xzone = XParam.outzone[o];

		XzoneB.xo = Xzone.xstart;
		XzoneB.yo = Xzone.ystart;
		XzoneB.xmax = Xzone.xend;
		XzoneB.ymax = Xzone.yend;

		std::vector<int> blkzone;
		double xl, xr, yb, yt;

		int nblk = 0;
		/*
		cornerblk = { 0, 0, 0, 0 };
		// Find the blocks to output for each zone (and the corner of this area) 
		//
		//We want the samller rectangular area, composed of full blocks, 
		//containing the area defined by the user. 
		//- If all the blocks have the same resolution, at least a part of the block
		//must be inside the user defined rectangular
		// -If there is blocks of different resolutions in the area, the corners of the area
		// must be defined first to have a rectangular zone. Then, a new pass through all blocks
		// identify the blocks inside this new defined zone.
		

		//Getting the new area's corners

		//Initialisation of the corners blocks on the domain boundaries
		//in case of the border given by user being out of the domain
		RectCornerBlk(XParam, XBlock, XParam.xo, XParam.yo, XParam.xmax, XParam.ymax, true, cornerblk);

		//Getting the corners blocks of the rectangle given by the user
		RectCornerBlk(XParam, XBlock, XParam.outzone[o].xstart, XParam.outzone[o].ystart, XParam.outzone[o].xend, XParam.outzone[o].yend, false, cornerblk);


		//left edge border
		int il = (XBlock.level[cornerblk[0]] < XBlock.level[cornerblk[1]]) ? cornerblk[0] : cornerblk[1];
		levdx = calcres(XParam.dx, XBlock.level[il]);
		XzoneB.xo = XParam.xo + XBlock.xo[il] - levdx / 2;
		//bottom edge border
		int ib = (XBlock.level[cornerblk[0]] < XBlock.level[cornerblk[3]]) ? cornerblk[0] : cornerblk[3];
		levdx = calcres(XParam.dx, XBlock.level[ib]);
		XzoneB.yo = XParam.yo + XBlock.yo[ib] - levdx / 2;
		//right edge border
		int ir = (XBlock.level[cornerblk[2]] < XBlock.level[cornerblk[3]]) ? cornerblk[2] : cornerblk[3];
		levdx = calcres(XParam.dx, XBlock.level[ir]);
		XzoneB.xmax = XParam.xo + XBlock.xo[ir] + (XParam.blkwidth - 1) * levdx + levdx/2;
		//top edge border
		int it = (XBlock.level[cornerblk[1]] < XBlock.level[cornerblk[2]]) ? cornerblk[1] : cornerblk[2];
		levdx = calcres(XParam.dx, XBlock.level[it]);
		XzoneB.ymax = XParam.yo + XBlock.yo[it] + (XParam.blkwidth - 1) * levdx + levdx/2;


		if (XParam.maxlevel != XParam.minlevel) //if adapatation
		{

			//This minimal rectangular can include only part of blocks depending of resolution.
			//the blocks containing the corners are found and the larger block impose its border on each side
			
			//In order of avoiding rounding error, a slightly smaller rectangular is used
			RectCornerBlk(XParam, XBlock, XzoneB.xo, XzoneB.yo, XzoneB.xmax, XzoneB.ymax, true, cornerblk);
	

			// for each side, the border is imposed by the larger block (the "further out" one) if adaptative,
			// if the grid is.

			//left edge border
			int il = (XBlock.level[cornerblk[0]] < XBlock.level[cornerblk[1]]) ? cornerblk[0] : cornerblk[1];
			levdx = calcres(XParam.dx, XBlock.level[il]);
			XzoneB.xo = XParam.xo + XBlock.xo[il] - levdx/2;
			//bottom edge border
			int ib = (XBlock.level[cornerblk[0]] < XBlock.level[cornerblk[3]]) ? cornerblk[0] : cornerblk[3];
			levdx = calcres(XParam.dx, XBlock.level[ib]);
			XzoneB.yo = XParam.yo + XBlock.yo[ib] - levdx/2;
			//right edge border
			int ir = (XBlock.level[cornerblk[2]] < XBlock.level[cornerblk[3]]) ? cornerblk[2] : cornerblk[3];
			levdx = calcres(XParam.dx, XBlock.level[ir]);
			XzoneB.xmax = XParam.xo + XBlock.xo[ir] + (XParam.blkwidth - 1) * levdx + levdx/2;
			//top edge border
			int it = (XBlock.level[cornerblk[1]] < XBlock.level[cornerblk[2]]) ? cornerblk[1] : cornerblk[2];
			levdx = calcres(XParam.dx, XBlock.level[it]);
			XzoneB.ymax = XParam.yo + XBlock.yo[it] + (XParam.blkwidth - 1) * levdx + levdx/2;
		}
		*/
		// Get the list of all blocks in the zone and the maximum and minimum level of refinement
		int maxlevel = XParam.minlevel;
		int minlevel = XParam.maxlevel;

		for (i = 0; i < XParam.nblk; i++)
		{
			ib = XBlock.active[i];
			levdx = calcres(XParam.dx, XBlock.level[ib]);

			// get the corners' locations of the block (center of the corner cell)
			xl = XParam.xo + XBlock.xo[ib];
			yb = XParam.yo + XBlock.yo[ib];
			xr = XParam.xo + XBlock.xo[ib] + (XParam.blkwidth - 1) * levdx;
			yt = XParam.yo + XBlock.yo[ib] + (XParam.blkwidth - 1) * levdx;

			// Checking if at least one part of the a cell of the block is 
			// inside the area defined by the user.
			if (OBBdetect(xl, xr, yb, yt, Xzone.xstart, Xzone.xend, Xzone.ystart, Xzone.yend))
			{
				// This block belongs to the output zone defined by the user
				blkzone.push_back(ib);
				nblk++;

				XzoneB.xo = min(XzoneB.xo,XParam.xo + XBlock.xo[ib] - levdx / 2);
				XzoneB.xmax = max(XzoneB.xmax, XParam.xo + XBlock.xo[ib] + (XParam.blkwidth - 1) * levdx + levdx / 2);
				XzoneB.yo = min(XzoneB.yo, XParam.yo + XBlock.yo[ib] - levdx / 2);
				XzoneB.ymax = max(XzoneB.ymax, XParam.yo + XBlock.yo[ib] + (XParam.blkwidth - 1) * levdx + levdx / 2);

				//min/max levels
				if (XBlock.level[ib] > maxlevel) { maxlevel = XBlock.level[ib]; }
				if (XBlock.level[ib] < minlevel) { minlevel = XBlock.level[ib]; }
			}
			

		}
		XzoneB.nblk = nblk;
		XzoneB.maxlevel = maxlevel;
		XzoneB.minlevel = minlevel;
		

		AllocateCPU(blkzone.size(), 1, XzoneB.blk);
		for (int b = 0; b < blkzone.size(); b++)
		{
			XzoneB.blk[b] = blkzone[b];
		}
		XzoneB.outname = XParam.outzone[o].outname;
		
		//All the zone informatin has been integrated in a outzoneB structure,
		// and pushed back to the initial variable.
		// If this variable has already be constructed and adjusted here (after adaptation for example),
		// just modify the variable

		if (XBlock.outZone.size() < XParam.outzone.size())
		{
			XBlock.outZone.push_back(XzoneB);
		}
		else
		{
			XBlock.outZone[o] = XzoneB;
		}
	}

}
template void Findoutzoneblks<float>(Param& XParam, BlockP<float>& XBlock);
template void Findoutzoneblks<double>(Param& XParam, BlockP<double>& XBlock);

/**
 * @brief Initializes output zones for the simulation domain.
 *
 * Sets up output zones based on user input or defaults to the full domain if none specified.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 */
template <class T> void Initoutzone(Param& XParam, BlockP<T>& XBlock)
{
	//The domain full domain is defined as the output zone by default 
	//(and the blocks have been initialised by default)
	// If a zone for the output has been requested by the user, the blocks in the 
	// zone and the corners are computed here:

	if (XParam.outzone.size() > 0)
	{
		XBlock.outZone.reserve(XParam.outzone.size()); //to avoid a change of location of memory if not enought space
		Findoutzoneblks(XParam, XBlock);
	}
	else
	{
		outzoneB XzoneB;
		std::vector<int> blksall;
		//Define the full domain as a zone
		XzoneB.outname = XParam.outfile; //.assign(XParam.outfile);
		XzoneB.xo = XParam.xo;
		XzoneB.yo = XParam.yo;
		XzoneB.xmax = XParam.xmax;
		XzoneB.ymax = XParam.ymax;
		XzoneB.nblk = XParam.nblk;
		XzoneB.maxlevel = XParam.maxlevel;
		XzoneB.minlevel = XParam.minlevel;
		XzoneB.OutputT = { XParam.totaltime, XParam.endtime };
		AllocateCPU(XParam.nblk, 1, XzoneB.blk);
		int I = 0;
		for (int ib = 0; ib < XParam.nblk; ib++)
		{
			XzoneB.blk[ib] = XBlock.active[ib];
		}

		if (XBlock.outZone.size() > 0) //If adaptative, the zone need to be written over
		{
			XBlock.outZone[0] = XzoneB;
		}
		else
		{
			XBlock.outZone.push_back(XzoneB);
		}

	}
}
template void Initoutzone<float>(Param& XParam, BlockP<float>& XBlock);
template void Initoutzone<double>(Param& XParam, BlockP<double>& XBlock);


/**
 * @brief Initializes boundary block assignments and segment information.
 *
 * Finds boundary blocks, assigns them to segments, and allocates arrays for segment sides and flow.
 *
 * *  Initialise bnd blk assign block to their relevant segment allocate memory...
 * 1. Find all the boundary blocks(block with themselves as neighbours)
 *
 * 2. make an array to store which segment they belong to
 *
 * If any bnd segment was specified
 * 3. scan each block and find which (if any) segment they belong to
 *	 For each segment
 *		 Calculate bbox
 *		 if inbbox calc inpoly
 *		if inpoly overwrite assingned segment with new one
 *
 *
 * 4. Calculate nblk per segment & allocate (do for each segment)
 *
 * 5. fill segment and side arrays for each segments
 * 
 * This is a template on the segment type (S) so it is used for both the flow (bndsegment) and the wave (wavebndsegment) boundaries.
 * The last segment of segs is the collector segment for the boundary blocks that are not in any segment.
 *
 * @tparam T Data type
 * @tparam S Segment type (bndsegment or wavebndsegment)
 * @param XParam Simulation parameters
 * @param segs Boundary segments
 * @param XBlock Block parameters
 * @param label Label used in the log
 */
template <class T, class S> void Initsegbndblks(Param& XParam, std::vector<S>& segs, BlockP<T> XBlock, std::string label, bool sideonly)
{
	// Owner segment of each side (0: left, 1: right, 2: top, 3: bot) of each boundary block.
	// By default the whole block belongs to the last segment whose polygon contains it.
	// With sideonly, a segment defined with a side keyword ("left", "right", "top", "bot") only claims that side of the
	// blocks, so that e.g. the corner blocks of waveleft + wavetop segments keep their left side in the left segment.
	std::vector<int> bndblks;
	std::vector<std::array<int, 4>> owner;
	const std::string sidename[4] = { "left", "right", "top", "bot" };

	// 1. Find all the boundary blocks (block with themselves as neighbours)
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];

		bool testbot = (XBlock.BotLeft[ib] == ib) || (XBlock.BotRight[ib] == ib) || (XBlock.TopLeft[ib] == ib) || (XBlock.TopRight[ib] == ib) || (XBlock.LeftTop[ib] == ib) || (XBlock.LeftBot[ib] == ib) || (XBlock.RightTop[ib] == ib) || (XBlock.RightBot[ib] == ib);
		if (testbot)
		{
			T dxlev = calcres(XParam.dx, XBlock.level[ib]);

			bndblks.push_back(ib);
			// i.e. by default the block doesn't belong to a segment so it belongs to collector (last) segemnt
			int last = int(segs.size()) - 1;
			owner.push_back({ last, last, last, last });
			//loop through all but the last bnd seg which is meant for block that are not in any segments
			for (int s = 0; s < segs.size()-1; s++)
			{
				bool inpoly=blockinpoly(T(XParam.xo + XBlock.xo[ib]), T(XParam.yo + XBlock.yo[ib]), dxlev, XParam.blkwidth, segs[s].poly);

				if (inpoly)
				{
					for (int d = 0; d < 4; d++)
					{
						bool claim = true;
						if (sideonly)
						{
							for (int e = 0; e < 4; e++)
							{
								if (segs[s].polyfile == sidename[e])
								{
									claim = (e == d);
								}
							}
						}
						if (claim)
						{
							owner.back()[d] = s;
						}
					}
				}

			}
		}
	}

	for (int s = 0; s < segs.size(); s++)
	{
		int segcount = 0;
		int leftcount = 0;
		int rightcount = 0;
		int topcount = 0;
		int botcount = 0;

		for (int pass = 0; pass < 2; pass++)
		{
			segcount = 0;
			leftcount = 0;
			rightcount = 0;
			topcount = 0;
			botcount = 0;
			for (int ibl = 0; ibl < bndblks.size(); ibl++)
			{
				int ib = bndblks[ibl];
				const std::array<int, 4>& own = owner[ibl];
				bool onbot = (XBlock.BotLeft[ib] == ib) || (XBlock.BotRight[ib] == ib);
				bool ontop = (XBlock.TopLeft[ib] == ib) || (XBlock.TopRight[ib] == ib);
				bool onleft = (XBlock.LeftBot[ib] == ib) || (XBlock.LeftTop[ib] == ib);
				bool onright = (XBlock.RightBot[ib] == ib) || (XBlock.RightTop[ib] == ib);
				bool any = false;
				if (onbot && own[3] == s)
				{
					if (pass == 1) { segs[s].bot.blk[botcount] = ib; }
					botcount++;
					any = true;
				}
				if (ontop && own[2] == s)
				{
					if (pass == 1) { segs[s].top.blk[topcount] = ib; }
					topcount++;
					any = true;
				}
				if (onleft && own[0] == s)
				{
					if (pass == 1) { segs[s].left.blk[leftcount] = ib; }
					leftcount++;
					any = true;
				}
				if (onright && own[1] == s)
				{
					if (pass == 1) { segs[s].right.blk[rightcount] = ib; }
					rightcount++;
					any = true;
				}
				segcount += any ? 1 : 0;
			}

			if (pass == 0)
			{
				segs[s].nblk = segcount;

				log("\n" + label + " " + std::to_string(s) + " : " + segs[s].inputfile + " has " + std::to_string(segcount) + " blocks ");

				segs[s].left.nblk = leftcount;
				segs[s].right.nblk = rightcount;
				segs[s].top.nblk = topcount;
				segs[s].bot.nblk = botcount;

				//allocate array
				ReallocArray(leftcount, 1, segs[s].left.blk);
				ReallocArray(rightcount, 1, segs[s].right.blk);
				ReallocArray(topcount, 1, segs[s].top.blk);
				ReallocArray(botcount, 1, segs[s].bot.blk);

				ReallocArray(leftcount, XParam.blkwidth, segs[s].left.qmean);
				ReallocArray(rightcount, XParam.blkwidth, segs[s].right.qmean);
				ReallocArray(topcount, XParam.blkwidth, segs[s].top.qmean);
				ReallocArray(botcount, XParam.blkwidth, segs[s].bot.qmean);

				FillCPU(leftcount, XParam.blkwidth, 0.0f, segs[s].left.qmean);
				FillCPU(rightcount, XParam.blkwidth, 0.0f, segs[s].right.qmean);
				FillCPU(topcount, XParam.blkwidth, 0.0f, segs[s].top.qmean);
				FillCPU(botcount, XParam.blkwidth, 0.0f, segs[s].bot.qmean);
			}
		}
	}
}
template void Initsegbndblks<float, bndsegment>(Param& XParam, std::vector<bndsegment>& segs, BlockP<float> XBlock, std::string label, bool sideonly);
template void Initsegbndblks<double, bndsegment>(Param& XParam, std::vector<bndsegment>& segs, BlockP<double> XBlock, std::string label, bool sideonly);
template void Initsegbndblks<float, wavebndsegment>(Param& XParam, std::vector<wavebndsegment>& segs, BlockP<float> XBlock, std::string label, bool sideonly);
template void Initsegbndblks<double, wavebndsegment>(Param& XParam, std::vector<wavebndsegment>& segs, BlockP<double> XBlock, std::string label, bool sideonly);

/**
 * @brief Find the boundary blocks of each flow boundary segment (see Initsegbndblks).
 */
template <class T> void Initbndblks(Param& XParam, Forcing<float>& XForcing, BlockP<T> XBlock)
{
	Initsegbndblks(XParam, XForcing.bndseg, XBlock, "Boundary Segment");
}
template void Initbndblks<float>(Param& XParam, Forcing<float>& XForcing, BlockP<float> XBlock);
template void Initbndblks<double>(Param& XParam, Forcing<float>& XForcing, BlockP<double> XBlock);

/**
 * @brief Calculates the number of blocks on each boundary of the domain.
 *
 * Updates counts for left, right, top, and bottom boundaries and stores them in the forcing and parameter structures.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XForcing Forcing data (float)
 * @param XBlock Block parameters
 */
template <class T> void Calcbndblks(Param& XParam, Forcing<float>& XForcing, BlockP<T> XBlock)
{
	//=====================================
	// Find how many blocks are on each bnds
	int blbr = 0, blbb = 0, blbl = 0, blbt = 0;
	T leftxo, rightxo, topyo, botyo;

	T initlevdx = calcres(XParam.dx, XParam.initlevel);

	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		//double espdist = 0.00000001;///WARMING

		int ib = XBlock.active[ibl];

		T levdx = calcres(XParam.dx, XBlock.level[ib]);

		leftxo = XBlock.xo[ib]; // in adaptive this shoulbe be a range 

		//leftyo =XBlock.yo[ib];
		rightxo = XBlock.xo[ib] + (XParam.blkwidth - 1) * levdx;
		//rightyo = XBlock.yo[ib];
		//topxo = XBlock.xo[ib];
		topyo = XBlock.yo[ib] + (XParam.blkwidth - 1) * levdx;
		//botxo = XBlock.xo[ib];
		botyo = XBlock.yo[ib];

		if ((rightxo - (XParam.xmax-XParam.xo)) > (-1.0 * levdx))
		{
			//
			blbr++;
			//bndrightblk[blbr] = bl;

		}

		if ((topyo - (XParam.ymax - XParam.yo)) > (-1.0 * levdx))
		{
			//
			blbt++;
			//bndtopblk[blbt] = bl;

		}
		if (botyo < levdx)
		{
			//
			blbb++;
			//bndbotblk[blbb] = bl;

		}
		if (leftxo < levdx)
		{
			//
			blbl++;
			//bndleftblk[blbl] = bl;

		}
	}

	// fill
	XForcing.left.nblk = blbl;
	XForcing.right.nblk = blbr;
	XForcing.top.nblk = blbt;
	XForcing.bot.nblk = blbb;


	XParam.nbndblkleft = blbl;
	XParam.nbndblkright = blbr;
	XParam.nbndblktop = blbt;
	XParam.nbndblkbot = blbb;


}


/*! \fn Findbndblks(Param XParam, Model<T> XModel,Forcing<float> &XForcing)
* Find which block on the model edge belongs to a "side boundary"
* 
*/
/**
 * @brief Finds which blocks on the model edge belong to a side boundary.
 *
 * Populates arrays for blocks on each side boundary and updates the forcing structure.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XModel Model data
 * @param XForcing Forcing data (float)
 */
template <class T> void Findbndblks(Param XParam, Model<T> XModel,Forcing<float> &XForcing)
{
	//=====================================
	// Find how many blocks are on each bnds
	int blbr = 0, blbb = 0, blbl = 0, blbt = 0;
	BlockP<T> XBlock = XModel.blocks;
	T initlevdx = calcres(XParam.dx, XParam.initlevel);
	T leftxo, rightxo, topyo, botyo;


	// Reallocate array if necessary
	ReallocArray(XParam.nbndblkleft, 1, XForcing.left.blks);
	ReallocArray(XParam.nbndblkright, 1, XForcing.right.blks);
	ReallocArray(XParam.nbndblktop, 1, XForcing.top.blks);
	ReallocArray(XParam.nbndblkbot, 1, XForcing.bot.blks);

	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		//double espdist = 0.00000001;///WARMING

		int ib = XBlock.active[ibl];
		T levdx = calcres(XParam.dx, XModel.blocks.level[ib]);


		leftxo = XBlock.xo[ib]; // in adaptive this shoulbe be a range 

		//leftyo = XBlock.yo[ib];
		rightxo = XBlock.xo[ib] + (XParam.blkwidth - 1) * levdx;
		//rightyo = XBlock.yo[ib];
		//topxo = XBlock.xo[ib];
		topyo = XBlock.yo[ib] + (XParam.blkwidth - 1) * levdx;
		//botxo = XBlock.xo[ib];
		botyo = XBlock.yo[ib];

		if ((rightxo - (XParam.xmax-XParam.xo)) > (-1.0 * levdx))
		{
			//
			XForcing.right.blks[blbr] = ib;
			blbr++;

		}

		if ((topyo - (XParam.ymax-XParam.yo)) > (-1.0 * levdx))
		{
			//
			XForcing.top.blks[blbt] = ib;
			blbt++;

		}
		if (botyo < levdx)
		{
			//
			XForcing.bot.blks[blbb] = ib;
			blbb++;

		}
		if (leftxo < levdx)
		{
			//
			XForcing.left.blks[blbl] = ib;
			blbl++;

		}
	}




}

/*! \fn RectCornerBlk(Param& XParam, BlockP<T>& XBlock, double xo, double yo, double xmax, double ymax, bool isEps, std::vector<int>& cornerblk)
	* Find the block containing the border of a rectangular box (used for the defining the output zones)
	* The indice of the blocks are returned through "cornerblk" from bottom left turning in the clockwise direction
	*/
/**
 * @brief Finds the blocks containing the corners of a rectangular box (for output zone definition).
 *
 * Returns indices of blocks through "cornerblk" at the corners of the rectangle, starting from bottom left and turning clockwise.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param xo X start
 * @param yo Y start
 * @param xmax X end
 * @param ymax Y end
 * @param isEps Whether to use epsilon margin
 * @param cornerblk Vector to store corner block indices
 */
template <class T> void RectCornerBlk(Param& XParam, BlockP<T>& XBlock, double xo, double yo, double xmax, double ymax, bool isEps, std::vector<int>& cornerblk)
{

	int ib;
	T levdx;
	double xl, yb, xr, yt;
	double eps = 0.0;

	for (int i = 0; i < XParam.nblk; i++)
	{
		ib = XBlock.active[i];
		levdx = calcres(XParam.dx, XBlock.level[ib]);

		// margin to search for block boundaries, to avoid machine error if rectangle corner are supposed to
		// be on blocks edges

		if (isEps == true)
		{
			eps = levdx/3;
		}

		// get the corners' locations of the block (edge of the corner cell)
		xl = XParam.xo + XBlock.xo[ib] - levdx/2;
		yb = XParam.yo + XBlock.yo[ib] - levdx/2;
		xr = XParam.xo + XBlock.xo[ib] + (XParam.blkwidth - 1) * levdx + levdx/2;
		yt = XParam.yo + XBlock.yo[ib] + (XParam.blkwidth - 1) * levdx + levdx/2;

		// Getting the bottom left corner coordinate of the output area
		if (xo + eps >= xl && xo + eps <= xr && yo + eps >= yb && yo + eps <= yt)
		{
			cornerblk[0] = ib;
		}
		// Getting the top left corner coordinate of the output area
		if (xo + eps >= xl && xo + eps <= xr && ymax - eps >= yb && ymax - eps <= yt)
		{
			cornerblk[1] = ib;
		}
		// Getting the top right corner coordinate of the output area
		if (xmax - eps >= xl && xmax - eps <= xr && ymax - eps >= yb && ymax - eps <= yt)
		{
			cornerblk[2] = ib;
		}
		// Getting the bottom right corner coordinate of the output area
		if (xmax - eps >= xl && xmax - eps <= xr && yo + eps >= yb && yo + eps <= yt)
		{
			cornerblk[3] = ib;
		}

	}

}

/**
 * @brief Calculates active cells in the domain based on mask elevation and area of interest.
 *
 * Sets the active cell flag for each cell, removing rain from masked and boundary cells as needed.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param XForcing Forcing data (float)
 * @param zb Bathymetry array
 */
template <class T> void calcactiveCellCPU(Param XParam, BlockP<T> XBlock, Forcing<float>& XForcing, T* zb)
{
	int ib,n,wn;

	// Remove rain from area above mask elevatio
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XBlock.active[ibl];
		
		for (int j = 0; j < XParam.blkwidth; j++)
		{
			for (int i = 0; i < XParam.blkwidth; i++)
			{
				double levdx = calcres(XParam.dx, XBlock.level[ib]);
				double x = XParam.xo + XBlock.xo[ib] + i * levdx;
				double y = XParam.yo + XBlock.yo[ib] + j * levdx;
				wn = 1;
				if (XForcing.AOI.active)
				{
					wn = wn_PnPoly(x, y, XForcing.AOI.poly);
				}
				n = memloc(XParam, i, j, ib);
				if (zb[n] < XParam.mask && wn != 0)
				{
					XBlock.activeCell[n] = 1;
				}
				else
				{
					XBlock.activeCell[n] = 0;
				}
			}
		}
	}

	//bool Modif = false;
	if (XParam.rainbnd== false) {
		// Remove rain from boundary cells
		for (int ibl = 0; ibl < XParam.nbndblkleft; ibl++)
		{
			ib = XForcing.left.blks[ibl];
			for (int j = 0; j < XParam.blkwidth; j++)
			{
				n = memloc(XParam, 0, j, ib);
				XBlock.activeCell[n] = 0;

				n = memloc(XParam, 1, j, ib);
				XBlock.activeCell[n] = 0;
			}
		}
		for (int ibl = 0; ibl < XParam.nbndblkright; ibl++)
		{
			ib = XForcing.right.blks[ibl];
			for (int j = 0; j < XParam.blkwidth; j++)
			{
				n = memloc(XParam, XParam.blkwidth - 1, j, ib);
				XBlock.activeCell[n] = 0;

				n = memloc(XParam, XParam.blkwidth - 2, j, ib);
				XBlock.activeCell[n] = 0;
			}
		}
		for (int ibl = 0; ibl < XParam.nbndblkbot; ibl++)
		{
			ib = XForcing.bot.blks[ibl];
			for (int i = 0; i < XParam.blkwidth; i++)
			{
				n = memloc(XParam, i, 0, ib);
				XBlock.activeCell[n] = 0;

				n = memloc(XParam, i, 1, ib);
				XBlock.activeCell[n] = 0;
			}
		}
		for (int ibl = 0; ibl < XParam.nbndblktop; ibl++)
		{
			ib = XForcing.top.blks[ibl];
			for (int i = 0; i < XParam.blkwidth; i++)
			{
				n = memloc(XParam, i, XParam.blkwidth - 1, ib);
				XBlock.activeCell[n] = 0;

				n = memloc(XParam, i, XParam.blkwidth - 2, ib);
				XBlock.activeCell[n] = 0;
			}
		}
	}
	
}


/**
 * @brief CUDA kernel to calculate active cells on the GPU based on mask elevation.
 *
 * Sets the active cell flag for each cell in the block using GPU parallelism.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param zb Bathymetry array
 */
template <class T> __global__ void calcactiveCellGPU(Param XParam, BlockP<T> XBlock, T *zb)
{
	unsigned int blkmemwidth = blockDim.x + XParam.halowidth * 2;
	unsigned int blksize = blkmemwidth * blkmemwidth;
	unsigned int ix = threadIdx.x;
	unsigned int iy = threadIdx.y;
	unsigned int ibl = blockIdx.x;
	unsigned int ib = XBlock.active[ibl];

	int n = memloc(XParam.halowidth, blkmemwidth, ix, iy, ib);

	if (zb[n] < XParam.mask)
	{
		XBlock.activeCell[n] = 1;
	}
	else
	{
		XBlock.activeCell[n] = 0;
	}
}

/**
 * @brief Initializes infiltration loss array for each cell.
 *
 * Sets initial infiltration loss to zero for wet cells.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param h Water depth array
 * @param initLoss Initial loss array
 * @param hgw Groundwater head array
 */
template <class T> void initinfiltration(Param XParam, BlockP<T> XBlock, T* h, T* initLoss ,T* hgw)
{
//Initialisation to 0 (cold or hot start)

	
	int ib;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XBlock.active[ibl];
		for (int j = 0; j < XParam.blkwidth; j++)
		{
			for (int i = 0; i < XParam.blkwidth; i++)
			{
				int n = (i + XParam.halowidth) + (j + XParam.halowidth) * XParam.blkmemwidth + ib * XParam.blksize;

				if (h[n] > XParam.eps)
				{
					initLoss[n]=T(0.0);
				}
				
			}
		}
	}
}

// Create a vector of times steps from the input structure Toutput
/**
 * @brief Creates a vector of output times from the input time structure.
 *
 * Combines independent values and time steps from the input structure.
 *
 * @param time_info Time output structure
 * @return Vector of output times
 */
std::vector<double> GetTimeOutput(T_output time_info)
{
	//std::vector<double> time_vect;
	//double time;
	
	//Add independant values
	//if (!time_info.val.empty())
	//{
	//	time_vect = time_info.val;
	//}
	
	//Add timesteps from the vector 
	//time = time_info.init;
	//while (time < time_info.end)
	//{
	//	time_vect.push_back(time);
	//	time += time_info.tstep;
	//}

	//Add last timesteps from the vector definition
	//time_vect.push_back(time_info.end);

	return(time_info.val);
}



// Creation of a vector for times requiering a map output
// Compilations of vectors and independent times from the general input
// and the different zones outputs
/**
 * @brief Compiles and sorts output times for map outputs, including zone outputs.
 *
 * Combines times from the main output structure and all zone outputs, sorts and removes duplicates, and assigns to output arrays.
 * 
 * Creation of a vector for times requiering a map output 
 * Compilations of vectors and independent times from the general input
 * and the different zones outputs
 * 
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param OutputT Output times vector
 * @param XBlock Block parameters
 */
template <class T> void initOutputTimes(Param XParam, std::vector<double>& OutputT, BlockP<T>& XBlock)
{
	std::vector<double> times;
	std::vector<double> times_partial;

	times_partial = GetTimeOutput(XParam.Toutput);
	//printf("Time partial:\n");
	//for (int k = 0; k < times_partial.size(); k++)
	//{
	//	printf("%f, ", times_partial[k]);
	//}
	//printf("\n");

	times.insert(times.end(), times_partial.begin(), times_partial.end());

	// if zoneOutputs, add their contribution
	if (XParam.outzone.size() > 0)
	{
		for (int ii = 0; ii < XParam.outzone.size(); ii++)
		{
			times_partial = GetTimeOutput(XParam.outzone[ii].Toutput);
			
			//Add to main vector
			times.insert(times.end(), times_partial.begin(), times_partial.end());
			//Sort and remove duplicate before saving in outZone struct
			std::sort(times_partial.begin(), times_partial.end());
			times_partial.erase(unique(times_partial.begin(), times_partial.end()), times_partial.end());
			
			XBlock.outZone[ii].OutputT = times_partial;
		}
	}
	else //If not zoneoutput, output zone saved in zoneoutput structure
	{
		std::sort(times_partial.begin(), times_partial.end());
		times_partial.erase(unique(times_partial.begin(), times_partial.end()), times_partial.end());
		
		XBlock.outZone[0].OutputT = times_partial;
	}

	// Sort the times for output
	std::sort(times.begin(), times.end());
	times.erase(unique(times.begin(), times.end()), times.end());
	
	printf("Output Times:\n");
	for (int k = 0; k < times.size(); k++)
	{
		printf("%e, ", times[k]);
	}
	printf("\n");
	
	

	OutputT = times;
}
