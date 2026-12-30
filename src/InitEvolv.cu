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


#include "InitEvolv.h"

#include "InitEvolv.h"

/**
 * @brief Initialize evolving variables for the simulation.
 *
 * Handles hotstart, coldstart, and warmstart initialization of water level, velocity, and bathymetry arrays.
 * Applies offsets and boundary conditions as needed.
 *
 * @tparam T Data type (float or double)
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param XForcing Forcing/boundary conditions
 * @param XEv Evolving variables (output)
 * @param zb Bathymetry array (input/output)
 * @return 1 if hotstart succeeded, 0 if cold/warm start was used
 */
template <class T> int initevolv(Param XParam, BlockP<T> XBlock,Forcing<float> XForcing, EvolvingP<T> &XEv,T* &zb)
{
	//move this to a subroutine
	int hotstartsucess = 0;
	if (!XParam.hotstartfile.empty())
	{
		// hotstart
		log("\tHotstart file used : " + XParam.hotstartfile);

		hotstartsucess = readhotstartfile(XParam, XBlock, XEv, zb);

		//add offset if present
		if (T(XParam.zsoffset) != T(0.0)) // apply specified zsoffset
		{
			printf("\t\tadd offset to zs and hh... ");
			//
			AddZSoffset(XParam, XBlock, XEv, zb);

		}


		if (hotstartsucess == 0)
		{
			printf("\t\tFailed...  ");
			write_text_to_log_file("\tHotstart failed switching to cold start");
		}
	}


	
	if (XParam.hotstartfile.empty() || hotstartsucess == 0)
	{
		//printf("Cold start  ");
		//log("Cold start");
		//Cold start
		// 2 options:
		//		(1) if zsinit is set, then apply zsinit everywhere
		//		(2) zsinit is not set so interpolate from boundaries. (if no boundaries were specified set zsinit to zeros and apply case (1))

		//Param defaultParam;
		//!leftWLbnd.empty()

		//case 0 (i.e. zsinint not specified by user and no boundaries were specified)
		bool bndison = false;
		for (int iseg = 0; iseg < XForcing.bndseg.size(); iseg++)
		{
			if (XForcing.bndseg[iseg].on)
			{
				bndison = true;
			}
		}


		
		if (std::isnan(XParam.zsinit) && (!bndison)) //zsinit is default
		{
			XParam.zsinit = 0.0; // better default value than nan
		}
		
		//case 1 cold start
		
		if (!std::isnan(XParam.zsinit)) // apply specified zsinit
		{
			log("\tCold start");
			int coldstartsucess = 0;
			coldstartsucess = coldstart(XParam, XBlock, zb, XEv);
			
		}
		// case 2 warm start
		else // lukewarm start i.e. inv. dist interpolation of zs at bnds // Argggh!
		{
			log("\tWarm start");
			warmstart(XParam, XForcing, XBlock, zb, XEv);
			
		}// end else
		
	}
	return hotstartsucess;
}
template int initevolv<float>(Param XParam, BlockP<float> XBlock, Forcing<float> XForcing, EvolvingP<float> &XEv, float* &zb);
template int initevolv<double>(Param XParam, BlockP< double > XBlock, Forcing<float> XForcing, EvolvingP< double > &XEv, double* &zb);


/**
 * @brief Cold start initialization of evolving variables.
 *
 * Sets initial water level, velocity, and bathymetry arrays for all blocks using specified zsinit and zsoffset.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param zb Bathymetry array
 * @param XEv Evolving variables (output)
 * @return Success flag (1 if successful)
 */
template <class T>
int coldstart(Param XParam, BlockP<T> XBlock, T* zb, EvolvingP<T> & XEv)
{
	T zzini = std::isnan(XParam.zsinit)? T(0.0): T(XParam.zsinit);
	T zzoffset = T(XParam.zsoffset);
	

	
	int coldstartsucess = 0;
	int ib;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XBlock.active[ibl];
		for (int j = 0; j < XParam.blkwidth; j++)
		{
			for (int i = 0; i < XParam.blkwidth; i++)
			{
				int n = (i + XParam.halowidth) + (j + XParam.halowidth) * XParam.blkmemwidth + ib * XParam.blksize;
				
				XEv.u[n] = T(0.0);
				XEv.v[n] = T(0.0);
				//zb[n] = 0.0f;
				XEv.zs[n] = utils::max(zzini + zzoffset, zb[n]);
				
				//if (i >= 64 && i < 82)
				//{
				//	zs[n] = max(zsbnd+0.2f, zb[i + j*nx]);
				//}
				XEv.h[n] = utils::max(XEv.zs[n] - zb[n], T(0.0));//0.0 or XParam.eps ??
			}
		}
	}
	
	coldstartsucess = 1;
	return coldstartsucess;
}

/**
 * @brief Warm start initialization using boundary conditions and interpolation.
 *
 * Sets initial water level, velocity, and bathymetry arrays for all blocks using boundary segments and atmospheric pressure forcing.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XForcing Forcing/boundary conditions
 * @param XBlock Block parameters
 * @param zb Bathymetry array
 * @param XEv Evolving variables (output)
 */
template <class T>
void warmstart(Param XParam, Forcing<float> XForcing, BlockP<T> XBlock, T* zb, EvolvingP<T>& XEv)
{
	int nuni=0;
	int ndyn=0;

	T zsbnduni=T(0.0);
	T zsbnd;
	for (int iseg = 0; iseg < XForcing.bndseg.size(); iseg++)
	{
		if (XForcing.bndseg[iseg].on)
		{
			if (XForcing.bndseg[iseg].uniform)
			{
				nuni++;

				int SLstepinbnd = 1;

				double difft = XForcing.bndseg[iseg].data[SLstepinbnd].time - XParam.totaltime;
				while (difft < 0.0)
				{
					SLstepinbnd++;
					difft = XForcing.bndseg[iseg].data[SLstepinbnd].time - XParam.totaltime;
				}

				//itime = SLstepinbnd - 1.0 + (totaltime - bndseg.data[SLstepinbnd - 1].time) / (bndseg.data[SLstepinbnd].time - bndseg.data[SLstepinbnd - 1].time);
				zsbnduni = zsbnduni + interptime(XForcing.bndseg[iseg].data[SLstepinbnd].wspeed, XForcing.bndseg[iseg].data[SLstepinbnd - 1].wspeed, XForcing.bndseg[iseg].data[SLstepinbnd].time - XForcing.bndseg[iseg].data[SLstepinbnd - 1].time, XParam.totaltime - XForcing.bndseg[iseg].data[SLstepinbnd - 1].time);

			}
			else
			{
				ndyn++;
				Forcingthisstep(XParam, XParam.totaltime, XForcing.bndseg[iseg].WLmap);
			}
		}
	}
	if (nuni > 0)
	{
		zsbnduni = zsbnduni / nuni;
	}

	int ib;
	double xi, yi;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XBlock.active[ibl];
		for (int j = 0; j < XParam.blkwidth; j++)
		{
			for (int i = 0; i < XParam.blkwidth; i++)
			{
				int n = (i + XParam.halowidth) + (j + XParam.halowidth) * XParam.blkmemwidth + ib * XParam.blksize;

				double levdx = calcres(XParam.dx, XBlock.level[ib]);
				xi = XParam.xo + XBlock.xo[ib] + i * levdx;
				yi = XParam.yo + XBlock.yo[ib] + j * levdx;

				zsbnd = zsbnduni;

				if (ndyn > 0)
				{
					zsbnd = zsbnduni * nuni;
					
					for (int iseg = 0; iseg < XForcing.bndseg.size(); iseg++)
					{
						if (XForcing.bndseg[iseg].on && !XForcing.bndseg[iseg].uniform)
						{
							//
							zsbnd = zsbnd + float(interp2BUQ(xi, yi, XForcing.bndseg[iseg].WLmap));
						}
					}

					zsbnd = zsbnd / (nuni + ndyn);
				}

				if (XParam.atmpforcing)
				{
					float atmpi;

					if (XForcing.Atmp.uniform)
					{
						atmpi = float(XForcing.Atmp.nowvalue);
					}
					else
					{
						atmpi = float(interp2BUQ(xi, yi, XForcing.Atmp));
					}
					zsbnd = zsbnd - (atmpi - (T)XParam.Paref) * (T)XParam.Pa2m;
				}

				XEv.zs[n] = utils::max(zsbnd, zb[n]);
				XEv.h[n] = utils::max(XEv.zs[n] - zb[n], T(0.0));
				XEv.u[n] = T(0.0);
				XEv.v[n] = T(0.0);
			}
		}
	}

}


/**
 * @brief Legacy warm start initialization using inverse distance to boundaries.
 *
 * Sets initial water level, velocity, and bathymetry arrays for all blocks using inverse distance interpolation from boundaries.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XForcing Forcing/boundary conditions
 * @param XBlock Block parameters
 * @param zb Bathymetry array
 * @param XEv Evolving variables (output)
 */
template <class T>
void warmstartold(Param XParam,Forcing<float> XForcing, BlockP<T> XBlock, T* zb, EvolvingP<T>& XEv)
{
	// This function read water level boundary if they have been setup and calculate the distance to the boundary 
	// toward the end the water level value is calculated as an inverse distance to the available boundaries.
	// While this may look convoluted its working quite simply.
	// look for each boundary side and calculate the closest water level value and the distance to that value

	double zsleft = 0.0;
	double zsright = 0.0;
	double zstop = 0.0;
	double zsbot = 0.0;
	T zsbnd = 0.0;

	double distleft, distright, disttop, distbot;

	double lefthere = 0.0;
	double righthere = 0.0;
	double tophere = 0.0;
	double bothere = 0.0;

	double xi, yi, jj, ii;
	int ib;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XBlock.active[ibl];
		for (int j = 0; j < XParam.blkwidth; j++)
		{
			for (int i = 0; i < XParam.blkwidth; i++)
			{
				int n = (i + XParam.halowidth) + (j + XParam.halowidth) * XParam.blkmemwidth + ib * XParam.blksize;

				double levdx = calcres(XParam.dx, XBlock.level[ib]);
				xi = XParam.xo + XBlock.xo[ib] + i * levdx;
				yi = XParam.yo + XBlock.yo[ib] + j * levdx;

				disttop = max((XParam.ymax - yi) / levdx, 0.1);//max((double)(ny - 1) - j, 0.1);// WTF is that 0.1? // distleft cannot be 0 //theoretical minumun is 0.5?
				distbot = max((yi - XParam.yo) / levdx, 0.1);
				distleft = max((xi - XParam.xo) / levdx, 0.1);//max((double)i, 0.1);
				distright = max((XParam.xmax - xi) / levdx, 0.1);//max((double)(nx - 1) - i, 0.1);

				jj = (yi - XParam.yo) / (XParam.ymax - XParam.yo);
				ii = (xi - XParam.xo) / (XParam.xmax - XParam.xo);

				if (XForcing.left.on)
				{
					lefthere = 1.0;
					int SLstepinbnd = 1;



					// Do this for all the corners
					//Needs limiter in case WLbnd is empty
					double difft = XForcing.left.data[SLstepinbnd].time - XParam.totaltime;

					while (difft < 0.0)
					{
						SLstepinbnd++;
						difft = XForcing.left.data[SLstepinbnd].time - XParam.totaltime;
					}
					std::vector<double> zsbndvec;
					for (int k = 0; k < XForcing.left.data[SLstepinbnd].wlevs.size(); k++)
					{
						zsbndvec.push_back(interptime(XForcing.left.data[SLstepinbnd].wlevs[k], XForcing.left.data[SLstepinbnd - 1].wlevs[k], XForcing.left.data[SLstepinbnd].time - XForcing.left.data[SLstepinbnd - 1].time, XParam.totaltime - XForcing.left.data[SLstepinbnd - 1].time));

					}
					if (zsbndvec.size() == 1)
					{
						zsleft = zsbndvec[0];
					}
					else
					{
						int iprev = utils::min(utils::max((int)floor(jj * (zsbndvec.size() - 1)), 0), (int)zsbndvec.size() - 2);
						int inext = iprev + 1;
						// here interp time is used to interpolate to the right node rather than in time...
						zsleft = interptime(zsbndvec[inext], zsbndvec[iprev], 1.0, (double)(jj * (zsbndvec.size() - 1) - iprev));
					}

				}

				if (XForcing.right.on)
				{
					int SLstepinbnd = 1;
					righthere = 1.0;


					// Do this for all the corners
					//Needs limiter in case WLbnd is empty
					double difft = XForcing.right.data[SLstepinbnd].time - XParam.totaltime;

					while (difft < 0.0)
					{
						SLstepinbnd++;
						difft = XForcing.right.data[SLstepinbnd].time - XParam.totaltime;
					}
					std::vector<double> zsbndvec;
					for (int k = 0; k < XForcing.right.data[SLstepinbnd].wlevs.size(); k++)
					{
						zsbndvec.push_back(interptime(XForcing.right.data[SLstepinbnd].wlevs[k], XForcing.right.data[SLstepinbnd - 1].wlevs[k], XForcing.right.data[SLstepinbnd].time - XForcing.right.data[SLstepinbnd - 1].time, XParam.totaltime - XForcing.right.data[SLstepinbnd - 1].time));

					}
					if (zsbndvec.size() == 1)
					{
						zsright = zsbndvec[0];
					}
					else
					{
						int iprev = utils::min(utils::max((int)floor(jj * (zsbndvec.size() - 1)), 0), (int)zsbndvec.size() - 2);
						int inext = iprev + 1;
						// here interp time is used to interpolate to the right node rather than in time...
						zsright = interptime(zsbndvec[inext], zsbndvec[iprev], 1.0, (double)(jj * (zsbndvec.size() - 1) - iprev));
					}


				}
				if (XForcing.bot.on)
				{
					int SLstepinbnd = 1;
					bothere = 1.0;




					// Do this for all the corners
					//Needs limiter in case WLbnd is empty
					double difft = XForcing.bot.data[SLstepinbnd].time - XParam.totaltime;

					while (difft < 0.0)
					{
						SLstepinbnd++;
						difft = XForcing.bot.data[SLstepinbnd].time - XParam.totaltime;
					}
					std::vector<double> zsbndvec;
					for (int k = 0; k < XForcing.bot.data[SLstepinbnd].wlevs.size(); k++)
					{
						zsbndvec.push_back(interptime(XForcing.bot.data[SLstepinbnd].wlevs[k], XForcing.bot.data[SLstepinbnd - 1].wlevs[k], XForcing.bot.data[SLstepinbnd].time - XForcing.bot.data[SLstepinbnd - 1].time, XParam.totaltime - XForcing.bot.data[SLstepinbnd - 1].time));

					}
					if (zsbndvec.size() == 1)
					{
						zsbot = zsbndvec[0];
					}
					else
					{
						int iprev = utils::min(utils::max((int)floor(ii * (zsbndvec.size() - 1)), 0), (int)zsbndvec.size() - 2);
						int inext = iprev + 1;
						// here interp time is used to interpolate to the right node rather than in time...
						zsbot = interptime(zsbndvec[inext], zsbndvec[iprev], 1.0, (double)(ii * (zsbndvec.size() - 1) - iprev));
					}

				}
				if (XForcing.top.on)
				{
					int SLstepinbnd = 1;
					tophere = 1.0;




					// Do this for all the corners
					//Needs limiter in case WLbnd is empty
					double difft = XForcing.top.data[SLstepinbnd].time - XParam.totaltime;

					while (difft < 0.0)
					{
						SLstepinbnd++;
						difft = XForcing.top.data[SLstepinbnd].time - XParam.totaltime;
					}
					std::vector<double> zsbndvec;
					for (int k= 0; k < XForcing.top.data[SLstepinbnd].wlevs.size(); k++)
					{
						zsbndvec.push_back(interptime(XForcing.top.data[SLstepinbnd].wlevs[k], XForcing.top.data[SLstepinbnd - 1].wlevs[k], XForcing.top.data[SLstepinbnd].time - XForcing.top.data[SLstepinbnd - 1].time, XParam.totaltime - XForcing.top.data[SLstepinbnd - 1].time));

					}
					if (zsbndvec.size() == 1)
					{
						zstop = zsbndvec[0];
					}
					else
					{
						int iprev = utils::min(utils::max((int)floor(ii * (zsbndvec.size() - 1)), 0), (int)zsbndvec.size() - 2);
						int inext = iprev + 1;
						// here interp time is used to interpolate to the right node rather than in time...
						zstop = interptime(zsbndvec[inext], zsbndvec[iprev], 1.0, (double)(ii * (zsbndvec.size() - 1) - iprev));
					}

				}


				zsbnd = T(((zsleft / distleft) * lefthere + (zsright / distright) * righthere + (zstop / disttop) * tophere + (zsbot / distbot) * bothere) / ((1.0 / distleft) * lefthere + (1.0 / distright) * righthere + (1.0 / disttop) * tophere + (1.0 / distbot) * bothere));

				if (XParam.atmpforcing)
				{
					float atmpi;

					if (XForcing.Atmp.uniform)
					{
						atmpi = float(XForcing.Atmp.nowvalue);
					}
					else
					{
						atmpi = float(interp2BUQ(xi, yi, XForcing.Atmp));
					}
					zsbnd = zsbnd - (atmpi- (T)XParam.Paref) * (T)XParam.Pa2m;
				}

				XEv.zs[n] = utils::max(zsbnd, zb[n]);
				XEv.h[n] = utils::max(XEv.zs[n] - zb[n], T(0.0));
				XEv.u[n] = T(0.0);
				XEv.v[n] = T(0.0);



			}
		}
	}
}


/**
 * @brief Add offset to surface elevation (zs) and update water depth (h).
 *
 * Applies zsoffset to zs and updates h for all blocks where h > eps.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param XEv Evolving variables (input/output)
 * @param zb Bathymetry array
 * @return Success flag (1 if successful)
 */
template <class T>
int AddZSoffset(Param XParam, BlockP<T> XBlock, EvolvingP<T> &XEv, T*zb)
{
	int success = 1;
	int ib;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XBlock.active[ibl];
		for (int j = 0; j < XParam.blkwidth; j++)
		{
			for (int i = 0; i < XParam.blkwidth; i++)
			{
				int n = memloc(XParam, i, j, ib);

				if (XEv.h[n] > XParam.eps)
				{

					XEv.zs[n] = max(XEv.zs[n] + T(XParam.zsoffset), zb[n]);

					XEv.h[n] = utils::max(XEv.zs[n] - zb[n], T(0.0));
				}
			}

		}
	}

	return success;
}


/**
 * @brief Read BG_Flood hotstart file and extract block attributes.
 *
 * Opens NetCDF hotstart file, checks for BG_Flood attribute, and closes file.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param XEv Evolving variables
 * @param zb Bathymetry array
 * @return Status code
 */
template <class T>
int readhotstartfileBG(Param XParam, BlockP<T> XBlock, EvolvingP<T>& XEv, T*& zb)
{
	int status;
	int ncid;
	//int dimids[NC_MAX_VAR_DIMS];   // dimension IDs 
	int ib;
	//double scalefac = 1.0;
	//double offset = 0.0;

	std::string zbname, zsname, hname, uname, vname, xname, yname;
	// Open the file for read access
	//netCDF::NcFile dataFile(XParam.hotstartfile, NcFile::read);

	bool isBG_Flood = false;

	int BG_vers = -999;

	// read ncfile attribute and see if BG_flood global attribute exists.
	//Open NC file
	printf("Open file...");
	status = nc_open(XParam.hotstartfile.c_str(), NC_NOWRITE, &ncid);

	status = nc_get_att_int(ncid, NC_GLOBAL, "BG_Flood", &BG_vers);

	//isBG_Flood = BG_vers >= 0)
	
	status = nc_close(ncid);
	
	
	
}

/**
 * @brief Read hotstart file and initialize evolving variables and bathymetry.
 *
 * Reads NetCDF hotstart file, extracts variables, and fills arrays for all blocks.
 * Handles missing variables and applies edge corrections.
 *
 * @tparam T Data type
 * @param XParam Simulation parameters
 * @param XBlock Block parameters
 * @param XEv Evolving variables (output)
 * @param zb Bathymetry array (output)
 * @return Success flag (1 if successful, 0 if fallback to cold start)
 */
template <class T>
int readhotstartfile(Param XParam, BlockP<T> XBlock, EvolvingP<T>& XEv, T*& zb)
{
	int status;
	int ncid;
	//int dimids[NC_MAX_VAR_DIMS];   // dimension IDs 
	int ib;
	//double scalefac = 1.0;
	//double offset = 0.0;
	
	std::string zbname, zsname, hname, uname, vname, xname, yname;
	// Open the file for read access
	//netCDF::NcFile dataFile(XParam.hotstartfile, NcFile::read);


	//Open NC file
	printf("Open file...");
	status = nc_open(XParam.hotstartfile.c_str(), NC_NOWRITE, &ncid);


	//bool isBG_Flood = false;

	// read ncfile attribute and see if BG_flood global attribute exists.

	//if it exist read each level separatly otherwise look for the following variables 

	if (status != NC_NOERR) handle_ncerror(status);
	zbname = checkncvarname(ncid, "zb", "z", "ZB", "Z", "zb_P0");
	zsname = checkncvarname(ncid, "zs", "eta", "ZS", "ETA", "zs_P0");
	hname = checkncvarname(ncid, "h", "hh", "hhh", "hhhh", "h_P0");
	uname = checkncvarname(ncid, "u", "uu", "uvel", "UVEL", "u_P0");
	vname = checkncvarname(ncid, "v", "vv", "vvel", "VVEL", "v_P0");

	//by default we assume that the x axis is called "xx" but that is not sure "x" shoudl be accepted and so does "lon" for spherical grid
	// The folowing section figure out which one is in the file and if none exits with the netcdf error
	// default name is "xx"
	//xname = checkncvarname(ncid, "x", "xx","lon","Lon");
	//yname = checkncvarname(ncid, "y", "yy", "lat", "Lat");

	status = nc_close(ncid);


	// First we should read x and y coordinates
	// Just as with other variables we expect the file follow the output naming convention of "xx" and "yy" both as a dimension and a variable
	StaticForcingP<float> zbhotstart, zshotstart, hhotstart, uhotstart, vhotstart;

	// Read hotstart block info if it exist
	// By default reuse mesh-layout
	// for now we pretend hotstart are just unifomr maesh layout



	//if hotstart has zb variable overright the previous ne
	//printf("Found variables: ");
	if (!zbname.empty())
	{
		//zb is set
		zbhotstart = readfileinfo(XParam.hotstartfile + "?" + zbname, zbhotstart);

		readstaticforcing(XParam.hotstep, zbhotstart);
		interp2BUQ(XParam, XBlock, zbhotstart, zb);

		//because we set the edges around empty blocks we need the set the edges for zs too
		// otherwise we create some gitantic waves at the edges of empty blocks
		setedges(XParam, XBlock, zb);



	}
	// second check if zs or hh are in the file


	//zs Section
	if (!zsname.empty())
	{
		log(" zs... ");

		zshotstart = readfileinfo(XParam.hotstartfile + "?" + zsname, zshotstart);
		//readforcingmaphead(zshotstart);
		readstaticforcing(XParam.hotstep, zshotstart);

		interp2BUQ(XParam, XBlock, zshotstart, XEv.zs);

		setedges(XParam, XBlock, XEv.zs);

		//setedges(XParam.nblk, leftblk, rightblk, topblk, botblk, zs);

		//check sanity
		for (int ibl = 0; ibl < XParam.nblk; ibl++)
		{
			ib = XBlock.active[ibl];
			for (int j = 0; j < XParam.blkwidth; j++)
			{
				for (int i = 0; i < XParam.blkwidth; i++)
				{
					int n = (i + XParam.halowidth) + (j + XParam.halowidth) * XParam.blkmemwidth + ib * XParam.blksize;
					XEv.zs[n] = utils::max(XEv.zs[n], zb[n]);
					//unpacked_value = packed_value * scale_factor + add_offset
				}
			}
		}


	}
	else
	{
		//Variable not found
		//It's ok if hh is specified
		log("zs not found in hotstart file. Looking for hh... ");

	}

	//hh section
	if (!hname.empty())
	{
		log("h... ");
		hhotstart = readfileinfo(XParam.hotstartfile + "?" + hname, hhotstart);
		//readforcingmaphead(zshotstart);
		readstaticforcing(XParam.hotstep, hhotstart);

		interp2BUQ(XParam, XBlock, hhotstart, XEv.h);

		setedges(XParam, XBlock, XEv.h);

		//if zs was not specified
		if (zsname.empty())
		{
			for (int ibl = 0; ibl < XParam.nblk; ibl++)
			{
				ib = XBlock.active[ibl];
				for (int j = 0; j < XParam.blkwidth; j++)
				{
					for (int i = 0; i < XParam.blkwidth; i++)
					{
						int n = (i + XParam.halowidth) + (j + XParam.halowidth) * XParam.blkmemwidth + ib * XParam.blksize;
						XEv.zs[n] = zb[n] + XEv.h[n];
						//unpacked_value = packed_value * scale_factor + add_offset
					}
				}
			}

		}
		


	}
	else
	{
		//if both zs and h were not specified
		if (zsname.empty() && hname.empty())
		{
			//Variable not found
			//It's ok if hh is specified
			log("neither zs nor hh were found in hotstart file. this is not a valid hotstart file. using a cold start instead");
			return 0;
		}
		else
		{
			//zs was specified but not h
			for (int ibl = 0; ibl < XParam.nblk; ibl++)
			{
				ib = XBlock.active[ibl];
				for (int j = 0; j < XParam.blkwidth; j++)
				{
					for (int i = 0; i < XParam.blkwidth; i++)
					{
						int n = memloc(XParam, i, j, ib);


						XEv.h[n] = utils::max(XEv.zs[n] - zb[n], T(0.0));
					}

				}
			}

		}
	}

	//u Section

	if (!uname.empty())
	{
		log("u... ");
		uhotstart = readfileinfo(XParam.hotstartfile + "?" + uname, uhotstart);
		//readforcingmaphead(zshotstart);
		readstaticforcing(XParam.hotstep, uhotstart);

		interp2BUQ(XParam, XBlock, uhotstart, XEv.u);

		setedges(XParam, XBlock, XEv.u);

	}
	else
	{
		InitArrayBUQ(XParam, XBlock, (T)0.0, XEv.u);
	}

	//vv section

	if (!vname.empty())
	{
		log("v... ");
		vhotstart = readfileinfo(XParam.hotstartfile + "?" + vname, vhotstart);
		//readforcingmaphead(zshotstart);
		readstaticforcing(XParam.hotstep, vhotstart);

		interp2BUQ(XParam, XBlock, vhotstart, XEv.v);

		setedges(XParam, XBlock, XEv.v);


	}
	else
	{
		InitArrayBUQ(XParam,XBlock, (T)0.0, XEv.v);
	}
	//status = nc_get_var_float(ncid, hh_id, zb);
	status = nc_close(ncid);



	return 1;

}
template int readhotstartfile<float>(Param XParam, BlockP<float> XBlock, EvolvingP<float>& XEv, float*& zb);
template int readhotstartfile<double>(Param XParam, BlockP<double> XBlock, EvolvingP<double>& XEv, double*& zb);

namespace {

template <class T>
void tryEnqueueWetCell(
	const Param& XParam,
	const std::vector<int>& blkToIdx,
	const T* zb,
	const EvolvingP<T>& XEv,
	std::vector<unsigned char>& visited,
	std::vector<size_t>& queue,
	int nb,
	int ni,
	int nj)
{
	int W = XParam.blkwidth;
	if (nb < 0 || nb >= XParam.nblkmem || ni < 0 || ni >= W || nj < 0 || nj >= W)
	{
		return;
	}
	int nibl = blkToIdx[nb];
	if (nibl < 0)
	{
		return;
	}
	size_t cellsPerBlk = static_cast<size_t>(W) * static_cast<size_t>(W);
	size_t ncid = static_cast<size_t>(nibl) * cellsPerBlk + static_cast<size_t>(nj) * static_cast<size_t>(W) + static_cast<size_t>(ni);
	if (visited[ncid])
	{
		return;
	}
	int nloc = memloc(XParam, ni, nj, nb);
	if (zb[nloc] < T(XParam.mask) && XEv.h[nloc] > T(XParam.eps))
	{
		visited[ncid] = 1;
		queue.push_back(ncid);
	}
}

template <class T>
void enqueueFaceNeighbors(
	const Param& XParam,
	const BlockP<T>& XBlock,
	const std::vector<int>& blkToIdx,
	const T* zb,
	const EvolvingP<T>& XEv,
	std::vector<unsigned char>& visited,
	std::vector<size_t>& queue,
	int ib,
	int nbLo,
	int nbHi,
	const int* oppLo,
	int t,
	int targetFixed,
	bool stepAlongX)
{
	if (nbLo < 0 || nbLo >= XParam.nblkmem)
	{
		return;
	}
	int W = XParam.blkwidth;
	int H = W / 2;

	auto enqueueAt = [&](int nb, int nt) {
		if (stepAlongX)
		{
			tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, nb, targetFixed, nt);
		}
		else
		{
			tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, nb, nt, targetFixed);
		}
	};

	if (nbLo == ib)
	{
		// Lower half is a domain/AOI boundary; upper half may still border a finer block
		if (t >= H && nbHi != ib)
		{
			int nt0 = (t - H) * 2;
			enqueueAt(nbHi, nt0);
			enqueueAt(nbHi, nt0 + 1);
		}
	}
	else if (XBlock.level[nbLo] == XBlock.level[ib])
	{
		enqueueAt(nbLo, t);
	}
	else if (XBlock.level[nbLo] > XBlock.level[ib])
	{
		if (t < H)
		{
			int nt0 = t * 2;
			enqueueAt(nbLo, nt0);
			enqueueAt(nbLo, nt0 + 1);
		}
		else if (nbHi != ib)
		{
			int nt0 = (t - H) * 2;
			enqueueAt(nbHi, nt0);
			enqueueAt(nbHi, nt0 + 1);
		}
	}
	else
	{
		// Neighbor block is one level coarser: map fine tangential cell onto shared coarse face
		int nt = (oppLo[nbLo] == ib) ? (t / 2) : (H + t / 2);
		enqueueAt(nbLo, nt);
	}
}

template <class T>
size_t seedBoundarySide(
	const Param& XParam,
	const BlockP<T>& XBlock,
	const std::vector<int>& blkToIdx,
	const T* zb,
	const EvolvingP<T>& XEv,
	std::vector<unsigned char>& visited,
	std::vector<size_t>& queue,
	const bndsegmentside& side,
	const int* bndLo,
	const int* bndHi,
	int fixedCoord,
	bool isXFace)
{
	int W = XParam.blkwidth;
	int H = W / 2;
	size_t facesChecked = 0;

	for (int k = 0; k < side.nblk; k++)
	{
		int ib = side.blk[k];
		if (ib < 0 || ib >= XParam.nblkmem || blkToIdx[ib] < 0)
		{
			continue;
		}
		if (bndLo[ib] == ib)
		{
			for (int t = 0; t < H; t++)
			{
				facesChecked++;
				if (isXFace)
				{
					tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, ib, fixedCoord, t);
				}
				else
				{
					tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, ib, t, fixedCoord);
				}
			}
		}
		if (bndHi[ib] == ib)
		{
			for (int t = H; t < W; t++)
			{
				facesChecked++;
				if (isXFace)
				{
					tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, ib, fixedCoord, t);
				}
				else
				{
					tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, ib, t, fixedCoord);
				}
			}
		}
	}
	return facesChecked;
}

} // namespace

/**
 * @brief Remove disconnected initial wet depressions (puddles) on cold/warm start.
 *
 * Performs a 4-connected breadth-first flood fill across BG_Flood's multi-resolution
 * Block Uniform Quadtree (BUQ) mesh starting from explicit depuddleseed coordinates
 * (if provided) or wet cells on open/forced water-level boundary segments.
 * Wet cells not hydrologically connected to any seed are reset to dry (h = 0, zs = zb, u = v = 0).
 *
 * @tparam T Data type (float or double)
 * @param XParam Simulation parameters
 * @param XForcing Forcing and boundary segment definitions (after Initbndblks)
 * @param XBlock BUQ block topology and metadata
 * @param zb Bed elevation array
 * @param XEv Evolving state arrays (updated in place)
 */
template <class T>
void depuddleColdStart(Param XParam, Forcing<float> XForcing, BlockP<T> XBlock, T* zb, EvolvingP<T>& XEv)
{
	int W = XParam.blkwidth;
	if (XParam.nblk <= 0 || XParam.nblkmem <= 0 || W <= 0)
	{
		return;
	}

	size_t cellsPerBlk = static_cast<size_t>(W) * static_cast<size_t>(W);
	size_t totalCells = static_cast<size_t>(XParam.nblk) * cellsPerBlk;

	std::vector<int> blkToIdx(static_cast<size_t>(XParam.nblkmem), -1);
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		if (ib >= 0 && ib < XParam.nblkmem)
		{
			blkToIdx[ib] = ibl;
		}
	}

	std::vector<unsigned char> visited(totalCells, 0);
	std::vector<size_t> queue;

	if (!XParam.depuddleseeds.empty())
	{
		for (size_t s = 0; s < XParam.depuddleseeds.size(); s++)
		{
			double sx = XParam.depuddleseeds[s].x;
			double sy = XParam.depuddleseeds[s].y;
			bool foundBlock = false;
			for (int ibl = 0; ibl < XParam.nblk; ibl++)
			{
				int ib = XBlock.active[ibl];
				double levdx = calcres(XParam.dx, XBlock.level[ib]);
				double blkxmin = XParam.xo + static_cast<double>(XBlock.xo[ib]) - 0.5 * levdx;
				double blkymin = XParam.yo + static_cast<double>(XBlock.yo[ib]) - 0.5 * levdx;
				double blkxmax = blkxmin + static_cast<double>(W) * levdx;
				double blkymax = blkymin + static_cast<double>(W) * levdx;

				if (sx >= blkxmin && sx <= blkxmax && sy >= blkymin && sy <= blkymax)
				{
					foundBlock = true;
					int ci = utils::min(utils::max(static_cast<int>(std::floor((sx - blkxmin) / levdx)), 0), W - 1);
					int cj = utils::min(utils::max(static_cast<int>(std::floor((sy - blkymin) / levdx)), 0), W - 1);
					int n = memloc(XParam, ci, cj, ib);
					if (zb[n] < T(XParam.mask) && XEv.h[n] > T(XParam.eps))
					{
						tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, ib, ci, cj);
					}
					else
					{
						log("\tWARNING: depuddleseed (" + std::to_string(sx) + ", " + std::to_string(sy) + ") lies on a dry or masked cell.");
					}
					break;
				}
			}
			if (!foundBlock)
			{
				log("\tWARNING: depuddleseed (" + std::to_string(sx) + ", " + std::to_string(sy) + ") lies outside the active model domain.");
			}
		}

		if (queue.empty())
		{
			log("\tWARNING: depuddle skipped because none of the specified depuddleseed locations are wet.");
			return;
		}
	}
	else
	{
		bool hasWaterLevelBnd = false;
		bool hasOpenBnd = false;
		for (size_t s = 0; s < XForcing.bndseg.size(); s++)
		{
			if (XForcing.bndseg[s].on || XForcing.bndseg[s].type >= 2)
			{
				hasWaterLevelBnd = true;
			}
			if (XForcing.bndseg[s].type != 0)
			{
				hasOpenBnd = true;
			}
		}

		if (!hasWaterLevelBnd && !hasOpenBnd)
		{
			log("\tWARNING: depuddle is enabled, but no depuddleseed or open boundary was found; skipping depuddling.");
			return;
		}

		size_t bndFacesChecked = 0;
		for (size_t s = 0; s < XForcing.bndseg.size(); s++)
		{
			const bndsegment& seg = XForcing.bndseg[s];
			bool useSeg = hasWaterLevelBnd ? (seg.on || seg.type >= 2) : (seg.type != 0);
			if (!useSeg)
			{
				continue;
			}

			bool onlyLeft = (case_insensitive_compare(seg.polyfile, std::string("left")) == 0);
			bool onlyRight = (case_insensitive_compare(seg.polyfile, std::string("right")) == 0);
			bool onlyBot = (case_insensitive_compare(seg.polyfile, std::string("bot")) == 0);
			bool onlyTop = (case_insensitive_compare(seg.polyfile, std::string("top")) == 0);
			bool allSides = !(onlyLeft || onlyRight || onlyBot || onlyTop);

			if (allSides || onlyLeft)
			{
				bndFacesChecked += seedBoundarySide(XParam, XBlock, blkToIdx, zb, XEv, visited, queue, seg.left, XBlock.LeftBot, XBlock.LeftTop, 0, true);
			}
			if (allSides || onlyRight)
			{
				bndFacesChecked += seedBoundarySide(XParam, XBlock, blkToIdx, zb, XEv, visited, queue, seg.right, XBlock.RightBot, XBlock.RightTop, W - 1, true);
			}
			if (allSides || onlyBot)
			{
				bndFacesChecked += seedBoundarySide(XParam, XBlock, blkToIdx, zb, XEv, visited, queue, seg.bot, XBlock.BotLeft, XBlock.BotRight, 0, false);
			}
			if (allSides || onlyTop)
			{
				bndFacesChecked += seedBoundarySide(XParam, XBlock, blkToIdx, zb, XEv, visited, queue, seg.top, XBlock.TopLeft, XBlock.TopRight, W - 1, false);
			}
		}

		if (bndFacesChecked == 0)
		{
			log("\tWARNING: depuddle is enabled, but selected open boundary segments contain no active boundary faces; skipping depuddling.");
			return;
		}
	}

	size_t seedCount = queue.size();
	for (size_t head = 0; head < queue.size(); head++)
	{
		size_t cid = queue[head];
		int ibl = static_cast<int>(cid / cellsPerBlk);
		size_t rem = cid % cellsPerBlk;
		int j = static_cast<int>(rem / static_cast<size_t>(W));
		int i = static_cast<int>(rem % static_cast<size_t>(W));
		int ib = XBlock.active[ibl];

		if (i > 0)
		{
			tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, ib, i - 1, j);
		}
		else
		{
			enqueueFaceNeighbors(XParam, XBlock, blkToIdx, zb, XEv, visited, queue, ib, XBlock.LeftBot[ib], XBlock.LeftTop[ib], XBlock.RightBot, j, W - 1, true);
		}

		if (i + 1 < W)
		{
			tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, ib, i + 1, j);
		}
		else
		{
			enqueueFaceNeighbors(XParam, XBlock, blkToIdx, zb, XEv, visited, queue, ib, XBlock.RightBot[ib], XBlock.RightTop[ib], XBlock.LeftBot, j, 0, true);
		}

		if (j > 0)
		{
			tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, ib, i, j - 1);
		}
		else
		{
			enqueueFaceNeighbors(XParam, XBlock, blkToIdx, zb, XEv, visited, queue, ib, XBlock.BotLeft[ib], XBlock.BotRight[ib], XBlock.TopLeft, i, W - 1, false);
		}

		if (j + 1 < W)
		{
			tryEnqueueWetCell(XParam, blkToIdx, zb, XEv, visited, queue, ib, i, j + 1);
		}
		else
		{
			enqueueFaceNeighbors(XParam, XBlock, blkToIdx, zb, XEv, visited, queue, ib, XBlock.TopLeft[ib], XBlock.TopRight[ib], XBlock.BotLeft, i, 0, false);
		}
	}

	size_t retainedWet = 0;
	size_t depuddledWet = 0;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		size_t blkOffset = static_cast<size_t>(ibl) * cellsPerBlk;
		for (int j = 0; j < W; j++)
		{
			for (int i = 0; i < W; i++)
			{
				int n = memloc(XParam, i, j, ib);
				size_t cid = blkOffset + static_cast<size_t>(j) * static_cast<size_t>(W) + static_cast<size_t>(i);
				if (visited[cid])
				{
					retainedWet++;
				}
				else if (XEv.h[n] > T(0.0))
				{
					if (XEv.h[n] > T(XParam.eps))
					{
						depuddledWet++;
					}
					XEv.h[n] = T(0.0);
					XEv.zs[n] = zb[n];
					XEv.u[n] = T(0.0);
					XEv.v[n] = T(0.0);
				}
			}
		}
	}

	log("\tCold-start depuddling: " + std::to_string(seedCount) + " seed cell(s), "
		+ std::to_string(retainedWet) + " connected wet cell(s) retained, "
		+ std::to_string(depuddledWet) + " disconnected wet cell(s) dried.");
}
template void depuddleColdStart<float>(Param XParam, Forcing<float> XForcing, BlockP<float> XBlock, float* zb, EvolvingP<float>& XEv);
template void depuddleColdStart<double>(Param XParam, Forcing<float> XForcing, BlockP<double> XBlock, double* zb, EvolvingP<double>& XEv);
//template int readhotstartfile<float>(Param XParam, int * leftblk, int *rightblk, int * topblk, int* botblk, double * blockxo, double * blockyo, float * &zs, float * &zb, float * &hh, float *&uu, float * &vv);

//template int readhotstartfile<double>(Param XParam, int * leftblk, int *rightblk, int * topblk, int* botblk, double * blockxo, double * blockyo, double * &zs, double * &zb, double * &hh, double *&uu, double * &vv);
