//////////////////////////////////////////////////////////////////////////////////
//BG_Flood Main function						                                    //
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
//////////////////////////////////////////////////////////////////////////////////

// Wave model tests (Testing.cu tests 20 to 25). Each test writes a small case (bathymetry netcdf file, wave and flow
// boundary files and a parameter file), runs it through the same steps as the main program (Readparamfile, readforcing,
// sanity checks, mesh, initial conditions, wave model initialisation, GPU setup and MainLoop) and compares the result
// with analytical solutions. If a GPU is available the cases are also run on the GPU and compared with the CPU results.

#include "TestingWave.h"


namespace
{
	const double gW = 9.81;

	double TWdisp(double sig, double h)
	{
		return WaveDispersion(sig, h, gW);
	}

	double TWcg(double sig, double h)
	{
		return WaveGroupVelocity(sig, TWdisp(sig, h), h);
	}

	std::string TWfmt(double v, int prec = 4)
	{
		std::ostringstream ss;
		ss.precision(prec);
		ss << std::fixed << v;
		return ss.str();
	}

	bool TWcheck(bool ok, const std::string& msg)
	{
		log("\t\t\t" + std::string(ok ? "[ok]   " : "[FAIL] ") + msg);
		return ok;
	}
}

/**
 * @brief Definition of a wave test case: regular grid of nx*ny cells of size dx (origin x0,y0), bed level function,
 * extra parameter lines and extra files (name, content).
 */
struct WaveTestCase
{
	std::string name;
	int nx = 64;
	int ny = 16;
	double dx = 10.0;
	double x0 = 0.0, y0 = 0.0;
	std::function<double(double, double)> zb;
	std::string params;
	std::vector<std::pair<std::string, std::string>> files;
};

template <class T> struct WaveTestResult
{
	Param XParam;
	WaveParam XWaveParam;
	Forcing<float> XForcing;
	Model<T> XModel;
	Model<T> XModel_g;
	WaveModel<T> XWave;
	WaveModel<T> XWave_g;
};

/**
 * @brief Write the files of a wave test case and run it (same steps as mainwork in BG_Flood.cu).
 * The results are copied back to the CPU structures if the case runs on the GPU.
 */
template <class T> void WaveTestRun(const WaveTestCase& tc, int gpu, WaveTestResult<T>& R)
{
	// Bathymetry (values at the cell centres)
	std::vector<double> xx(tc.nx), yy(tc.ny), zz(size_t(tc.nx) * size_t(tc.ny));
	for (int i = 0; i < tc.nx; i++) { xx[i] = tc.x0 + tc.dx * (i + 0.5); }
	for (int j = 0; j < tc.ny; j++) { yy[j] = tc.y0 + tc.dx * (j + 0.5); }
	for (int j = 0; j < tc.ny; j++)
	{
		for (int i = 0; i < tc.nx; i++)
		{
			zz[size_t(j) * tc.nx + i] = tc.zb(xx[i], yy[j]);
		}
	}
	std::string bathyfile = tc.name + "_bathy.nc";
	std::vector<char> fname(bathyfile.begin(), bathyfile.end()); fname.push_back('\0');
	char zname[] = "z";
	create2dnc(fname.data(), tc.nx, tc.ny, xx.data(), yy.data(), zz.data(), zname);

	for (int n = 0; n < tc.files.size(); n++)
	{
		std::ofstream f(tc.files[n].first);
		f << tc.files[n].second;
	}

	std::string paramfile = tc.name + "_param.txt";
	std::string outfile = tc.name + (gpu >= 0 ? "_GPU" : "_CPU") + ".nc";
	std::remove(outfile.c_str()); // otherwise the model writes to a new file name (outfile_1.nc)
	{
		std::ofstream f(paramfile);
		f << "topo = " << bathyfile << "?z\n";
		f << "gpudevice = " << gpu << "\n";
		f << "zsinit = 0.0\n";
		f << "outfile = " << outfile << "\n";
		f << tc.params;
	}

	log("\t\tRunning " + tc.name + (gpu >= 0 ? " on the GPU" : " on the CPU"));

	Readparamfile(R.XParam, R.XForcing, R.XWaveParam, paramfile);
	readforcing(R.XParam, R.XForcing);
	checkparamsanity(R.XParam, R.XForcing);
	checkwaveparamsanity(R.XParam, R.XWaveParam, R.XForcing);
	InitMesh(R.XParam, R.XForcing, R.XModel);
	InitialConditions(R.XParam, R.XForcing, R.XModel);
	InitialAdaptation(R.XParam, R.XForcing, R.XModel);
	InitWaveModel(R.XParam, R.XWaveParam, R.XForcing, R.XModel, R.XWave);
	SetupGPU(R.XParam, R.XModel, R.XForcing, R.XModel_g);
	SetupWaveGPU(R.XParam, R.XWaveParam, R.XForcing, R.XModel_g, R.XWave, R.XWave_g);
	if (R.XWaveParam.wavemodel && R.XParam.flowmodel && R.XWaveParam.waveflowcoupling)
	{
		R.XModel.wavefx = R.XWave.force.Fx;
		R.XModel.wavefy = R.XWave.force.Fy;
		if (R.XParam.GPUDEVICE >= 0)
		{
			R.XModel_g.wavefx = R.XWave_g.force.Fx;
			R.XModel_g.wavefy = R.XWave_g.force.Fy;
		}
	}

	MainLoop(R.XParam, R.XWaveParam, R.XForcing, R.XModel, R.XModel_g, R.XWave, R.XWave_g);

	if (R.XParam.GPUDEVICE >= 0)
	{
		int nb = R.XParam.nblkmem, bs = R.XParam.blksize;
		CopyGPUtoCPU(nb, bs, R.XModel.evolv.zs, R.XModel_g.evolv.zs);
		CopyGPUtoCPU(nb, bs, R.XModel.evolv.h, R.XModel_g.evolv.h);
		CopyGPUtoCPU(nb, bs, R.XModel.evolv.u, R.XModel_g.evolv.u);
		CopyGPUtoCPU(nb, bs, R.XModel.evolv.v, R.XModel_g.evolv.v);
		if (R.XWaveParam.wavemodel)
		{
			CopyGPUtoCPU(nb, bs, R.XWave.bulk.Hs, R.XWave_g.bulk.Hs);
			CopyGPUtoCPU(nb, bs, R.XWave.bulk.Dir, R.XWave_g.bulk.Dir);
			CopyGPUtoCPU(nb, bs, R.XWave.bulk.Tp, R.XWave_g.bulk.Tp);
			CopyGPUtoCPU(nb, bs, R.XWave.bulk.Hig, R.XWave_g.bulk.Hig);
			CopyGPUtoCPU(nb, bs, R.XWave.bulk.Qb, R.XWave_g.bulk.Qb);
			CopyGPUtoCPU(nb, bs, R.XWave.dissip.Dbr, R.XWave_g.dissip.Dbr);
			CopyGPUtoCPU(nb, bs, R.XWave.force.Sxx, R.XWave_g.force.Sxx);
			CopyGPUtoCPU(nb, bs, R.XWave.force.Fx, R.XWave_g.force.Fx);
			CopyGPUtoCPU(nb, bs, R.XWave.roller.Er, R.XWave_g.roller.Er);
			CopyGPUtoCPU(nb, bs, R.XWave.roller.Dr, R.XWave_g.roller.Dr);
		}
	}
}

/**
 * @brief Value of a 2D array in the cell that contains the point (x, y) (NaN if outside the active blocks).
 */
template <class T> double WaveTestAt(const Param& XParam, const BlockP<T>& XBlock, const T* a, double x, double y)
{
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		double delta = calcres(XParam.dx, XBlock.level[ib]);
		int ix = int(floor((x - XParam.xo - XBlock.xo[ib]) / delta + 0.5));
		int iy = int(floor((y - XParam.yo - XBlock.yo[ib]) / delta + 0.5));
		if (ix >= 0 && ix < XParam.blkwidth && iy >= 0 && iy < XParam.blkwidth)
		{
			return double(a[memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib)]);
		}
	}
	return std::nan("");
}

/**
 * @brief Read the last time step of a (uniform resolution) map output variable from the netcdf output file and store it
 * with the memory layout of the model arrays (the mean variables are reset after each output, so they are only
 * available in the file).
 */
template <class T> std::vector<T> WaveTestReadOutput(const Param& XParam, const BlockP<T>& XBlock, std::string var, int nx, int ny)
{
	std::vector<T> out(size_t(XParam.nblkmem) * size_t(XParam.blksize), T(0.0));
	int ncid, varid, ndims, dimids[4];
	if (nc_open(XParam.outfile.c_str(), NC_NOWRITE, &ncid) != NC_NOERR)
	{
		log("\t\t\tcannot open " + XParam.outfile);
		return out;
	}
	std::string vname = var + "_P0";
	if (nc_inq_varid(ncid, vname.c_str(), &varid) == NC_NOERR)
	{
		size_t nt;
		nc_inq_varndims(ncid, varid, &ndims);
		nc_inq_vardimid(ncid, varid, dimids);
		nc_inq_dimlen(ncid, dimids[0], &nt);
		std::vector<float> slice(size_t(nx) * size_t(ny));
		size_t start[3] = { nt - 1, 0, 0 };
		size_t count[3] = { 1, size_t(ny), size_t(nx) };
		nc_get_vara_float(ncid, varid, start, count, slice.data());
		for (int ibl = 0; ibl < XParam.nblk; ibl++)
		{
			int ib = XBlock.active[ibl];
			double delta = calcres(XParam.dx, XBlock.level[ib]);
			for (int iy = 0; iy < XParam.blkwidth; iy++)
			{
				for (int ix = 0; ix < XParam.blkwidth; ix++)
				{
					int i = int(floor((XBlock.xo[ib] + ix * delta) / XParam.dx));
					int j = int(floor((XBlock.yo[ib] + iy * delta) / XParam.dx));
					if (i >= 0 && i < nx && j >= 0 && j < ny)
					{
						out[memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib)] = T(slice[size_t(j) * nx + i]);
					}
				}
			}
		}
	}
	else
	{
		log("\t\t\tvariable " + vname + " not found in " + XParam.outfile);
	}
	nc_close(ncid);
	return out;
}

/**
 * @brief Maximum absolute difference of a 2D array between two runs of the same case (same mesh) and NaN check.
 */
template <class T> double WaveTestMaxDiff(const Param& XParam, const BlockP<T>& XBlock, const T* a, const T* b)
{
	double d = 0.0;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);
				double di = fabs(double(a[i]) - double(b[i]));
				if (std::isnan(di))
				{
					return std::numeric_limits<double>::infinity();
				}
				d = std::max(d, di);
			}
		}
	}
	return d;
}

/**
 * @brief true if a 2D array has no NaN in the active cells
 */
template <class T> bool WaveTestFinite(const Param& XParam, const BlockP<T>& XBlock, const T* a)
{
	return std::isfinite(WaveTestMaxDiff(XParam, XBlock, a, a));
}

/**
 * @brief Run a case on the CPU, check it, and if a GPU is available run it on the GPU, check it and compare with the CPU.
 */
template <class T> bool WaveTestCPUGPU(const WaveTestCase& tc, int gpu, std::function<bool(WaveTestResult<T>&)> check, std::vector<std::string> cmpvars, double tol)
{
	bool ok = true;
	WaveTestResult<T> Rc;
	WaveTestRun(tc, -1, Rc);
	ok = check(Rc) && ok;
	if (gpu >= 0)
	{
		WaveTestResult<T> Rg;
		WaveTestRun(tc, gpu, Rg);
		ok = check(Rg) && ok;
		for (int n = 0; n < cmpvars.size(); n++)
		{
			const std::string& v = cmpvars[n];
			auto var = [&v](WaveTestResult<T>& R) -> const T* {
				if (v == "Hs") { return R.XWave.bulk.Hs; }
				if (v == "zs") { return R.XModel.evolv.zs; }
				if (v == "Tp") { return R.XWave.bulk.Tp; }
				if (v == "Hig") { return R.XWave.bulk.Hig; }
				return R.XWave.bulk.Dir;
			};
			const T* a = var(Rc);
			const T* b = var(Rg);
			double d = WaveTestMaxDiff(Rc.XParam, Rc.XModel.blocks, a, b);
			ok = TWcheck(d <= tol, tc.name + ": CPU vs GPU max |difference| of " + v + " = " + TWfmt(d, 6) + " (tolerance " + TWfmt(tol, 6) + ")") && ok;
		}
	}
	return ok;
}

static std::string TWbndline(double Hs, double Tp, double Dir, double Dspr)
{
	return "0.0 " + TWfmt(Hs) + " " + TWfmt(Tp) + " " + TWfmt(Dir) + " " + TWfmt(Dspr) + "\n";
}


//==============================================================================
// Test 20: explicit solver (wavemodel = 2)
//==============================================================================

/**
 * @brief Test 20: explicit spectral wave model (wavemodel = 2)
 *
 * a) Propagation over a flat bed (h = 20 m, T = 8 s): position of the energy front after 60 s (cg t), wave height
 *    behind the front and uniformity across the domain with zero gradient (Neumann) lateral boundaries.
 * b) Shoaling on a slope (20 m to 3 m) at normal incidence: steady state wave height against linear theory
 *    (conservation of the energy flux, H/H0 = sqrt(cg0/cg)).
 */
bool WaveTestExplicit(int gpu)
{
	bool ok = true;
	const double T = 8.0, sig = 2.0 * pi / T;

	// a) front propagation
	{
		WaveTestCase tc;
		tc.name = "WaveTest20a";
		tc.nx = 64; tc.ny = 16; tc.dx = 20.0;
		tc.zb = [](double x, double y) { return -20.0; };
		tc.files = { { "WaveTest20_bnd.txt", TWbndline(1.0, T, 270.0, 2.0) } };
		tc.params = "flowmodel = false\nwavemodel = 2\nnfreq = 1\nfmin = 0.125\nndir = 36\nwaveleft = WaveTest20_bnd.txt,2\nwaveaoibnd = 1\n"
			"breaking = 0\nwavefriction = 0\nwhitecapping = 0\nendtime = 60\noutputtimestep = 60\noutvars = Hs\n";
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			double y0 = 160.0, xexp = TWcg(sig, 20.0) * 60.0, xf = -1.0;
			double Eprev = 1.0, xprev = 0.0;
			for (int i = 0; i < tc.nx; i++)
			{
				double x = tc.dx * (i + 0.5);
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x, y0);
				double E = Hs * Hs;
				if (E < 0.5 && xf < 0.0)
				{
					xf = xprev + (0.5 - Eprev) / (E - Eprev) * (x - xprev);
				}
				Eprev = E; xprev = x;
			}
			c = TWcheck(fabs(xf - xexp) < 0.03 * xexp, "20a energy front at x = " + TWfmt(xf, 1) + " m, cg t = " + TWfmt(xexp, 1) + " m") && c;
			double H1 = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, 110.0, y0);
			c = TWcheck(fabs(H1 - 1.0) < 0.01, "20a Hs behind the front = " + TWfmt(H1) + " m (boundary Hs = 1 m)") && c;
			double dmax = 0.0;
			for (int j = 0; j < tc.ny; j++)
			{
				for (double x : { 110.0, 310.0 })
				{
					double Hm = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x, y0);
					dmax = std::max(dmax, fabs(WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x, tc.dx * (j + 0.5)) - Hm));
				}
			}
			c = TWcheck(dmax < 0.005, "20a uniformity across the domain with Neumann lateral boundaries: max |dHs| = " + TWfmt(dmax, 5) + " m") && c;
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs" }, 1.0e-3) && ok;
	}

	// b) shoaling
	{
		WaveTestCase tc;
		tc.name = "WaveTest20b";
		tc.nx = 64; tc.ny = 16; tc.dx = 20.0;
		const double L = tc.nx * tc.dx;
		auto hfun = [L](double x) { return 20.0 - 17.0 * x / L; };
		tc.zb = [hfun](double x, double y) { return -hfun(x); };
		tc.files = { { "WaveTest20_bnd.txt", TWbndline(1.0, T, 270.0, 2.0) } };
		tc.params = "flowmodel = false\nwavemodel = 2\nnfreq = 1\nfmin = 0.125\nndir = 36\nwaveleft = WaveTest20_bnd.txt,2\nwaveaoibnd = 1\n"
			"breaking = 0\nwavefriction = 0\nwhitecapping = 0\nendtime = 400\noutputtimestep = 400\noutvars = Hs\n";
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			double cg0 = TWcg(sig, hfun(0.0));
			for (double x : { 110.0, 410.0, 710.0, 1010.0, 1210.0 })
			{
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x, 160.0);
				double Ha = sqrt(cg0 / TWcg(sig, hfun(x)));
				c = TWcheck(fabs(Hs / Ha - 1.0) < 0.02, "20b shoaling at x = " + TWfmt(x, 0) + " m (h = " + TWfmt(hfun(x), 2) + " m): Hs = " + TWfmt(Hs) + " m, linear theory " + TWfmt(Ha) + " m") && c;
			}
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs" }, 1.0e-3) && ok;
	}
	return ok;
}


//==============================================================================
// Test 21: implicit solver (wavemodel = 1)
//==============================================================================

/**
 * @brief Test 21: implicit (SWAN-like, stationary) spectral wave model (wavemodel = 1)
 *
 * a) Refraction and shoaling of oblique waves (30 deg) on a planar slope: wave direction (Snell's law) and wave height
 *    (conservation of the energy flux) against linear theory.
 * b) Uniform wave field over a flat bed with zero gradient (Neumann) lateral boundaries, given with waveaoibnd = 1 and
 *    with wavetop / wavebot = 1 (the left boundary must keep the corner blocks).
 * c) Depth induced breaking (Battjes and Janssen 1978) on a beach: wave height against an independent 1D energy flux
 *    integration.
 */
bool WaveTestImplicit(int gpu)
{
	bool ok = true;
	const double T = 8.0, sig = 2.0 * pi / T;
	const std::string base = "flowmodel = false\nwavemodel = 1\ndtcouple = 600\nnfreq = 1\nfmin = 0.125\nndir = 36\n"
		"wavefriction = 0\nwhitecapping = 0\nendtime = 600\noutputtimestep = 600\n";

	// a) refraction and shoaling
	{
		WaveTestCase tc;
		tc.name = "WaveTest21a";
		tc.nx = 64; tc.ny = 64; tc.dx = 20.0;
		const double L = tc.nx * tc.dx, th0 = 30.0;
		auto hfun = [L](double x) { return 20.0 - 17.0 * x / L; };
		tc.zb = [hfun](double x, double y) { return -hfun(x); };
		tc.files = { { "WaveTest21_bnd.txt", TWbndline(1.0, T, 270.0 - th0, 10.0) } };
		tc.params = base + "waveleft = WaveTest21_bnd.txt,2\nbreaking = 0\noutvars = Hs,Dir\n";
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			double c0 = sig / TWdisp(sig, hfun(0.0)), cg0 = TWcg(sig, hfun(0.0));
			for (double x : { 110.0, 510.0, 910.0, 1250.0 })
			{
				double h = hfun(x), cc = sig / TWdisp(sig, h);
				double th = asin(sin(th0 * pi / 180.0) * cc / c0);
				double Ha = sqrt(cg0 * cos(th0 * pi / 180.0) / (TWcg(sig, h) * cos(th)));
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x, 1100.0);
				double thm = 270.0 - WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Dir, x, 1100.0);
				c = TWcheck(fabs(thm - th * 180.0 / pi) < 3.0 && fabs(Hs / Ha - 1.0) < 0.04, "21a x = " + TWfmt(x, 0) + " m: direction " + TWfmt(thm, 2) + " deg (Snell " + TWfmt(th * 180.0 / pi, 2) + "), Hs = " + TWfmt(Hs) + " m (theory " + TWfmt(Ha) + ")") && c;
			}
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs" }, 0.02) && ok;
	}

	// b) Neumann lateral boundaries
	for (int variant = 0; variant < 2; variant++)
	{
		WaveTestCase tc;
		tc.name = variant == 0 ? "WaveTest21b" : "WaveTest21c";
		tc.nx = 64; tc.ny = 32; tc.dx = 20.0;
		tc.zb = [](double x, double y) { return -15.0; };
		tc.files = { { "WaveTest21_bnd.txt", TWbndline(1.0, T, 270.0, 20.0) } };
		tc.params = base + "waveleft = WaveTest21_bnd.txt,2\nbreaking = 0\noutvars = Hs\n" + (variant == 0 ? "waveaoibnd = 1\n" : "wavetop = 1\nwavebot = 1\n");
		auto check = [&](WaveTestResult<float>& R) {
			double dmax = 0.0;
			for (int j = 0; j < tc.ny; j++)
			{
				for (int i = 0; i < tc.nx; i += 4)
				{
					double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, tc.dx * (i + 0.5), tc.dx * (j + 0.5));
					dmax = std::isnan(Hs) ? 1.0e9 : std::max(dmax, fabs(Hs - 1.0));
				}
			}
			return TWcheck(dmax < 0.005, tc.name + std::string(variant == 0 ? " (waveaoibnd = 1)" : " (wavetop = 1, wavebot = 1)") + ": uniform field over a flat bed, max |Hs - 1| = " + TWfmt(dmax, 5) + " m");
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs" }, 0.01) && ok;
	}

	// c) depth induced breaking
	{
		WaveTestCase tc;
		tc.name = "WaveTest21d";
		tc.nx = 128; tc.ny = 16; tc.dx = 5.0;
		const double L = tc.nx * tc.dx, H0 = 1.5, gam = 0.73;
		auto hfun = [L](double x) { return 10.0 - 9.5 * x / L; };
		tc.zb = [hfun](double x, double y) { return -hfun(x); };
		tc.files = { { "WaveTest21_bnd.txt", TWbndline(H0, T, 270.0, 2.0) } };
		tc.params = base + "waveleft = WaveTest21_bnd.txt,2\nwaveaoibnd = 1\nwindinput = 0\nbreaking = 1\noutvars = Hs,Qb,Dbr\n";

		// independent 1D solution: d(E cg)/dx = -Dbr, Battjes and Janssen (1978) with the SWAN approximation of Qb (RK4)
		auto Qbf = [](double beta) {
			if (beta < 0.2) { return 0.0; }
			if (beta >= 1.0) { return 1.0; }
			double b2 = beta * beta, Q0 = (beta <= 0.5) ? 0.0 : (2.0 * beta - 1.0) * (2.0 * beta - 1.0), ex = exp((Q0 - 1.0) / b2);
			return std::min(std::max(Q0 - b2 * (Q0 - ex) / (b2 - ex), 0.0), 1.0);
		};
		auto dFdx = [&](double x, double F) {
			double h = hfun(x), m0 = F / TWcg(sig, h), Hm = gam * h;
			return -0.25 * Qbf(sqrt(8.0 * m0) / Hm) * (sig / (2.0 * pi)) * Hm * Hm;
		};
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			double x = tc.dx * 0.5, F = H0 * H0 / 16.0 * TWcg(sig, hfun(x)), ds = 0.5;
			for (double xt : { 302.5, 452.5, 522.5, 562.5, 602.5 })
			{
				while (x < xt - 1.0e-9)
				{
					double k1 = dFdx(x, F), k2 = dFdx(x + ds / 2, F + ds / 2 * k1), k3 = dFdx(x + ds / 2, F + ds / 2 * k2), k4 = dFdx(x + ds, F + ds * k3);
					F += ds / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
					x += ds;
				}
				double Href = 4.0 * sqrt(F / TWcg(sig, hfun(xt)));
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, xt, 40.0);
				c = TWcheck(fabs(Hs / Href - 1.0) < 0.03, "21d breaking at x = " + TWfmt(xt, 1) + " m (h = " + TWfmt(hfun(xt), 2) + " m): Hs = " + TWfmt(Hs) + " m, 1D energy flux balance " + TWfmt(Href) + " m") && c;
			}
			double Qb = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Qb, 602.5, 40.0);
			c = TWcheck(Qb > 0.1 && Qb <= 1.0, "21d fraction of breakers in the surf zone Qb = " + TWfmt(Qb, 3)) && c;
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs" }, 0.02) && ok;
	}
	return ok;
}


//==============================================================================
// Test 22: wave group resolving model (wavemodel = 3)
//==============================================================================

/**
 * @brief Test 22: wave group resolving model (wavemodel = 3)
 *
 * a) Bound wave transfer function: for a narrow band pair of collinear components it must reduce to the
 *    Longuet-Higgins and Stewart (1964) set-down -(2n - 1/2) g / (g h - cg^2).
 * b) Wave group boundary: over the repeat period of the realisation the mean energy at the boundary is Hs^2/16 and the
 *    energy is modulated by the groups; the bound infragravity wave imposed on the flow boundary is in antiphase with
 *    the wave energy (set-down under the groups).
 * c) Coupled run (flow, wave groups, Roelvink breaking, roller) on a beach: finite and bounded results, breaking and
 *    roller in the surf zone.
 */
bool WaveTestGroups(int gpu)
{
	bool ok = true;

	// a) transfer function
	{
		const double fp = 0.1, df = 0.002;
		for (double h : { 5.0, 10.0, 20.0 })
		{
			double w1 = 2.0 * pi * (fp - 0.5 * df), w2 = 2.0 * pi * (fp + 0.5 * df), w = 2.0 * pi * fp;
			double D = WaveBoundTransfer(gW, h, w1, TWdisp(w1, h), 0.0, w2, TWdisp(w2, h), 0.0);
			double cg = TWcg(w, h), n = cg * TWdisp(w, h) / w;
			double lhs = -(2.0 * n - 0.5) * gW / (gW * h - cg * cg);
			ok = TWcheck(fabs(D / lhs - 1.0) < 0.01, "22a bound wave transfer at h = " + TWfmt(h, 0) + " m: " + TWfmt(D) + " 1/m, Longuet-Higgins and Stewart " + TWfmt(lhs) + " 1/m") && ok;
		}
	}

	// b) and c) coupled run on a beach (flat 10 m deep then 1:40 slope)
	{
		const double H0 = 1.0, Tp = 10.0, trec = 600.0;
		WaveTestCase tc;
		tc.name = "WaveTest22";
		tc.nx = 128; tc.ny = 16; tc.dx = 5.0;
		tc.zb = [](double x, double y) { return x < 200.0 ? -10.0 : -10.0 + (x - 200.0) / 40.0; };
		tc.files = { { "WaveTest22_bnd.txt", TWbndline(H0, Tp, 270.0, 10.0) }, { "WaveTest22_zs.txt", "0.0 0.0\n100000.0 0.0\n" } };
		tc.params = "wavemodel = 3\nndir = 36\nwaveleft = WaveTest22_bnd.txt,3\nleft = WaveTest22_zs.txt,3\nwaveaoibnd = 1\n"
			"wavegrouptrec = 600\ncf = 0.003\nendtime = 200\noutputtimestep = 200\noutvars = zs,h,u,Hs,Qb,Er\n";
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			const Param& P = R.XParam;
			const BlockP<float>& B = R.XModel.blocks;
			c = TWcheck(WaveTestFinite(P, B, R.XModel.evolv.zs) && WaveTestFinite(P, B, R.XWave.bulk.Hs) && WaveTestFinite(P, B, R.XWave.roller.Er), "22c coupled run: no NaN in zs, Hs, Er") && c;
			double zmax = 0.0, Hmax = 0.0, Ermin = 0.0, Qbsurf = 0.0, Ersurf = 0.0;
			for (int i = 0; i < tc.nx; i++)
			{
				double x = tc.dx * (i + 0.5);
				double h = WaveTestAt(P, B, R.XModel.evolv.h, x, 40.0);
				if (h > 0.05)
				{
					zmax = std::max(zmax, fabs(WaveTestAt(P, B, R.XModel.evolv.zs, x, 40.0)));
				}
				Hmax = std::max(Hmax, WaveTestAt(P, B, R.XWave.bulk.Hs, x, 40.0));
				Ermin = std::min(Ermin, WaveTestAt(P, B, R.XWave.roller.Er, x, 40.0));
				if (x > 480.0 && x < 580.0)
				{
					Qbsurf = std::max(Qbsurf, WaveTestAt(P, B, R.XWave.bulk.Qb, x, 40.0));
					Ersurf = std::max(Ersurf, WaveTestAt(P, B, R.XWave.roller.Er, x, 40.0));
				}
			}
			c = TWcheck(zmax < 0.5 && Hmax < 3.0 * H0 && Ermin >= 0.0, "22c bounded results: max |zs| = " + TWfmt(zmax) + " m, max Hs = " + TWfmt(Hmax) + " m, min Er = " + TWfmt(Ermin, 2) + " J/m2") && c;
			c = TWcheck(Qbsurf > 0.05 && Ersurf > 0.0, "22c breaking (max Qb = " + TWfmt(Qbsurf, 3) + ") and roller (max Er = " + TWfmt(Ersurf, 1) + " J/m2) in the surf zone") && c;

			// b) wave group boundary and bound wave (evaluated on the host over the repeat period of the realisation)
			WaveGroupGen* gen = nullptr;
			for (int s = 0; s < R.XForcing.wavebndseg.size(); s++)
			{
				gen = (R.XForcing.wavebndseg[s].grp != nullptr) ? R.XForcing.wavebndseg[s].grp : gen;
			}
			WaveBoundIG* ig = nullptr;
			for (int s = 0; s < R.XForcing.bndseg.size(); s++)
			{
				ig = (R.XForcing.bndseg[s].ig != nullptr) ? R.XForcing.bndseg[s].ig : ig;
			}
			c = TWcheck(gen != nullptr && ig != nullptr, "22b wave group generator and bound wave on the left flow boundary") && c;
			if (gen != nullptr && ig != nullptr && gen->sideoff[1] > 0 && ig->sideoff[1] > 0)
			{
				int f = gen->sideoff[1] / 2; // a face in the middle of the left side
				int fi = ig->sideoff[1] / 2;
				int nt = int(trec);
				std::vector<double> m0(nt), zeta(nt);
				for (int it = 0; it < nt; it++)
				{
					double t = 1000.0 + it; // any time: the realisation repeats every trec
					WaveGroupUpdate(gen, t);
					WaveBoundIGUpdate(ig, t);
					double m = 0.0;
					for (int d = 0; d < gen->ndir; d++)
					{
						m += gen->Nh[0][size_t(f) * gen->ndir + d] * gen->sigrep * gen->dsig * gen->wp.dtheta;
					}
					m0[it] = m;
					zeta[it] = ig->zh[0][fi] / ig->fac;
				}
				double mm = 0.0, zm = 0.0;
				for (int it = 0; it < nt; it++) { mm += m0[it] / nt; zm += zeta[it] / nt; }
				double vm = 0.0, vz = 0.0, cmz = 0.0;
				for (int it = 0; it < nt; it++)
				{
					vm += (m0[it] - mm) * (m0[it] - mm) / nt;
					vz += (zeta[it] - zm) * (zeta[it] - zm) / nt;
					cmz += (m0[it] - mm) * (zeta[it] - zm) / nt;
				}
				double corr = cmz / sqrt(std::max(vm * vz, 1.0e-30));
				c = TWcheck(fabs(mm / (H0 * H0 / 16.0) - 1.0) < 0.02, "22b mean energy at the boundary m0 = " + TWfmt(mm, 5) + " m2 (Hs^2/16 = " + TWfmt(H0 * H0 / 16.0, 5) + ")") && c;
				c = TWcheck(sqrt(vm) / mm > 0.3 && sqrt(vm) / mm < 1.2, "22b groupiness std(m0)/mean(m0) = " + TWfmt(sqrt(vm) / mm, 3)) && c;
				// The correlation depends on the random realisation (-0.37 to -0.75 over 31 seeds, about -0.6 on average);
				// a missing or wrong sign bound wave gives |corr| < 0.15 or a positive value over the 600 s record.
				c = TWcheck(corr < -0.25 && sqrt(vz) > 1.0e-4, "22b bound wave: correlation with the wave energy " + TWfmt(corr, 3) + " (set-down under the groups), std = " + TWfmt(sqrt(vz), 5) + " m") && c;
			}
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs", "zs" }, 0.05) && ok;
	}
	return ok;
}


//==============================================================================
// Test 23: wave forces on the flow
//==============================================================================

/**
 * @brief Test 23: wave forcing of the flow (implicit wave model coupled every 30 s)
 *
 * Wave set-up on a beach: in the steady state the pressure gradient balances the wave force in the surf zone,
 * rho g h dzs/dx = Fx, the set-up at the shoreline is positive and the mean velocity is small. The water level and
 * velocity are averaged over the last 1200 s (zsmean, umean) to filter the seiche of the basin.
 */
bool WaveTestCoupling(int gpu)
{
	bool ok = true;
	WaveTestCase tc;
	tc.name = "WaveTest23";
	tc.nx = 64; tc.ny = 16; tc.dx = 10.0;
	const double L = tc.nx * tc.dx;
	tc.zb = [L](double x, double y) { return -6.0 + 7.0 * x / L; };
	tc.files = { { "WaveTest23_bnd.txt", TWbndline(1.5, 8.0, 270.0, 10.0) } };
	tc.params = "wavemodel = 1\ndtcouple = 30\nnfreq = 1\nfmin = 0.125\nndir = 36\nwaveleft = WaveTest23_bnd.txt,2\nwaveaoibnd = 1\n"
		"whitecapping = 0\ncf = 0.005\nwavebndtaper = 300\nendtime = 3600\noutputtimestep = 1200\nsmallnc = 0\noutvars = zs,zsmean,h,umean,Hs,Fwx\n";
	auto check = [&](WaveTestResult<float>& R) {
		bool c = true;
		const Param& P = R.XParam;
		const BlockP<float>& B = R.XModel.blocks;
		std::vector<float> zsmv = WaveTestReadOutput(P, B, "zsmean", tc.nx, tc.ny);
		std::vector<float> umv = WaveTestReadOutput(P, B, "umean", tc.nx, tc.ny);
		const float* zsm = zsmv.data();
		const float* um = umv.data();
		double y0 = 80.0, sum = 0.0, umax = 0.0, setup = -1.0;
		int n = 0;
		for (int i = 1; i < tc.nx - 1; i++)
		{
			double x = tc.dx * (i + 0.5);
			double h = WaveTestAt(P, B, R.XModel.evolv.h, x, y0);
			double hl = WaveTestAt(P, B, R.XModel.evolv.h, x - tc.dx, y0), hr = WaveTestAt(P, B, R.XModel.evolv.h, x + tc.dx, y0);
			if (h > 0.05)
			{
				umax = std::max(umax, fabs(WaveTestAt(P, B, um, x, y0)));
				setup = WaveTestAt(P, B, zsm, x, y0);
			}
			if (h > 0.05 && hl > 0.05 && hr > 0.05)
			{
				double F = WaveTestAt(P, B, R.XWave.force.Fx, x, y0);
				if (fabs(F) > 0.5)
				{
					double dz = (WaveTestAt(P, B, zsm, x + tc.dx, y0) - WaveTestAt(P, B, zsm, x - tc.dx, y0)) / (2.0 * tc.dx);
					double lhs = P.rho * P.g * h * dz;
					sum += fabs(lhs - F) / fabs(F);
					n++;
				}
			}
		}
		double err = (n > 0) ? sum / n : 1.0e9;
		c = TWcheck(n > 3 && err < 0.1, "23 momentum balance in the surf zone rho g h dzs/dx = Fwx: mean relative difference " + TWfmt(100.0 * err, 1) + " % over " + std::to_string(n) + " cells") && c;
		c = TWcheck(setup > 0.05, "23 wave set-up at the shoreline " + TWfmt(setup) + " m") && c;
		c = TWcheck(umax < 0.05, "23 steady state: max |mean u| = " + TWfmt(umax) + " m/s") && c;
		return c;
	};
	ok = WaveTestCPUGPU<float>(tc, gpu, check, { "zs" }, 0.005) && ok;
	return ok;
}


//==============================================================================
// Test 24: SnapWave-like solver (wavemodel = 4)
//==============================================================================

/**
 * @brief Test 24: SnapWave-like stationary solver (wavemodel = 4)
 *
 * a) Refraction and shoaling of oblique waves (30 deg) on a planar slope against linear theory (Snell's law, conservation
 *    of the energy flux), with 5 deg bins (with 10 deg bins the directional spectrum, narrowed by the refraction, is not
 *    resolved near the shore: the direction error there is about 3 deg and decreases with the bin width); b) the same on a mesh refined in the shallow half (ray interpolation across the resolution levels).
 * c) Uniform wave field over a flat bed with zero gradient (Neumann) lateral boundaries, oblique waves.
 * d) Breaking (Baldock et al. 1998), bottom friction and infragravity wave energy on a beach against an independent 1D
 *    integration of the energy balances.
 * e) Wind growth: wave height and period against the fetch limited growth curves the source terms are derived from.
 * f) Coupled run: the wave force of the breaking dissipation gives a positive set-up and no NaN, with wet and dry cells.
 */
bool WaveTestSnap(int gpu)
{
	bool ok = true;
	const double T = 8.0, sig = 2.0 * pi / T;
	const std::string base = "wavemodel = 4\ndtcouple = 600\nndir = 36\nendtime = 600\noutputtimestep = 600\n";

	// a) and b) refraction and shoaling
	for (int variant = 0; variant < 2; variant++)
	{
		WaveTestCase tc;
		tc.name = variant == 0 ? "WaveTest24a" : "WaveTest24b";
		tc.nx = 64; tc.ny = 64; tc.dx = 20.0;
		const double L = tc.nx * tc.dx, th0 = 30.0;
		auto hfun = [L](double x) { return 20.0 - 17.0 * x / L; };
		tc.zb = [hfun](double x, double y) { return -hfun(x); };
		tc.files = { { "WaveTest24_bnd.txt", TWbndline(1.0, T, 270.0 - th0, 10.0) } };
		tc.params = std::string("wavemodel = 4\ndtcouple = 600\nndir = 72\nendtime = 600\noutputtimestep = 600\nflowmodel = false\nwaveleft = WaveTest24_bnd.txt,2\nbreaking = 0\nwavefriction = 0\noutvars = Hs,Dir\n")
			+ (variant == 0 ? "" : "initlevel = 0\nminlevel = 0\nmaxlevel = 1\nAdaptation = Inrange,-10.0,0.0,zb\n");
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			double c0 = sig / TWdisp(sig, hfun(0.0)), cg0 = TWcg(sig, hfun(0.0));
			if (variant == 1)
			{
				int lmin = 99, lmax = -99;
				for (int ibl = 0; ibl < R.XParam.nblk; ibl++)
				{
					int lev = R.XModel.blocks.level[R.XModel.blocks.active[ibl]];
					lmin = std::min(lmin, lev);
					lmax = std::max(lmax, lev);
				}
				c = TWcheck(lmax == lmin + 1, "24b mesh with 2 resolution levels (" + std::to_string(lmin) + " to " + std::to_string(lmax) + ")") && c;
			}
			for (double x : { 110.0, 510.0, 910.0, 1250.0 })
			{
				double h = hfun(x), cc = sig / TWdisp(sig, h);
				double th = asin(sin(th0 * pi / 180.0) * cc / c0);
				double Ha = sqrt(cg0 * cos(th0 * pi / 180.0) / (TWcg(sig, h) * cos(th)));
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x, 1100.0);
				double thm = 270.0 - WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Dir, x, 1100.0);
				c = TWcheck(fabs(thm - th * 180.0 / pi) < 2.0 && fabs(Hs / Ha - 1.0) < 0.03, tc.name.substr(8) + " x = " + TWfmt(x, 0) + " m: direction " + TWfmt(thm, 2) + " deg (Snell " + TWfmt(th * 180.0 / pi, 2) + "), Hs = " + TWfmt(Hs) + " m (theory " + TWfmt(Ha) + ")") && c;
			}
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs", "Dir" }, 0.01) && ok;
	}

	// c) Neumann lateral boundaries
	{
		WaveTestCase tc;
		tc.name = "WaveTest24c";
		tc.nx = 64; tc.ny = 32; tc.dx = 20.0;
		tc.zb = [](double x, double y) { return -15.0; };
		tc.files = { { "WaveTest24_bnd.txt", TWbndline(1.0, T, 250.0, 20.0) } };
		tc.params = base + "flowmodel = false\nwaveleft = WaveTest24_bnd.txt,2\nbreaking = 0\nwavefriction = 0\noutvars = Hs\nwaveaoibnd = 1\n";
		auto check = [&](WaveTestResult<float>& R) {
			double dmax = 0.0;
			for (int j = 0; j < tc.ny; j++)
			{
				for (int i = 0; i < tc.nx; i += 4)
				{
					double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, tc.dx * (i + 0.5), tc.dx * (j + 0.5));
					dmax = std::isnan(Hs) ? 1.0e9 : std::max(dmax, fabs(Hs - 1.0));
				}
			}
			return TWcheck(dmax < 0.005, "24c uniform field of oblique waves over a flat bed, max |Hs - 1| = " + TWfmt(dmax, 5) + " m");
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs" }, 0.005) && ok;
	}

	// d) breaking, friction and infragravity energy
	{
		WaveTestCase tc;
		tc.name = "WaveTest24d";
		tc.nx = 256; tc.ny = 16; tc.dx = 2.5;
		const double L = tc.nx * tc.dx, H0 = 1.5, gam = 0.7, gamx = 0.6, fw = 0.02, fwig = 0.015;
		auto hfun = [L](double x) { return 10.0 - 9.5 * x / L; };
		tc.zb = [hfun](double x, double y) { return -hfun(x); };
		tc.files = { { "WaveTest24_bnd.txt", TWbndline(H0, T, 270.0, 2.0) } };
		tc.params = base + "flowmodel = false\nwaveleft = WaveTest24_bnd.txt,2\nwaveaoibnd = 1\nsnapfw = 0.02\nsnapig = true\noutvars = Hs,Hig,Qb,Dbr\n";

		// independent 1D solution (RK4): d(E cg)/dx = -(Dw + Df) - S, d(Eig cg)/dx = S - Dig
		auto baldock = [](double per, double H, double Hm) { return H > 0.0 ? 0.28 / per * exp(-(Hm / H) * (Hm / H)) * (Hm * Hm + H * H) : 0.0; };
		auto rhs = [&](double x, const double F[2], double dF[2]) {
			double h = hfun(x), cg = TWcg(sig, h), k = TWdisp(sig, h), sigi = sig / 9.0, ki = TWdisp(sigi, h);
			double E = F[0] / cg, Ei = F[1] / cg, Hr = sqrt(8.0 * E), H = std::min(Hr, gam * h);
			double lim = std::max(1.0, Hr * Hr / (gamx * gamx * h * h));
			double u = 0.5 * sig * H / sinh(k * h);
			double DE = (baldock(T, H, gam * h) + 0.28 * fw * u * u * u / gW) * lim;
			double dcg = (cg - TWcg(sig, hfun(x - 0.5))) / 0.5, slope = 9.5 / L;
			double S = std::max(-0.8 * exp(-4.0 * sqrt(slope / sigi * sqrt(gW / h))) * dcg, 0.0) * E;
			double Hi = sqrt(8.0 * Ei), Hmi = 0.88 / ki * tanh(gam * ki * h / 0.88);
			double Di = fwig * 0.0361 * pow(gW / h, 1.5) * H * Ei + (Hi > 0.2 * Hmi ? baldock(7.0 * T, Hi, Hmi) : 0.0);
			dF[0] = -DE - S;
			dF[1] = S - Di;
		};
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			double x = 0.0, cg0 = TWcg(sig, hfun(0.0)), ds = 0.25;
			double F[2] = { H0 * H0 / 16.0 * cg0, 0.01 * H0 * H0 / 16.0 * cg0 };
			for (double xt : { 301.25, 451.25, 521.25, 561.25, 601.25 })
			{
				while (x < xt - 1.0e-9)
				{
					double k1[2], k2[2], k3[2], k4[2], G[2];
					rhs(x, F, k1);
					for (int n = 0; n < 2; n++) { G[n] = F[n] + ds / 2 * k1[n]; }
					rhs(x + ds / 2, G, k2);
					for (int n = 0; n < 2; n++) { G[n] = F[n] + ds / 2 * k2[n]; }
					rhs(x + ds / 2, G, k3);
					for (int n = 0; n < 2; n++) { G[n] = F[n] + ds * k3[n]; }
					rhs(x + ds, G, k4);
					for (int n = 0; n < 2; n++) { F[n] += ds / 6.0 * (k1[n] + 2.0 * k2[n] + 2.0 * k3[n] + k4[n]); }
					x += ds;
				}
				double cgt = TWcg(sig, hfun(xt));
				double Href = 4.0 * sqrt(F[0] / cgt), Hiref = 4.0 * sqrt(F[1] / cgt);
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, xt, 20.0);
				double Hig = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hig, xt, 20.0);
				c = TWcheck(fabs(Hs / Href - 1.0) < 0.03 && fabs(Hig / Hiref - 1.0) < 0.05, "24d x = " + TWfmt(xt, 1) + " m (h = " + TWfmt(hfun(xt), 2) + " m): Hs = " + TWfmt(Hs) + " m (1D balance " + TWfmt(Href) + "), Hig = " + TWfmt(Hig) + " m (1D balance " + TWfmt(Hiref) + ")") && c;
			}
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs", "Hig" }, 0.005) && ok;
	}

	// e) wind growth
	{
		WaveTestCase tc;
		tc.name = "WaveTest24e";
		tc.nx = 128; tc.ny = 16; tc.dx = 500.0;
		const double U = 15.0;
		tc.zb = [](double x, double y) { return -100.0; };
		tc.files = { { "WaveTest24_wind.txt", "0.0 15.0 270.0\n100000.0 15.0 270.0\n" } };
		tc.params = base + "flowmodel = false\nWind = WaveTest24_wind.txt\nwaveleft = 0\nwaveaoibnd = 1\noutvars = Hs,Tp\n";
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			for (double x : { 10250.0, 30250.0, 60250.0 })
			{
				// the distribution of the wind input over the directions (cos^2) gives about 4/pi more energy than a single direction
				double F = gW * x / (U * U);
				double Ha = 0.00288 * pow(F, 0.45) * U * U / gW * sqrt(4.0 / pi), Ta = 0.459 * pow(F, 0.27) * U / gW;
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x, 4000.0);
				double Tp = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Tp, x, 4000.0);
				c = TWcheck(fabs(Hs / Ha - 1.0) < 0.15 && fabs(Tp / Ta - 1.0) < 0.15, "24e fetch " + TWfmt(x / 1000.0, 1) + " km: Hs = " + TWfmt(Hs, 2) + " m (growth curve " + TWfmt(Ha, 2) + "), T = " + TWfmt(Tp, 2) + " s (growth curve " + TWfmt(Ta, 2) + ")") && c;
			}
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs", "Tp" }, 0.01) && ok;
	}

	// f) coupled run
	{
		WaveTestCase tc;
		tc.name = "WaveTest24f";
		tc.nx = 64; tc.ny = 16; tc.dx = 10.0;
		const double L = tc.nx * tc.dx;
		tc.zb = [L](double x, double y) { return -6.0 + 7.0 * x / L; };
		tc.files = { { "WaveTest24_bnd.txt", TWbndline(1.5, T, 270.0, 10.0) } };
		tc.params = "wavemodel = 4\ndtcouple = 60\nndir = 36\nwaveleft = WaveTest24_bnd.txt,2\nwaveaoibnd = 1\ncf = 0.005\nwavebndtaper = 300\nendtime = 1800\noutputtimestep = 1800\noutvars = zs,h,Hs,Fwx\n";
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			const Param& P = R.XParam;
			const BlockP<float>& B = R.XModel.blocks;
			c = TWcheck(WaveTestFinite(P, B, R.XModel.evolv.zs) && WaveTestFinite(P, B, R.XWave.bulk.Hs) && WaveTestFinite(P, B, R.XWave.force.Fx), "24f coupled run: no NaN in zs, Hs, Fwx") && c;
			double setup = -1.0, Fmax = 0.0, Hdry = 0.0;
			for (int i = 1; i < tc.nx - 1; i++)
			{
				double x = tc.dx * (i + 0.5), h = WaveTestAt(P, B, R.XModel.evolv.h, x, 80.0);
				Fmax = std::max(Fmax, WaveTestAt(P, B, R.XWave.force.Fx, x, 80.0));
				if (h > 0.05) { setup = WaveTestAt(P, B, R.XModel.evolv.zs, x, 80.0); }
				if (h < 0.01) { Hdry = std::max(Hdry, WaveTestAt(P, B, R.XWave.bulk.Hs, x, 80.0)); }
			}
			c = TWcheck(Fmax > 1.0 && setup > 0.02 && setup < 0.5, "24f set-up at the shoreline " + TWfmt(setup) + " m, max wave force " + TWfmt(Fmax, 1) + " N/m2") && c;
			c = TWcheck(Hdry == 0.0, "24f no waves in the dry cells") && c;
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs", "zs" }, 0.01) && ok;
	}

	// g) wind growth with a wind that is oblique to the grid: no oscillations between the cells
	{
		WaveTestCase tc;
		tc.name = "WaveTest24g";
		tc.nx = 192; tc.ny = 192; tc.dx = 100.0;
		tc.zb = [](double x, double y) { return -40.0; };
		tc.files = { { "WaveTest24_wind.txt", "0.0 12.0 250.0\n100000.0 12.0 250.0\n" } };
		tc.params = base + "flowmodel = false\nWind = WaveTest24_wind.txt\nwaveleft = 0\noutvars = Hs,Tp\n";
		auto check = [&](WaveTestResult<float>& R) {
			double osc = 0.0, Hmax = 0.0;
			for (int j = 1; j < tc.ny - 1; j++)
			{
				for (int i = 1; i < tc.nx - 1; i++)
				{
					double x = tc.dx * (i + 0.5), y = tc.dx * (j + 0.5);
					double H0 = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x, y);
					double Hl = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x - tc.dx, y);
					double Hr = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x + tc.dx, y);
					osc = std::max(osc, fabs(H0 - 0.5 * (Hl + Hr)));
					Hmax = std::max(Hmax, H0);
				}
			}
			return TWcheck(osc < 0.1 && Hmax > 0.5 && Hmax < 1.7, "24g oblique wind: max Hs = " + TWfmt(Hmax, 2) + " m, max oscillation between cells " + TWfmt(osc, 3) + " m");
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs", "Tp" }, 0.01) && ok;
	}
	return ok;
}


//==============================================================================
// Test 25: spherical (longitude, latitude) grids
//==============================================================================

namespace
{
	const double RW = 6371220.0; // default Radius of the model
	const double degm = RW * 3.14159265358979 / 180.0; // length of 1 degree of latitude (m)

	/**
	 * @brief Follow a great circle backwards from the point (lon, lat) with the direction th (rad, anticlockwise from the local
	 * East) to the meridian lon = 0. Returns false if it leaves the latitudes latmin to latmax before. Angles in radians.
	 */
	bool TWgreatcircle(double lon, double lat, double th, double latmin, double latmax, double& thb)
	{
		double P[3] = { cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat) };
		double e[3] = { -sin(lon), cos(lon), 0.0 };
		double n[3] = { -sin(lat) * cos(lon), -sin(lat) * sin(lon), cos(lat) };
		double t[3], B[3], tb[3];
		for (int c = 0; c < 3; c++) { t[c] = e[c] * cos(th) + n[c] * sin(th); }
		double a = atan2(P[1], t[1]);
		for (int s = 1; s <= 100; s++)
		{
			double lats = asin(P[2] * cos(a * s / 100.0) - t[2] * sin(a * s / 100.0));
			if (lats < latmin || lats > latmax) { return false; }
		}
		for (int c = 0; c < 3; c++)
		{
			B[c] = P[c] * cos(a) - t[c] * sin(a);
			tb[c] = P[c] * sin(a) + t[c] * cos(a);
		}
		double latb = asin(B[2]);
		thb = atan2(-sin(latb) * tb[0] + cos(latb) * tb[2], tb[1]);
		return B[0] > 0.0 && cos(thb) > 0.0;
	}

	/**
	 * @brief Wave height and direction (nautical) from the directional distribution at the boundary (as WaveJonswapShape), with
	 * the spectral density conserved along the rays. ray(th, thb) gives the direction thb at the boundary of the ray that arrives
	 * with the direction th, or returns false if the ray does not come from the boundary. Angles in radians.
	 */
	void TWrayref(double Hs, double Dir, double Dspr, std::function<bool(double, double&)> ray, double& Href, double& Dirref)
	{
		const int n = 7200;
		double thm = (270.0 - Dir) * pi / 180.0, dspr = Dspr * pi / 180.0, s2 = 2.0 * (2.0 / (dspr * dspr) - 1.0);
		double sum0 = 0.0, sum = 0.0, Ex = 0.0, Ey = 0.0;
		for (int d = 0; d < n; d++)
		{
			double th = -pi + 2.0 * pi * (d + 0.5) / n, thb;
			sum0 += pow(fabs(cos(0.5 * (th - thm))), s2);
			if (ray(th, thb))
			{
				double E = pow(fabs(cos(0.5 * (thb - thm))), s2);
				sum += E; Ex += E * cos(th); Ey += E * sin(th);
			}
		}
		Href = Hs * sqrt(sum / sum0);
		Dirref = 270.0 - atan2(Ey, Ex) * 180.0 / pi;
	}
}

/**
 * @brief Test 25: wave models on a spherical (longitude, latitude) grid
 *
 * a) Swell across an ocean basin of constant depth (32 x 24 degrees): wave height and direction against great circle rays,
 *    for the wavemodel 2, 1 and 4.
 * b) Swell to the North, uniform along the parallels, on a mesh with 2 resolution levels: increase of the wave height with
 *    the convergence of the meridians, for the same models.
 * c) Refraction and shoaling on a planar slope at 60 degrees North, where the cells are twice as high as they are wide,
 *    against linear theory (as tests 21a and 24a), for the same models.
 * d) Wave groups, roller and flow on a beach at the equator: same results as on a cartesian grid.
 * e) Wave set-up on a beach at 60 degrees North: momentum balance in the surf zone (as test 23).
 */
bool WaveTestSpherical(int gpu)
{
	bool ok = true;
	const double T = 12.0;
	const int models[3] = { 2, 1, 4 };

	// a) great circle propagation
	for (int m = 0; m < 3; m++)
	{
		WaveTestCase tc;
		tc.name = "WaveTest25a" + std::to_string(models[m]);
		tc.nx = 64; tc.ny = 48; tc.dx = 0.5; tc.y0 = 36.0;
		tc.zb = [](double x, double y) { return -4000.0; };
		const double Dir = 250.0, Dspr = 10.0;
		tc.files = { { "WaveTest25_bnd.txt", TWbndline(1.0, T, Dir, Dspr) } };
		tc.params = "spherical = 1\nflowmodel = false\nwavemodel = " + std::to_string(models[m]) + "\nnfreq = 1\nfmin = 0.0833333\nndir = 72\n"
			"waveleft = WaveTest25_bnd.txt,2\nbreaking = 0\nwavefriction = 0\nwhitecapping = 0\nendtime = 400000\noutputtimestep = 400000\noutvars = Hs,Dir\n"
			+ (models[m] == 2 ? "" : "dtcouple = 400000\n");
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			for (double x : { 8.25, 16.25, 24.25 })
			{
				double y = 48.25, Ha, Da;
				TWrayref(1.0, Dir, Dspr, [&](double th, double& thb) { return TWgreatcircle(x * pi / 180.0, y * pi / 180.0, th, tc.y0 * pi / 180.0, (tc.y0 + tc.ny * tc.dx) * pi / 180.0, thb); }, Ha, Da);
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x, y);
				double D = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Dir, x, y);
				c = TWcheck(fabs(D - Da) < 2.0 && fabs(Hs / Ha - 1.0) < 0.05, tc.name.substr(8) + " (wavemodel " + std::to_string(models[m]) + ") lon = " + TWfmt(x, 2) + ", lat = " + TWfmt(y, 2) + ": direction " + TWfmt(D, 2) + " deg (great circle rays " + TWfmt(Da, 2) + "), Hs = " + TWfmt(Hs) + " m (" + TWfmt(Ha) + ")") && c;
			}
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs", "Dir" }, 0.02) && ok;
	}

	// b) convergence of the meridians (the depth has no effect on the waves, it is only used for the refinement)
	for (int m = 0; m < 3; m++)
	{
		WaveTestCase tc;
		tc.name = "WaveTest25b" + std::to_string(models[m]);
		tc.nx = 32; tc.ny = 64; tc.dx = 0.5; tc.y0 = 20.0;
		tc.zb = [](double x, double y) { return y < 36.0 ? -5000.0 : -4000.0; };
		const double Dspr = 10.0;
		tc.files = { { "WaveTest25_bnd.txt", TWbndline(1.0, T, 180.0, Dspr) } };
		tc.params = "spherical = 1\nflowmodel = false\nwavemodel = " + std::to_string(models[m]) + "\nnfreq = 1\nfmin = 0.0833333\nndir = 72\n"
			"wavebot = WaveTest25_bnd.txt,2\nwaveaoibnd = 1\nbreaking = 0\nwavefriction = 0\nwhitecapping = 0\nendtime = 500000\noutputtimestep = 500000\noutvars = Hs,Dir\n"
			"initlevel = 0\nminlevel = 0\nmaxlevel = 1\nAdaptation = Inrange,-4500.0,0.0,zb\n"
			+ (models[m] == 2 ? "" : "dtcouple = 500000\n");
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			for (double y : { 28.25, 40.25, 50.25 })
			{
				double Ha, Da;
				// along a great circle cos(lat) cos(theta) is constant (Clairaut)
				TWrayref(1.0, 180.0, Dspr, [&](double th, double& thb) {
					thb = acos(cos(th) * cos(y * pi / 180.0) / cos(tc.y0 * pi / 180.0));
					return th > 0.0; }, Ha, Da);
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, 8.1, y);
				double dH = fabs(WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, 2.1, y) - Hs);
				double D = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Dir, 8.1, y);
				c = TWcheck(fabs(D - Da) < 0.5 && fabs(Hs / Ha - 1.0) < 0.02 && dH < 0.01, tc.name.substr(8) + " (wavemodel " + std::to_string(models[m]) + ") lat = " + TWfmt(y, 2) + ": Hs = " + TWfmt(Hs) + " m (great circle rays " + TWfmt(Ha) + "), direction " + TWfmt(D, 2) + " deg, variation along the parallel " + TWfmt(dH, 5) + " m") && c;
			}
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs", "Dir" }, 0.02) && ok;
	}

	// c) refraction and shoaling at 60 degrees North
	for (int m = 0; m < 3; m++)
	{
		WaveTestCase tc;
		tc.name = "WaveTest25c" + std::to_string(models[m]);
		const double Ts = 8.0, sig = 2.0 * pi / Ts, th0 = 30.0, lat0 = 60.0;
		tc.nx = 64; tc.ny = 64; tc.dx = 40.0 / degm; tc.y0 = lat0;
		const double xm = degm * cos((lat0 + 0.5 * tc.ny * tc.dx) * pi / 180.0); // length of 1 degree of longitude (m)
		const double L = tc.nx * tc.dx * xm;
		auto hfun = [L](double x) { return 20.0 - 17.0 * x / L; };
		tc.zb = [hfun, xm](double lon, double lat) { return -hfun(lon * xm); };
		tc.files = { { "WaveTest25_bnd.txt", TWbndline(1.0, Ts, 270.0 - th0, 10.0) } };
		tc.params = "spherical = 1\nflowmodel = false\nwavemodel = " + std::to_string(models[m]) + "\nnfreq = 1\nfmin = 0.125\nndir = 72\n"
			"waveleft = WaveTest25_bnd.txt,2\nbreaking = 0\nwavefriction = 0\nwhitecapping = 0\nendtime = 600\noutputtimestep = 600\noutvars = Hs,Dir\n";
		auto check = [&](WaveTestResult<float>& R) {
			bool c = true;
			double c0 = sig / TWdisp(sig, hfun(0.0)), cg0 = TWcg(sig, hfun(0.0));
			for (double x : { 110.0, 510.0, 910.0, 1250.0 })
			{
				double h = hfun(x), cc = sig / TWdisp(sig, h);
				double th = asin(sin(th0 * pi / 180.0) * cc / c0);
				double Ha = sqrt(cg0 * cos(th0 * pi / 180.0) / (TWcg(sig, h) * cos(th)));
				double Hs = WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Hs, x / xm, tc.y0 + 2200.0 / degm);
				double thm = 270.0 - WaveTestAt(R.XParam, R.XModel.blocks, R.XWave.bulk.Dir, x / xm, tc.y0 + 2200.0 / degm);
				c = TWcheck(fabs(thm - th * 180.0 / pi) < 3.0 && fabs(Hs / Ha - 1.0) < 0.04, tc.name.substr(8) + " (wavemodel " + std::to_string(models[m]) + ") x = " + TWfmt(x, 0) + " m: direction " + TWfmt(thm, 2) + " deg (Snell " + TWfmt(th * 180.0 / pi, 2) + "), Hs = " + TWfmt(Hs) + " m (theory " + TWfmt(Ha) + ")") && c;
			}
			return c;
		};
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "Hs" }, 0.02) && ok;
	}

	// d) wave groups and roller at the equator
	for (int dev = -1; dev <= gpu; dev += std::max(gpu + 1, 1))
	{
		WaveTestResult<float> R[2];
		for (int sph = 0; sph < 2; sph++)
		{
			WaveTestCase tc;
			tc.name = sph == 0 ? "WaveTest25dc" : "WaveTest25ds";
			const double dxm = 5.0, scale = sph == 0 ? 1.0 : degm;
			tc.nx = 128; tc.ny = 16; tc.dx = dxm / scale; tc.y0 = -0.5 * tc.ny * tc.dx;
			tc.zb = [scale](double x, double y) { return x * scale < 200.0 ? -10.0 : -10.0 + (x * scale - 200.0) / 40.0; };
			tc.files = { { "WaveTest25_bnd.txt", TWbndline(1.0, 10.0, 260.0, 10.0) }, { "WaveTest25_zs.txt", "0.0 0.0\n100000.0 0.0\n" } };
			tc.params = "spherical = " + std::to_string(sph) + "\nwavemodel = 3\nndir = 36\nwaveleft = WaveTest25_bnd.txt,3\nleft = WaveTest25_zs.txt,3\nwaveaoibnd = 1\n"
				"wavegrouptrec = 600\ncf = 0.003\nendtime = 150\noutputtimestep = 150\noutvars = zs,h,u,Hs,Qb,Er\n";
			WaveTestRun(tc, dev, R[sph]);
		}
		const Param& P = R[0].XParam;
		const BlockP<float>& B = R[0].XModel.blocks;
		std::vector<float> zero(size_t(P.nblkmem) * size_t(P.blksize), 0.0f);
		double dHs = WaveTestMaxDiff(P, B, R[0].XWave.bulk.Hs, R[1].XWave.bulk.Hs), Hmax = WaveTestMaxDiff(P, B, R[0].XWave.bulk.Hs, zero.data());
		double dEr = WaveTestMaxDiff(P, B, R[0].XWave.roller.Er, R[1].XWave.roller.Er), Ermax = WaveTestMaxDiff(P, B, R[0].XWave.roller.Er, zero.data());
		double dzs = WaveTestMaxDiff(P, B, R[0].XModel.evolv.zs, R[1].XModel.evolv.zs);
		ok = TWcheck(dHs < 0.02 * Hmax && dEr < 0.05 * Ermax && dzs < 0.01 && Ermax > 1.0, std::string("25d wave groups at the equator (") + (dev < 0 ? "CPU" : "GPU") + "), spherical and cartesian grids: max |dHs| = " + TWfmt(dHs, 5) + " m (max Hs " + TWfmt(Hmax, 2) + "), max |dEr| = " + TWfmt(dEr, 3) + " J/m2 (max Er " + TWfmt(Ermax, 1) + "), max |dzs| = " + TWfmt(dzs, 5) + " m") && ok;
	}

	// e) wave set-up at 60 degrees North
	{
		WaveTestCase tc;
		tc.name = "WaveTest25e";
		tc.nx = 64; tc.ny = 16; tc.dx = 20.0 / degm; tc.y0 = 60.0;
		const double xm = degm * cos((tc.y0 + 0.5 * tc.ny * tc.dx) * pi / 180.0), dxm = tc.dx * xm, L = tc.nx * dxm;
		tc.zb = [L, xm](double lon, double lat) { return -6.0 + 7.0 * lon * xm / L; };
		tc.files = { { "WaveTest25_bnd.txt", TWbndline(1.5, 8.0, 270.0, 10.0) } };
		tc.params = "spherical = 1\nwavemodel = 1\ndtcouple = 30\nnfreq = 1\nfmin = 0.125\nndir = 36\nwaveleft = WaveTest25_bnd.txt,2\nwaveaoibnd = 1\n"
			"whitecapping = 0\ncf = 0.005\nwavebndtaper = 300\nendtime = 3600\noutputtimestep = 1200\nsmallnc = 0\noutvars = zs,zsmean,h,Hs,Fwx\n";
		auto check = [&](WaveTestResult<float>& R) {
			const Param& P = R.XParam;
			const BlockP<float>& B = R.XModel.blocks;
			std::vector<float> zsmv = WaveTestReadOutput(P, B, "zsmean", tc.nx, tc.ny);
			double y0 = tc.y0 + 8.5 * tc.dx, sumF = 0.0, sum = 0.0;
			int n = 0;
			for (int i = 1; i < tc.nx - 1; i++)
			{
				double x = tc.dx * (i + 0.5);
				double h = WaveTestAt(P, B, R.XModel.evolv.h, x, y0);
				double hl = WaveTestAt(P, B, R.XModel.evolv.h, x - tc.dx, y0), hr = WaveTestAt(P, B, R.XModel.evolv.h, x + tc.dx, y0);
				double F = WaveTestAt(P, B, R.XWave.force.Fx, x, y0);
				if (h > 0.05 && hl > 0.05 && hr > 0.05 && fabs(F) > 0.5)
				{
					double dz = (WaveTestAt(P, B, zsmv.data(), x + tc.dx, y0) - WaveTestAt(P, B, zsmv.data(), x - tc.dx, y0)) / (2.0 * dxm);
					sum += fabs(P.rho * P.g * h * dz - F);
					sumF += fabs(F);
					n++;
				}
			}
			double err = (n > 0) ? sum / sumF : 1.0e9;
			return TWcheck(n > 3 && err < 0.1, "25e momentum balance in the surf zone at 60 degrees North, rho g h dzs/dx = Fwx: relative difference " + TWfmt(100.0 * err, 1) + " % over " + std::to_string(n) + " cells");
		};
		// The tolerance is larger than in test 23 because the flow solver is not identical on the CPU and the GPU on a spherical
		// grid: Coriolis term on the CPU only (see updateEVGPU) and rounding errors of calcCM in single precision
		ok = WaveTestCPUGPU<float>(tc, gpu, check, { "zs" }, 0.01) && ok;
	}
	return ok;
}
