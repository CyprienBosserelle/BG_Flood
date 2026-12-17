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
* Wave source terms (SWAN GEN3 KOMEN formulations)
* ================================================
* For each bin the source terms are written as  S/sigma = A + (B - D) N  (action density):
*  - wind input (Komen et al. 1984 after Snyder et al. 1981): B = max(0, 0.25 rho_a/rho_w (28 ustar/c cos(theta - theta_w) - 1)) sigma,
*    ustar from U10 with the drag coefficient of Wu (1982); optional linear growth A (Cavaleri & Malanotte-Rizzoli 1981, SWAN AGROW)
*  - whitecapping (Komen et al. 1984): D = Cds ((1-delta) + delta k/k~) (s~/s~PM)^p sigma~ (k/k~)^powk,
*    s~ = k~ sqrt(m0), p = 2 powst, s~PM^2 = stpm, sigma~ = m0/m-1, k~ = (sum(k^-1/2 E)/m0)^-2
*  - depth induced breaking (Battjes & Janssen 1978): Dtot = 1/4 alpha Qb (sigma_m/2pi) Hmax^2, Hmax = gamma h,
*    Qb from (1-Qb)/ln(Qb) = -(Hrms/Hmax)^2 (SWAN approximation), distributed as D = Dtot/m0 over all the bins
*  - bottom friction: D = Cf sigma^2/(g^2 sinh^2(kh)), Cf = cfjon (JONSWAP) or cfw g Urms (Collins)
* The sinks (D) are treated implicitly and the wind growth (A, B) explicitly in both solvers.
*/

#include "WaveSource.h"


/**
 * @brief Scalar source term coefficients from the model parameters (host). See WaveSrcCoef.
 */
template <class T> WaveSrcCoef<T> WaveSrcCoefMake(const Param& XParam, const WaveParam& XWaveParam)
{
	WaveSrcCoef<T> cf;
	cf.nfreq = XWaveParam.nfreq;
	cf.ndir = XWaveParam.ndir;
	cf.specstride = XWaveParam.specstride;
	cf.dtheta = T(XWaveParam.dtheta);
	cf.wavedepthmin = T(XWaveParam.wavedepthmin);
	cf.g = T(XParam.g);
	cf.rho = T(XParam.rho);

	cf.windinput = XWaveParam.windinput;
	cf.whitecapping = XWaveParam.whitecapping;
	cf.breaking = XWaveParam.breaking;
	cf.wavefriction = XWaveParam.wavefriction;
	cf.lineargrowth = XWaveParam.lineargrowth;
	cf.wavelimiter = XWaveParam.wavelimiter;

	cf.cds = T(XWaveParam.cds);
	cf.stpm = T(XWaveParam.stpm);
	cf.powst = T(XWaveParam.powst);
	cf.powk = T(XWaveParam.powk);
	cf.wcdelta = T(XWaveParam.wcdelta);
	cf.gammabr = T(XWaveParam.gammabr);
	cf.alphabr = T(XWaveParam.alphabr);
	cf.gammaroe = T(XWaveParam.gammaroe);
	cf.nroe = T(XWaveParam.nroe);
	cf.cfjon = T(XWaveParam.cfjon);
	cf.cfw = T(XWaveParam.cfw);
	cf.rhoa_rhow = T(XWaveParam.rhoair / XParam.rho);
	cf.limiterfac = T(XWaveParam.limiterfac);
	return cf;
}
template WaveSrcCoef<float> WaveSrcCoefMake<float>(const Param& XParam, const WaveParam& XWaveParam);
template WaveSrcCoef<double> WaveSrcCoefMake<double>(const Param& XParam, const WaveParam& XWaveParam);


/**
 * @brief True if at least one source term is active (host version, from the wave parameters).
 */
template <class T> bool WaveAnySource(const WaveParam& XWaveParam)
{
	return XWaveParam.windinput > 0 || XWaveParam.whitecapping > 0 || XWaveParam.breaking > 0 || XWaveParam.wavefriction > 0;
}
template bool WaveAnySource<float>(const WaveParam& XWaveParam);
template bool WaveAnySource<double>(const WaveParam& XWaveParam);

/**
 * @brief 10 m wind seen by the wave model (CPU), from the flow model wind forcing (as AddwindforcingCPU).
 */
template <class T> void WaveWindCPU(Param XParam, WaveParam XWaveParam, Forcing<float> XForcing, BlockP<T> XBlock, WaveModel<T> XWave)
{
	bool haswind = (XWaveParam.windinput > 0) && !XForcing.UWind.inputfile.empty();
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		T delta = calcres(T(XParam.dx), XBlock.level[ib]);
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);
				T uw = T(0.0), vw = T(0.0);
				if (haswind)
				{
					T x = T(XParam.xo) + XBlock.xo[ib] + ix * delta;
					T y = T(XParam.yo) + XBlock.yo[ib] + iy * delta;
					uw = XForcing.UWind.uniform ? T(XForcing.UWind.nowvalue) : interp2BUQ(x, y, XForcing.UWind);
					vw = XForcing.VWind.uniform ? T(XForcing.VWind.nowvalue) : interp2BUQ(x, y, XForcing.VWind);
				}
				XWave.medium.uwind[i] = uw;
				XWave.medium.vwind[i] = vw;
			}
		}
	}
}
template void WaveWindCPU<float>(Param XParam, WaveParam XWaveParam, Forcing<float> XForcing, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveWindCPU<double>(Param XParam, WaveParam XWaveParam, Forcing<float> XForcing, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief 10 m wind seen by the wave model (GPU), from the flow model wind forcing (as AddwindforcingGPU).
 */
template <class T> __global__ void WaveWindGPU(Param XParam, WaveParam XWaveParam, DynForcingP<float> Uwind, DynForcingP<float> Vwind, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib = XBlock.active[blockIdx.x];
	int ix = threadIdx.x, iy = threadIdx.y;
	int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);
	T delta = calcres(T(XParam.dx), XBlock.level[ib]);
	T x = T(XParam.xo) + XBlock.xo[ib] + ix * delta;
	T y = T(XParam.yo) + XBlock.yo[ib] + iy * delta;
	XWave.medium.uwind[i] = Uwind.uniform ? T(Uwind.nowvalue) : interpDyn2BUQ(x, y, Uwind.GPU);
	XWave.medium.vwind[i] = Vwind.uniform ? T(Vwind.nowvalue) : interpDyn2BUQ(x, y, Vwind.GPU);
}
template __global__ void WaveWindGPU<float>(Param XParam, WaveParam XWaveParam, DynForcingP<float> Uwind, DynForcingP<float> Vwind, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveWindGPU<double>(Param XParam, WaveParam XWaveParam, DynForcingP<float> Uwind, DynForcingP<float> Vwind, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Source term step of the explicit solver for all active cells (CPU).
 */
template <class T> void WaveSourceStepCPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave)
{
	WaveSrcCoef<T> cf = WaveSrcCoefMake<T>(XParam, XWaveParam);
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				WaveSourceStepCell(memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib), dt, cf, XWave.medium.h, XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, XWave.kin.k, XWave.kin.cg, XWave.medium.uwind, XWave.medium.vwind, XWave.action.N);
			}
		}
	}
}
template void WaveSourceStepCPU<float>(Param XParam, WaveParam XWaveParam, float dt, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveSourceStepCPU<double>(Param XParam, WaveParam XWaveParam, double dt, BlockP<double> XBlock, WaveModel<double> XWave);


/**
 * @brief Source term step of the explicit solver (GPU), one thread per cell.
 */
template <class T> __global__ void WaveSourceStepGPU(Param XParam, WaveSrcCoef<T> cf, T dt, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib = XBlock.active[blockIdx.x];
	int i = memloc(XParam.halowidth, XParam.blkmemwidth, threadIdx.x, threadIdx.y, ib);
	WaveSourceStepCell(i, dt, cf, XWave.medium.h, XWave.spec.sigma, XWave.spec.dsigma, XWave.spec.theta, XWave.kin.k, XWave.kin.cg, XWave.medium.uwind, XWave.medium.vwind, XWave.action.N);
}
template __global__ void WaveSourceStepGPU<float>(Param XParam, WaveSrcCoef<float> cf, float dt, BlockP<float> XBlock, WaveModel<float> XWave);
template __global__ void WaveSourceStepGPU<double>(Param XParam, WaveSrcCoef<double> cf, double dt, BlockP<double> XBlock, WaveModel<double> XWave);
