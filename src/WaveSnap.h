#ifndef WAVESNAP_H
#define WAVESNAP_H

#include "General.h"
#include "Param.h"
#include "WaveParam.h"
#include "Arrays.h"
#include "WaveArrays.h"
#include "Forcing.h"
#include "MemManagement.h"
#include "Setup_GPU.h"
#include "Halo.h"
#include "Write_txtlog.h"
#include "WaveCPU.h"
#include "WaveImplicit.h"

// Maximum number of direction bins of the SnapWave-like solver (size of the local arrays of one cell)
#define WAVE_SNAPMAXDIR 120

/**
 * @brief Scalar mesh / physics parameters of the SnapWave-like cell solver (no pointers).
 * Built on the host (WaveSnapCoefMake) and passed by value, so Param/WaveParam never reach a device function.
 */
template <class T>
struct WaveSnapCoef
{
	int halowidth;
	int blkmemwidth;
	int blkwidth;
	int nblkmem;
	int ndir;
	int stride;
	bool periodic; // full circle (periodic in theta)
	bool refraction;
	bool upwindtheta;
	T refmax; // maximum refraction (turning of the waves) per cell (rad), 0: no limit
	bool breaking;
	bool friction;
	bool wind;
	bool ig;
	bool dissipforce; // wave force from the breaking dissipation (SnapWave) instead of the radiation stress gradients
	int mwind;
	T delta0;
	bool spherical;
	T Radius;
	T yo; // origin of the model in y (latitude, only used on a spherical grid)
	T wavedepthmin;
	T dtheta;
	T g;
	T rho;
	T sig0; // representative radian frequency (boundary)
	T invdt; // 1 / pseudo time step
	T alpha, gamma, gammax;
	T fw, fwcutoff;
	T sigmin, sigmax; // wind growth: bounds of the local frequency
	T fwig, alphaig;
	T emin; // wind growth: lowest energy density per direction (m2/rad)
};

// Setup
double WaveSnapPeriod(const WaveParam& XWaveParam, const Forcing<float>& XForcing, double time);
template <class T> void InitWaveSnap(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T>& XWave);
template <class T> void SetupWaveSnapGPU(Param XParam, WaveModel<T>& XWave, WaveModel<T>& XWave_g);
template <class T> WaveSnapCoef<T> WaveSnapCoefMake(const Param& XParam, const WaveParam& XWaveParam, double sig0);

// Solvers (return the number of iterations, convpct is the percentage of converged wet cells)
template <class T> int WaveSnapCPU(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave, double& convpct);
template <class T> int WaveSnapGPU(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave, double& convpct);

// Bulk parameters, dissipation, radiation stresses and (dissipation based) wave forces
template <class T> void WaveSnapBulkCPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave);

// GPU kernels
template <class T> __global__ void WaveSnapLevelGPU(WaveSnapCoef<T> sc, int sweep, int* blks, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> __global__ void WaveSnapKinGPU(WaveSnapCoef<T> sc, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> __global__ void WaveSnapCornerGPU(int halowidth, int blkmemwidth, int blkwidth, int nblkmem, int stride, int nvar, int* blks, int* cornersrc, T* z);
template <class T> __global__ void WaveSnapBulkGPU(WaveSnapCoef<T> sc, BlockP<T> XBlock, WaveModel<T> XWave);

// End of global definition
#endif
