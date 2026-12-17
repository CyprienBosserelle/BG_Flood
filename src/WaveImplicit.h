#ifndef WAVEIMPLICIT_H
#define WAVEIMPLICIT_H

#include "General.h"
#include "Param.h"
#include "WaveParam.h"
#include "Arrays.h"
#include "WaveArrays.h"
#include "Forcing.h"
#include "MemManagement.h"
#include "Setup_GPU.h"
#include "Halo.h"
#include "Updateforcing.h"
#include "Write_txtlog.h"
#include "WaveCPU.h"
#include "WaveSource.h"

// Setup
template <class T> void InitWaveImplicit(Param XParam, WaveParam& XWaveParam, Forcing<float>& XForcing, Model<T>& XModel, WaveModel<T>& XWave);
template <class T> void SetupWaveImplicitGPU(Param XParam, WaveParam XWaveParam, WaveModel<T>& XWave, WaveModel<T>& XWave_g);

// Shared (CPU/GPU) cell functions

// Solvers (return the number of iterations, convpct is the percentage of converged wet cells)
/**
 * @brief Scalar mesh / spectral parameters of the implicit cell solver (no pointers).
 * Built on the host (WaveImpCoefMake) and passed by value, so Param/WaveParam never reach a device function.
 */
template <class T>
struct WaveImpCoef
{
	int halowidth;
	int blkmemwidth;
	int blkwidth;
	int nblkmem;
	int nfreq;
	int ndir;
	int nspec;
	int specstride;
	bool refraction;
	bool freqshift;
	bool dirsector;
	T wavedepthmin;
	T dtheta;
	T wavecdd;
	T wavecss;
};

template <class T> WaveImpCoef<T> WaveImpCoefMake(const Param& XParam, const WaveParam& XWaveParam);

template <class T> __host__ __device__ void WaveImplicitCell(int ix, int iy, int ib, int qs, int ql, T invdt, T delta, WaveMetric<T> wm, WaveImpCoef<T> ic, WaveSrcCoef<T> cf, const int* LeftBot, const int* LeftTop, const int* RightBot, const int* RightTop, const int* BotLeft, const int* BotRight, const int* TopLeft, const int* TopRight, const int* bslot, const int* slottype, const T* Nbf, const T* sigma, const T* dsigma, const T* theta, const T* costh, const T* sinth, const T* h, const T* u, const T* v, const T* dhdx, const T* dhdy, const T* dhdt, const T* dudx, const T* dudy, const T* dvdx, const T* dvdy, const T* uwind, const T* vwind, const T* k, const T* cg, const T* dsdd, const T* No, T* N);
template <class T> __host__ __device__ void WaveImplicitConvCell(int i, int nfreq, int ndir, int stride, T dtheta, T wavedepthmin, T wavedrel, T wavedhabs, const T* h, const T* sigma, const T* dsigma, const T* N, T* conv, T* Hsold);
template <class T> __host__ __device__ void WaveImplicitBndFace(int bw, int slot, int tx, int type, T Hs, T Tp, T Dir, T Dspr, T gamma, T m0n, T Dsumn, T bndfac, int nspec, int nfreq, int ndir, bool dirsector, T dtheta, const T* sigma, const T* dsigma, const T* theta, T* Nbf);

template <class T> int WaveImplicitCPU(Param XParam, WaveParam XWaveParam, double tadv, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave, double& convpct);
template <class T> int WaveImplicitGPU(Param XParam, WaveParam XWaveParam, double tadv, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave, double& convpct);

// Incoming action density on the boundary faces at a given time (also used by wavemodel = 4)
template <class T> void WaveImplicitBndCPU(Param XParam, WaveParam XWaveParam, double time, Forcing<float> XForcing, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> void WaveImplicitBndAllGPU(Param XParam, WaveParam XWaveParam, double time, const Forcing<float>& XForcing, BlockP<T> XBlock, WaveModel<T> XWave);

// GPU kernels
template <class T> __global__ void WaveImplicitLevelGPU(Param XParam, WaveImpCoef<T> ic, WaveSrcCoef<T> cf, int sweep, int qs, int ql, T invdt, int* blks, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> __global__ void WaveImplicitConvGPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> __global__ void WaveImplicitBndGPU(Param XParam, WaveParam XWaveParam, int slot0, int type, bool interpmaps, T Hs, T Tp, T Dir, T Dspr, T gamma, T m0n, T Dsumn, TexSetP texHs, TexSetP texTp, TexSetP texDir, TexSetP texDspr, T bndfac, BlockP<T> XBlock, WaveModel<T> XWave);

// End of global definition
#endif
