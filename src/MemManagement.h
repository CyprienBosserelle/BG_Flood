
#ifndef MEMMANAGEMENT_H
#define MEMMANAGEMENT_H

#include "General.h"
#include "Param.h"
#include "Arrays.h"
#include "WaveParam.h"
#include "WaveArrays.h"
#include "Setup_GPU.h"


template <class T> void AllocateCPU(int nx, int ny, T*& zb);
template <class T> void AllocateCPU(int nx, int ny, T*& zs, T*& h, T*& u, T*& v);
template <class T> void AllocateCPU(int nx, int ny, T*& zs, T*& h, T*& u, T*& v, T*& U, T*& hU);

template <class T> void AllocateCPU(int nx, int ny, GradientsP<T>& Grad);
template <class T> void AllocateCPU(int nblk, int blksize, EvolvingP<T> &Ev);
template <class T> void AllocateCPU(int nblk, int blksize, EvolvingP_M<T>& Ev);
template <class T> void AllocateCPU(int nblk, int blksize, Param XParam, Model<T>& XModel);
template <class T> void AllocateCPU(int nblk, int blksize, WaveParam XWaveParam, WaveModel<T>& XWave);


template <class T> void ReallocArray(int nblk, int blksize, T*& zb);
template <class T> void ReallocArray(int nblk, int blksize, T*& zs, T*& h, T*& u, T*& v);
template <class T> void ReallocArray(int nblk, int blksize, T*& zs, T*& h, T*& u, T*& v, T*& U, T*& hU);
template <class T> void ReallocArray(int nblk, int blksize, EvolvingP<T>& Ev);
template <class T> void ReallocArray(int nblk, int blksize, EvolvingP_M<T>& Ev);
template <class T> void ReallocArray(int nblk, int blksize, Param XParam, Model<T>& XModel);

template <class T> void AllocateMappedMemCPU(int nx, int ny, int gpudevice, T*& z);


template <class T> __host__ void FillCPU(int nx, int ny, T fillval, T*& zb);

int memloc(const Param& XParam, int i, int j, int ib);
//__device__ int memloc(int halowidth, int blkmemwidth, int  blksize, int i, int j, int ib);
// Defined in the header (inline) so that it is inlined in every kernel: with separate compilation (-rdc=true) a
// function defined in another .cu file is a real function call on the GPU, even for one line of index arithmetic.
__host__ __device__ inline int memloc(int halowidth, int blkmemwidth, int i, int j, int ib)
{
	return (i + halowidth) + (j + halowidth) * blkmemwidth + ib * (blkmemwidth * blkmemwidth);
}

template <class T> void AllocateGPU(int nblk, int blksize, Param XParam, Model<T>& XModel);
template <class T> void AllocateGPU(int nblk, int blksize, WaveParam XWaveParam, WaveModel<T>& XWave);
template <class T> void AllocateGPU(int nx, int ny, T*& z_g);
template <class T> void AllocateMappedMemGPU(int nx, int ny, int gpudevice, T*& z_g, T* z);
// End of global definition
#endif
