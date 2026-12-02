#ifndef WAVESOURCE_H
#define WAVESOURCE_H

#include "General.h"
#include "Param.h"
#include "WaveParam.h"
#include "Arrays.h"
#include "WaveArrays.h"
#include "Forcing.h"
#include "Updateforcing.h"
#include "WaveCPU.h"

template <class T> WaveSrcCoef<T> WaveSrcCoefMake(const Param& XParam, const WaveParam& XWaveParam);

template <class T> bool WaveAnySource(const WaveParam& XWaveParam);


template <class T> void WaveWindCPU(Param XParam, WaveParam XWaveParam, Forcing<float> XForcing, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> __global__ void WaveWindGPU(Param XParam, WaveParam XWaveParam, DynForcingP<float> Uwind, DynForcingP<float> Vwind, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> void WaveSourceStepCPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> __global__ void WaveSourceStepGPU(Param XParam, WaveSrcCoef<T> cf, T dt, BlockP<T> XBlock, WaveModel<T> XWave);

// End of global definition
#endif
