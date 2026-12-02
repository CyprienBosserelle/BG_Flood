#ifndef WAVECPU_H
#define WAVECPU_H

#include "General.h"
#include "Param.h"
#include "WaveParam.h"
#include "Arrays.h"
#include "WaveArrays.h"
#include "Forcing.h"
#include "Util_CPU.h"
#include "MemManagement.h"
#include "Halo.h"
#include "GridManip.h"
#include "Advection.h"
#include "Gradients.h"
#include "WaveCell.cuh"

// Index of a spectral bin value in a spectral array (see WaveArrays.h for the memory layout)

// Shared (CPU/GPU) wave physics helpers

// Wave time stepping
template <class T> double CalcWavetimestep(Param XParam, Loop<T> XLoop, WaveModel<T> XWave);
template <class T> double CalcWavedtmaxCPU(Param XParam, WaveParam XWaveParam, Model<T> XModel, WaveModel<T> XWave);
template <class T> Loop<T> WaveDummyLoop();

// Shared (CPU/GPU) propagation helpers
Param WaveLightParam(Param XParam, double theta);
template <class T> Model<T> WaveLightModel(Model<T> XModel);
double WaveBndTaper(Param XParam, WaveParam XWaveParam, double time);
template <class T> void WaveBndSideNeighbours(int isright, int istop, const BlockP<T>& XBlock, const int*& nbrlo, const int*& nbrhi);
void WaveBndValues(const wavebndsegment& seg, double time, double gammadefault, double& Hs, double& Tp, double& Dir, double& Dspr, double& gamma);

// Wave model CPU engine
template <class T> void WaveCPU(Param XParam, WaveParam XWaveParam, T dt, double time, bool dobulk, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave);
template <class T> void WavePrepCPU(Param XParam, WaveParam XWaveParam, double tadv, Model<T> XModel, WaveModel<T> XWave);
template <class T> void WaveRHSCPU(Param XParam, Param XParamN, WaveParam XWaveParam, T dt, double time, Forcing<float> XForcing, Model<T> XModel, WaveModel<T> XWave);
template <class T> void fillHaloWave(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveSpectrumP<T> XAction);
template <class T> void ResetWaveAdvCPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveAdvanceP<T> XAdv);
template <class T> void WaveGeoPropCPU(Param XParam, Param XParamN, WaveParam XWaveParam, const std::vector<wavebndsegment>& segs, double time, T bndfac, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> void WavebndFluxCPU(Param XParam, WaveParam XWaveParam, const wavebndsegment& seg, double time, T bndfac, int ispec0, int nbins, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> void WaveSpecPropCPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> void UpdateWaveActionCPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, T dt, T alpha, WaveModel<T> XWave);
template <class T> void WaveForceCPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave);
template <class T> void CalcWaveBulkCPU(Param XParam, WaveParam XWaveParam, Model<T> XModel, WaveModel<T> XWave);

// End of global definition
#endif
