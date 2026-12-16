#ifndef MAINLOOP_H
#define MAINLOOP_H

#include "General.h"
#include "Param.h"
#include "Arrays.h"
#include "Forcing.h"
#include "Mesh.h"
#include "Write_netcdf.h"
#include "InitialConditions.h"
#include "MemManagement.h"
#include "Boundary.h"
#include "FlowGPU.h"
#include "FlowCPU.h"
#include "Meanmax.h"
#include "Updateforcing.h"
#include "FlowMLGPU.h"
#include "WaveParam.h"
#include "WaveArrays.h"
#include "WaveCPU.h"
#include "WaveGPU.h"
#include "WaveImplicit.h"
#include "WaveSnap.h"
#include "WaveSource.h"

template <class T> void MainLoop(Param& XParam, Forcing<float> XForcing, Model<T>& XModel, Model<T>& XModel_g);
template <class T> void MainLoop(Param& XParam, WaveParam& XWaveParam, Forcing<float> XForcing, Model<T>& XModel, Model<T>& XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g);

template <class T> void WaveStep(Param XParam, WaveParam XWaveParam, Loop<T>& XLoop, Forcing<float> XForcing, Model<T>& XModel, Model<T>& XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g);
template <class T> void WaveUpdateWind(Param XParam, WaveParam XWaveParam, Forcing<float> XForcing, Model<T>& XModel, Model<T>& XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g);
template <class T> void WaveUpdateMedium(Param XParam, WaveParam XWaveParam, double tadv, Model<T>& XModel, Model<T>& XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g);
template <class T> double WaveDtmax(Param XParam, WaveParam XWaveParam, Model<T>& XModel, Model<T>& XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g);

template <class T> void DebugLoop(Param& XParam, Forcing<float> XForcing, Model<T>& XModel, Model<T>& XModel_g);

template <class T> __host__ double initdt(Param XParam, Loop<T> XLoop, Model<T> XModel);

template <class T> Loop<T> InitLoop(Param& XParam, Model<T>& XModel);

template <class T> void printstatus(T totaltime, T dt);


template <class T> __global__ void storeTSout(Param XParam, int noutnodes, int outnode, int istep, int blknode, int inode, int jnode, int* blkTS, EvolvingP<T> XEv, T* store);


// End of global definition
#endif
