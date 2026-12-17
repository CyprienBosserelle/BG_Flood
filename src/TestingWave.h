#ifndef TESTINGWAVE_H
#define TESTINGWAVE_H

#include "General.h"
#include "Param.h"
#include "WaveParam.h"
#include "Write_txtlog.h"
#include "ReadInput.h"
#include "ReadForcing.h"
#include "Write_netcdf.h"
#include "Arrays.h"
#include "WaveArrays.h"
#include "Forcing.h"
#include "Mesh.h"
#include "InitialConditions.h"
#include "Adaptation.h"
#include "Setup_GPU.h"
#include "Mainloop.h"
#include "WaveInit.h"
#include "WaveCPU.h"
#include "WaveGroup.h"

// Wave model tests (see Testing.cu, tests 20 to 25)
bool WaveTestExplicit(int gpu);
bool WaveTestImplicit(int gpu);
bool WaveTestGroups(int gpu);
bool WaveTestCoupling(int gpu);
bool WaveTestSnap(int gpu);
bool WaveTestSpherical(int gpu);

// End of global definition
#endif
