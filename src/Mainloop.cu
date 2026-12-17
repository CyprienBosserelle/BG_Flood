#include "Mainloop.h"



/**
 * @brief Main simulation loop for the flood model (flow only).
 *
 * Kept for backward compatibility (e.g. Testing): runs the main loop without the wave model.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XForcing Forcing data (float)
 * @param XModel Model state (CPU)
 * @param XModel_g Model state (GPU)
 */
template <class T> void MainLoop(Param &XParam, Forcing<float> XForcing, Model<T>& XModel, Model<T> &XModel_g)
{
	WaveParam XWaveParam; // wavemodel = false by default
	WaveModel<T> XWave, XWave_g;
	MainLoop(XParam, XWaveParam, XForcing, XModel, XModel_g, XWave, XWave_g);
}
template void MainLoop<float>(Param& XParam, Forcing<float> XForcing, Model<float>& XModel, Model<float>& XModel_g);
template void MainLoop<double>(Param& XParam, Forcing<float> XForcing, Model<double>& XModel, Model<double>& XModel_g);

/**
 * @brief Main simulation loop for the flood and wave models.
 *
 * Advances the simulation in time, applying boundary conditions, forcing, core engine(s), output, and crash detection.
 * Handles both CPU and GPU execution paths.
 * - flowmodel=true, wavemodel=false: flow only (time step from the flow CFL)
 * - flowmodel=true, wavemodel=true: coupled, the wave model is advanced to the flow time (sub-cycling if needed, or every dtcouple)
 * - flowmodel=false, wavemodel=true: wave only (time step from the wave CFL)
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XWaveParam Wave model parameters
 * @param XForcing Forcing data (float)
 * @param XModel Model state (CPU)
 * @param XModel_g Model state (GPU)
 * @param XWave Wave model state (CPU)
 * @param XWave_g Wave model state (GPU)
 */
template <class T> void MainLoop(Param &XParam, WaveParam& XWaveParam, Forcing<float> XForcing, Model<T>& XModel, Model<T> &XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g)
{
	
	log("Initialising model main loop");
	
	Loop<T> XLoop = InitLoop(XParam, XModel);

	//Define some useful variables 
	Initmeanmax(XParam, XLoop, XModel, XModel_g);

	// Implicit wave models: first wave update at the start of the simulation (before the initial output) for a
	// stationary run or a warm start (stationary first update, the following updates are nonstationary)
	if (WaveIsImplicit(XWaveParam) && (XWaveParam.wavestationary || XWaveParam.wavewarmstart))
	{
		double dtsave = XLoop.dt;
		XLoop.dt = 0.0;
		if (XWaveParam.wavemodel == 4)
		{
			updateforcing(XParam, XLoop, XForcing); // wind and boundary maps at the start of the simulation
		}
		WaveStep(XParam, XWaveParam, XLoop, XForcing, XModel, XModel_g, XWave, XWave_g);
		XLoop.dt = dtsave;
	}

	// Check for map output (output initialisation if needed)
	mapoutput(XParam, XLoop, XModel, XModel_g);
	
	log("\t\tCompleted");
	log("Model Running...");

	while (XLoop.totaltime < XParam.endtime)
	{
		// Bnd stuff here
		//updateBnd(XParam, XLoop, XForcing, XModel, XModel_g);


		// Calculate dynamic forcing at this step
		updateforcing(XParam, XLoop, XForcing);

		// Core engine
		if (XParam.flowmodel)
		{
			if (XParam.GPUDEVICE >= 0)
			{
				if (XParam.engine == 5)
				{
					FlowMLGPU(XParam, XLoop, XForcing, XModel_g);
				}
				else
				{
					FlowGPU(XParam, XLoop, XForcing, XModel_g);
				}
			}
			else
			{
				FlowCPU(XParam, XLoop, XForcing, XModel);
			}
		}
		else
		{
			// Wave only: the main loop time step is controlled by the wave model
			WaveUpdateMedium(XParam, XWaveParam, 0.0, XModel, XModel_g, XWave, XWave_g);
			XLoop.dt = CalcWavetimestep(XParam, XLoop, XWave);
			XLoop.dtmax = XLoop.dt;
		}

		// Wave engine (advance the wave model to totaltime + dt)
		if (XWaveParam.wavemodel)
		{
			WaveStep(XParam, XWaveParam, XLoop, XForcing, XModel, XModel_g, XWave, XWave_g);
		}
		
				
		// Time keeping
		XLoop.totaltime = XLoop.totaltime + XLoop.dt;
		//log("timestep = " + std::to_string(XLoop.totaltime));

		// Detected if the model crashed
		CrashDetection(XParam, XLoop, XModel, XModel_g);

		// Apply tsunami deformation if any (this needs to happen after totaltime has been incremented)
		deformstep(XParam, XLoop, XForcing.deform, XModel, XModel_g);

		// Do Sum & Max variables Here
		Calcmeanmax(XParam, XLoop, XModel, XModel_g);

		// Check & collect TSoutput
		pointoutputstep(XParam, XLoop, XModel, XModel_g);

		// Check for map output
		mapoutput(XParam, XLoop, XModel, XModel_g);

		// Reset mean/Max if needed
		resetmeanmax(XParam, XLoop, XModel, XModel_g);

		


		printstatus(XLoop.totaltime, XLoop.dt);
	}
	
	if (XWaveParam.wavemodel)
	{
		log("\nWave model: " + std::to_string(XWave.clock.nstep) + " wave steps (last wave time step: " + std::to_string(XWave.clock.dt) + " s)");
	}

}
template void MainLoop<float>(Param& XParam, WaveParam& XWaveParam, Forcing<float> XForcing, Model<float>& XModel, Model<float>& XModel_g, WaveModel<float>& XWave, WaveModel<float>& XWave_g);
template void MainLoop<double>(Param& XParam, WaveParam& XWaveParam, Forcing<float> XForcing, Model<double>& XModel, Model<double>& XModel_g, WaveModel<double>& XWave, WaveModel<double>& XWave_g);


/**
 * @brief Maximum stable wave time step (dispatch to the CPU or GPU version).
 *
 * @tparam T Data type (float or double)
 * @return Maximum wave time step (s)
 */
template <class T> double WaveDtmax(Param XParam, WaveParam XWaveParam, Model<T>& XModel, Model<T>& XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g)
{
	if (XParam.GPUDEVICE >= 0)
	{
		return CalcWavedtmaxGPU(XParam, XWaveParam, XModel_g, XWave_g);
	}
	else
	{
		return CalcWavedtmaxCPU(XParam, XWaveParam, XModel, XWave);
	}
}
template double WaveDtmax<float>(Param XParam, WaveParam XWaveParam, Model<float>& XModel, Model<float>& XModel_g, WaveModel<float>& XWave, WaveModel<float>& XWave_g);
template double WaveDtmax<double>(Param XParam, WaveParam XWaveParam, Model<double>& XModel, Model<double>& XModel_g, WaveModel<double>& XWave, WaveModel<double>& XWave_g);


/**
 * @brief Update the 10 m wind seen by the wave model (wind input source term) from the flow model wind forcing.
 */
template <class T> void WaveUpdateWind(Param XParam, WaveParam XWaveParam, Forcing<float> XForcing, Model<T>& XModel, Model<T>& XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g)
{
	if (XWaveParam.windinput <= 0 || XForcing.UWind.inputfile.empty())
	{
		return;
	}
	if (XParam.GPUDEVICE >= 0)
	{
		dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
		dim3 gridDim(XParam.nblk, 1, 1);
		WaveWindGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, XForcing.UWind, XForcing.VWind, XModel_g.blocks, XWave_g);
		CUDA_CHECK(cudaGetLastError());
	}
	else
	{
		WaveWindCPU(XParam, XWaveParam, XForcing, XModel.blocks, XWave);
	}
}
template void WaveUpdateWind<float>(Param XParam, WaveParam XWaveParam, Forcing<float> XForcing, Model<float>& XModel, Model<float>& XModel_g, WaveModel<float>& XWave, WaveModel<float>& XWave_g);
template void WaveUpdateWind<double>(Param XParam, WaveParam XWaveParam, Forcing<float> XForcing, Model<double>& XModel, Model<double>& XModel_g, WaveModel<double>& XWave, WaveModel<double>& XWave_g);


/**
 * @brief Update the medium seen by the wave model and the maximum stable wave time step.
 *
 * Recalculates the depth, dh/dt, currents and their gradients, the kinematics (k, cg, dsigma/dh for each frequency)
 * and the wave time step. When the medium is static (XWaveParam.staticmedium: no flow model, or no water level and
 * current coupling) this is only done once, so the propagation velocities (cx, cy, ctheta, csigma) are built from
 * cached quantities at every step.
 *
 * @param tadv Time since the last update, used for dh/dt (0 for no time variation)
 */
template <class T> void WaveUpdateMedium(Param XParam, WaveParam XWaveParam, double tadv, Model<T>& XModel, Model<T>& XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g)
{
	if (XWaveParam.staticmedium && XWave.clock.mediumready)
	{
		return;
	}

	Param XParamW = WaveLightParam(XParam, XParam.theta);
	if (XParam.GPUDEVICE >= 0)
	{
		WavePrepGPU(XParamW, XWaveParam, tadv, WaveLightModel(XModel_g), XWave_g);
	}
	else
	{
		WavePrepCPU(XParamW, XWaveParam, tadv, WaveLightModel(XModel), XWave);
	}
	// The implicit solver is unconditionally stable: its time step is the coupling interval
	XWave.clock.dtmax = WaveIsImplicit(XWaveParam) ? XWaveParam.dtcouple : WaveDtmax(XParam, XWaveParam, XModel, XModel_g, XWave, XWave_g);
	XWave.clock.mediumready = true;
}
template void WaveUpdateMedium<float>(Param XParam, WaveParam XWaveParam, double tadv, Model<float>& XModel, Model<float>& XModel_g, WaveModel<float>& XWave, WaveModel<float>& XWave_g);
template void WaveUpdateMedium<double>(Param XParam, WaveParam XWaveParam, double tadv, Model<double>& XModel, Model<double>& XModel_g, WaveModel<double>& XWave, WaveModel<double>& XWave_g);


/**
 * @brief Advance the wave model from its current time to the end of the current main loop step (XLoop.totaltime + XLoop.dt).
 *
 * The wave model keeps its own clock (XWave.clock):
 * - If dtcouple == 0 (default) or the flow model is off, the wave model is advanced every main loop step.
 * - If dtcouple > 0 and the flow model is on, the wave model is only advanced when the coupling time is reached
 *   (the wave forcing seen by the flow is then updated every dtcouple seconds).
 * The interval is split in sub-steps that satisfy the wave CFL (sub-cycling when the wave time step is smaller than the flow time step).
 *
 * @tparam T Data type (float or double)
 * @param XParam Flow model parameters
 * @param XWaveParam Wave model parameters
 * @param XLoop Main loop structure (XLoop.dt must already be known)
 * @param XForcing Forcing data
 * @param XModel Flow model (CPU)
 * @param XModel_g Flow model (GPU)
 * @param XWave Wave model (CPU, holds the wave clock)
 * @param XWave_g Wave model (GPU)
 */
template <class T> void WaveStep(Param XParam, WaveParam XWaveParam, Loop<T>& XLoop, Forcing<float> XForcing, Model<T>& XModel, Model<T>& XModel_g, WaveModel<T>& XWave, WaveModel<T>& XWave_g)
{
	double tend = XLoop.totaltime + XLoop.dt;
	double tiny = 0.0000001;

	// Wait for the next coupling time
	if (XParam.flowmodel && XWaveParam.dtcouple > 0.0 && (tend < (XWave.clock.nextcoupletime - XLoop.dt * tiny)))
	{
		return;
	}

	double tadv = tend - XWave.clock.totaltime;
	if (tadv <= 0.0 && !(WaveIsImplicit(XWaveParam) && XWave.clock.nstep == 0))
	{
		return;
	}

	//============================================
	// Implicit solvers (wavemodel = 1 and 4): one implicit solution at the coupling time (loose coupling)
	if (WaveIsImplicit(XWaveParam))
	{
		const bool snap = XWaveParam.wavemodel == 4;
		// the SnapWave-like solver can give the wave force directly (from the breaking dissipation)
		const bool doforce = XParam.flowmodel && XWaveParam.waveflowcoupling && !(snap && XWaveParam.snapforce == 0);
		WaveUpdateMedium(XParam, XWaveParam, XParam.flowmodel ? tadv : 0.0, XModel, XModel_g, XWave, XWave_g);

		if (XWaveParam.dtcouple > 0.0)
		{
			while (XWave.clock.nextcoupletime <= (tend + XLoop.dt * tiny))
			{
				XWave.clock.nextcoupletime = XWave.clock.nextcoupletime + XWaveParam.dtcouple;
			}
		}

		Param XParamW = WaveLightParam(XParam, XParam.theta);
		WaveUpdateWind(XParamW, XWaveParam, XForcing, XModel, XModel_g, XWave, XWave_g);

		// Warm start: the first update is stationary, the following ones nonstationary
		bool firstupdate = (XWave.clock.nstep == 0);
		WaveParam XWaveParamS = XWaveParam;
		if (XWaveParam.wavewarmstart && firstupdate)
		{
			XWaveParamS.wavestationary = true;
		}

		double convpct = 0.0;
		int niter;
		auto tsolve0 = std::chrono::steady_clock::now();
		double tsolve = 0.0; // wall time of the implicit solver (s); the convergence count copied back ends with the solver
		if (XParam.GPUDEVICE >= 0)
		{
			Model<T> XModelW_g = WaveLightModel(XModel_g);
			niter = snap ? WaveSnapGPU(XParamW, XWaveParamS, tend, XForcing, XModelW_g, XWave_g, convpct) : WaveImplicitGPU(XParamW, XWaveParamS, tadv, tend, XForcing, XModelW_g, XWave_g, convpct);
			tsolve = std::chrono::duration<double>(std::chrono::steady_clock::now() - tsolve0).count();
			dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
			dim3 gridDim(XParam.nblk, 1, 1);
			if (!snap)
			{
				CalcWaveBulkGPU <<< gridDim, blockDim, 0 >>> (XParamW, XWaveParam, WaveSrcCoefMake<T>(XParamW, XWaveParam), XModelW_g.blocks, XModelW_g.evolv, XModelW_g.zb, XWave_g);
				CUDA_CHECK(cudaGetLastError());
			}
			if (doforce)
			{
				WaveForceGPU(XParamW, XWaveParam, XModelW_g.blocks, XWave_g);
			}
		}
		else
		{
			Model<T> XModelW = WaveLightModel(XModel);
			niter = snap ? WaveSnapCPU(XParamW, XWaveParamS, tend, XForcing, XModelW, XWave, convpct) : WaveImplicitCPU(XParamW, XWaveParamS, tadv, tend, XForcing, XModelW, XWave, convpct);
			tsolve = std::chrono::duration<double>(std::chrono::steady_clock::now() - tsolve0).count();
			if (snap)
			{
				WaveSnapBulkCPU(XParamW, XWaveParam, XModelW.blocks, XWave);
			}
			else
			{
				CalcWaveBulkCPU(XParamW, XWaveParam, XModelW, XWave);
			}
			if (doforce)
			{
				WaveForceCPU(XParamW, XWaveParam, XModelW.blocks, XWave);
			}
		}
		XWave.clock.dt = tadv;
		XWave.clock.totaltime = tend;
		XWave.clock.nstep++;
		log("\nWave model (" + std::string(snap ? "SnapWave-like, " : "implicit, ") + std::string(XWaveParamS.wavestationary ? "stationary" : "nonstationary") + std::string((XWaveParam.wavewarmstart && firstupdate) ? ", warm start" : "") + ") at t=" + std::to_string(tend) + " s: " + std::to_string(niter) + " iterations, " + std::to_string(convpct) + "% of the wet cells converged, solver wall time " + std::to_string(tsolve) + " s (" + std::to_string(tsolve / utils::max(niter, 1)) + " s per iteration)");
		return;
	}

	// Update the medium seen by the waves (depth, dh/dt, currents, gradients, k, cg, dsigma/dh) and the stable time step
	// (only done once when the medium is static, e.g. no flow model)
	WaveUpdateMedium(XParam, XWaveParam, XParam.flowmodel ? tadv : 0.0, XModel, XModel_g, XWave, XWave_g);

	int nsub = utils::max(1, int(ceil(tadv / XWave.clock.dtmax - tiny)));
	XWave.clock.dt = tadv / double(nsub);

	// Next coupling time
	if (XWaveParam.dtcouple > 0.0)
	{
		while (XWave.clock.nextcoupletime <= (tend + XLoop.dt * tiny))
		{
			XWave.clock.nextcoupletime = XWave.clock.nextcoupletime + XWaveParam.dtcouple;
		}
	}

	// The bulk parameters are only needed for the flow coupling (radiation stresses) or if a map output happens
	// before the next wave update. They are calculated at the end of the last sub-step only.
	double nextupdate = (XParam.flowmodel && XWaveParam.dtcouple > 0.0) ? XWave.clock.nextcoupletime : tend;
	bool bulkneeded = (XParam.flowmodel && XWaveParam.waveflowcoupling) || (XLoop.nextoutputtime <= nextupdate + XLoop.dt * tiny);

	// Light copies of the parameters and of the flow model (the block functions take Param and BlockP by value)
	Param XParamW = WaveLightParam(XParam, XParam.theta);
	Model<T> XModelW = WaveLightModel(XModel);
	Model<T> XModelW_g = WaveLightModel(XModel_g);

	// Wind seen by the waves at this update
	WaveUpdateWind(XParamW, XWaveParam, XForcing, XModel, XModel_g, XWave, XWave_g);

	for (int isub = 0; isub < nsub; isub++)
	{
		// the roller (wavemodel = 3) needs the breaking dissipation at every step
		bool dobulk = (bulkneeded && (isub == nsub - 1)) || XWaveParam.roller;
		if (XParam.GPUDEVICE >= 0)
		{
			WaveGPU(XParamW, XWaveParam, T(XWave.clock.dt), XWave.clock.totaltime, dobulk, XForcing, XModelW_g, XWave_g);
		}
		else
		{
			WaveCPU(XParamW, XWaveParam, T(XWave.clock.dt), XWave.clock.totaltime, dobulk, XForcing, XModelW, XWave);
		}
		XWave.clock.totaltime = XWave.clock.totaltime + XWave.clock.dt;
		XWave.clock.nstep++;
	}
	// avoid round-off drift between the flow and the wave clocks
	XWave.clock.totaltime = tend;
}
template void WaveStep<float>(Param XParam, WaveParam XWaveParam, Loop<float>& XLoop, Forcing<float> XForcing, Model<float>& XModel, Model<float>& XModel_g, WaveModel<float>& XWave, WaveModel<float>& XWave_g);
template void WaveStep<double>(Param XParam, WaveParam XWaveParam, Loop<double>& XLoop, Forcing<float> XForcing, Model<double>& XModel, Model<double>& XModel_g, WaveModel<double>& XWave, WaveModel<double>& XWave_g);



/**
 * @brief Debugging loop for the flood model.
 *
 * Used to debug and wrap the debug flow engine. Runs a fixed number of steps and outputs diagnostic information.
 * Handles both CPU and GPU execution paths.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XForcing Forcing data (float)
 * @param XModel Model state (CPU)
 * @param XModel_g Model state (GPU)
 */
template <class T> void DebugLoop(Param& XParam, Forcing<float> XForcing, Model<T>& XModel, Model<T>& XModel_g)
{

	log("Initialising model main loop");

	Loop<T> XLoop = InitLoop(XParam, XModel);

	//Define some useful variables 
	Initmeanmax(XParam, XLoop, XModel, XModel_g);

	// fill halo for zb
	// only need to do that once 
	fillHaloC(XParam, XModel.blocks, XModel.zb);
	gradientC(XParam, XModel.blocks, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);
	gradientHalo(XParam, XModel.blocks, XModel.zb, XModel.grad.dzbdx, XModel.grad.dzbdy);
	if (XParam.GPUDEVICE >= 0)
	{
		dim3 blockDim(16, 16, 1);
		dim3 gridDim(XParam.nblk, 1, 1);
		CUDA_CHECK(cudaStreamCreate(&XLoop.streams[0]));
		fillHaloGPU(XParam, XModel_g.blocks, XLoop.streams[0], XModel_g.zb);
		cudaStreamDestroy(XLoop.streams[0]);

		gradient <<< gridDim, blockDim, 0 >>> (XParam.halowidth, XModel_g.blocks.active, XModel_g.blocks.level, (T)XParam.theta, (T)XParam.delta, XModel_g.zb, XModel_g.grad.dzbdx, XModel_g.grad.dzbdy);
		CUDA_CHECK(cudaDeviceSynchronize());

		gradientHaloGPU(XParam, XModel_g.blocks, XModel_g.zb, XModel_g.grad.dzbdx, XModel_g.grad.dzbdy);

	}



	log("\t\tCompleted");
	log("Model Running...");
	while (XLoop.nstep < 100)
	{
		// Bnd stuff here
		updateBnd(XParam, XLoop, XForcing, XModel, XModel_g);


		// Calculate Forcing at this step
		updateforcing(XParam, XLoop, XForcing);

		// Core engine
		if (XParam.GPUDEVICE >= 0)
		{
			//HalfStepGPU(XParam, XLoop, XForcing, XModel_g);
		}
		else
		{
			HalfStepCPU(XParam, XLoop, XForcing, XModel);
		}

		// Time keeping
		XLoop.totaltime = XLoop.totaltime + XLoop.dt;

		// Force output at every step
		XLoop.nextoutputtime = XLoop.totaltime;

		// Apply tsunami deformation if any (this needs to happen after totaltime has been incremented)
		deformstep(XParam, XLoop, XForcing.deform, XModel, XModel_g);

		// Do Sum & Max variables Here
		Calcmeanmax(XParam, XLoop, XModel, XModel_g);

		// Check & collect TSoutput
		pointoutputstep(XParam, XLoop, XModel, XModel_g);

		// Check for map output
		mapoutput(XParam, XLoop, XModel, XModel_g);

		// Reset mean/Max if needed
		resetmeanmax(XParam, XLoop, XModel, XModel_g);

		printstatus(XLoop.totaltime, XLoop.dt);
		XLoop.nstep++;
	}




}
template void DebugLoop<float>(Param& XParam, Forcing<float> XForcing, Model<float>& XModel, Model<float>& XModel_g);
template void DebugLoop<double>(Param& XParam, Forcing<float> XForcing, Model<double>& XModel, Model<double>& XModel_g);



 
/**
 * @brief Initialize the simulation loop structure.
 *
 * Sets up loop control variables, output buffers, and initial time step.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XModel Model state
 * @return Initialized loop control structure
 */
template <class T> Loop<T> InitLoop(Param &XParam, Model<T> &XModel)
{
	Loop<T> XLoop;
	XLoop.atmpuni = T(XParam.Paref);
	XLoop.totaltime = XParam.totaltime;
	XLoop.dt = 0.0; // FlowCPU applies the boundaries of the first step before dt is calculated
	XLoop.nextoutputtime = XModel.OutputT[0];
	
	// Prepare output files
	InitSave2Netcdf(XParam, XModel);
	InitTSOutput(XParam);
	// Add empty row for each output point
	// This will allow for the loop to each point to work later
	for (int o = 0; o < XParam.TSnodesout.size(); o++)
	{
		XLoop.TSAllout.push_back(std::vector<Pointout>());
	}

	// GPU stuff
	//if (XParam.GPUDEVICE >= 0)
	//{
		//XLoop.blockDim = (16, 16, 1);
		//XLoop.gridDim = (XParam.nblk, 1, 1);
	//}

	//XLoop.hugenegval = std::numeric_limits<T>::min();

	XLoop.hugeposval = std::numeric_limits<T>::max();
	XLoop.hugenegval = T(-1.0)* XLoop.hugeposval;
	XLoop.epsilon = std::numeric_limits<T>::epsilon();


	XLoop.dtmax = initdt(XParam, XLoop, XModel);
	//XLoop.dtmin = XLoop.dtmax;

	return XLoop;

}

/**
 * @brief Update boundary conditions for the simulation.
 *
 * Applies boundary flows for each segment, handling both CPU and GPU execution paths.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XLoop Loop control structure
 * @param XForcing Forcing data (float)
 * @param XModel Model state (CPU)
 * @param XModel_g Model state (GPU)
 */
template <class T> void updateBnd(Param XParam, Loop<T> XLoop, Forcing<float> XForcing, Model<T> XModel, Model<T> XModel_g)
{
	for (int ibndseg = 0; ibndseg < XForcing.bndseg.size(); ibndseg++)
	{
		if (XParam.GPUDEVICE >= 0)
		{


			Flowbnd(XParam, XLoop, XModel_g.blocks, XForcing.left, XForcing.Atmp, XModel_g.evolv);
			Flowbnd(XParam, XLoop, XModel_g.blocks, XForcing.right, XForcing.Atmp, XModel_g.evolv);
			Flowbnd(XParam, XLoop, XModel_g.blocks, XForcing.top, XForcing.Atmp, XModel_g.evolv);
			Flowbnd(XParam, XLoop, XModel_g.blocks, XForcing.bot, XForcing.Atmp, XModel_g.evolv);

		}
		else
		{
			Flowbnd(XParam, XLoop, XModel.blocks, XForcing.left, XForcing.Atmp, XModel.evolv);
			Flowbnd(XParam, XLoop, XModel.blocks, XForcing.right, XForcing.Atmp, XModel.evolv);
			Flowbnd(XParam, XLoop, XModel.blocks, XForcing.top, XForcing.Atmp, XModel.evolv);
			Flowbnd(XParam, XLoop, XModel.blocks, XForcing.bot, XForcing.Atmp, XModel.evolv);
		}
	}
}




/**
 * @brief Output map data at specified simulation times.
 *
 * Saves model state to NetCDF files when output times are reached, handling both CPU and GPU data transfer.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XLoop Loop control structure
 * @param XModel Model state (CPU)
 * @param XModel_g Model state (GPU)
 */
template <class T> void mapoutput(Param XParam, Loop<T> &XLoop, Model<T>& XModel, Model<T> XModel_g)
{
	XLoop.nstepout++;
	double tiny = 0.0000001;
	/*
	if  (abs(XLoop.nextoutputtime - XParam.totaltime) < tiny)
	{
		if (XParam.GPUDEVICE >= 0)
		{
			for (int ivar = 0; ivar < XParam.outvars.size(); ivar++)
			{
				CUDA_CHECK(cudaMemcpy(XModel.OutputVarMap[XParam.outvars[ivar]], XModel_g.OutputVarMap[XParam.outvars[ivar]], XParam.nblkmem * XParam.blksize * sizeof(T), cudaMemcpyDeviceToHost));
			}
		}

		SaveInitialisation2Netcdf(XParam, XModel);

		XLoop.indNextoutputtime++;
		if (XLoop.indNextoutputtime < XModel.OutputT.size())
		{
			XLoop.nextoutputtime = min(XModel.OutputT[XLoop.indNextoutputtime], XParam.endtime);

		}

		XLoop.nstepout = 0;

	}
	*/
	if (XLoop.nextoutputtime - XLoop.totaltime <= max(XLoop.dt * tiny,0.0))
	{
		if (XParam.GPUDEVICE >= 0)
		{
			for (int ivar = 0; ivar < XParam.outvars.size(); ivar++)
			{
				CUDA_CHECK(cudaMemcpy(XModel.OutputVarMap[XParam.outvars[ivar]], XModel_g.OutputVarMap[XParam.outvars[ivar]], XParam.nblkmem * XParam.blksize * sizeof(T), cudaMemcpyDeviceToHost));
			}
		}

		Save2Netcdf(XParam, XLoop, XModel);

		XLoop.indNextoutputtime++;
		if (XLoop.indNextoutputtime < XModel.OutputT.size())
		{
			XLoop.nextoutputtime = min(XModel.OutputT[XLoop.indNextoutputtime], XParam.endtime);

		}

		XLoop.nstepout = 0;
	}

	
}

/**
 * @brief Output time series data for specified nodes.
 *
 * Collects and writes time series output for selected nodes, handling both CPU and GPU data paths and buffer management.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XLoop Loop control structure
 * @param XModel Model state (CPU)
 * @param XModel_g Model state (GPU)
 */
template <class T> void pointoutputstep(Param XParam, Loop<T> &XLoop, Model<T> XModel, Model<T> XModel_g)
{
	//
	dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
	dim3 gridDim(XModel.bndblk.nblkTs, 1, 1);
	FILE* fsSLTS;
	if (XParam.GPUDEVICE>=0)
	{

		for (int o = 0; o < XParam.TSnodesout.size(); o++)
		{
			//
			Pointout stepread;
		
			stepread.time = XLoop.totaltime;
			stepread.zs = 0.0;// That is a bit useless
			stepread.h = 0.0;
			stepread.u = 0.0;
			stepread.v = 0.0;
			XLoop.TSAllout[o].push_back(stepread);
					
			
			storeTSout <<<gridDim, blockDim, 0 >>> (XParam,(int)XParam.TSnodesout.size(), o, XLoop.nTSsteps, XParam.TSnodesout[o].block, XParam.TSnodesout[o].i, XParam.TSnodesout[o].j, XModel_g.bndblk.Tsout, XModel_g.evolv, XModel_g.TSstore);
			CUDA_CHECK(cudaDeviceSynchronize());
		}
		//CUDA_CHECK(cudaDeviceSynchronize());
	}
	else
	{
		for (int o = 0; o < XParam.TSnodesout.size(); o++)
		{
			//
			Pointout stepread;

			int i = memloc(XParam.halowidth, XParam.blkmemwidth, XParam.TSnodesout[o].i, XParam.TSnodesout[o].j, XParam.TSnodesout[o].block);

			stepread.time = XLoop.totaltime;
			stepread.zs = XModel.evolv.zs[i];
			stepread.h = XModel.evolv.h[i];;
			stepread.u = XModel.evolv.u[i];;
			stepread.v = XModel.evolv.v[i];;
			XLoop.TSAllout[o].push_back(stepread);

		}
	}
	XLoop.nTSsteps++;

	// if the buffer is full or if the model is complete
	if ((XLoop.nTSsteps + 1) * XParam.TSnodesout.size() * 4 > XParam.maxTSstorage || XParam.endtime - XLoop.totaltime <= XLoop.dt * 0.00001f)
	{

		//Flush to disk
		if (XParam.GPUDEVICE >= 0 && XParam.TSnodesout.size() > 0)
		{
			CUDA_CHECK(cudaMemcpy(XModel.TSstore, XModel_g.TSstore, XParam.maxTSstorage * sizeof(T), cudaMemcpyDeviceToHost));
			int oo;
			
			for (int o = 0; o < XParam.TSnodesout.size(); o++)
			{
				for (int istep = 0; istep < XLoop.TSAllout[o].size(); istep++)
				{
					oo = o * 4 + istep * int(XParam.TSnodesout.size()) * 4;
					//
					XLoop.TSAllout[o][istep].h = XModel.TSstore[0 + oo];
					XLoop.TSAllout[o][istep].zs = XModel.TSstore[1 + oo];
					XLoop.TSAllout[o][istep].u = XModel.TSstore[2 + oo];
					XLoop.TSAllout[o][istep].v = XModel.TSstore[3 + oo];
				}
			}

		}
		for (int o = 0; o < XParam.TSnodesout.size(); o++)
		{
			fsSLTS = fopen(XParam.TSnodesout[o].outname.c_str(), "a");


			for (int n = 0; n < XLoop.nTSsteps; n++)
			{
				//


				fprintf(fsSLTS, "%f\t%.4f\t%.4f\t%.4f\t%.4f\n", XLoop.TSAllout[o][n].time, XLoop.TSAllout[o][n].zs, XLoop.TSAllout[o][n].h, XLoop.TSAllout[o][n].u, XLoop.TSAllout[o][n].v);


			}
			fclose(fsSLTS);
			//reset output buffer
			XLoop.TSAllout[o].clear();
		}
		// Reset buffer counter
		XLoop.nTSsteps = 0;




	}
}


/**
 * @brief CUDA kernel to store time series output for specified nodes.
 *
 * Writes evolving variables for selected nodes and time steps to output storage array.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param noutnodes Number of output nodes
 * @param outnode Output node index
 * @param istep Time step index
 * @param blknode Block index
 * @param inode Node i-index
 * @param jnode Node j-index
 * @param blkTS Block time series mapping
 * @param XEv Evolving state variables
 * @param store Output storage array
 */
template <class T> __global__ void storeTSout(Param XParam,int noutnodes, int outnode, int istep,int blknode, int inode,int jnode, int * blkTS, EvolvingP<T> XEv, T* store)
{
	unsigned int halowidth = XParam.halowidth;
	unsigned int blkmemwidth = blockDim.y + halowidth * 2;
	//unsigned int blksize = blkmemwidth * blkmemwidth;
	unsigned int ix = threadIdx.x;
	unsigned int iy = threadIdx.y;
	unsigned int ibl = blockIdx.x;
	unsigned int ib = blkTS[ibl];

	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);

	//printf("ib=%d; ix=%d; iy=%d; blknode=%d; inode=%d; jnode=%d\n", ib, ix,iy,blknode,inode,jnode);

	if (ib == blknode && ix == inode && iy == jnode)
	{
		store[0 + outnode * 4 + istep * noutnodes * 4] = XEv.h[i];
		store[1 + outnode * 4 + istep * noutnodes * 4] = XEv.zs[i];
		store[2 + outnode * 4 + istep * noutnodes * 4] = XEv.u[i];
		store[3 + outnode * 4 + istep * noutnodes * 4] = XEv.v[i];



		//printf("XEv.h[i]=%f; store[h]=%f\n", XEv.h[i], store[0 + outnode * 4 + istep * noutnodes * 4]);
	}
}


/**
 * @brief Initialize the simulation time step.
 *
 * Calculates the initial time step based on user input or model parameters.
 * Uses either a user-specified value or computes a safe initial value based on water depth and cell resolution.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XLoop Loop control structure
 * @param XModel Model state
 * @return Initial time step value
 */
template <class T> __host__ double initdt(Param XParam, Loop<T> XLoop, Model<T> XModel)
{
	//dim3 blockDim = (XParam.blkwidth, XParam.blkwidth, 1);
	//dim3 gridDim = (XParam.nblk, 1, 1);

	double initdt;

	XLoop.dtmax = XLoop.hugeposval;

	//to limit the initial time steps (by user input)
	if (XParam.dtinit > 0)
	{
		XLoop.dtmax = XParam.dtinit / 1.5;
	}
	else
	{
		// WARNING here we specify at least an initial time step if there was 10.0m of water at the highest resolution cell.
		// The modle will recalculate the optimal dt in subsequent step;
		XLoop.dtmax = calcres(XParam.delta, XParam.maxlevel) / (sqrt(XParam.g * 10.0));
	}

	//BlockP<T> XBlock = XModel.blocks;

	/*
	if (XParam.GPUDEVICE >= 0)
	{
		CalcInitdtGPU <<< gridDim, blockDim, 0 >>> (XParam, XModel.blocks, XModel.evolv, XModel.time.dtmax);
		initdt = double(CalctimestepGPU(XParam, XLoop, XModel.blocks, XModel.time));
	}
	else
	{
	*/
		CalcInitdtCPU(XParam, XModel.blocks, XModel.evolv, XModel.time.dtmax);
		initdt = double(CalctimestepCPU(XParam, XLoop, XModel.blocks, XModel.time));

	//}

	
	return initdt;
}
template __host__ double initdt<float>(Param XParam, Loop<float> XLoop, Model<float> XModel);
template __host__ double initdt<double>(Param XParam, Loop<double> XLoop, Model<double> XModel);

/**
 * @brief Calculate initial time step values on the CPU for all blocks and nodes.
 *
 * Computes the maximum allowable time step for each cell based on local water depth and cell resolution.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XBlock Block data
 * @param XEvolv Evolving state variables
 * @param dtmax Output array for maximum time step per cell
 */
template <class T> __host__ void CalcInitdtCPU(Param XParam, BlockP<T> XBlock, EvolvingP<T> XEvolv, T* dtmax)
{
	int ib;
	T delta;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		ib = XBlock.active[ibl];

		delta = calcres(T(XParam.delta), XBlock.level[ib]);

		for (int iy = 0; iy < XParam.blkwidth; iy++)
		{
			for (int ix = 0; ix < XParam.blkwidth; ix++)
			{
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib);

				dtmax[i] = delta / sqrt(T(XParam.g) * std::max(XEvolv.h[i],T(XParam.eps)));
			}
		}
	}
}

/**
 * @brief CUDA kernel to calculate initial time step values on the GPU for all blocks and nodes.
 *
 * Computes the maximum allowable time step for each cell using GPU parallelism.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters
 * @param XBlock Block data
 * @param XEvolv Evolving state variables
 * @param dtmax Output array for maximum time step per cell
 */
template <class T> __global__ void CalcInitdtGPU(Param XParam, BlockP<T> XBlock,EvolvingP<T> XEvolv, T* dtmax)
{
	unsigned int halowidth = XParam.halowidth;
	unsigned int blkmemwidth = blockDim.y + halowidth * 2;

	unsigned int ix = threadIdx.x;
	unsigned int iy = threadIdx.y;
	unsigned int ibl = blockIdx.x;
	unsigned int ib = XBlock.active[ibl];

	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);
	T delta = calcres(XParam.delta, XBlock.level[ib]);

	dtmax[i] = delta / sqrt(XParam.g * max(XEvolv.h[i],T(XParam.eps)));
}


/**
 * @brief Print the current simulation time and time step to the console.
 *
 * Displays the total simulation time and current time step in a formatted manner.
 *
 * @tparam T Data type (float or double)
 * @param totaltime Current simulation time
 * @param dt Current time step
 */
template <class T> void printstatus(T totaltime, T dt)
{
	std::cout << "\r\e[K" << std::flush;
	std::cout << "\rtotaltime = "<< std::to_string(totaltime) << "   dt = " << std::to_string(dt) << std::flush;
	std::cout << "\r" << std::flush;
	//std::cout << std::endl; // all done
}

/**
 * @brief Detects simulation crash due to small time steps and generates a crash report.
 *
 * If the time step falls below the minimum allowed value before the simulation end time, stops the model and writes output variables to a crash report file.
 * Handles both CPU and GPU data transfer for output variables.
 *
 * @tparam T Data type (float or double)
 * @param XParam Model parameters (may be modified)
 * @param XLoop Loop control structure
 * @param XModel Model state (CPU)
 * @param XModel_g Model state (GPU)
 */
template <class T> void CrashDetection(Param& XParam, Loop<T> XLoop, Model<T> XModel, Model<T> XModel_g)
{
	if ((XLoop.dt < XParam.dtmin) && (XLoop.totaltime < XParam.endtime))
	{
		// stop the model
		XParam.endtime = XLoop.totaltime;
		XLoop.nextoutputtime = XLoop.totaltime;

		log(" \n ");
		log("\t\tModel CRASHED: time steps (" + std::to_string(XLoop.dt) + ") inferior to " + std::to_string(XParam.dtmin) + "\n");

		std::vector<std::string> outvi = { "zb","h","zs","u","v","ho","vo","uo","zso" };
		std::vector<std::string> outvold = XParam.outvars;
		if (XParam.GPUDEVICE >= 0)
		{
			for (int ivar = 0; ivar < outvi.size(); ivar++)
			{
				CUDA_CHECK(cudaMemcpy(XModel.OutputVarMap[outvi[ivar]], XModel_g.OutputVarMap[outvi[ivar]], XParam.nblkmem * XParam.blksize * sizeof(T), cudaMemcpyDeviceToHost));
			}
		}
		std::vector<std::string> extvec = split(XModel.blocks.outZone[0].outname, '.');
		std::string newname, oldname;

		oldname = XParam.outfile;

		newname = extvec[0];
		for (int nstin = 1; nstin < extvec.size() - 1; nstin++)
		{
			// This is in case there are "." in the file name that do not relate to the file extension"
			newname = newname + "." + extvec[nstin];
		}
		newname = newname + "_CrashReport.nc";

		//XParam.outfile = newname;
		XParam.outvars = outvi;


		outzoneB XzoneB;
		std::vector<int> blksall;
		//Define the full domain as a zone
		XzoneB.outname = newname; //.assign(XParam.outfile);
		XzoneB.xo = XParam.xo;
		XzoneB.yo = XParam.yo;
		XzoneB.xmax = XParam.xmax;
		XzoneB.ymax = XParam.ymax;
		XzoneB.nblk = XParam.nblk;
		XzoneB.maxlevel = XParam.maxlevel;
		XzoneB.minlevel = XParam.minlevel;
		AllocateCPU(XParam.nblk, 1, XzoneB.blk);
		int I = 0;
		for (int ib = 0; ib < XParam.nblk; ib++)
		{
			XzoneB.blk[ib] = XModel.blocks.active[ib];
		}
		//InitSave2Netcdf(XParam, XModel);
		creatncfileBUQ(XParam, XModel.blocks.active, XModel.blocks.level, XModel.blocks.xo, XModel.blocks.yo, XzoneB);
		writenctimestep(XzoneB.outname, XParam.totaltime);
		for (int ivar = 0; ivar < XParam.outvars.size(); ivar++)
		{
			defncvarBUQ(XParam, XModel.blocks.active, XModel.blocks.level, XModel.blocks.xo, XModel.blocks.yo, XParam.outvars[ivar], 3, XModel.OutputVarMap[XParam.outvars[ivar]], XzoneB);
		}
		XParam.outvars = outvold;
		//XParam.outfile = oldname;



	}
	//double weight = 0.25;
	//log("\t\tdt=" + std::to_string(XLoop.dt) + ", dtmin=" + std::to_string(XLoop.dtmin) + "\n");
	//XLoop.dtmin = weight * XLoop.dt + (1 - weight) * XLoop.dtmin;

}
