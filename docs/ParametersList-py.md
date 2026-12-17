# Paramter and Forcing list for BG_Flood

BG_flood user interface consists in a text file (`BG_param.txt` by default), associating key words to user chosen input parameters and forcing information.
## List of the input Parameters


### General parameters
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|test|test| -1|-1: no test, 99: run all independent tests, X: run test X|
|g|g| 9.81|Acceleration of gravity in m.s-2|
|rho|rho| 1025.0|Fluid density in kg.m-3|
|eps|eps| 0.0001|Drying height in m (if h<eps, the surface is concidered dry)|
|dt|dt| 0.0|Model time step in s.|
|CFL|CFL| 0.5|Current Freidrich Limiter criterium (between 0 and 1. Higher values may make the model unstable)|
|theta|theta| 1.3|Minmod limiter parameter, theta in [1,2]. <br>Can be used to tune the momentum dissipation (theta=1 gives minmod the most dissipative limiter and theta = 2 gives	superbee, the least dissipative).|
|VelThreshold| VelThreshold , vthresh , vmax , velmax | -1.0|Using Velocity threshold if the the velocuity exceeds that threshold. Advice value of 16.0 to use or negative value (-1) to turn off|
|frictionmodel|frictionmodel| 0|Bottom friction model flag (-1: Manning model, 0: quadratic, 1: Smart roughtness length model)|
|cf| cf , roughness , cfmap | 0.0001|Bottom friction coefficient for the model (if constant)|
|Cd|Cd| 0.002|Wind drag coefficient|
|il| il , Rain_il , initialloss | 0.0|Initial Loss value (if constant)|
|cl| cl , Rain_cl , continuousloss | 0.0|Continuous Loss value (if constant)|
|conserveElevation|conserveElevation| false|Switch to force the conservation of zs instead of h at the interface between coarse and fine blocks|
|wetdryfix| wetdryfix , reminstab , fixinstab | true|Switch to remove wet/dry instability (i.e. true reoves instability and false leaves the model as is)|
|ForceMassConserve| ForceMassConserve , MassConservation , MassCon , forcemassconservation , forcevolumeconservation , Volumeconservation , VolumeCon , ForceVolConserve | false|Switch to enforce mass conservation only useful on steep slope|
|Pa2m|Pa2m| 0.00009916|Conversion between atmospheric pressure changes to water level changes in Pa (if unit is hPa then user should use 0.009916)|
|Paref|Paref| 101300.0|Reference pressure in Pa (if unit is hPa then user should use 1013.0)|
|GPUDEVICE| GPUDEVICE , gpu | 0|0: first available GPU, -1: CPU single core, 2+: other GPU|
|doubleprecision|doubleprecision| 0|0: float precision, 1: double precision (for the solver and math)|
|savebyblk| savebyblk , writebyblk , saveperblk , writeperblk , savebyblock , writebyblock , saveperblock , writeperblock | true||
|engine|engine| 1|1: Buttinger-Kreuzhuber et al. 2019, 2: Kurganov (Popinet 2011), 3: KurganovATMP same as Kurganov but with atmospheric forcing terms |
|flowmodel| flowmodel , runflow , flow | true|Switch to run the flow (shallow water) model. Set to false to run the wave model only (see WaveParam.h, "wavemodel" keyword)|

### Grid parameters
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|dx|dx| nan("")|Grid resolution, in m for a metric grid or in decimal degree for a sperical grid.|
|nx|nx| 0|Initial/input grid size (number of nodes) in x direction|
|ny|ny| 0|Initial/input grid size (number of nodes) in y direction|
|xo| xo , xmin | nan("")|Grid x origin (if not alter by the user, will be defined based on the topography/bathymetry input map)|
|yo| yo , ymin | nan("")|Grid y origin (if not alter by the user, will be defined based on the topography/bathymetry input map)|
|ymax|ymax| nan("")|Grid ymax (if not alter by the user, will be defined based on the topography/bathymetry input map)|
|xmax|xmax| nan("")|Grid xmax (if not alter by the user, will be defined based on the topography/bathymetry input map)|
|grdalpha|grdalpha| nan("")|Grid rotation on Y axis from the North input in degrees but later converted to rad|
|posdown|posdown| 0|Flag for bathy input. Model requirement is positive up  so if posdown ==1 then zb=zb*-1.0f|
|spherical| spherical , geo | 0|Flag for sperical coordinate (still in development)|
|Radius|Radius| 6371220.|Earth radius [m]|
|mask|mask| 9999.0|Mask any zb above this value. If the entire Block is masked then it is not allocated in the memory|

### Adaptation
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|initlevel|initlevel| 0|Initial level of grid adaptation (based on dx if defined by the user or on the resolution of the topography/bathymetry input)|
|maxlevel|maxlevel| -99999|Maximum level for grid adaptation (overwrite the adaptation map if use) |
|minlevel|minlevel| -99999|Minumim level for grid adaptation (overwrite the adaptation map if use) |
|membuffer|membuffer| 1.05|Needs to allocate more memory than initially needed so adaptation can happen without memory reallocation|

### Timekeeping
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|outputtimestep| outputtimestep , outtimestep , outputstep | 0.0|Number of seconds between netCDF outputs, 0.0 for none|
|endtime| endtime , stoptime , end , stop , end_time , stop_time | 0.0|Number of seconds between netCDF outputs, 0.0 for none|
|totaltime| totaltime , inittime , starttime , start_time , init_time , start , init | 0.0|Total simulation time in s|
|dtinit|dtinit| -1|Maximum initial time steps in s (should be positive, advice 0.1 if dry domain initialement) |
|dtmin|dtmin| 0.0005|Minimum accepted time steps in s (a lower value will be concidered a crash of the code, and stop the run)|
|reftime| reftime , referencetime , timeref | ""|Reference time string as yyyy-mm-ddTHH:MM:SS|
|crs_ref| crs_ref , crs , spatialref , spatial_ref , wtk , crsinfo , crs_info | "no_crs"|crs reference string |
|Toutput|Toutput| "no_crs"|crs reference string |

### Boundaries
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|aoibnd| aoibnd , remainderbnd , remainbndtype , aoibndtype | 0; // Boundary type for AOI: 0=wall; 1 neumann|3 absorbing|
|bndrelaxtime|bndrelaxtime| 3600.0|Realxation time for absorbing boundary|
|bndfiltertime|bndfiltertime| 60.0|Filtering time for absorbing boundary|
|rainbnd| rainbnd , rainonbnd | false|when false it force the rain forcing on the bnd cells to be null.|

###  Initialisation
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|zsinit| zsinit , initzs | nan("")|Init zs for cold start in m. If not specified by user and no bnd file = 1 then sanity check will set it to 0.0|
|zsoffset|zsoffset| nan("")|Add a water level offset in m to initial conditions and boundaries (0.0 by default)|
|hotstartfile|hotstartfile|None<br>|Allow to hotstart (or restart) the computation providing a netcdf file containing at least zb, h or zs, u and v<br>|
|hotstep|hotstep| 0|Step to read if hotstart file has multiple steps (step and not (computation) time)|
|bndtaper|bndtaper| 0.0|number of second to taper boundary values to smooth transition with initial conditions default is no tapering but 600s is good practice|

### Outputs
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|TSnodesout| TSnodesout , TSOutput |None<br>|Time serie output, giving a file name and a (x,y) position<br>(which will be converted to nearest grid position).<br>This keyword can be used multiple times to extract time series at different locations.<br>The data is stocked for each timestep and written by flocs.<br>The resulting file contains (t,zs,h,u,v)<br>Example: "TSnodesout = Offshore.txt,3101.00,4982.57" (*filename,x,y*)<br>|
|outfile|outfile| "Output.nc"|Netcdf output file name (if it exists, a number will be happened to the file name to not overwrite it)|
|outvars|outvars|"zb", "zs", "u", "v", "h"<br>|List of names of the variables to output (for 2D maps)<br>Supported variables = "zb", "zs", "u", "v", "h", "hmean", "zsmean", "umean", "vmean", "hUmean", "Umean", "hmax", "zsmax", "umax", "vmax", "hUmax", "Umax", "twet", "dhdx","dhdy","dzsdx","dzsdy","dudx","dudy","dvdx","dvdy","Fhu","Fhv","Fqux","Fqvy","Fquy","Fqvx","Su","Sv","dh","dhu","dhv","cf","Patm", "datmpdx","datmpdy","il","cl","hgw";<br>Example: "outvars = zs,h,u,v,zb,hmax,Umax;"<br>|
|outzone|outzone|Full domain<br>|Zoned output (netcdf file), giving a file name and the position of two corner points<br>(which will be converted to a rectagle containing full blocks).<br>Time vector or values can also be added to specified special outputs for this one in particular.<br>This keyword can be used multiple times to output maps of different areas.<br>Example: "outzone=zoomed.nc,5.3,5.4,0.5,0.8;" (*filename,x1,x2,y1,y2*) or "outzone=zoomed.nc,5.3,5.4,0.5,0.8, 3600:360:7200;" (*filename,x1,x2,y1,y2, t_init:t_step:t_end*)<br>|
|resetmax|resetmax| false|Switch to reset the "max" outputs after each output (reset if 1, no reset if 0)|
|outishift|outishift| 0|DEBUGGING ONLY: allow cell shift (1 or -1) in x direction to visualise the halo around blocks in the output |
|outjshift|outjshift| 0|DEBUGGING ONLY: allow cell shift (1 or -1) in y direction to visualise the halo around blocks in the output |

### Netcdf parameters
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|smallnc|smallnc| 0|Short integer conversion for netcdf outputs. 1: save as short integer for the netcdf file, if 0 then save all variables as float|
|scalefactor|scalefactor| 0.01f|Scale factor used for the short integer conversion for netcdf outputs. This follow the COARDS convention.|
|addoffset|addoffset| 0.0f|Offset add during the short integer conversion for netcdf outputs (follow the COARDS convention)|

###  ParaView Catalyst parameters (special use with ParaView)
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|use_catalyst|use_catalyst| 0|Switch to use ParaView Catalyst|
|catalyst_python_pipeline|catalyst_python_pipeline| 0|Pipeline to use ParaView Catalyst|
|vtk_output_frequency|vtk_output_frequency| 0|Output frequency for ParaView Catalyst|
|vtk_output_time_interval|vtk_output_time_interval| 1.0|Output time step for ParaView Catalyst|
|vtk_outputfile_root|vtk_outputfile_root| "bg_out"|output file name for ParaView Catalyst|
|python_pipeline|python_pipeline| "coproc.py"|python pipeline for ParaView Catalyst|
|adaptmaxiteration| adaptmaxiteration , maxiterationadapt | 20|Maximum number of iteration for adaptation. default 20|


## List of the Forcings' inputs

|_Reference_|_Keys_|_default_|_Example_|_Explanation_|
|---|---|---|---|---|
|cf| cf , roughness , cfmap |(see constant in parameters)|cf=0.001;<br>cf=bottom_friction.nc?bfc;|Bottom friction coefficient map (associated to the chosen bottom friction model: n, z0, ...)<br>A list of roughness map can be provide. At any grid point, the last one defined will be used.|
|il| il , Rain_il , initialloss |(see constant in parameters)|il=rain_loss.nc?initial_loss;|Initial Rain loss coefficient map (in mm)|
|cl| cl , Rain_cl , continuousloss |(see constant in parameters)|cl=rain_loss.nc?continuous_loss;|Continuous Rain loss coefficient map (in mm/h)|
|Bathy| Bathy , bathyfile , bathymetry , depfile , depthfile , topofile , topo , DEM |None but input NECESSARY|bathy=Westport_DEM_2020.nc?z<br>topo=Westport_DEM_2020.asc| Bathymetry/Topography input, ONLY NECESSARY INPUT<br>Different format are accepted: .asc, .nc, .md. , the grid must be regular with growing coordinate.<br>This grid will define the extend of the model domain and model resolution (if not inform by the user).<br>The coordinate can be cartesian or spherical (still in development).<br>A list of file can also be use to provide a thiner resolution localy by using the key word each time on a different line.<br>The first file will be use to define the domain area and base resolution but the following file<br>will be used during the refinement process.|
|AOI| AOI , aoipoly |N/A|AOI=myarea.gmt;|Area of interest polygon<br>the input file is a text file with 2 columns containing the coordinate of a closed polygon (last line==first line)|
|left| left , leftbndfile , leftbnd |1|left = 0;<br>left = leftBnd.txt,2;| 0:Wall (no slip); 1:neumann (zeros gradient) [Default]; 2:sealevel dirichlet; 3: Absorbing 1D 4: Absorbing 2D (not yet implemented)<br>For type 2 and 3 boundary, a file need to be added to determine the vaules at the boundary. This file will consist in a first column containing time (with possibly variable time steps) and forcing values in the following columns (1 column of values corresponding to a constant value along the boundary, 2 columns correspond to values at boundary edges with linear evolution in between, n columns correspond to n regularly spaced values applied along the boundary)|
|right| right , rightbndfile , rightbnd |1|right = 0;<br>right = rightBnd.txt,2;|Same as left boundary|
|top| top , topbndfile , topbnd |1|top = 0;<br>top = topBnd.txt,2;|Same as left boundary|
|bot| bot , botbndfile , botbnd , bottom |1|bot = 0;<br>bot = botBnd.txt,2;|Same as left boundary|
|wavebndseg| wavebndseg , wavebnd |none|wavebndseg=offshore.txt,wavebnd.txt,2;<br>waveleft=wavebnd.nc,2;| Wave boundary segment (wave model only). Same logic as bndseg: a polygon (or "left","right","top","bot","all"), an optional forcing file and a type.<br>The forcing file is either a text file with columns: time, Hs, Tp, Dir, Dspr[, gamma] (spatially uniform)<br>or a netcdf file with time slices of the Hs, Tp, Dir and Dspr maps (variable names Hs/hs/hm0/swh/VHM0, Tp/tp/tps/VTPK, Dir/dir/mwd/th1m/VMDR, Dspr/dspr/spr/sth1m/VSPR).<br>As for the other forcing maps, the edges of the maps are overwritten (Hs=0) so the maps should extend beyond the model domain.<br>Types: 0: absorbing (no incoming waves); 1: Neumann (zero gradient); 2: JONSWAP spectrum from the forcing file.<br>The keywords waveleft, waveright, wavetop and wavebot are shortcuts for a whole side of the domain (e.g. "wavetop = bnd.txt,2").<br>Boundary blocks that are not in any wave boundary segment use waveaoibnd (default 0: absorbing).|
|deform|deform|None|deform = myDeform.nc?z_def,3.0,10.0;<br>deform = *filename*, *time of initial rupture*, *rising time*;|Deform are maps to apply to both zs and zb; this is often co-seismic vertical deformation used to generate tsunami initial wave<br>Here you can spread the deformation across a certain amount of time and apply it at any point in the model.|
|rivers| rivers , river |None|river = Votualevu_R.txt,1867430,1867455,3914065,3914090;<br>river = *Fluxfile*, *xstart*, *xend*, *ystart*, *yend*;|The river is added as a vertical discharge (m3/s) on a chosen area (the user input consists in a time serie and a rectangular area definition).<br>The whole cells containing the corners of the area will be included in the area, no horizontal velocity is applied.<br>To add multiple rivers, just add different lines in the input file (one by river).|
|Wind| Wind , windfiles |None|Wind = mywind.nc?uw,mywind.nc?vw<br>Wind = MyWind.txt|Spacially varying (.nc): 2 files are given, 1st file is U wind and second is V wind (no rotation of the data is performed)<br>Spacially uniform (.txt): 1 file is given then a 3 column file is expected, showing time, windspeed and direction.<br>Wind direction is rotated (later) to the grid direction (using grdalpha input parameter)|
|Atmp| Atmp , atmpfile |None|Atmp=AtmosphericPressure.nc?p| Atmospheric forcing file. The forcing pressure is expected to be in Pa and the effect of the atmospheric pressure gradient is calculated as the difference to a reference pressure Paref, converted to a height using the Pa2m parameter.|
|Rain| Rain , rainfile |None|rain=rain_forcing.txt <br>rain=rain_forcing.nc?RainIntensity| This allow to force a time varying, space varying rain intensity on the model, in mm/h.<br>Spacially varrying (rain map), a netcdf file is expected (with the variable associated to the rain after "?").<br>Spacially uniform: the rain is forced using a time serie using a 2 column values table containing time (not necessary unformly distributed) and rain.|


## List of the wave model Parameters


### Wave model switches
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|wavemodel| wavemodel , runwave , wave , waves | 0|Spectral wave model (0: off, flow only [Default], 1: implicit SWAN-like solver (four-sweep Gauss-Seidel, unconditionally stable) run every dtcouple seconds (loose coupling, e.g. every 10 min to 1 h of model time), 2: explicit solver run every flow time step or every dtcouple (tight coupling), 3: wave group resolving model (XBeach surfbeat like): explicit solver with a single representative period, run every flow time step, wave groups and bound infragravity waves generated at the boundary (wave boundary type 3) and a roller model, 4: SnapWave-like solver: stationary directional energy balance with a single representative period, implicit along the wave rays, run every dtcouple seconds). "wavemodel = true" is the same as 1. The flow model can be turned off using "flowmodel = false"|
|wavecurrent| wavecurrent , wavecurrentinteraction | true|Include wave-current interaction (Doppler shift and current refraction) using the flow model velocities u,v|
|wavewaterlevel| wavewaterlevel , wavedepth | true|Use the flow model water depth (h) for wave propagation. If false the depth is calculated using zsinit (or 0.0) and zb|
|waveflowcoupling| waveflowcoupling , wavecoupling , waveforcing | true|Feed the wave forces (radiation stress gradient) back to the flow model (only relevant when both models are running)|
|wavesolver| wavesolver , wavescheme | 2|(wavemodel = 2 only) Explicit propagation scheme for the action balance equation (1: first order upwind with forward Euler time stepping, 2: second order upwind (MUSCL reconstruction with a limiter) with second order (Heun / SSP-RK2) time stepping [Default])|
|wavetheta| wavetheta , wavelimitertheta | 1.0|Slope limiter parameter for the second order upwind scheme, wavetheta in [1,2] (1: minmod, the most diffusive but most robust [Default], 2: superbee, the least diffusive)|
|refraction| refraction , refrac , waverefraction | true|Switch for depth and current induced refraction, and great circle turning on a spherical grid (propagation in theta-space, SWAN REFRAC)|
|freqshift| freqshift , fshift , frequencyshift | true|Switch for the frequency shift due to time varying depth and currents (propagation in sigma-space, SWAN FSHIFT)|
|wavebinchunk| wavebinchunk , wavechunk | 0|Number of spectral bins propagated together in one batch (one kernel launch) in geographic space. 0 (default): ndir bins (one frequency). Larger values are faster on the GPU but need 4*wavebinchunk extra 2D arrays of memory (wavebinchunk = nspec is the fastest)|
|ctmax| ctmax , wavectmax | 0.5|(wavemodel = 2 only) Maximum Courant number allowed for the refraction and frequency shift (cth*dt/dtheta and csig*dt/dsigma are clipped to this value, similar to the WW3 CTMAX refraction limiter)|

### Spectral grid
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|nfreq| nfreq , wavenfreq , nfrequencies | 25|Number of (logarithmically distributed) frequency bins|
|ndir| ndir , wavendir , ndirections | 36|Number of directional bins (over the full circle or over the directional sector dirstart-dirend). 36 bins on the full circle give a 10 degree resolution|
|fmin| fmin , wavefmin , flow_freq | 0.0418|Lowest discrete frequency in Hz (WW3 default 0.0418 Hz)|
|fmax| fmax , wavefmax , fhigh_freq | 0.4117|Highest discrete frequency in Hz (WW3 default 0.0418*1.1^24 = 0.4117 Hz)|
|dirstart| dirstart , wavedirstart | 0.0|Full circle: direction of the first directional bin. Directional sector (dirend given): start of the sector. In degrees, nautical convention (direction waves are coming from, clockwise from North)|
|dirend| dirend , wavedirend , dirstop | -1.0|End of the directional sector (degrees nautical). The sector goes clockwise from dirstart to dirend and is divided in ndir bins of width (dirend-dirstart)/ndir (SWAN CGRID SECTOR). Energy refracted out of the sector is lost. Negative (default): full circle|

### Time stepping
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|wavedt| wavedt , dtwave | 0.0|Wave model time step in s. If 0.0 (default) the time step is calculated based on waveCFL|
|waveCFL| waveCFL , CFLwave | 0.5|Courant-Friedrichs-Lewy criterium for the explicit wave propagation (between 0 and 1)|
|dtcouple| dtcouple , wavedtcouple , couplinginterval | 0.0|Coupling interval (s) between the wave and the flow model: the wave model is updated every dtcouple seconds of model time (with the flow depth and currents at that time) and the wave field is kept until the next update. For wavemodel = 2, 0.0 (default) means every flow time step. For wavemodel = 1 and 4, 0.0 means 600 s (10 min). In wave only simulations this is the wave time step of the implicit solver|
|wavestationary| wavestationary , wavestat , stationary | true|(wavemodel = 1 only) true: stationary solution at each coupling time (SWAN MODE STATIONARY) [Default], false: nonstationary solution with an implicit (backward Euler) time step equal to the coupling interval (SWAN MODE NONSTATIONARY)|
|wavecdd| wavecdd , cdd | 1.0|(wavemodel = 1 only) Blending of central (0) and first order upwind (1) differences for the refraction (SWAN CDD). 1 (first order upwind) [Default] is the most robust, the SWAN default is 0.5 (less diffusive but not suited to very narrow directional spectra)|
|wavecss| wavecss , css | 1.0|(wavemodel = 1 only) Blending of central (0) and first order upwind (1) differences for the frequency shift (SWAN CSS). 1 (first order upwind) [Default] is the most robust, the SWAN default is 0.5 (can slow down the convergence with strong currents)|
|wavewarmstart| wavewarmstart , wavestatinit , warmstart | false|(wavemodel = 1 only) Warm start: the first wave update (at the start of the simulation) is a stationary solution and all the following updates are nonstationary (implies wavestationary = false)|
|wavemaxiter| wavemaxiter , mxitst , wavemaxiteration | 50|(wavemodel = 1 and 4) Maximum number of iterations (each iteration is 4 sweeps) of the implicit solver per coupling (SWAN MXITST)|
|wavedrel| wavedrel , drel | 0.01|(wavemodel = 1 and 4) Convergence criterion: relative change of Hs between 2 iterations (SWAN DREL)|
|wavedhabs| wavedhabs , dhabs | 0.005|(wavemodel = 1 and 4) Convergence criterion: absolute change of Hs (m) between 2 iterations (SWAN DHABS)|
|wavenpnts| wavenpnts , npnts | 99.5|(wavemodel = 1 and 4) Convergence criterion: percentage of wet cells where the Hs criteria must be met to stop the iterations (SWAN NPNTS)|
|wavedepthmin| wavedepthmin , depmin , depthmin | 0.05|Minimum water depth (m) for the wave model. Cells with h < wavedepthmin are considered dry for the wave model (SWAN DEPMIN)|

### Physics (source terms)
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|windinput| windinput , wavewindinput | 1|Wind input formulation (0: off, 1: Komen et al. (1984) / Snyder (1981) [Default]). Uses the flow model wind forcing ("Wind" keyword), turned off if no wind is given|
|rhoair| rhoair , waverhoair | 1.225|Air density (kg/m3) used by the wind input|
|lineargrowth| lineargrowth , agrow | true|Cavaleri & Malanotte-Rizzoli (1981) linear growth term (SWAN AGROW). On by default so that waves can grow from a calm sea (the exponential wind input is proportional to the existing energy)|
|whitecapping| whitecapping , wcap | -1|Whitecapping formulation (0: off, 1: Komen et al. 1984). Default (-1): 1 for wavemodel 1 and 2, 0 for wavemodel 3 and 4|
|cds| cds , wccds | 2.36e-5|Komen whitecapping rate coefficient (SWAN cds2)|
|stpm| stpm , wcstpm | 3.02e-3|Komen Pierson-Moskowitz steepness (SWAN stpm)|
|powst| powst , wcpowst | 2.0|Komen power of steepness normalized with PM steepness (SWAN powst)|
|wcdelta|wcdelta| 1.0|Komen weighting between linear and quadratic wavenumber dependency (SWAN delta)|
|powk| powk , wcpowk | 1.0|Komen power of wavenumber normalized with the mean wave number (SWAN powk)|
|quadruplets| quadruplets , quad | 0|Quadruplet formulation (0: off [Default], 1: Discrete Interaction Approximation (DIA) - not implemented yet)|
|dialambda| dialambda , quadlambda | 0.25|DIA lambda (SWAN lambda, WW3 LAMBDA)|
|diaCnl4| diaCnl4 , quadCnl4 , Cnl4 | 3.0e7|DIA proportionality coefficient (SWAN Cnl4, WW3 NLPROP=2.78e7)|
|triads| triads , triad | 0|Triad formulation (0: off [Default], 1: Lumped Triad Approximation (LTA) - not implemented yet)|
|trfac|trfac| 0.8|LTA proportionality coefficient (SWAN trfac)|
|cutfr|cutfr| 2.5|LTA maximum frequency as a factor of the mean frequency (SWAN cutfr)|
|breaking| breaking , wavebreaking | -1|Depth induced breaking formulation (0: off, 1: Battjes & Janssen (1978), 2: Roelvink (1993) for wave groups, 3: Baldock et al. (1998) (wavemodel = 4 only)). Default (-1): 1 for wavemodel 1 and 2, 2 for wavemodel 3, 3 for wavemodel 4|
|alphabr| alphabr , breakingalpha | 1.0|Breaking dissipation proportionality coefficient (SWAN alpha)|
|gammabr| gammabr , breakinggamma , breakerindex | 0.73|Breaker index Hmax/d (SWAN gamma) for breaking = 1|
|gammaroe| gammaroe , gammaxb | 0.55|Breaker index Hmax/d for the Roelvink (1993) breaking (breaking = 2, XBeach gamma, with H = Hrms)|
|nroe| nroe , nxb | 10.0|Power of the Roelvink (1993) breaking Qb = 1 - exp(-(Hrms/Hmax)^nroe) (XBeach n)|
|wavefriction| wavefriction , wavebotfriction | -1|Bottom friction formulation (0: off, 1: JONSWAP (Hasselmann et al. 1973), 2: Collins (1972), 3: constant friction factor snapfw (wavemodel = 4 only)). Default (-1): 1 for wavemodel 1, 2 and 3, 3 for wavemodel 4|
|cfjon| cfjon , wavecfjon | 0.038|JONSWAP bottom friction coefficient in m2/s3 (SWAN default 0.038, WW3 SBT1 0.067)|
|cfw| cfw , wavecfw | 0.015|Collins friction coefficient|
|kn| kn , wavekn | 0.05|Madsen equivalent roughness length (m)|
|wavelimiter| wavelimiter , limiter | true|Limit the change of action density per time step / iteration when the wind input is active (SWAN/WW3 style limiter, Hersbach & Janssen 1999): |dN| <= limiterfac * Phillips level|
|limiterfac| limiterfac , wavelimiterfac | 0.1|Fraction of the Phillips (PM) level used by the limiter (SWAN qb=0.1)|

### Wave groups and rollers (wavemodel = 3)
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|roller| roller , waveroller | true|Roller energy balance (Svendsen 1984, as in XBeach): the breaking dissipation feeds the roller, which adds to the radiation stresses (wavemodel = 3 only)|
|rollerbeta| rollerbeta , beta | 0.10|Slope of the breaking wave front used for the roller dissipation (XBeach beta)|
|wavetrep| wavetrep , trep | 0.0|Representative wave period (s) of the single period models (wavemodel = 3 and 4). 0 (default): wavemodel 3: Tm-1,0 of the spectrum of the first wave group boundary (type 3), wavemodel 4: mean peak period of the JONSWAP boundaries (type 2) at the time of the wave update|
|wavegrouptrec| wavegrouptrec , grouptrec | 3600.0|Duration (s) of the random wave group realisation at the boundary (the frequency resolution of the components is 1/wavegrouptrec, the time series repeats after this time)|
|wavegroupflo| wavegroupflo , groupflo | 0.5|Lowest frequency of the wave components as a fraction of the peak frequency. It is also the highest frequency of the bound infragravity wave|
|wavegroupfhi| wavegroupfhi , groupfhi | 2.5|Highest frequency of the wave components as a fraction of the peak frequency|
|waveseed| waveseed , randomseed | 1|Seed of the random phases and directions of the wave components (same seed: same wave groups)|
|wavedtbc| wavedtbc , dtbc | 1.0|Interval (s) between two evaluations of the wave group envelope at the boundary (linear interpolation in between). 0: every wave time step|
|waveboundig| waveboundig , boundig , waveig | true|Add the bound infragravity wave to the flow boundary water level (flow boundaries of type 2 or 3, type 3 absorbing-generating recommended) along the wave group boundaries|

### SnapWave-like solver (wavemodel = 4)
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|snapgamma| snapgamma , gammabaldock | 0.7|(wavemodel = 4 only) Breaker index Hmax/d of the Baldock et al. (1998) breaking (SnapWave gamma, with H = Hrms). The proportionality coefficient is alphabr|
|snapgammax|snapgammax| 0.6|(wavemodel = 4 only) Maximum Hrms/d: the dissipation rate increases (and the wind waves are limited) above this value (SnapWave gammax)|
|snapfw|snapfw| 0.01|(wavemodel = 4 only) Bottom friction factor (SnapWave fw)|
|snapfwcutoff| snapfwcutoff , fwcutoff | 200.0|(wavemodel = 4 only) Depth (m) above which the bottom friction is neglected (SnapWave fwcutoff)|
|snaprefrac| snaprefrac , upwindref | 0|(wavemodel = 4 only) Refraction scheme (0: central differences, gradually replaced by upwind where the waves turn by more than one direction bin per cell [Default], 1: first order upwind everywhere (more diffusive))|
|snaprefmax|snaprefmax| 0.5|(wavemodel = 4 only) Maximum refraction (rad) over one cell. Where the bed slope is too steep for the resolution, the linear refraction formula turns the waves too much, even backwards. 0: no limit (as SnapWave)|
|snapforce|snapforce| 0|(wavemodel = 4 only) Wave force on the flow (0: from the breaking dissipation, Dbr k/sigma in the wave direction [Default] (as SnapWave), 1: radiation stress gradients (as the other engines))|
|snapdt|snapdt| 36000.0|(wavemodel = 4 only) Pseudo time step (s) of the stationary iterations (SnapWave dt)|
|snapmwind| snapmwind , mwind | 2|(wavemodel = 4 only) Power of the cosine directional distribution of the wind input (SnapWave mwind)|
|snapig|snapig| false|(wavemodel = 4 only) Infragravity wave energy balance (SnapWave ig): the infragravity energy grows by shoaling of the incident waves and is dissipated by friction and breaking. Gives the output Hig. The infragravity waves have no effect on the flow|
|snapalphaig| snapalphaig , shinc2ig | 0.8|(wavemodel = 4 only) Coefficient of the infragravity energy source (SnapWave shinc2ig)|
|snapfwig| snapfwig , fwig | 0.015|(wavemodel = 4 only) Bottom friction factor of the infragravity waves (SnapWave fwig)|

### Initial conditions
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|waveinit| waveinit , initwave | 0|Wave initial condition (0: calm sea, N=0 [Default], 1: uniform parametric JONSWAP spectrum using Hsinit, Tpinit, Dirinit, Dsprinit)|
|Hsinit| Hsinit , initHs | 0.0|Initial significant wave height (m) for waveinit=1|
|Tpinit| Tpinit , initTp | 10.0|Initial peak period (s) for waveinit=1|
|Dirinit| Dirinit , initDir | 0.0|Initial mean wave direction (degrees nautical, coming from) for waveinit=1|
|Dsprinit| Dsprinit , initDspr | 30.0|Initial directional spreading (degrees, directional standard deviation) for waveinit=1|

### Boundaries
|_Reference_|_Keys_|_default_|_Explanation_|
|---|---|---|---|
|waveaoibnd| waveaoibnd , waveremainderbnd | 0|Wave boundary type for the boundary blocks that are not in any wave boundary segment (0: absorbing i.e. no incoming waves [Default], 1: Neumann i.e. zero gradient)|
|gammajsp| gammajsp , jonswapgamma , gammajonswap | 3.3|JONSWAP peak enhancement factor used for parametric spectra (initial condition, and boundary conditions when the forcing file does not provide gamma)|
|wavebndtaper|wavebndtaper| 0.0|Number of seconds to taper the wave boundary from 0 to full value (similar to bndtaper for the flow)|


## List of the non-identified inputs

|_Reference_|_Keys_|
|---|---|
|Adaptation|Adaptation|
|bnd| bnd , bndseg |
|waveleft| waveleft , leftwave , waveleftbnd |
|waveright| waveright , rightwave , waverightbnd |
|wavetop| wavetop , topwave , wavetopbnd |
|wavebot| wavebot , botwave , wavebotbnd , wavebottom |
|cavity|cavity|
|culvert|culvert|


!!! note 
    The keys are not case sensitive.
