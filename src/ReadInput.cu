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

#include "ReadInput.h"
// Included here and not in the header: WaveSnap.h includes (through Setup_GPU.h) headers that include
// ReadInput.h, so in the header it would be a circular include
#include "WaveSnap.h"


// Collection of functions to read input to the model


/*! \fn T readfileinfo(std::string input,T outinfo)
* convert file name into name and extension
* This is used for various input classes
*
* template inputmap readfileinfo<inputmap>(std::string input, inputmap outinfo);
* template forcingmap readfileinfo<forcingmap>(std::string input, forcingmap outinfo);
* template StaticForcingP<float> readfileinfo<StaticForcingP<float>>(std::string input, StaticForcingP<float> outinfo);
* template DynForcingP<float> readfileinfo<DynForcingP<float>>(std::string input, DynForcingP<float> outinfo);
* template deformmap<float> readfileinfo<deformmap<float>>(std::string input, deformmap<float> outinfo);
*/
/**
 * @brief Parse a parameter string and update the parameter structure.
 * Parses a line from the parameter file and updates the given parameter structure.
 * Convert file name into name and extension. 
 * This is used for various input classes
 * template inputmap readfileinfo<inputmap>(std::string input, inputmap outinfo);
 * template forcingmap readfileinfo<forcingmap>(std::string input, forcingmap outinfo);
 * template StaticForcingP<float> readfileinfo<StaticForcingP<float>>(std::string input, StaticForcingP<float> outinfo);
 * template DynForcingP<float> readfileinfo<DynForcingP<float>>(std::string input, DynForcingP<float> outinfo);
 * template deformmap<float> readfileinfo<deformmap<float>>(std::string input, deformmap<float> outinfo);
 *
 * @param line Input line from parameter file
 * @param param Parameter structure to update
 * @return Updated parameter structure
 */
template <class T> T readfileinfo(std::string input, T outinfo)
{
	// Outinfo is based on an inputmap (or it's sub classes)

	//filename include the file extension

	std::vector<std::string> extvec = split(input, '.');

	//outinfo.inputfile = extvec.front();

	std::vector<std::string> nameelements, filename;
	//
	nameelements = split(extvec.back(), '?');

	filename = split(input, '?');
	if (nameelements.size() > 1)
	{
		//variable name for bathy is not given so it is assumed to be zb
		outinfo.extension = nameelements[0];
		outinfo.varname = nameelements.back();

	}
	else
	{
		outinfo.extension = extvec.back();
		outinfo.varname = "z";
	}

	//Reconstruct filename with extension but without varname
	//outinfo.inputfile = extvec.front() + "." + outinfo.extension;
	outinfo.inputfile = filename.front();

	return outinfo;
}

template inputmap readfileinfo<inputmap>(std::string input, inputmap outinfo);
template forcingmap readfileinfo<forcingmap>(std::string input, forcingmap outinfo);
template StaticForcingP<float> readfileinfo<StaticForcingP<float>>(std::string input, StaticForcingP<float> outinfo);
template DynForcingP<float> readfileinfo<DynForcingP<float>>(std::string input, DynForcingP<float> outinfo);
template deformmap<float> readfileinfo<deformmap<float>>(std::string input, deformmap<float> outinfo);




/*! \fn void Readparamfile(Param &XParam, Forcing<float> & XForcing)
* Open the BG_param.txt file and read the parameters
* save the parameter in the Param class and or Forcing class.
*/
/**
 * @brief Read and parse the parameter file.
 * Opens the specified parameter file (default: BG_param.txt file), reads its contents, and updates the provided
 * parameter structures: Param class (XParam) and Forcing class (XForcing).
 * @param XParam Reference to the parameter structure to be updated
 * @param XForcing Reference to the forcing structure to be updated
 * @param Paramfile Name of the parameter file to read
 */
void Readparamfile(Param& XParam, Forcing<float>& XForcing, std::string Paramfile)
{
	// Flow only version: the wave parameters are read but discarded
	WaveParam XWaveParam;
	Readparamfile(XParam, XForcing, XWaveParam, Paramfile);
}

/**
 * @brief Read and parse the parameter file (flow, forcing and wave parameters).
 * Opens the specified parameter file (default: BG_param.txt file), reads its contents, and updates the provided
 * parameter structures: Param class (XParam), Forcing class (XForcing) and WaveParam class (XWaveParam).
 * @param XParam Reference to the parameter structure to be updated
 * @param XForcing Reference to the forcing structure to be updated
 * @param XWaveParam Reference to the wave parameter structure to be updated
 * @param Paramfile Name of the parameter file to read
 */
void Readparamfile(Param& XParam, Forcing<float>& XForcing, WaveParam& XWaveParam, std::string Paramfile)
{
	//
	log("\nReading parameter file: " + Paramfile + " ...");
	//std::ifstream fs("BG_param.txt");
	std::ifstream fs(Paramfile);

	if (fs.fail()) {
		//std::cerr << "BG_param.txt file could not be opened" << std::endl;
		log("ERROR: BG_param.txt file could not be opened...use this log file to create a file named BG_param.txt");
		SaveParamtolog(XParam);

		exit(1);

	}
	else
	{
		// Read and interpret each line of the BG_param.txt
		std::string line;
		while (std::getline(fs, line))
		{

			//Get param or skip empty lines
			if (!line.empty() && line.substr(0, 1).compare("#") != 0)
			{
				XParam = readparamstr(line, XParam);
				XForcing = readparamstr(line, XForcing);
				XWaveParam = readparamstr(line, XWaveParam);

				//std::cout << line << std::endl;
			}

		}
		fs.close();


	}

}





/*! \fn Param readparamstr(std::string line, Param param)
* Read BG_param.txt line and convert parameter to the righ parameter in the class
* return an updated Param class
*/
/**
 * @brief Parse a parameter string and update the parameter structure.
 *
 * Parses a line from the parameter file and updates the given parameter structure.
 * Read BG_param.txt line and convert parameter to the right parameter in the class
 * Return an updated Param class
 *
 * @param line Input line from parameter file
 * @param param Parameter structure to update
 * @return Updated parameter structure
 */
Param readparamstr(std::string line, Param param)
{


	std::string parameterstr, parametervalue;
	std::vector<std::string> paramvec;
	///////////////////////////////////////////////////////
	// General parameters
	//

	parameterstr = "test";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.test = std::stoi(parametervalue);
	}

	paramvec = { "GPUDEVICE","gpu" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.GPUDEVICE = std::stoi(parametervalue);
	}

	parameterstr = "doubleprecision";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.doubleprecision = std::stoi(parametervalue);
	}

	parameterstr = "engine";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		std::vector<std::string> buttingerstr = { "b","butt","buttinger","1" };
		std::size_t found;
		bool foo = false;
		for (int ii = 0; ii < buttingerstr.size(); ii++)
		{
			found = case_insensitive_compare(parametervalue, buttingerstr[ii]);// it needs to strictly compare
			if (found == 0)
			{
				param.engine = 1;
				foo = true;
			}

		}
		std::vector<std::string> buttingercorrstr = { "bc","buttcorr","buttingercorrected","4" };
		if (!foo)
		{
			for (int ii = 0; ii < buttingercorrstr.size(); ii++)
			{
				found = case_insensitive_compare(parametervalue, buttingercorrstr[ii]);// it needs to strictly compare
				if (found == 0)
				{
					param.engine = 4;
					foo = true;
				}

			}
		}
		if (!foo)
		{
			param.engine = std::stoi(parametervalue);
		}
	}
	paramvec = { "flowmodel", "runflow", "flow" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.flowmodel = readparambool(parametervalue, param.flowmodel);
	}

	///////////////////////////////////////////////////////
	// Adaptation
	//
	parameterstr = "maxlevel";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.maxlevel = std::stoi(parametervalue);
	}

	parameterstr = "minlevel";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.minlevel = std::stoi(parametervalue);
	}

	parameterstr = "initlevel";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.initlevel = std::stoi(parametervalue);
	}

	paramvec = { "adaptmaxiteration","maxiterationadapt" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.adaptmaxiteration = std::stoi(parametervalue);
	}

	parameterstr = "conserveElevation";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.conserveElevation = readparambool(parametervalue, param.conserveElevation);
	}

	paramvec = { "wetdryfix","reminstab","fixinstab" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{

		param.wetdryfix = readparambool(parametervalue, param.wetdryfix);

	}


	parameterstr = "membuffer";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.membuffer = std::stod(parametervalue);
	}

	///////////////////////////////////////////////////////
	// Flow parameters
	//
	parameterstr = "eps";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.eps = std::stod(parametervalue);
	}

	paramvec = { "cf","roughness","cfmap" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		if (std::any_of(parametervalue.begin(), parametervalue.end(), ::isalpha) == false) //(std::isdigit(parametervalue[0]) == true)
		{
			param.cf = std::stod(parametervalue);
		}
	}

	paramvec = { "il","Rain_il","initialloss" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		if (std::any_of(parametervalue.begin(), parametervalue.end(), ::isalpha) == false) //(std::isdigit(parametervalue[0]) == true)
		{
			param.il = std::stod(parametervalue);
			param.infiltration = true;
		}
	}

	paramvec = { "cl","Rain_cl","continuousloss" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		if (std::any_of(parametervalue.begin(), parametervalue.end(), ::isalpha) == false) //(std::isdigit(parametervalue[0]) == true)
		{
			param.cl = std::stod(parametervalue);
			param.infiltration = true;
		}
	}

	paramvec = { "VelThreshold","vthresh","vmax","velmax" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.VelThreshold = std::stod(parametervalue);
	}

	parameterstr = "Cd";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.Cd = std::stod(parametervalue);
	}

	parameterstr = "Pa2m";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.Pa2m = std::stod(parametervalue);
	}

	parameterstr = "Paref";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.Paref = std::stod(parametervalue);
	}

	parameterstr = "mask";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.mask = std::stod(parametervalue);
	}

	///////////////////////////////////////////////////////
	// Timekeeping parameters
	//
	parameterstr = "dt";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.dt = std::stod(parametervalue);

	}

	parameterstr = "dtmin";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.dtmin = std::stod(parametervalue);

	}
	parameterstr = "bndtaper";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.bndtaper = std::stod(parametervalue);

	}

	parameterstr = "bndrelaxtime";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.bndrelaxtime = std::stod(parametervalue);

	}
	parameterstr = "bndfiltertime";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.bndfiltertime = std::stod(parametervalue);

	}


	paramvec = { "aoibnd","remainderbnd","remainbndtype","aoibndtype" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.aoibnd = std::stoi(parametervalue);
	}


	parameterstr = "CFL";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.CFL = std::stod(parametervalue);

	}
	parameterstr = "theta";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.theta = std::stod(parametervalue);

	}

	paramvec = { "outputtimestep","outtimestep","outputstep" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.outputtimestep = std::stod(parametervalue);

	}

	paramvec = { "endtime", "stoptime", "end", "stop","end_time","stop_time" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.endtime = readinputtimetxt(parametervalue, param.reftime);

	}

	paramvec = { "totaltime","inittime","starttime", "start_time", "init_time", "start", "init" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		//param.totaltime = std::stod(parametervalue);
		param.totaltime = readinputtimetxt(parametervalue, param.reftime);

	}

	paramvec = { "ForceMassConserve", "MassConservation", "MassCon","forcemassconservation","forcevolumeconservation","Volumeconservation","VolumeCon", "ForceVolConserve" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		//param.totaltime = std::stod(parametervalue);
		param.totaltime = readinputtimetxt(parametervalue, param.reftime);
		param.ForceMassConserve = readparambool(parametervalue, param.ForceMassConserve);

	}


	parameterstr = "dtinit";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.dtinit = std::stod(parametervalue);

	}

	paramvec = { "reftime","referencetime","timeref" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		if (param.reftime.empty())
		{
			param.reftime = parametervalue;
		}

	}

	///////////////////////////////////////////////////////
	// Input and output files
	//

	parameterstr = "outfile";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.outfile = parametervalue;

	}


	// Below is a bit more complex than usual because more than 1 node can be outputed as a timeseries
	paramvec = { "TSnodesout","TSOutput" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		TSoutnode node;
		std::vector<std::string> nodeitems = split(parametervalue, ',');
		if (nodeitems.size() >= 3)
		{
			node.outname = nodeitems[0];
			node.x = std::stod(nodeitems[1]);
			node.y = std::stod(nodeitems[2]);

			param.TSnodesout.push_back(node);
		}
		else
		{
			std::cerr << "Node input failed there should be 3 arguments (comma separated) when inputing a outout node: TSOutput = filename, xvalue, yvalue; see log file for details" << std::endl;

			log("Node input failed there should be 3 arguments (comma separated) when inputing a outout node: TSOutput = filename, xvalue, yvalue; see log file for details. Input was: " + parametervalue);

		}

	}



	//outvars
	parameterstr = "outvars";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		std::vector<std::string> vars = split(parametervalue, ',');
		for (int nv = 0; nv < vars.size(); nv++)
		{
			//Verify that the variable name makes sense?
			//Need to add more here


			std::vector<std::string> SupportedVarNames = { "zb","zs","u","v","h","zso","uo","vo","ho","hmean","zsmean","umean","vmean","hUmean","Umean","hmax","zsmax","umax","vmax","hUmax","Umax","twet","dhdx","dhdy","dzsdx","dzsdy","dzbdx","dzbdy","dudx","dudy","dvdx","dvdy","Fhu","Fhv","Fqux","Fqvy","Fquy","Fqvx","Su","Sv","dh","dhu","dhv","cf","Patm","datmpdx","datmpdy","il","cl","hgw","hu","hv","hfu" ,"hfv","hau","hav","Fux","Fvx","Fuy","Fvy",
				// Wave model outputs (bulk parameters, keep in sync with WaveOutputVarNames in WaveParam.h)
				"Hs","Tm01","Tm02","Tmm10","Tp","Dir","Dp","Dspr","km","Urms","Qb","Dbr","Dfr","Dwc","Sxx","Sxy","Syy","Fwx","Fwy","Er","Dr","Hig" };




			std::string vvar = trim(vars[nv], " ");
			for (int isup = 0; isup < SupportedVarNames.size(); isup++)
			{

				//std::cout << "..." << vvar << "..." << std::endl;
				if (vvar.compare(SupportedVarNames[isup]) == 0)
				{
					param.outvars.push_back(vvar);
					break;
				}

			}

			param.outmean = (vvar.compare("hmean") == 0) ? true : param.outmean;
			param.outmean = (vvar.compare("zsmean") == 0) ? true : param.outmean;
			param.outmean = (vvar.compare("umean") == 0) ? true : param.outmean;
			param.outmean = (vvar.compare("vmean") == 0) ? true : param.outmean;
			param.outmean = (vvar.compare("Umean") == 0) ? true : param.outmean;
			param.outmean = (vvar.compare("hUmean") == 0) ? true : param.outmean;

			param.outmax = (vvar.compare("hmax") == 0) ? true : param.outmax;
			param.outmax = (vvar.compare("zsmax") == 0) ? true : param.outmax;
			param.outmax = (vvar.compare("umax") == 0) ? true : param.outmax;
			param.outmax = (vvar.compare("vmax") == 0) ? true : param.outmax;
			param.outmax = (vvar.compare("Umax") == 0) ? true : param.outmax;
			param.outmax = (vvar.compare("hUmax") == 0) ? true : param.outmax;

			param.outtwet = (vvar.compare("twet") == 0) ? true : param.outtwet;

			//param.outvort = (vvar.compare("vort") == 0) ? true : param.outvort;
			//param.outU = (vvar.compare("U") == 0) ? true : param.outU;
		}



	}


	// Same as for TSnodesout, the same key word can be used for different zones Output
	parameterstr = "outzone";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		outzoneP zone;
		std::vector<std::string> zoneitems = split(parametervalue, ',');
		if (zoneitems.size() >= 5)
		{
			zone.outname = zoneitems[0];
			zone.xstart = std::stod(zoneitems[1]);
			zone.xend = std::stod(zoneitems[2]);
			zone.ystart = std::stod(zoneitems[3]);
			zone.yend = std::stod(zoneitems[4]);
		}
		if (zoneitems.size() > 5)
		{
			// concatenate 5,6,.... together
			std::string constr;

			for (int ist = 5; ist < zoneitems.size(); ist++)
			{
				constr = constr + zoneitems[ist];
				if (ist < (zoneitems.size() - 1))
				{
					constr = constr + ",";
				}

			}
			zone.Toutput.inputstr = ReadToutSTR(constr);
			
			
		}
		else if (zoneitems.size() == 5)//No time input in the zone area
		{
			zone.Toutput.inputstr = ReadToutSTR(""); // Thats needs to move to sanity check
		}
		else
		{
			std::cerr << "Zone input failed there should be at least 5 arguments (comma separated) when inputing a outout zone: outzone = filename, xstart, xend, ystart, yend; see log file for details" << std::endl;
			log("Node input failed there should be at least 5 arguments (comma separated) when inputing a outout zone: outzone = filename, xstart, xend, ystart, yend; see log file for details (with possibly some time inputs after). Input was: " + parametervalue);
		}
		param.outzone.push_back(zone);
	}

	parameterstr = "resetmax";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		if (std::stoi(parametervalue) == 1)
		{
			param.resetmax = true;
		}
	}

	// WARNING FOR DEBUGGING PURPOSE ONLY
	// For debugging one can shift the output by 1 or -1 in the i and j direction.
	// this will save the value in the halo to the output file allowing debugging of values there.
	parameterstr = "outishift";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.outishift = std::stoi(parametervalue);
	}
	parameterstr = "outjshift";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.outjshift = std::stoi(parametervalue);
	}

	////////////////////////////////////////////////////////////////


	parameterstr = "nx";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.nx = std::stoi(parametervalue);
	}

	parameterstr = "ny";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.ny = std::stoi(parametervalue);
	}

	parameterstr = "dx";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.dx = std::stod(parametervalue);
	}

	parameterstr = "grdalpha";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.grdalpha = std::stod(parametervalue);
	}

	paramvec = { "xo","xmin" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.xo = std::stod(parametervalue);
	}

	paramvec = { "yo","ymin" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.yo = std::stod(parametervalue);
	}

	parameterstr = "xmax";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.xmax = std::stod(parametervalue);
	}

	parameterstr = "ymax";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.ymax = std::stod(parametervalue);
	}

	parameterstr = "g";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.g = std::stod(parametervalue);

	}

	parameterstr = "rho";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.rho = std::stod(parametervalue);
	}

	parameterstr = "smallnc";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.smallnc = std::stoi(parametervalue);
	}
	parameterstr = "scalefactor";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.scalefactor = std::stof(parametervalue);
	}
	parameterstr = "addoffset";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.addoffset = std::stof(parametervalue);
	}
	parameterstr = "posdown";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.posdown = std::stoi(parametervalue);
	}

#ifdef USE_CATALYST
	parameterstr = "use_catalyst";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.use_catalyst = std::stoi(parametervalue);
	}
	parameterstr = "catalyst_python_pipeline";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.catalyst_python_pipeline = std::stoi(parametervalue);
	}
	parameterstr = "vtk_output_frequency";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.vtk_output_frequency = std::stoi(parametervalue);
	}
	parameterstr = "vtk_output_time_interval";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.vtk_output_time_interval = std::stod(parametervalue);
	}
	parameterstr = "vtk_outputfile_root";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.vtk_outputfile_root = parametervalue;
	}
	parameterstr = "python_pipeline";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.python_pipeline = parametervalue;
	}
#endif

	paramvec = { "zsinit", "initzs" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.zsinit = std::stod(parametervalue);
	}

	parameterstr = "zsoffset";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.zsoffset = std::stod(parametervalue);
	}
	paramvec = { "rainbnd", "rainonbnd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.rainbnd = readparambool(parametervalue, param.rainbnd);

	}


	parameterstr = "hotstartfile";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.hotstartfile = parametervalue;

	}

	parameterstr = "hotstep";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.hotstep = std::stoi(parametervalue);
	}


	paramvec = { "spherical", "geo" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.spherical = readparambool(parametervalue, param.spherical);
	}

	parameterstr = "Radius";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.Radius = std::stod(parametervalue);
	}

	parameterstr = "frictionmodel";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.frictionmodel = std::stoi(parametervalue);
	}

	parameterstr = "Adaptation";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		std::vector<std::string> adaptpar = split(parametervalue, ',');

		if (!adaptpar.empty())
		{
			param.AdaptCrit = adaptpar[0];
			if (adaptpar.size() > 1)
				param.Adapt_arg1 = adaptpar[1];
			if (adaptpar.size() > 2)
				param.Adapt_arg2 = adaptpar[2];
			if (adaptpar.size() > 3)
				param.Adapt_arg3 = adaptpar[3];
			if (adaptpar.size() > 4)
				param.Adapt_arg4 = adaptpar[4];
			if (adaptpar.size() > 5)
				param.Adapt_arg5 = adaptpar[5];
		}
	}

	paramvec = { "crs_ref", "crs", "spatialref", "spatial_ref", "wtk", "crsinfo","crs_info" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.crs_ref = parametervalue;
	}

	//Read Flexible Toutput variable
	parameterstr = "Toutput";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		param.Toutput.inputstr = ReadToutSTR(parametervalue);
	}

	paramvec = { "savebyblk", "writebyblk","saveperblk", "writeperblk","savebyblock", "writebyblock","saveperblock", "writeperblock" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		param.savebyblk = readparambool(parametervalue, param.savebyblk);
	}

	return param;
}



/**
 * @brief Parse a parameter string and update the wave parameter structure.
 *
 * Wave equivalent of readparamstr(line, Param). Parses a line from the parameter file (BG_param.txt)
 * and updates the given wave parameter structure.
 * Wave keywords are chosen so they do not conflict with the flow keywords (e.g. "wavedt" vs "dt").
 *
 * @param line Input line from parameter file
 * @param wparam Wave parameter structure to update
 * @return Updated wave parameter structure
 */
WaveParam readparamstr(std::string line, WaveParam wparam)
{
	std::string parameterstr, parametervalue;
	std::vector<std::string> paramvec;

	///////////////////////////////////////////////////////
	// Wave model switches
	//
	paramvec = { "wavemodel", "runwave", "wave", "waves" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		// 0: off, 1: implicit (loose coupling), 2: explicit, 3: wave groups, 4: SnapWave-like. true/yes/on is the implicit solver
		if (case_insensitive_compare(parametervalue, std::vector<std::string>({ "true", "yes", "on", "implicit", "swan" })) == 0)
		{
			wparam.wavemodel = 1;
		}
		else if (case_insensitive_compare(parametervalue, std::vector<std::string>({ "false", "no", "off" })) == 0)
		{
			wparam.wavemodel = 0;
		}
		else if (case_insensitive_compare(parametervalue, std::vector<std::string>({ "explicit" })) == 0)
		{
			wparam.wavemodel = 2;
		}
		else if (case_insensitive_compare(parametervalue, std::vector<std::string>({ "snapwave", "snap" })) == 0)
		{
			wparam.wavemodel = 4;
		}
		else
		{
			wparam.wavemodel = std::stoi(parametervalue);
		}
	}

	paramvec = { "wavecurrent", "wavecurrentinteraction" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavecurrent = readparambool(parametervalue, wparam.wavecurrent);
	}

	paramvec = { "wavewaterlevel", "wavedepth" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavewaterlevel = readparambool(parametervalue, wparam.wavewaterlevel);
	}

	paramvec = { "waveflowcoupling", "wavecoupling", "waveforcing" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.waveflowcoupling = readparambool(parametervalue, wparam.waveflowcoupling);
	}

	paramvec = { "wavesolver", "wavescheme" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavesolver = std::stoi(parametervalue);
	}

	paramvec = { "wavetheta", "wavelimitertheta" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavetheta = std::stod(parametervalue);
	}

	paramvec = { "refraction", "refrac", "waverefraction" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.refraction = readparambool(parametervalue, wparam.refraction);
	}

	paramvec = { "freqshift", "fshift", "frequencyshift" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.freqshift = readparambool(parametervalue, wparam.freqshift);
	}

	paramvec = { "wavestationary", "wavestat", "stationary" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavestationary = readparambool(parametervalue, wparam.wavestationary);
	}

	paramvec = { "wavecdd", "cdd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavecdd = std::stod(parametervalue);
	}

	paramvec = { "wavecss", "css" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavecss = std::stod(parametervalue);
	}

	paramvec = { "wavewarmstart", "wavestatinit", "warmstart" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavewarmstart = readparambool(parametervalue, wparam.wavewarmstart);
	}

	paramvec = { "wavemaxiter", "mxitst", "wavemaxiteration" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavemaxiter = std::stoi(parametervalue);
	}

	paramvec = { "wavedrel", "drel" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavedrel = std::stod(parametervalue);
	}

	paramvec = { "wavedhabs", "dhabs" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavedhabs = std::stod(parametervalue);
	}

	paramvec = { "wavenpnts", "npnts" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavenpnts = std::stod(parametervalue);
	}

	paramvec = { "wavebinchunk", "wavechunk" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavebinchunk = std::stoi(parametervalue);
	}

	paramvec = { "ctmax", "wavectmax" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.ctmax = std::stod(parametervalue);
	}

	///////////////////////////////////////////////////////
	// Spectral grid
	//
	paramvec = { "nfreq", "wavenfreq", "nfrequencies" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.nfreq = std::stoi(parametervalue);
	}

	paramvec = { "ndir", "wavendir", "ndirections" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.ndir = std::stoi(parametervalue);
	}

	paramvec = { "fmin", "wavefmin", "flow_freq" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.fmin = std::stod(parametervalue);
	}

	paramvec = { "fmax", "wavefmax", "fhigh_freq" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.fmax = std::stod(parametervalue);
	}

	paramvec = { "dirend", "wavedirend", "dirstop" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.dirend = std::stod(parametervalue);
	}

	paramvec = { "dirstart", "wavedirstart" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.dirstart = std::stod(parametervalue);
	}

	///////////////////////////////////////////////////////
	// Time stepping
	//
	paramvec = { "wavedt", "dtwave" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavedt = std::stod(parametervalue);
	}

	paramvec = { "waveCFL", "CFLwave" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.waveCFL = std::stod(parametervalue);
	}

	paramvec = { "dtcouple", "wavedtcouple", "couplinginterval" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.dtcouple = std::stod(parametervalue);
	}

	paramvec = { "wavedepthmin", "depmin", "depthmin" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavedepthmin = std::stod(parametervalue);
	}

	///////////////////////////////////////////////////////
	// Source terms
	//
	paramvec = { "windinput", "wavewindinput" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.windinput = std::stoi(parametervalue);
	}

	paramvec = { "rhoair", "waverhoair" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.rhoair = std::stod(parametervalue);
	}

	paramvec = { "lineargrowth", "agrow" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.lineargrowth = readparambool(parametervalue, wparam.lineargrowth);
	}

	paramvec = { "whitecapping", "wcap" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.whitecapping = std::stoi(parametervalue);
	}

	paramvec = { "cds", "wccds" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.cds = std::stod(parametervalue);
	}

	paramvec = { "stpm", "wcstpm" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.stpm = std::stod(parametervalue);
	}

	paramvec = { "powst", "wcpowst" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.powst = std::stod(parametervalue);
	}

	parameterstr = "wcdelta";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.wcdelta = std::stod(parametervalue);
	}

	paramvec = { "powk", "wcpowk" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.powk = std::stod(parametervalue);
	}

	paramvec = { "quadruplets", "quad" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.quadruplets = std::stoi(parametervalue);
	}

	paramvec = { "dialambda", "quadlambda" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.dialambda = std::stod(parametervalue);
	}

	paramvec = { "diaCnl4", "quadCnl4", "Cnl4" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.diaCnl4 = std::stod(parametervalue);
	}

	paramvec = { "triads", "triad" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.triads = std::stoi(parametervalue);
	}

	parameterstr = "trfac";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.trfac = std::stod(parametervalue);
	}

	parameterstr = "cutfr";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.cutfr = std::stod(parametervalue);
	}

	paramvec = { "breaking", "wavebreaking" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.breaking = std::stoi(parametervalue);
	}

	paramvec = { "alphabr", "breakingalpha" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.alphabr = std::stod(parametervalue);
	}

	paramvec = { "gammabr", "breakinggamma", "breakerindex" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.gammabr = std::stod(parametervalue);
	}

	paramvec = { "wavefriction", "wavebotfriction" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavefriction = std::stoi(parametervalue);
	}

	paramvec = { "cfjon", "wavecfjon" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.cfjon = std::stod(parametervalue);
	}

	paramvec = { "cfw", "wavecfw" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.cfw = std::stod(parametervalue);
	}

	paramvec = { "kn", "wavekn" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.kn = std::stod(parametervalue);
	}

	paramvec = { "wavelimiter", "limiter" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavelimiter = readparambool(parametervalue, wparam.wavelimiter);
	}

	paramvec = { "limiterfac", "wavelimiterfac" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.limiterfac = std::stod(parametervalue);
	}

	///////////////////////////////////////////////////////
	// SnapWave-like solver (wavemodel = 4)
	//
	paramvec = { "snapgamma", "gammabaldock" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.snapgamma = std::stod(parametervalue);
	}

	parameterstr = "snapgammax";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.snapgammax = std::stod(parametervalue);
	}

	parameterstr = "snapfw";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.snapfw = std::stod(parametervalue);
	}

	paramvec = { "snapfwcutoff", "fwcutoff" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.snapfwcutoff = std::stod(parametervalue);
	}

	paramvec = { "snaprefrac", "upwindref" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.snaprefrac = std::stoi(parametervalue);
	}

	parameterstr = "snaprefmax";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.snaprefmax = std::stod(parametervalue);
	}

	parameterstr = "snapforce";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.snapforce = std::stoi(parametervalue);
	}

	parameterstr = "snapdt";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.snapdt = std::stod(parametervalue);
	}

	paramvec = { "snapmwind", "mwind" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.snapmwind = std::stoi(parametervalue);
	}

	parameterstr = "snapig";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.snapig = readparambool(parametervalue, wparam.snapig);
	}

	paramvec = { "snapalphaig", "shinc2ig" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.snapalphaig = std::stod(parametervalue);
	}

	paramvec = { "snapfwig", "fwig" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.snapfwig = std::stod(parametervalue);
	}

	///////////////////////////////////////////////////////
	// Initial conditions
	//
	paramvec = { "waveinit", "initwave" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.waveinit = std::stoi(parametervalue);
	}

	paramvec = { "Hsinit", "initHs" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.Hsinit = std::stod(parametervalue);
	}

	paramvec = { "Tpinit", "initTp" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.Tpinit = std::stod(parametervalue);
	}

	paramvec = { "Dirinit", "initDir" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.Dirinit = std::stod(parametervalue);
	}

	paramvec = { "Dsprinit", "initDspr" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.Dsprinit = std::stod(parametervalue);
	}

	///////////////////////////////////////////////////////
	// Boundaries
	//
	paramvec = { "gammaroe", "gammaxb" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.gammaroe = std::stod(parametervalue);
	}

	paramvec = { "nroe", "nxb" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.nroe = std::stod(parametervalue);
	}

	paramvec = { "roller", "waveroller" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.roller = readparambool(parametervalue, wparam.roller);
	}

	paramvec = { "rollerbeta", "beta" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.rollerbeta = std::stod(parametervalue);
	}

	paramvec = { "wavetrep", "trep" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavetrep = std::stod(parametervalue);
	}

	paramvec = { "wavegrouptrec", "grouptrec" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavegrouptrec = std::stod(parametervalue);
	}

	paramvec = { "wavegroupflo", "groupflo" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavegroupflo = std::stod(parametervalue);
	}

	paramvec = { "wavegroupfhi", "groupfhi" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavegroupfhi = std::stod(parametervalue);
	}

	paramvec = { "waveseed", "randomseed" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.waveseed = std::stoi(parametervalue);
	}

	paramvec = { "wavedtbc", "dtbc" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.wavedtbc = std::stod(parametervalue);
	}

	paramvec = { "waveboundig", "boundig", "waveig" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.waveboundig = readparambool(parametervalue, wparam.waveboundig);
	}

	paramvec = { "waveaoibnd", "waveremainderbnd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.waveaoibnd = std::stoi(parametervalue);
	}

	paramvec = { "gammajsp", "jonswapgamma", "gammajonswap" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		wparam.gammajsp = std::stod(parametervalue);
	}

	parameterstr = "wavebndtaper";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		wparam.wavebndtaper = std::stod(parametervalue);
	}

	return wparam;
}


/*! \fn Forcing<T> readparamstr(std::string line, Forcing<T> forcing)
* Read BG_param.txt line and convert parameter to the righ parameter in the class
* return an updated Param class
*/
/**
 * @brief Parse a parameter string and update the forcing structure.
 * Parses a line from the parameter file and updates the given forcing structure.
 * Read BG_param.txt line and convert parameter to the right parameter in the class	
 * Return an updated Forcing class
 * 
 * @param line Input line from parameter file
 * @param forcing Forcing structure to update
 * @return Updated forcing structure
 */
template <class T>
Forcing<T> readparamstr(std::string line, Forcing<T> forcing)
{
	std::string parameterstr, parametervalue;
	std::vector<std::string> paramvec;

	paramvec = { "Bathy","bathyfile","bathymetry","depfile","depthfile","topofile","topo","DEM" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		StaticForcingP<float> infobathy;
		forcing.Bathy.push_back(readfileinfo(parametervalue, infobathy));
		//std::cerr << "Bathymetry file found!" << std::endl;
	}



	paramvec = { "AOI","aoipoly" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		forcing.AOI.file = parametervalue;
		forcing.AOI.active = true;
	}


	// Boundaries

	paramvec = { "left","leftbndfile","leftbnd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		//forcing.left = readbndline(parametervalue);
		forcing.bndseg.push_back(readbndlineside(parametervalue, "left"));



	}

	paramvec = { "right","rightbndfile","rightbnd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		//forcing.right = readbndline(parametervalue);
		forcing.bndseg.push_back(readbndlineside(parametervalue, "right"));

	}

	paramvec = { "top","topbndfile","topbnd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		//forcing.top = readbndline(parametervalue);
		forcing.bndseg.push_back(readbndlineside(parametervalue, "top"));
	}

	paramvec = { "bot","botbndfile","botbnd","bottom" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		//forcing.bot = readbndline(parametervalue);
		forcing.bndseg.push_back(readbndlineside(parametervalue, "bot"));
	}

	paramvec = { "bnd","bndseg" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		//forcing.bot = readbndline(parametervalue);
		forcing.bndseg.push_back(readbndline(parametervalue));
	}

	// Wave boundaries (same syntax as the flow boundaries)
	paramvec = { "wavebndseg","wavebnd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		forcing.wavebndseg.push_back(readwavebndline(parametervalue));
	}

	paramvec = { "waveleft","leftwave","waveleftbnd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		forcing.wavebndseg.push_back(readwavebndlineside(parametervalue, "left"));
	}

	paramvec = { "waveright","rightwave","waverightbnd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		forcing.wavebndseg.push_back(readwavebndlineside(parametervalue, "right"));
	}

	paramvec = { "wavetop","topwave","wavetopbnd" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		forcing.wavebndseg.push_back(readwavebndlineside(parametervalue, "top"));
	}

	paramvec = { "wavebot","botwave","wavebotbnd","wavebottom" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		forcing.wavebndseg.push_back(readwavebndlineside(parametervalue, "bot"));
	}


	//Tsunami deformation input files
	parameterstr = "deform";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{

		deformmap<float> thisdeform;
		std::vector<std::string> items = split(parametervalue, ',');
		//Need sanity check here
		thisdeform = readfileinfo(items[0], thisdeform);
		//thisdeform.inputfile = items[0];
		if (items.size() > 1)
		{
			thisdeform.startime = std::stod(items[1]);

		}
		if (items.size() > 2)
		{
			thisdeform.duration = std::stod(items[2]);

		}

		forcing.deform.push_back(thisdeform);

	}

	//Tsunami deformation input files
	parameterstr = "cavity";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{

		deformmap<float> thisdeform;

		thisdeform.iscavity = true;
		std::vector<std::string> items = split(parametervalue, ',');
		//Need sanity check here
		thisdeform = readfileinfo(items[0], thisdeform);
		//thisdeform.inputfile = items[0];
		if (items.size() > 1)
		{
			thisdeform.startime = std::stod(items[1]);

		}
		if (items.size() > 2)
		{
			thisdeform.duration = std::stod(items[2]);

		}

		forcing.deform.push_back(thisdeform);

	}

	//River
	paramvec = { "rivers","river" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		std::vector<std::string> vars = split(parametervalue, ',');
		if (vars.size() == 5)
		{
			River thisriver;
			thisriver.Riverflowfile = trim(vars[0], " ");
			thisriver.xstart = std::stod(vars[1]);
			thisriver.xend = std::stod(vars[2]);
			thisriver.ystart = std::stod(vars[3]);
			thisriver.yend = std::stod(vars[4]);

			forcing.rivers.push_back(thisriver);
		}
		else
		{
			//Failed there should be 5 arguments (comma separated) when inputing a river: filename, xstart,xend,ystart,yend;
			std::cerr << "River input failed there should be 5 arguments (comma separated) when inputing a river: river = filename, xstart,xend,ystart,yend; see log file for details" << std::endl;

			log("River input below failed there should be 5 arguments (comma separated) when inputing a river: river = filename, xstart,xend,ystart,yend;");
			log(parametervalue);
		}
	}

	// friction coefficient (mapped or constant)
	// if it is a constant no-need to do anything below but if it is a file it overwrites any other value
	paramvec = { "cf","roughness","cfmap" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		if (std::any_of(parametervalue.begin(), parametervalue.end(), ::isalpha)) //(std::isdigit(parametervalue[0]) == false)
		{
			//forcing.cf = readfileinfo(parametervalue, forcing.cf);
			StaticForcingP<float> infoRoughness;
			forcing.cf.push_back(readfileinfo(parametervalue, infoRoughness));
		}
	}


	//if (!parametervalue.empty())
	//{
	//
		//std::cerr << "Bathymetry file found!" << std::endl;
	//}

	// Rain losses, initial and continuous loss
	paramvec = { "il","Rain_il","initialloss" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		if (std::any_of(parametervalue.begin(), parametervalue.end(), ::isalpha)) //(std::isdigit(parametervalue[0]) == false)
		{
			forcing.il = readfileinfo(parametervalue, forcing.il);
		}
	}
	paramvec = { "cl","Rain_cl","continuousloss" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		if (std::any_of(parametervalue.begin(), parametervalue.end(), ::isalpha)) //(std::isdigit(parametervalue[0]) == false)
		{
			forcing.cl = readfileinfo(parametervalue, forcing.cl);
		}
	}

	// wind forcing
	paramvec = { "Wind","windfiles" }; //## forcing.Wind
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{

		std::vector<std::string> vars = split(parametervalue, ',');
		if (vars.size() == 2)
		{
			// If 2 parameters (files) are given then 1st file is U wind and second is V wind.
			// This is for variable winds no rotation of the data is performed

			forcing.UWind = readfileinfo(trim(vars[0], " "), forcing.UWind);
			forcing.VWind = readfileinfo(trim(vars[1], " "), forcing.VWind);
		}
		else if (vars.size() == 1)
		{
			// if 1 parameter(file) is given then a 3 column file is expected showing time windspeed and direction
			// wind direction is rotated (later) to the grid direction (via grdalpha)
			forcing.UWind = readfileinfo(parametervalue, forcing.UWind);
			forcing.UWind.uniform = 1;

			//apply the same for Vwind? seem unecessary but need to be careful later in the code
		}
		else
		{
			//Failed there should be 5 arguments (comma separated) when inputing a river: filename, xstart,xend,ystart,yend;
			//std::cerr << "Wind input failed there should be 2 arguments (comma separated) when inputing a wind: windfiles = windfile.nc?uwind, windfile.nc?vwind; see log file for details" << std::endl;

			log("Wind input failed there should be 2 arguments(comma separated) when inputing a wind : windfiles = windfile.nc ? uwind, windfile.nc ? vwind; see log file for details");
			log(parametervalue);
		}

	}

	// atmospheric pressure forcing
	paramvec = { "Atmp","atmpfile" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		// needs to be a netcdf file 
		forcing.Atmp = readfileinfo(parametervalue, forcing.Atmp);

	}

	// rain forcing
	paramvec = { "Rain","rainfile" };
	parametervalue = findparameter(paramvec, line);
	if (!parametervalue.empty())
	{
		// netcdf file == Variable spatially
		// txt file (other than .nc) == spatially cst (txt file with 2 col time and mmm/h )
		forcing.Rain = readfileinfo(parametervalue, forcing.Rain);

		//set the expected type of input

		if (forcing.Rain.extension.compare("nc") == 0)
		{
			forcing.Rain.uniform = 0;
		}
		else
		{
			forcing.Rain.uniform = 1;
		}

	}

	parameterstr = "Adaptation";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		std::vector<std::string> adaptpar = split(parametervalue, ',');
		// special case for 'Targetlevel' adaptation
		if (!adaptpar.empty())
		{
			//if (adaptpar[0].compare("Targetlevel") == 0)
			if (case_insensitive_compare(adaptpar[0], std::string("Targetlevel")) == 0)
			{
				for (int ng = 1; ng < adaptpar.size(); ng++)
				{
					StaticForcingP<int> infogrid;
					forcing.targetadapt.push_back(readfileinfo(adaptpar[ng], infogrid));
				}
			}
		}

	}

	parameterstr = "culvert";
	parametervalue = findparameter(parameterstr, line);
	if (!parametervalue.empty())
	{
		std::vector<std::string> culvertpar = split(parametervalue, ',');

		if (!culvertpar.empty())
		{	
			int MyCulvertType = std::stoi(culvertpar[0]);
			Culvert myculvert;
			
			myculvert.type = MyCulvertType;
			if (culvertpar.size() > 1)
				myculvert.x1 = std::stof(culvertpar[1]);
			if (culvertpar.size() > 2)
				myculvert.y1 = std::stof(culvertpar[2]);
			if (culvertpar.size() > 3)
				myculvert.x2 = std::stof(culvertpar[3]);
			if (culvertpar.size() > 4)
				myculvert.y2 = std::stof(culvertpar[4]);
			if (culvertpar.size() > 5)
			{
				if (MyCulvertType >= 1)
				{
					myculvert.width = std::stof(culvertpar[5]);
				}
				else
				{
					myculvert.Qmax = std::stof(culvertpar[5]);
				}
			}
			if (culvertpar.size() > 6)
				myculvert.fac = std::stof(culvertpar[6]);

			if (culvertpar.size() > 7)
				myculvert.shape = std::stof(culvertpar[7]);
			if (culvertpar.size() > 8)
				myculvert.n = std::stof(culvertpar[8]);
			if (culvertpar.size() > 9)
				myculvert.k_ex = std::stof(culvertpar[9]);
			if (culvertpar.size() > 10)
				myculvert.k_en = std::stof(culvertpar[10]);
			if (culvertpar.size() > 11)
				myculvert.C_d = std::stof(culvertpar[11]);
			if (culvertpar.size() > 12)
				myculvert.zb1 = std::stof(culvertpar[12]);
			if (culvertpar.size() > 13)
				myculvert.zb2 = std::stof(culvertpar[13]);
			forcing.culverts.push_back(myculvert);
		}
		else
		{
			//Failed there should be 5 arguments (comma separated) when inputing a river: type, xstart,xend,ystart,yend;
			std::cerr << "Culvert input failed there should be 5 arguments (comma separated) when inputing a river: culvert = type, xstart,xend,ystart,yend; see log file for details" << std::endl;

			log("Culvert input below failed there should be 5 arguments (comma separated) when inputing a culvert: culvert = type, xstart,xend,ystart,yend;");
			log(parametervalue);
		}
	}

	return forcing;
}



/**
 * @brief Check and adjust the sanity of model parameters and forcing data.
 * This function checks the sanity of the model parameters and forcing data.
 * It adjusts parameters as needed, ensuring they are within acceptable ranges
 * and consistent with each other.
 * @param XParam Reference to the model parameters structure to be checked and adjusted.
 * @param XForcing Reference to the forcing data structure to be checked and adjusted.
 */
void checkparamsanity(Param& XParam, Forcing<float>& XForcing)
{
	Param DefaultParams;

	double tiny = 0.0000001;

	// Sanity check for model levels
	int minlev = XParam.minlevel;
	int maxlev = XParam.maxlevel;

	if (minlev == -99999)
	{
		minlev = XParam.initlevel;
	}
	if (maxlev == -99999)
	{
		maxlev = XParam.initlevel;
	}

	XParam.maxlevel = utils::max(maxlev, minlev);
	XParam.minlevel = utils::min(maxlev, minlev);

	XParam.initlevel = utils::min(utils::max(XParam.minlevel, XParam.initlevel), XParam.maxlevel);

	//force double for Rain on grid cases
	if (!XForcing.Rain.inputfile.empty())
	{
		XParam.doubleprecision = 1;
	}

	XParam.blkmemwidth = XParam.blkwidth + 2 * XParam.halowidth;
	XParam.blksize = utils::sq(XParam.blkmemwidth);

	///////////////////////////////////////////
	// zsoffset
	///////////////////////////////////////////

	XParam.zsoffset = std::isnan(XParam.zsoffset) ? 0.0 : XParam.zsoffset;

	///////////////////////////////////////////
	//  Read Bathy Information
	///////////////////////////////////////////

	//this sets xo yo  etc...

	// Any of xo,yo,xmax,ymax or dx not defined is assigned the value from bathy file
	//default value is nan in default param file

	//inputmap Bathymetry;
	//Bathymetry.inputfile = XForcing.Bathy.inputfile;
	//XForcing.Bathy = readforcinghead(XForcing.Bathy);



	if (std::isnan(XParam.xo))
		XParam.xo = XForcing.Bathy[0].xo - (0.5 * XForcing.Bathy[0].dx);
	if (std::isnan(XParam.xmax))
		XParam.xmax = XForcing.Bathy[0].xmax + (0.5 * XForcing.Bathy[0].dx);
	if (std::isnan(XParam.yo))
		XParam.yo = XForcing.Bathy[0].yo - (0.5 * XForcing.Bathy[0].dx);
	if (std::isnan(XParam.ymax))
		XParam.ymax = XForcing.Bathy[0].ymax + (0.5 * XForcing.Bathy[0].dx);

	if (std::isnan(XParam.dx))
		XParam.dx = XForcing.Bathy[0].dx;

	if (std::isnan(XParam.grdalpha))
		XParam.grdalpha = XForcing.Bathy[0].grdalpha; // here the default bathy grdalpha is 0.0 as defined by inputmap/Bathymetry class


	//Check Bathy input type
	if (XForcing.Bathy[0].extension.compare("dep") == 0 || XForcing.Bathy[0].extension.compare("bot") == 0)
	{
		if (std::isnan(XParam.dx))
		{
			//std::cerr << "FATAL ERROR: nx or ny or dx were not specified. These parameters are required when using ." << bathyext << " file" << std::endl;
			log("FATAL ERROR: nx or ny or dx were not specified. These parameters are required when using ." + XForcing.Bathy[0].extension + " file");
			exit(1);
		}
	}

	double levdx = calcres(XParam.dx, XParam.initlevel);// true grid resolution as in dx/2^(initlevel)
	//printf("levdx=%f;1 << XParam.initlevel=%f\n", levdx, calcres(1.0, XParam.initlevel));

	// First estimate nx and ny
	XParam.nx = ftoi((XParam.xmax - XParam.xo) / (levdx));
	XParam.ny = ftoi((XParam.ymax - XParam.yo) / (levdx)); //+1?
	//if desire size in one direction is under the bathy resolution or dx requested
	if (XParam.nx == 0) { XParam.nx = 1; }
	if (XParam.ny == 0) { XParam.ny = 1; }


	// Adjust xmax and ymax so that nx and ny are a factor of XParam.blkwidth [16]
	XParam.xmax = XParam.xo + (ceil(XParam.nx / ((double)XParam.blkwidth)) * ((double)XParam.blkwidth)) * levdx;
	XParam.ymax = XParam.yo + (ceil(XParam.ny / ((double)XParam.blkwidth)) * ((double)XParam.blkwidth)) * levdx;

	// Update nx and ny 
	XParam.nx = ftoi((XParam.xmax - XParam.xo) / (levdx));
	XParam.ny = ftoi((XParam.ymax - XParam.yo) / (levdx)); //+1?

	log("\nAdjusted model domain (xo/xmax/yo/ymax): ");
	log("\t" + std::to_string(XParam.xo) + "/" + std::to_string(XParam.xmax) + "/" + std::to_string(XParam.yo) + "/" + std::to_string(XParam.ymax));
	log("\t Initial resolution (level " + std::to_string(XParam.initlevel) + ") = " + std::to_string(levdx));

	if (XParam.spherical == false)
	{
		XParam.delta = XParam.dx;
		XParam.grdalpha = XParam.grdalpha * pi / 180.0; // grid rotation

	}
	else
	{
		//Geo grid

		XParam.delta = XParam.dx * XParam.Radius * pi / 180.0;
		//XParam.engine = 2;

		//printf("Using spherical coordinate; delta=%f rad\n", XParam.delta);
		log("Using spherical coordinate; delta=" + std::to_string(XParam.delta));
		if (XParam.grdalpha != 0.0)
		{
			//printf("grid rotation in spherical coordinate is not supported yet. grdalpha=%f rad\n", XParam.grdalpha);
			log("grid rotation in spherical coordinate is not supported yet. grdalpha=" + std::to_string(XParam.grdalpha * 180.0 / pi));
		}
	}

	// Read/setup bdn segment polygon. Note this can't be part of the "readforcing" step because xmin, xmax ymin ymax are not known then
	for (int iseg = 0; iseg < XForcing.bndseg.size(); iseg++)
	{

		XForcing.bndseg[iseg].poly= readbndpolysegment(XForcing.bndseg[iseg], XParam);
		//if (XForcing.bndseg[iseg].type == 2)
		//{
		//	XForcing.bndseg[iseg].type = 3;
		//}


		XForcing.bndseg[iseg].left.isright = -1;
		XForcing.bndseg[iseg].left.istop = 0;

		XForcing.bndseg[iseg].right.isright = 1;
		XForcing.bndseg[iseg].right.istop = 0;

		XForcing.bndseg[iseg].top.isright = 0;
		XForcing.bndseg[iseg].top.istop = 1;

		XForcing.bndseg[iseg].bot.isright = 0;
		XForcing.bndseg[iseg].bot.istop = -1;
	}

	bndsegment remainderblk;

	remainderblk.left.isright = -1;
	remainderblk.left.istop = 0;

	remainderblk.right.isright = 1;
	remainderblk.right.istop = 0;

	remainderblk.top.isright = 0;
	remainderblk.top.istop = 1;

	remainderblk.bot.isright = 0;
	remainderblk.bot.istop = -1;
	remainderblk.type = XParam.aoibnd;

	XForcing.bndseg.push_back(remainderblk);
	for (int iseg = 0; iseg < XForcing.bndseg.size(); iseg++)
	{

		AllocateCPU(1, 1, XForcing.bndseg[iseg].left.blk);
		AllocateCPU(1, 1, XForcing.bndseg[iseg].right.blk);
		AllocateCPU(1, 1, XForcing.bndseg[iseg].top.blk);
		AllocateCPU(1, 1, XForcing.bndseg[iseg].bot.blk);

		AllocateCPU(1, 1, XForcing.bndseg[iseg].left.qmean);
		AllocateCPU(1, 1, XForcing.bndseg[iseg].right.qmean);
		AllocateCPU(1, 1, XForcing.bndseg[iseg].top.qmean);
		AllocateCPU(1, 1, XForcing.bndseg[iseg].bot.qmean);
	}





	//setup extra infor about boundaries
	// This is not needed anymore
	XForcing.left.side = 3;
	XForcing.left.isright = -1;
	XForcing.left.istop = 0;

	XForcing.right.side = 1;
	XForcing.right.isright = 1;
	XForcing.right.istop = 0;

	XForcing.top.side = 0;
	XForcing.top.isright = 0;
	XForcing.top.istop = 1;

	XForcing.bot.side = 2;
	XForcing.bot.isright = 0;
	XForcing.bot.istop = -1;


	//

	XForcing.Atmp.clampedge = float(XParam.Paref);

	if (!XForcing.Atmp.inputfile.empty())
	{
		XParam.atmpforcing = true;

		if (XParam.engine < 3)
		{
			XParam.engine = 3;
		}
		
	}


	// Make sure the nriver in param (used for preallocation of memory) and number of rivers in XForcing are consistent
	XParam.nrivers = int(XForcing.rivers.size());

  // Same for culverts
	XParam.nculverts = int(XForcing.culverts.size());

	// Engine checks
	if (XParam.engine == 5)
	{
		XParam.CFL = utils::max(XParam.CFL, 0.5);
		XParam.wetdryfix = false;
		//XParam.eps = 0.0000000001;
	}

	// Check whether endtime was specified by the user
	//No; i.e. endtimne =0.0
	//so the following conditions are useless



	if (abs(XParam.endtime - DefaultParams.endtime) <= tiny)
	{
		//No; i.e. endtimne =0.0
		XParam.endtime = 1.0 / tiny; //==huge
	}

	XParam.endtime = setendtime(XParam, XForcing);


	// Assign a value for reftime if not yet set. 
	//It is needed in the Netcdf file generation
	if (XParam.reftime.empty())
	{
		XParam.reftime = "2000-01-01T00:00:00";
	}

	XParam.inittime = XParam.totaltime;

	log("Reference time: " + XParam.reftime);
	log("Model Initial time: " + std::to_string(XParam.totaltime) + " ; " );

	log("Model end time: " + std::to_string(XParam.endtime));

	// Check that outputtimestep is not zero, so at least the first and final time step are saved
	// If only the model stepup is needed than just run with endtime=0.0
	/*
	// No longer needed
	if (abs(XParam.outputtimestep - DefaultParams.outputtimestep) <= tiny)
	{
		XParam.outputtimestep = XParam.endtime;
		//otherwise there is really no point running the model
	}
	if (XParam.outputtimestep > XParam.endtime)
	{
		XParam.outputtimestep = XParam.endtime;
		//otherwise, no final output
	}
	*/
	//Initialisation of the main time output vector
	//Initialise default values for Toutput (output times for map outputs)
	InitialiseToutput(XParam.Toutput, XParam);
	if (XParam.Toutput.val.empty())
	{
		if (abs(XParam.outputtimestep - DefaultParams.outputtimestep) <= tiny)
		{
			XParam.Toutput.val.push_back(XParam.totaltime);
			XParam.Toutput.val.push_back(XParam.endtime);
		}
		else
		{
			int nstep = (XParam.endtime - XParam.totaltime) / XParam.outputtimestep + 1;

			for (int k = 0; k < nstep; k++)
			{
				XParam.Toutput.val.push_back(std::min(XParam.totaltime + XParam.outputtimestep * k, XParam.endtime));
			}
			// the loop above does not always include endtime and should
			XParam.Toutput.val.push_back(XParam.endtime);

		}
	}
	else
	{

		XParam.Toutput.val.push_back(XParam.totaltime);
		XParam.Toutput.val.push_back(XParam.endtime);
	}
	

	// Initialisation of the time output vector for the zones outputs
	if (XParam.outzone.size() > 0)
	{
		for (int ii = 0; ii < XParam.outzone.size(); ii++)
		{
			{
				InitialiseToutput(XParam.outzone[ii].Toutput, XParam);
			}
		}
	}



	if (XParam.outvars.empty() && XParam.outputtimestep > 0.0)
	{
		//a nc file was specified but no output variable were specified
		std::vector<std::string> SupportedVarNames = { "zb", "zs", "u", "v", "h" };
		for (int isup = 0; isup < SupportedVarNames.size(); isup++)
		{
			XParam.outvars.push_back(SupportedVarNames[isup]);

		}

	}


	// Check whether a cuda compatible GPU is present
	if (XParam.GPUDEVICE >= 0)
	{
		// Init GPU
		int nDevices;
		cudaGetDeviceCount(&nDevices);
		cudaDeviceProp prop;

		if (XParam.GPUDEVICE > (nDevices - 1))
		{
			//  if no GPU device are present then use the CPU (GPUDEVICE = -1)
			XParam.GPUDEVICE = (nDevices - 1);
		}
		cudaGetDeviceProperties(&prop, XParam.GPUDEVICE);
		//printf("There are %d GPU devices on this machine\n", nDevices);
		log("There are " + std::to_string(nDevices) + " GPU devices on this machine");

		if (XParam.GPUDEVICE >= 0)
		{

			log("Using Device: " + std::string(prop.name));
		}
		else
		{
			log("No GPU device were detected on this machine... Using CPU instead");
		}

	}


	if (XParam.minlevel != XParam.maxlevel)
	{
		if (XParam.AdaptCrit.empty())
		{
			XParam.AdaptCrit = "Threshold";
			XParam.Adapt_arg1 = "0.0";
			XParam.Adapt_arg2 = "h";
		}
	}

	//Check that we have both initial loss and continuous loss if one is given
	if (!XForcing.il.inputfile.empty())
	{
		if (XForcing.cl.inputfile.empty())
		{
			log("Error: File identified for initial loss but no data entered for continuous loss.\n Please, enter a ");
		}
	}
	if (!XForcing.cl.inputfile.empty())
	{
		if (XForcing.il.inputfile.empty())
		{
			log("Error: File identified for continuous loss but no data entered for initial loss");
		}
	}

	//Check that the Initial Loss/ Continuing Loss model is used if il, cl or hgw output are asked by user.
	if (!XParam.infiltration) // (XForcing.il.inputfile.empty() && XForcing.cl.inputfile.empty() && (XParam.il == 0.0) && (XParam.cl == 0.0))
	{
		std::vector<std::string> namestr = { "il","cl","hgw" };
		for (int ii = 0; ii < namestr.size(); ii++)
		{
			std::vector<std::string>::iterator itr = std::find(XParam.outvars.begin(), XParam.outvars.end(), namestr[ii]);
			if (itr != XParam.outvars.end())
			{
				log("The output variable associated to the ILCL model \"" + namestr[ii] + "\" is requested but the model is not used. The variable is removed from the outputs.");
				XParam.outvars.erase(itr);
			}
		}
	}

	//Check that the atmospheric forcing is used if datmpdx, datmpdy output are asked by user.
	if (XForcing.Atmp.inputfile.empty())
	{
		std::vector<std::string> namestr = { "datmpdx", "datmpdy" };
		for (int ii = 0; ii < namestr.size(); ii++)
		{
			std::vector<std::string>::iterator itr = std::find(XParam.outvars.begin(), XParam.outvars.end(), namestr[ii]);
			if (itr != XParam.outvars.end())
			{
				log("The output variable associated to the atmosheric forcing \"" + namestr[ii] + "\" is requested but the model is not used. The variable is removed from the outputs.");
				XParam.outvars.erase(itr);
			}
		}

	}

}

/**
 * @brief Check the wave model parameters and calculate the derived parameters.
 *
 * Wave equivalent of checkparamsanity. Must be called after checkparamsanity.
 * - Makes sure at least one of the flow or the wave model is running
 * - Calculates the spectral grid parameters (nspec, freqfactor, dtheta)
 * - Removes wave outputs if the wave model is not running
 * - Turns off wave physics that need a forcing that was not provided (e.g. wind)
 *
 * @param XParam Flow parameter structure
 * @param XWaveParam Wave parameter structure
 * @param XForcing Forcing structure
 */
void checkwaveparamsanity(Param& XParam, WaveParam& XWaveParam, Forcing<float>& XForcing)
{
	//Check that at least one model is running
	if (!XParam.flowmodel && !XWaveParam.wavemodel)
	{
		log("WARNING: Both the flow model and the wave model are turned off. The flow model is turned back on.");
		XParam.flowmodel = true;
	}

	if (!XWaveParam.wavemodel)
	{
		//Remove the wave outputs if requested by the user
		std::vector<std::string> namestr = WaveOutputVarNames();
		for (int ii = 0; ii < namestr.size(); ii++)
		{
			std::vector<std::string>::iterator itr = std::find(XParam.outvars.begin(), XParam.outvars.end(), namestr[ii]);
			if (itr != XParam.outvars.end())
			{
				log("The output variable associated to the wave model \"" + namestr[ii] + "\" is requested but the wave model is not used. The variable is removed from the outputs.");
				XParam.outvars.erase(itr);
			}
		}
		if (XForcing.wavebndseg.size() > 0)
		{
			log("Wave boundaries are defined but the wave model is not used. They are ignored.");
		}
		return;
	}

	log("Wave model is ON" + std::string(XParam.flowmodel ? " (coupled with the flow model)" : " (flow model is OFF)"));

	if (XWaveParam.wavemodel < 1 || XWaveParam.wavemodel > 4)
	{
		log("WARNING: wavemodel must be 0 (off), 1 (implicit), 2 (explicit), 3 (wave groups) or 4 (SnapWave-like). wavemodel set to 1");
		XWaveParam.wavemodel = 1;
	}

	// Defaults that depend on the engine
	if (XWaveParam.wavemodel == 4)
	{
		// The SnapWave-like solver has its own breaking and friction (on or off)
		if (XWaveParam.breaking == 1 || XWaveParam.breaking == 2)
		{
			log("WARNING: wavemodel = 4 only has the Baldock et al. (1998) breaking (breaking = 3). It is used.");
		}
		if (XWaveParam.wavefriction == 1 || XWaveParam.wavefriction == 2)
		{
			log("WARNING: wavemodel = 4 only has the constant friction factor snapfw (wavefriction = 3). It is used.");
		}
		XWaveParam.breaking = (XWaveParam.breaking == 0) ? 0 : 3;
		XWaveParam.wavefriction = (XWaveParam.wavefriction == 0) ? 0 : 3;
		XWaveParam.whitecapping = 0; // part of the wind growth formulation
	}
	else if (XWaveParam.breaking > 2)
	{
		log("WARNING: breaking = " + std::to_string(XWaveParam.breaking) + " is not available for wavemodel = " + std::to_string(XWaveParam.wavemodel) + ". The default is used.");
		XWaveParam.breaking = -1;
	}
	if (XWaveParam.breaking < 0)
	{
		XWaveParam.breaking = (XWaveParam.wavemodel == 3) ? 2 : 1;
	}
	if (XWaveParam.wavefriction < 0)
	{
		XWaveParam.wavefriction = 1;
	}
	if (XWaveParam.whitecapping < 0)
	{
		XWaveParam.whitecapping = (XWaveParam.wavemodel == 3) ? 0 : 1;
	}
	if (XWaveParam.wavemodel != 3)
	{
		XWaveParam.roller = false; // the roller is part of the wave group resolving model
		XWaveParam.waveboundig = false;
	}

	//==============================
	// Wave group resolving model: one representative frequency, every flow time step
	if (XWaveParam.wavemodel == 3)
	{
		double Trep = XWaveParam.wavetrep;
		if (Trep <= 0.0)
		{
			for (int iseg = 0; iseg < XForcing.wavebndseg.size(); iseg++)
			{
				const wavebndsegment& seg = XForcing.wavebndseg[iseg];
				if (seg.type == 3 && seg.on && seg.uniform && seg.data.size() > 0)
				{
					// Tm-1,0 of the JONSWAP spectrum of the first record (frequency range of the wave components)
					const WaveBndIn& b = seg.data[0];
					double gam = b.gamma < 0.0 ? XWaveParam.gammajsp : b.gamma;
					double fp = 1.0 / b.Tp, m0 = 0.0, mm1 = 0.0;
					int nfi = 2000;
					double f0 = XWaveParam.wavegroupflo * fp, f1 = XWaveParam.wavegroupfhi * fp, dfi = (f1 - f0) / nfi;
					for (int n = 0; n < nfi; n++)
					{
						double f = f0 + (n + 0.5) * dfi;
						double sj = (f <= fp) ? 0.07 : 0.09;
						double E = pow(f, -5.0) * exp(-1.25 * pow(fp / f, 4.0)) * pow(gam, exp(-(f - fp) * (f - fp) / (2.0 * sj * sj * fp * fp)));
						m0 += E * dfi;
						mm1 += E / f * dfi;
					}
					Trep = mm1 / m0;
					break;
				}
			}
		}
		if (Trep <= 0.0)
		{
			log("ERROR: wavemodel = 3 needs a wave group boundary (wavebndseg / waveleft ... of type 3) or a representative period (wavetrep)");
			exit(1);
		}
		XWaveParam.wavetrep = Trep;
		XWaveParam.nfreq = 1;
		XWaveParam.fmin = 1.0 / Trep;
		XWaveParam.fmax = XWaveParam.fmin;
		XWaveParam.freqshift = false;
		XWaveParam.dtcouple = 0.0;
		log("Wave group resolving model: representative period Trep = " + std::to_string(Trep) + " s (Tm-1,0), " + std::to_string(XWaveParam.ndir) + " directional bins, roller " + std::string(XWaveParam.roller ? "on" : "off"));
	}

	//==============================
	// SnapWave-like solver: one representative frequency, stationary solutions
	if (XWaveParam.wavemodel == 4)
	{
		bool windgrowth = XWaveParam.windinput > 0 && !XForcing.UWind.inputfile.empty();
		double Trep = WaveSnapPeriod(XWaveParam, XForcing, XParam.totaltime);
		if (Trep <= 0.0)
		{
			bool hasbnd = false;
			for (int iseg = 0; iseg < XForcing.wavebndseg.size(); iseg++)
			{
				hasbnd = hasbnd || XForcing.wavebndseg[iseg].type == 2;
			}
			if (hasbnd || !windgrowth)
			{
				log("ERROR: wavemodel = 4 needs a JONSWAP boundary (type 2) with a text forcing file, or a representative period (wavetrep, e.g. with netcdf boundaries)");
				exit(1);
			}
			Trep = 1.0; // waves generated by the wind only: initial period of SnapWave
		}
		XWaveParam.nfreq = 1;
		XWaveParam.fmin = 1.0 / Trep;
		XWaveParam.fmax = XWaveParam.fmin;
		XWaveParam.freqshift = false;
		XWaveParam.wavestationary = true;
		XWaveParam.wavewarmstart = false;
		if (XWaveParam.ndir > WAVE_SNAPMAXDIR)
		{
			log("ERROR: wavemodel = 4 supports up to " + std::to_string(WAVE_SNAPMAXDIR) + " directions (ndir)");
			exit(1);
		}
		if (windgrowth && XWaveParam.snapig)
		{
			log("WARNING: the infragravity energy balance (snapig) is not available with wind growth. snapig is turned off (use windinput = 0 to keep it)");
			XWaveParam.snapig = false;
		}
		if (XWaveParam.snapdt <= 0.0)
		{
			WaveParam DefaultWaveParams;
			log("WARNING: snapdt must be > 0. snapdt set to " + std::to_string(DefaultWaveParams.snapdt));
			XWaveParam.snapdt = DefaultWaveParams.snapdt;
		}
		log("SnapWave-like solver: representative period " + std::to_string(Trep) + " s, " + std::to_string(XWaveParam.ndir) + " directional bins, wind growth " + std::string(windgrowth ? "on" : "off") + ", infragravity energy " + std::string(XWaveParam.snapig ? "on" : "off") + ", wave force from the " + std::string(XWaveParam.snapforce == 0 ? "breaking dissipation" : "radiation stresses"));
	}

	///////////////////////////////////////////
	// Spectral grid
	///////////////////////////////////////////
	if (XWaveParam.nfreq < 1)
	{
		log("WARNING: nfreq must be >= 1. nfreq set to 1");
		XWaveParam.nfreq = 1;
	}
	if (XWaveParam.ndir < 1)
	{
		log("WARNING: ndir must be >= 1. ndir set to 1");
		XWaveParam.ndir = 1;
	}
	if (XWaveParam.ndir < 8)
	{
		log("WARNING: Low directional resolution (ndir = " + std::to_string(XWaveParam.ndir) + "). Refraction will be poorly resolved.");
	}
	if (XWaveParam.fmin <= 0.0)
	{
		WaveParam DefaultWaveParams;
		log("WARNING: fmin must be > 0. fmin set to " + std::to_string(DefaultWaveParams.fmin));
		XWaveParam.fmin = DefaultWaveParams.fmin;
	}

	XWaveParam.nspec = XWaveParam.nfreq * XWaveParam.ndir;
	XWaveParam.dtheta = 2.0 * pi / double(XWaveParam.ndir);
	XWaveParam.dirsector = false;
	if (XWaveParam.dirend >= 0.0)
	{
		double width = fmod(XWaveParam.dirend - XWaveParam.dirstart + 720.0, 360.0);
		if (width < 1.0e-6)
		{
			log("WARNING: dirend = dirstart: full directional circle");
		}
		else
		{
			XWaveParam.dirsector = true;
			XWaveParam.dtheta = width * pi / 180.0 / double(XWaveParam.ndir);
			log("Directional sector: from " + std::to_string(XWaveParam.dirstart) + " to " + std::to_string(XWaveParam.dirend) + " deg (nautical, clockwise), " + std::to_string(XWaveParam.ndir) + " bins of " + std::to_string(width / XWaveParam.ndir) + " deg");
		}
	}


	// Number of spectral bins propagated together (one batch / kernel launch)
	// The implicit solvers process all the bins of a block at once
	XWaveParam.nchunk = (XWaveParam.wavebinchunk > 0) ? XWaveParam.wavebinchunk : XWaveParam.ndir;
	if (WaveIsImplicit(XWaveParam))
	{
		XWaveParam.nchunk = XWaveParam.nspec;
	}
	XWaveParam.nchunk = utils::min(utils::max(XWaveParam.nchunk, 1), XWaveParam.nspec);

	if (WaveIsImplicit(XWaveParam))
	{
		if (XWaveParam.dtcouple <= 0.0)
		{
			XWaveParam.dtcouple = 600.0;
			log("Implicit wave model: no coupling interval given (dtcouple), the wave model is updated every 600 s");
		}
		if (XWaveParam.wavemodel == 1 && XWaveParam.ndir / 4 + 2 > WAVE_MAXQDIR)
		{
			log("ERROR: the implicit wave solver supports up to " + std::to_string(4 * (WAVE_MAXQDIR - 2)) + " directions (ndir)");
			exit(1);
		}
		XWaveParam.wavemaxiter = utils::max(XWaveParam.wavemaxiter, 1);
		if (XWaveParam.wavewarmstart)
		{
			// warm start: stationary first update then nonstationary updates
			XWaveParam.wavestationary = false;
		}
		XWaveParam.wavecdd = utils::min(utils::max(XWaveParam.wavecdd, 0.0), 1.0);
		XWaveParam.wavecss = utils::min(utils::max(XWaveParam.wavecss, 0.0), 1.0);
		log("Implicit wave model (" + std::string(XWaveParam.wavewarmstart ? "stationary warm start then nonstationary" : (XWaveParam.wavestationary ? "stationary" : "nonstationary")) + "), updated every " + std::to_string(XWaveParam.dtcouple) + " s");
	}

	// The medium seen by the waves only changes if the flow model runs and the waves feel its water level or currents
	XWaveParam.staticmedium = !XParam.flowmodel || (!XWaveParam.wavewaterlevel && !XWaveParam.wavecurrent);

	if (XWaveParam.nfreq > 1)
	{
		if (XWaveParam.fmax <= XWaveParam.fmin)
		{
			log("ERROR: fmax (" + std::to_string(XWaveParam.fmax) + ") must be larger than fmin (" + std::to_string(XWaveParam.fmin) + ")");
			exit(1);
		}
		XWaveParam.freqfactor = pow(XWaveParam.fmax / XWaveParam.fmin, 1.0 / double(XWaveParam.nfreq - 1));
	}
	else
	{
		XWaveParam.freqfactor = 1.0;
		XWaveParam.fmax = XWaveParam.fmin;
	}

	///////////////////////////////////////////
	// Time stepping
	///////////////////////////////////////////
	if (XWaveParam.waveCFL <= 0.0 || XWaveParam.waveCFL > 1.0)
	{
		WaveParam DefaultWaveParams;
		log("WARNING: waveCFL must be in ]0,1]. waveCFL set to " + std::to_string(DefaultWaveParams.waveCFL));
		XWaveParam.waveCFL = DefaultWaveParams.waveCFL;
	}
	XWaveParam.dtcouple = utils::max(XWaveParam.dtcouple, 0.0);

	///////////////////////////////////////////
	// Propagation scheme
	///////////////////////////////////////////
	if (XWaveParam.wavesolver != 1 && XWaveParam.wavesolver != 2)
	{
		WaveParam DefaultWaveParams;
		log("WARNING: wavesolver must be 1 (first order upwind) or 2 (second order upwind). wavesolver set to " + std::to_string(DefaultWaveParams.wavesolver));
		XWaveParam.wavesolver = DefaultWaveParams.wavesolver;
	}
	XWaveParam.wavetheta = utils::min(utils::max(XWaveParam.wavetheta, 1.0), 2.0);
	if (XWaveParam.ctmax <= 0.0 || XWaveParam.ctmax > 1.0)
	{
		WaveParam DefaultWaveParams;
		log("WARNING: ctmax must be in ]0,1]. ctmax set to " + std::to_string(DefaultWaveParams.ctmax));
		XWaveParam.ctmax = DefaultWaveParams.ctmax;
	}
	if (XParam.spherical)
	{
		// The metric terms (cos(latitude), tan(latitude)) are singular at the poles
		if (utils::max(std::abs(XParam.yo), std::abs(XParam.ymax)) >= 90.0)
		{
			log("ERROR: the wave model cannot be used in spherical coordinates on a domain that reaches a pole (latitudes " + std::to_string(XParam.yo) + " to " + std::to_string(XParam.ymax) + ")");
			exit(1);
		}
		log("Wave model in spherical coordinates (great circle propagation)");
	}
	if (std::abs(XParam.grdalpha) > 0.0 && !std::isnan(XParam.grdalpha))
	{
		log("WARNING: The wave directions are relative to the model grid (grid rotation grdalpha is ignored by the wave model).");
	}
	XWaveParam.wavedepthmin = utils::max(XWaveParam.wavedepthmin, XParam.eps);

	///////////////////////////////////////////
	// Physics
	///////////////////////////////////////////
	if (XWaveParam.windinput > 0 && XForcing.UWind.inputfile.empty())
	{
		log("No wind forcing provided: wave wind input (windinput) is turned off.");
		XWaveParam.windinput = 0;
	}

	if (!XParam.flowmodel)
	{
		// Nothing to couple to
		XWaveParam.waveflowcoupling = false;
	}
	if (XWaveParam.quadruplets > 0)
	{
		log("WARNING: quadruplet wave-wave interactions (DIA) are not implemented yet: quadruplets turned off.");
		XWaveParam.quadruplets = 0;
	}
	if (XWaveParam.triads > 0)
	{
		log("WARNING: triad wave-wave interactions (LTA) are not implemented yet: triads turned off.");
		XWaveParam.triads = 0;
	}
	if (XWaveParam.wavefriction > 2 && XWaveParam.wavemodel != 4)
	{
		log("WARNING: wavefriction must be 0 (off), 1 (JONSWAP) or 2 (Collins). JONSWAP is used.");
		XWaveParam.wavefriction = 1;
	}
	log("Wave source terms: wind input " + std::to_string(XWaveParam.windinput) + ", whitecapping " + std::to_string(XWaveParam.whitecapping) + ", depth induced breaking " + std::to_string(XWaveParam.breaking) + ", bottom friction " + std::to_string(XWaveParam.wavefriction));

	///////////////////////////////////////////
	// Boundaries
	///////////////////////////////////////////
	if (XWaveParam.waveaoibnd != 0 && XWaveParam.waveaoibnd != 1)
	{
		log("WARNING: waveaoibnd must be 0 (absorbing) or 1 (Neumann). waveaoibnd set to 0");
		XWaveParam.waveaoibnd = 0;
	}
	for (int iseg = 0; iseg < XForcing.wavebndseg.size(); iseg++)
	{
		wavebndsegment& seg = XForcing.wavebndseg[iseg];
		if (seg.type < 0 || seg.type > 3)
		{
			log("ERROR: wave boundary segment " + std::to_string(iseg) + " (" + seg.polyfile + "): unknown type " + std::to_string(seg.type) + " (0: absorbing, 1: Neumann, 2: JONSWAP, 3: JONSWAP wave groups)");
			exit(1);
		}
		if (seg.type == 3 && (XWaveParam.wavemodel != 3 || !seg.on || !seg.uniform))
		{
			log("ERROR: wave boundary segment " + std::to_string(iseg) + " (" + seg.polyfile + "): wave groups (type 3) need wavemodel = 3 and a text forcing file (time, Hs, Tp, Dir, Dspr[, gamma])");
			exit(1);
		}
		if (XWaveParam.wavemodel == 3 && seg.type == 2)
		{
			log("WARNING: wave boundary segment " + std::to_string(iseg) + " (" + seg.polyfile + "): JONSWAP boundary (type 2) with the wave group model: no wave groups are generated there (use type 3)");
		}
		if (seg.type == 2 && !seg.on)
		{
			log("ERROR: wave boundary segment " + std::to_string(iseg) + " (" + seg.polyfile + "): a JONSWAP boundary (type 2) needs a forcing file");
			exit(1);
		}

		// Polygon (reusing the flow boundary function)
		bndsegment tmpseg;
		tmpseg.polyfile = seg.polyfile;
		tmpseg.WLmap = seg.Hs;
		tmpseg.WLmap.uniform = seg.uniform ? 1 : 0;
		seg.poly = readbndpolysegment(tmpseg, XParam);

		seg.left.isright = -1; seg.left.istop = 0;
		seg.right.isright = 1; seg.right.istop = 0;
		seg.top.isright = 0; seg.top.istop = 1;
		seg.bot.isright = 0; seg.bot.istop = -1;
	}

	// Collector segment for the boundary blocks that are not in any wave boundary segment
	wavebndsegment remainderseg;
	remainderseg.left.isright = -1; remainderseg.left.istop = 0;
	remainderseg.right.isright = 1; remainderseg.right.istop = 0;
	remainderseg.top.isright = 0; remainderseg.top.istop = 1;
	remainderseg.bot.isright = 0; remainderseg.bot.istop = -1;
	remainderseg.type = XWaveParam.waveaoibnd;
	remainderseg.polyfile = "remainder";
	XForcing.wavebndseg.push_back(remainderseg);

	for (int iseg = 0; iseg < XForcing.wavebndseg.size(); iseg++)
	{
		AllocateCPU(1, 1, XForcing.wavebndseg[iseg].left.blk);
		AllocateCPU(1, 1, XForcing.wavebndseg[iseg].right.blk);
		AllocateCPU(1, 1, XForcing.wavebndseg[iseg].top.blk);
		AllocateCPU(1, 1, XForcing.wavebndseg[iseg].bot.blk);

		AllocateCPU(1, 1, XForcing.wavebndseg[iseg].left.qmean);
		AllocateCPU(1, 1, XForcing.wavebndseg[iseg].right.qmean);
		AllocateCPU(1, 1, XForcing.wavebndseg[iseg].top.qmean);
		AllocateCPU(1, 1, XForcing.wavebndseg[iseg].bot.qmean);
	}

}

//Initialise default values for Toutput (output times for map outputs)
/**
 * @brief Initialise the Toutput structure with output times.
 * This function reads the output times from a specified input string
 * and ensures that the times are within the simulation time range.
 * If no valid times are provided, it defaults to using the total time and end time.
 * @param Toutput_loc Reference to the T_output structure to be initialised.
 * @param XParam The Param structure containing simulation parameters.
 */
void InitialiseToutput(T_output& Toutput_loc, Param XParam)
{
	double totaltime = XParam.totaltime;
	
	Toutput_loc.val = ReadToutput(Toutput_loc.inputstr, XParam);
	// Make sure Toutput is not empty and that all values are >= totaltime and <= endtime

	Toutput_loc.val.erase(
		std::remove_if(Toutput_loc.val.begin(), Toutput_loc.val.end(), [totaltime](double x) {
			return x < totaltime; }), Toutput_loc.val.end());
	if (Toutput_loc.val.empty())
	{
		for (int i = 0; i < XParam.Toutput.val.size(); i++)
		{
			Toutput_loc.val.push_back(std::min(std::max(XParam.totaltime, XParam.Toutput.val[i]), XParam.endtime));
		}
	}
	
	// This may seem redundant but the uniq function used in the initial condition should clean out duplicate
	

	
}


/**
 * @brief Adjust the simulation "endtime" based on maximum time in forcings.
 * This function checks the end times of boundary forcing data and adjusts
 * the simulation end time if any boundary forcing ends before the specified end time.
 * A warning is logged if the end time is reduced.
 * @param XParam The Param structure containing simulation parameters, including the initial end time.
 * @param XForcing The Forcing structure containing boundary forcing data.
 */
double setendtime(Param XParam, Forcing<float> XForcing)
{
	//endtime cannot be bigger than the smallest time set in a boundary
	SLTS tempSLTS;
	double endtime = XParam.endtime;
	if (XForcing.left.on)
	{
		tempSLTS = XForcing.left.data.back();
		endtime = utils::min(endtime, tempSLTS.time);

	}
	if (XForcing.right.on)
	{
		tempSLTS = XForcing.right.data.back();
		endtime = utils::min(endtime, tempSLTS.time);
	}
	if (XForcing.top.on)
	{
		tempSLTS = XForcing.top.data.back();
		endtime = utils::min(endtime, tempSLTS.time);
	}
	if (XForcing.bot.on)
	{
		tempSLTS = XForcing.bot.data.back();
		endtime = utils::min(endtime, tempSLTS.time);
	}

	if (endtime < XParam.endtime)
	{
		log("\nWARNING: Boundary definition too short, endtime of the simulation reduced to : " + std::to_string(endtime));
	}

	return endtime;
}


/**
 * @brief Find and extract the value of a specified parameter from a configuration line.
 * This function searches for a specified parameter in a given line of text,
 * and extracts its associated value if found. It handles comments and whitespace appropriately.
 * @param parameterstr The parameter name to search for.
 * @param line The line of text to search within.
 * @return The extracted parameter value as a string, or an empty string if the parameter is not found.
 */
std::string findparameter(std::vector<std::string> parameterstr, std::string line)
{
	std::size_t found;

	std::string parameternumber,left,right;
	std::vector<std::string> splittedstr, splittedstrnohash;
	

	// first look for an equal sign
	// No equal sign mean not a valid line so skip
	splittedstr = split(line, '=');
	if (splittedstr.size() > 1)
	{
		left = trim(splittedstr[0], " ");
		right = splittedstr[1]; // if there are more than one equal sign in the line the second one is ignored
		for (int ieq = 2; ieq < splittedstr.size(); ieq++)
		{
			right = right + "=" + splittedstr[ieq];
		}
		for (int ii = 0; ii < parameterstr.size(); ii++)
		{
			found = case_insensitive_compare(left, parameterstr[ii]);// it needs to strictly compare
			if (found == 0)
				break;
		}
		if (found == 0) // found the parameter
		{
			//std::cout <<"found LonMin at : "<< found << std::endl;
			//Numberstart = found + parameterstr.length();

			
			splittedstrnohash = split(right, '#');
			
			splittedstr = split(splittedstrnohash[0], ';');

			if (splittedstr.size() >= 1)
			{
				parameternumber = splittedstr[0];
			}
			//std::cout << parameternumber << std::endl;

		}
	}
	return trim(parameternumber, " ");
	//return parameternumber;
}

/**
 * @brief Find and extract the value of a specified parameter from a configuration line.
 * This function searches for a specified parameter in a given line of text,
 * and extracts its associated value if found. It handles comments and whitespace appropriately.
 * @param parameterstr The parameter name to search for.
 * @param line The line of text to search within.
 * @return The extracted parameter value as a string, or an empty string if the parameter is not found.
 */
std::string findparameter(std::string parameterstr, std::string line)
{
	std::vector<std::string> parametervec;

	parametervec.push_back(parameterstr);
	return findparameter(parametervec, line);
}



/**
 * @brief Split a string into tokens based on a specified delimiter, skipping empty tokens.
 * This function takes a string and splits it into a vector of substrings using the specified delimiter.
 * Empty tokens resulting from consecutive delimiters are skipped.
 * @param s The input string to be split.
 * @param delim The character used as the delimiter for splitting the string.
 * @param elems A reference to a vector where the resulting substrings will be stored.
 */
void split(const std::string& s, char delim, std::vector<std::string>& elems) {
	std::stringstream ss;
	ss.str(s);
	std::string item;
	while (std::getline(ss, item, delim)) {
		if (!item.empty())//skip empty tokens
		{
			elems.push_back(item);
		}

	}
}


/**
 * @brief Split a string into tokens based on a specified character delimiter, skipping empty tokens.
 * This function takes a string and splits it into a vector of substrings using the specified delimiter.
 * Empty tokens resulting from consecutive delimiters are skipped.	
 * @param s The input string to be split.
 * @param delim The character used as the delimiter for splitting the string.
 * @return A vector containing the resulting substrings.
 */
std::vector<std::string> split(const std::string& s, char delim) {
	std::vector<std::string> elems;
	split(s, delim, elems);
	return elems;
}



/*! \fn void split_full(const std::string &s, char delim, std::vector<std::string> &elems)
* split string based in character, conserving empty item
*
*/
/**
 * @brief Split a string into tokens based on a specified delimiter, preserving empty tokens.
 * This function takes a string and splits it into a vector of substrings using the specified delimiter.
 * Unlike the standard split function, this version preserves empty tokens that result from consecutive delimiters.	
 * @param s The input string to be split.
 * @param delim The character used as the delimiter for splitting the string.
 * @param elems A reference to a vector where the resulting substrings will be stored.
 */
void split_full(const std::string& s, char delim, std::vector<std::string>& elems) {
	std::stringstream ss;
	ss.str(s);
	std::string item;
	while (std::getline(ss, item, delim)) {
		std::string::iterator end_pos = std::remove(item.begin(), item.end(), ' ');
		item.erase(end_pos, item.end());
		elems.push_back(item);
	}
	if (s[s.length() - 1] == delim)
	{
		std::string item;
		elems.push_back(item);
	}
}

/*! \fn std::vector<std::string> split_full(const std::string &s, char delim)
* split string based in character, conserving empty items
*
*/
/**
 * @brief Split a string into tokens based on a specified character delimiter, preserving empty tokens.
 * This function takes a string and splits it into a vector of substrings using the specified delimiter.
 * Unlike the standard split function, this version preserves empty tokens that result from consecutive delimiters.	
 * @param s The input string to be split.
 * @param delim The character used as the delimiter for splitting the string.
 */
std::vector<std::string> split_full(const std::string& s, char delim) {
	std::vector<std::string> elems;
	split_full(s, delim, elems);
	return elems;
}

/**
 * @brief Split a string into tokens based on a specified substring delimiter.
 * This function takes a string and splits it into a vector of substrings using the specified substring delimiter.
 * @param s The input string to be split.
 * @param delim The substring used as the delimiter for splitting the string.
 * @return A vector containing the resulting substrings.
 */
std::vector<std::string> split(const std::string s, const std::string delim)
{
	size_t ide = 0;
	int loc = 0;
	std::vector<std::string> output;
	std::string rem = s;


	while (ide < std::string::npos || output.size() == 0)
	{

		ide = rem.find(delim);
		if (ide == 0 || ide == std::string::npos)
		{
			output.push_back(rem);
			ide = std::string::npos;
		}
		else
		{
			output.push_back(rem.substr(loc, ide));
		}

		if (ide < (rem.length() - delim.length()))
		{
			loc = int(ide + delim.length());
			rem = rem.substr(loc);
		}
	}

	return output;



}


/*! \fn std::string trim(const std::string& str, const std::string& whitespace)
* remove leading and trailing space in a string
*
*/
/**
 * @brief Trim leading and trailing whitespace from a string.
 * This function removes all leading and trailing characters from the input string
 * that are present in the specified whitespace string.
 * @param str The input string to be trimmed.
 * @param whitespace A string containing all characters considered as whitespace.
 */
std::string trim(const std::string& str, const std::string& whitespace)
{
	const auto strBegin = str.find_first_not_of(whitespace);
	if (strBegin == std::string::npos)
		return ""; // no content

	const auto strEnd = str.find_last_not_of(whitespace);
	const auto strRange = strEnd - strBegin + 1;

	return str.substr(strBegin, strRange);
}

/*! \fn std::size_t case_insensitive_compare(const std::string& str, const std::string& str)
* case non-sensitive string comparison (return 0 if the same, as for the "compare" function)
*
*/
/**
 * @brief Perform a non case-insensitive comparison between two strings or a string and a vector of strings.
 * This function converts both strings to lowercase and compares them.
 * If a vector of strings is provided, it compares the first string against each string in the vector.
 * @param s1 The first string to compare.
 * @param s2 The second string to compare, or a vector of strings to compare against
 */
std::size_t case_insensitive_compare(std::string s1, std::string s2)
{
	//Convert s1 and s2 to lower case strings
	std::transform(s1.begin(), s1.end(), s1.begin(), ::tolower);
	std::transform(s2.begin(), s2.end(), s2.begin(), ::tolower);
	//if (s1.compare(s2) == 0)
	return s1.compare(s2);
}

/**
 * @brief Perform a non case-insensitive comparison between a string and a vector of strings.
 * This function converts the first string to lowercase and compares it against each string in the vector.	
 * @param s1 The first string to compare.
 * @param vecstr The vector of strings to compare against.
 */
std::size_t case_insensitive_compare(std::string s1, std::vector<std::string> vecstr)
{
	std::size_t found;
	//Convert s1 and s2 to lower case strings
	for (int ii = 0; ii < vecstr.size(); ii++)
	{
		found = case_insensitive_compare(s1, vecstr[ii]);// it needs to strictly compare
		if (found == 0)
		{
			break;
		}
	}
	return found;
}

/**
 * @brief Read boundary segment information from a parameter value string for a specific side.
 * This function parses a parameter value string to extract boundary segment information,
 * including type, input file, and polygon file for a specified side.
 * It also reads file information and sets the expected type of input based on the file extension.
 * @param parametervalue The parameter value string containing boundary segment information.
 * @param side The side (e.g., "left", "right", "top", "bot") for which the boundary segment is defined.
 */
bndsegment readbndlineside(std::string parametervalue, std::string side)
{
	bndsegment bnd;


	std::vector<std::string> items = split(parametervalue, ',');

	if (items.size() == 1)
	{
		bnd.type = std::stoi(items[0]);

	}
	else if (items.size() >= 2)
	{
		const char* cstr = items[1].c_str();

		if (isdigit(cstr[0]))
		{
			//?
			bnd.type = std::stoi(items[1]);
			bnd.inputfile = items[0];
			bnd.on = true;



		}
		else
		{
			bnd.type = std::stoi(items[0]);
			bnd.inputfile = items[1];
			bnd.on = true;
		}

	}
	bnd.polyfile = side;
	if (bnd.on)
	{
		bnd.WLmap = readfileinfo(bnd.inputfile, bnd.WLmap);

		//set the expected type of input

		if (bnd.WLmap.extension.compare("nc") == 0)
		{
			bnd.WLmap.uniform = 0;
			bnd.uniform = 0;
		}
		else
		{
			bnd.WLmap.uniform = 1;
			bnd.uniform = 1;
		}
	}
	return bnd;
}

/**
 * @brief Read boundary segment information from a parameter value string.
 * This function parses a parameter value string to extract boundary segment information,
 * including type, input file, and polygon file.
 * It also reads file information and sets the expected type of input based on the file extension.
 * @param parametervalue The parameter value string containing boundary segment information.
 */
bndsegment readbndline(std::string parametervalue)
{
	//bndseg = area.txt, waterlevelforcing, 1;
	bndsegment bnd;
	std::vector<std::string> items = split(parametervalue, ',');
	if (items.size() == 1)
	{
		bnd.type = std::stoi(items[0]);

	}
	else if (items.size() >= 2)
	{
		const char* cstr = items[1].c_str();
		if (items[1].length() > 2)
		{
			bnd.polyfile = items[0];
			bnd.type = std::stoi(items[2]);
			bnd.inputfile = items[1];
			bnd.on = true;

		}
		else
		{
			bnd.polyfile = items[0];
			bnd.type = std::max(std::stoi(items[1]), 1); // only 2 param implies that it is either a wall or Neumann bnd

		}
	}


	//set the expected type of input

	if (bnd.on)
	{
		bnd.WLmap = readfileinfo(bnd.inputfile, bnd.WLmap);

		//set the expected type of input

		if (bnd.WLmap.extension.compare("nc") == 0)
		{
			bnd.WLmap.uniform = 0;
			bnd.uniform = 0;
		}
		else
		{
			bnd.WLmap.uniform = 1;
			bnd.uniform = 1;
		}
	}
	return bnd;
}


/**
 * @brief Set the forcing information of a wave boundary segment from its forcing file name.
 *
 * Text file: spatially uniform time series (time, Hs, Tp, Dir, Dspr[, gamma]).
 * Netcdf file: time slices of the Hs, Tp, Dir and Dspr maps (the variable names are checked when the file is read).
 */
void setwavebndforcinginfo(wavebndsegment& bnd)
{
	if (!bnd.on)
	{
		return;
	}
	std::vector<std::string> extvec = split(bnd.inputfile, '.');
	std::string ext = extvec.empty() ? "" : trim(extvec.back(), " ");
	bnd.uniform = !(ext.compare("nc") == 0);

	if (!bnd.uniform)
	{
		// Find the name of the wave parameter variables in the netcdf file
		int ncid;
		int status = nc_open(bnd.inputfile.c_str(), NC_NOWRITE, &ncid);
		if (status != NC_NOERR)
		{
			log("ERROR: wave boundary file " + bnd.inputfile + " could not be opened");
			exit(1);
		}
		std::string hsname = checkncvarname(ncid, "Hs", "hs", "hm0", "swh", "VHM0");
		std::string tpname = checkncvarname(ncid, "Tp", "tp", "tps", "fp", "VTPK");
		std::string dirname = checkncvarname(ncid, "Dir", "dir", "mwd", "th1m", "VMDR");
		std::string dsprname = checkncvarname(ncid, "Dspr", "dspr", "spr", "sth1m", "VSPR");
		nc_close(ncid);

		if (hsname.empty() || tpname.empty() || dirname.empty() || dsprname.empty())
		{
			log("ERROR: wave boundary file " + bnd.inputfile + " must contain the Hs, Tp, Dir and Dspr variables (see the wavebndseg documentation for the accepted names)");
			exit(1);
		}
		if (tpname.compare("fp") == 0)
		{
			log("ERROR: wave boundary file " + bnd.inputfile + ": peak frequency (fp) is not supported, please provide the peak period (Tp)");
			exit(1);
		}

		bnd.Hs = readfileinfo(bnd.inputfile + "?" + hsname, bnd.Hs);
		bnd.Tp = readfileinfo(bnd.inputfile + "?" + tpname, bnd.Tp);
		bnd.Dir = readfileinfo(bnd.inputfile + "?" + dirname, bnd.Dir);
		bnd.Dspr = readfileinfo(bnd.inputfile + "?" + dsprname, bnd.Dspr);
		bnd.Hs.uniform = 0; bnd.Tp.uniform = 0; bnd.Dir.uniform = 0; bnd.Dspr.uniform = 0;
	}
}

/**
 * @brief Read a wave boundary segment from a parameter value string (wave equivalent of readbndline).
 * wavebndseg = polygon, forcingfile, type ;  or  wavebndseg = polygon, type ;
 */
wavebndsegment readwavebndline(std::string parametervalue)
{
	wavebndsegment bnd;
	std::vector<std::string> items = split(parametervalue, ',');
	for (int ii = 0; ii < items.size(); ii++)
	{
		items[ii] = trim(items[ii], " ");
	}
	if (items.size() == 1)
	{
		// only a polygon was given
		bnd.polyfile = items[0];
	}
	else if (items.size() == 2)
	{
		bnd.polyfile = items[0];
		bnd.type = std::stoi(items[1]);
	}
	else if (items.size() >= 3)
	{
		bnd.polyfile = items[0];
		bnd.inputfile = items[1];
		bnd.type = std::stoi(items[2]);
		bnd.on = true;
	}
	setwavebndforcinginfo(bnd);
	return bnd;
}

/**
 * @brief Read a wave boundary segment covering a whole side of the domain (wave equivalent of readbndlineside).
 * waveleft = forcingfile, type ;  or  waveleft = type, forcingfile ;  or  waveleft = type ;
 */
wavebndsegment readwavebndlineside(std::string parametervalue, std::string side)
{
	wavebndsegment bnd;
	std::vector<std::string> items = split(parametervalue, ',');
	for (int ii = 0; ii < items.size(); ii++)
	{
		items[ii] = trim(items[ii], " ");
	}
	if (items.size() == 1)
	{
		bnd.type = std::stoi(items[0]);
	}
	else if (items.size() >= 2)
	{
		if (isdigit(items[1].c_str()[0]))
		{
			bnd.type = std::stoi(items[1]);
			bnd.inputfile = items[0];
		}
		else
		{
			bnd.type = std::stoi(items[0]);
			bnd.inputfile = items[1];
		}
		bnd.on = true;
	}
	bnd.polyfile = side;
	setwavebndforcinginfo(bnd);
	return bnd;
}


/**
 * @brief Convert a parameter string to a boolean value, with a default fallback.
 * This function interprets a parameter string as a boolean value, returning true for
 * recognized true values and false for recognized false values. If the string does not match any known values,
 * it returns a specified default value.	
 * @param paramstr The parameter string to be interpreted.
 * @param defaultval The default boolean value to return if the string does not match known values
 */
bool readparambool(std::string paramstr, bool defaultval)
{
	bool out = defaultval;
	std::vector<std::string> truestr = { "1","true","yes", "on" };
	std::vector<std::string> falsestr = { "-1","false","no","off" };

	if (case_insensitive_compare(paramstr, truestr) == 0)
	{
		out = true;
	}
	if (case_insensitive_compare(paramstr, falsestr) == 0)
	{
		out = false;
	}

	return out;
}




//inline bool fileexists(const std::string& name) {
//	struct stat buffer;
//	return (stat(name.c_str(), &buffer) == 0);
//}

/**
 * @brief Split a comma-separated parameter string into a vector of strings.
 * 
 * This function takes a parameter string containing values separated by commas
 * and splits it into a vector of individual strings.
 * @param paramstr The parameter string to be split.
 * @return A vector of strings obtained by splitting the input string at commas.
 */
std::vector<std::string> ReadToutSTR(std::string paramstr)
{
	std::vector<std::string> Toutputpar = split(paramstr, ',');
	return Toutputpar;

}

/**
 * @brief Read and interpret a time value string, converting it to a double within specified bounds.
 * This function interprets a time value string, which can represent specific keywords
 * ("start", "end"), relative times, or absolute date-time strings. It converts the	
 * string to a double value representing time, ensuring it falls within the provided start and end bounds.
 * @param timestr The time value string to be interpreted.
 * @param start The start time bound.
 * @param end The end time bound.
 * @param reftime The reference time for interpreting absolute date-time strings.
 * @return A double value representing the interpreted time, constrained within the start and end bounds.
 */
double ReadTvalstr(std::string timestr,double start, double end,std::string reftime)
{
	double time = 0.0;
	std::vector<std::string> STstr = { "start","begin" };
	std::vector<std::string> ENstr = { "end","finish" };

	bool isdatest = timestr.find('T') != std::string::npos;

	if (case_insensitive_compare(timestr, STstr) == 0)
	{
		time = start;
	}
	else if (case_insensitive_compare(timestr, ENstr) == 0)
	{
		time = end;
	}
	else if (!isdatest)
	{
		time = start + readApproxtimestr(timestr);
	}
	else
	{
		time = date_string_to_s(timestr, reftime);
	}

	return time = std::min(std::max(start, time), end);

}

/**
 * @brief Read and interpret a time range string, converting it to a vector of doubles within specified bounds.
 * This function interprets a time range string formatted as "t_init:t_step:t_end", where each component can be
 * a specific time value or a keyword representing the start or end of the overall time range.
 * It converts the range into a vector of double values representing discrete time steps,
 * ensuring all values fall within the provided start and end bounds.
 * @param timestr A vector of strings representing the time range components: [t_init, t_step, t_end].
 * @param start The start time bound.
 * @param end The end time bound.
 * @param reftime The reference time for interpreting absolute date-time strings.
 * @return A vector of double values representing the interpreted time steps within the specified range.	
 */
std::vector<double> ReadTRangestr(std::vector<std::string> timestr, double start, double end, std::string reftime)
{
	double init = 0.0;
	double step = 0.0;
	double last = 0.0;

	std::vector<std::string> STstr = { "start","begin" };

	std::vector<std::string> ENstr = { "end","finish" };

	std::string initstr = timestr[0];
	std::string stepstr = timestr[1];
	std::string laststr = timestr[2];

	bool isdateinit = initstr.find('T') != std::string::npos;
	
	bool isdatelast = laststr.find('T') != std::string::npos;

	
	if (case_insensitive_compare(initstr, STstr) == 0 || initstr.empty())
	{
		init = start;
	}
	else if (!isdateinit)
	{
		init = start + readApproxtimestr(initstr);
	}
	else
	{
		init = date_string_to_s(initstr, reftime);
	}
	
	if (case_insensitive_compare(laststr, ENstr) == 0 || laststr.empty())
	{
		last = end;
	}
	else if (!isdatelast)
	{
		last = start + readApproxtimestr(laststr);
	}
	else
	{
		last = date_string_to_s(laststr, reftime);
	}

	if (stepstr.empty())
	{
		step = (last - init);
	}
	else
	{
		step = readApproxtimestr(stepstr);
	}

	std::vector<double> tout;
	int nstep = (last - init) / step + 1;

	for (int k = 0; k < nstep; k++)
	{
		tout.push_back(std::min(init + step * k, last));
	}


	return tout;

}

/**
 * @brief Convert an approximate time string to a double value in seconds.
 * This function interprets a time string that may include a numeric value followed by a time unit
 * (e.g., "seconds", "minutes", "hours", "days", "months", "years") and converts it to a double value
 * representing the equivalent time in seconds. If the unit is not recognized, it defaults to seconds.
 * @param input The approximate time string to be converted (e.g., "10 minutes", "2.5 hours").
 * @return A double value representing the time in seconds.
 */
double readApproxtimestr(std::string input)
{
	double time = 0.0;

	double fac = 1.0;

	std::string numberst;
	std::string unit;
	
	// first split the digit from the string
	for (auto e : input)
	{
		if (isalpha(e) && e!='.')
			unit.push_back(e);
		else if (isdigit(e) || e == '.')
			numberst.push_back(e);
	}

	double number = std::stod(numberst);

	std::vector<std::string> secondvec = { "seconds","second","sec","s" };
	std::vector<std::string> minutevec = { "minutes","minute","min","m" };
	std::vector<std::string> hourvec = { "hours","hour","hrs","hr","h" };
	std::vector<std::string> dayvec = { "days","day","d" };
	std::vector<std::string> monthvec = { "months","month","mths", "mth", "mon" };
	std::vector<std::string> yearvec = { "years","year","yrs", "yr", "y" };


	std::size_t found;
	found = case_insensitive_compare(unit, secondvec);
	if (found == 0)
		fac = 1.0;

	found = case_insensitive_compare(unit, minutevec);
	if (found == 0)
		fac = 60.0;

	found = case_insensitive_compare(unit, hourvec);
	if (found == 0)
		fac = 3600.0;

	found = case_insensitive_compare(unit, dayvec);
	if (found == 0)
		fac = 3600.0 * 24.0;

	found = case_insensitive_compare(unit, monthvec);
	if (found == 0)
		fac = 3600.0 * 24.0 * 30.4375;

	found = case_insensitive_compare(unit, yearvec);
	if (found == 0)
		fac = 3600.0 * 24.0 * 365.25;

	// If unit is not understood it will return number
	time = fac * number;

	return time;
}

/**
 * @brief Read and interpret output time specifications from a vector of parameter strings.
 * This function processes a vector of parameter strings that specify output times,	
 * which can include individual time values or ranges defined by a start, step, and end.
 * It converts these specifications into a vector of double values representing the output times,
 * ensuring all times fall within the simulation's total time and end time.
 * @param paramstr A vector of strings specifying output times or ranges.
 * @param XParam The Param structure containing simulation parameters, including total time and end time.
 * @return A vector of double values representing the interpreted output times.
 */
std::vector<double> ReadToutput(std::vector<std::string> paramstr,Param XParam)
{
	//

	T_output tout;
	double Xstart = XParam.totaltime;
	double Xend = XParam.endtime;
	std::string reftime = XParam.reftime;
	

	for (int ipa = 0; ipa < paramstr.size(); ipa++)
	{

		//Check if it is a range or a single value


		std::vector<std::string> Toutputpar_vect = split_full(paramstr[ipa], '|');

		if (Toutputpar_vect.size() == 3)
		{

			// It is range
			std::vector<double> rgvals = ReadTRangestr(Toutputpar_vect, Xstart, Xend, reftime);
			//a.insert(a.end(), b.begin(), b.end());
			tout.val.insert(tout.val.end(), rgvals.begin(), rgvals.end());
			

		}
		else if (Toutputpar_vect.size() > 1)
		{
			//Failed: Toutput must be exactly 3 values, separated by ":" for a vector shape, in virst position. "t_init:t_step:t_end" (with possible empty values as "t_init:t_setps: " to use the last time steps as t_end;
			std::cerr << "Failed: Toutput must be exactly 3 values, separated by '|' for a vector shape, in virst position. 't_init | t_step | t_end' (with possible empty values as 't_init | t_setps | ' to use the last time steps as t_end; see log file for details" << std::endl;

			log("Failed: Toutput must be exactly 3 values, separated by '|' for a vector shape, in virst position. 't_init | t_step | t_end' (with possible empty values as 't_init | t_setps | ' to use the last time steps as t_end;");
			log(paramstr[ipa]);
		}
		else {
			tout.val.push_back(ReadTvalstr(paramstr[ipa],Xstart, Xend, reftime));
		}
	}
	
	return tout.val;
}



