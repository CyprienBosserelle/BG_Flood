//////////////////////////////////////////////////////////////////////////////////
//						                                                        //
//Copyright (C) 2018 Bosserelle                                                 //
// This code contains an adaptation of the St Venant equation from Basilisk		//
// See																			//
// http://basilisk.fr/src/saint-venant.h and									//
// S. Popinet. Quadtree-adaptive tsunami modelling. Ocean Dynamics,				//
// doi: 61(9) : 1261 - 1285, 2011												//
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


#include "Util_CPU.h"


// utils::sq, max, min and nearest are defined inline in Util_CPU.h (see the note there)

/**
 * @brief Computes the next power of two greater than or equal to x.
 * Computes the next power of two greater than or equal to x.
 */
unsigned int nextPow2(unsigned int x)
{
	--x;
	x |= x >> 1;
	x |= x >> 2;
	x |= x >> 4;
	x |= x >> 8;
	x |= x >> 16;
	return ++x;
}

/**
 * @brief Linear interpolation between two values.
 */
double interptime(double next, double prev, double timenext, double time)
{
	return prev + (time) / (timenext)*(next - prev);
}


/**
 * @brief Bilinear interpolation within a rectangle.
 * Bilinear interpolation within a rectangle defined by (x1, y1) and (x2, y2).
 * The values at the corners of the rectangle are q11, q12, q21, and q22.
 * q11 is Bottom Left q12 is top left q21 is bottom right and q22 is top right
 * The function returns the interpolated value at the point (x, y).	
 * @param q11 Value at (x1, y1)
 * @param q12 Value at (x1, y2)
 * @param q21 Value at (x2, y1)
 * @param q22 Value at (x2, y2)
 * @param x1 x-coordinate of the bottom-left corner
 * @param x2 x-coordinate of the top-right corner
 * @param y1 y-coordinate of the bottom-left corner
 * @param y2 y-coordinate of the top-right corner
 * @param x x-coordinate of the point to interpolate
 * @param y y-coordinate of the point to interpolate
 */
template <class T> __host__ __device__ T BilinearInterpolation(T q11, T q12, T q21, T q22, T x1, T x2, T y1, T y2, T x, T y)
{
	T x2x1, y2y1, x2x, y2y, yy1, xx1;
	x2x1 = x2 - x1;
	y2y1 = y2 - y1;
	x2x = x2 - x;
	y2y = y2 - y;
	yy1 = y - y1;
	xx1 = x - x1;
	return (T)1.0 / (x2x1 * y2y1) * (
		q11 * x2x * y2y +
		q21 * xx1 * y2y +
		q12 * x2x * yy1 +
		q22 * xx1 * yy1
		);
}

template __host__ __device__ float BilinearInterpolation<float>(float q11, float q12, float q21, float q22, float x1, float x2, float y1, float y2, float x, float y);
template __host__ __device__ double BilinearInterpolation<double>(double q11, double q12, double q21, double q22, double x1, double x2, double y1, double y2, double x, double y);

/**
 * @brief Barycentric interpolation within a triangle.
 * Barycentric interpolation within a triangle defined by the vertices (x1, y1), (x2, y2), and (x3, y3).
 * The values at the vertices are q1, q2, and q3.
 * The function returns the interpolated value at the point (x, y).
 * @param q1 Value at (x1, y1)
 * @param x1 x-coordinate of the first vertex
 * @param y1 y-coordinate of the first vertex
 * @param q2 Value at (x2, y2)
 * @param x2 x-coordinate of the second vertex
 * @param y2 y-coordinate of the second vertex
 * @param q3 Value at (x3, y3)
 * @param x3 x-coordinate of the third vertex
 * @param y3 y-coordinate of the third vertex
 * @param x x-coordinate of the point to interpolate
 * @param y y-coordinate of the point to interpolate
 * @return Interpolated value at (x, y)
 */
template <class T> T BarycentricInterpolation(T q1, T x1, T y1, T q2, T x2, T y2, T q3, T x3, T y3, T x, T y)
{
	T w1, w2, w3, D;

	D = (y2 - y3) * (x1 + x3) + (x3 - x2) * (y1 - y3);

	w1 = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / D;
	w2 = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / D;
	w3 = 1 - w1 - w2;

	return q1 * w1 + q2 * w2 + q3 * w3;
}

template float BarycentricInterpolation(float q1, float x1, float y1, float q2, float x2, float y2, float q3, float x3, float y3, float x, float y);
template double BarycentricInterpolation(double q1, double x1, double y1, double q2, double x2, double y2, double q3, double x3, double y3, double x, double y);


/**
 * @brief Calculate the grid resolution at a given refinement level.
 * Calculate the grid resolution at a given refinement level.
 * If level is negative, the resolution is coarsened (doubled for each level).
 * If level is positive, the resolution is refined (halved for each level).
 * @param dx The base grid resolution.
 * @param level The refinement level (negative for coarsening, positive for refining).
 * @return The calculated grid resolution at the specified level.
 */
// calcres(dx, level) is defined inline in Util_CPU.h

/**
 * @brief Calculate the grid resolution at a given refinement level, considering spherical coordinates.
 * Calculate the grid resolution at a given refinement level, considering spherical coordinates.
 * If level is negative, the resolution is coarsened (doubled for each level).
 * If level is positive, the resolution is refined (halved for each level).
 * If the grid is spherical, the resolution is adjusted by the Earth's radius and converted from degrees to meters.
 * @param XParam The parameter object containing grid settings.
 * @param dx The base grid resolution.
 * @param level The refinement level (negative for coarsening, positive for refining).
 * @return The calculated grid resolution at the specified level, adjusted for spherical coordinates if applicable.
 */
template <class T>
__host__ __device__ T calcres(Param XParam, T dx, int level)
{
	T ddx = calcres(dx, level); // here use dx as the cue for the compiler to use the float or double version of this function
	
	if (XParam.spherical)
	{
		ddx = ddx * T(XParam.Radius * pi / 180.0);
	}
		
	return ddx;
	//should be 1<< -level
}
template __host__ __device__ double calcres<double>(Param XParam, double dx, int level);
template __host__ __device__ float calcres<float>(Param XParam, float dx, int level);

/**
 * @brief Minmod limiter function for slope limiting in numerical schemes.
 * Minmod limiter function for slope limiting in numerical schemes.
 * The function takes a parameter theta and three slope values (s0, s1, s2).
 * Theta is used to tune the limiting (theta=1 gives minmod, the most dissipative limiter, and theta=2 gives superbee, the least dissipative).
 * The function returns the limited slope value based on the input slopes and theta.
 * Usual value : float theta = 1.3f;
 * @param theta The tuning parameter for the limiter (between 1 and 2).
 * @param s0 The slope value at the left cell.
 * @param s1 The slope value at the center cell.
 * @param s2 The slope value at the right cell.
 * @return The limited slope value.
 * 
 */
// minmod2(theta, s0, s1, s2) is defined inline in Util_CPU.h

/**
 * @brief Overlapping Bounding Box detection.
 * Overlapping Bounding Box detection to determine if two axis-aligned bounding boxes overlap.
 * The function takes the minimum and maximum coordinates of two bounding boxes (A and B).
 * It returns true if the bounding boxes overlap, and false otherwise.
 * @param Axmin Minimum x-coordinate of bounding box A.
 * @param Axmax Maximum x-coordinate of bounding box A.
 * @param Aymin Minimum y-coordinate of bounding box A.
 * @param Aymax Maximum y-coordinate of bounding box A.
 * @param Bxmin Minimum x-coordinate of bounding box B.
 * @param Bxmax Maximum x-coordinate of bounding box B.
 * @param Bymin Minimum y-coordinate of bounding box B.
 * @param Bymax Maximum y-coordinate of bounding box B.
 * @return True if the bounding boxes overlap, false otherwise.
 */
/*! \fn OBBdetect(T Axmin, T Axmax, T Aymin, T Aymax, T Bxmin, T Bxmax, T Bymin, T Bymax)
	* Overlaping Bounding Box to detect which cell river falls into. It is the simplest version of the algorythm where the bounding box are paralle;l to the axis
	*/
template <class T> __host__  __device__  bool OBBdetect(T Axmin, T Axmax, T Aymin, T Aymax, T Bxmin, T Bxmax, T Bymin, T Bymax)
{
	bool overlap = false;

	bool testX = Bxmin <= Axmax && Bxmax >= Axmin;
	bool testY = Bymin <= Aymax && Bymax >= Aymin;

	overlap = testX && testY;

	return overlap;
}

template __host__  __device__  bool OBBdetect(float Axmin, float Axmax, float Aymin, float Aymax, float Bxmin, float Bxmax, float Bymin, float Bymax);
template __host__  __device__  bool OBBdetect(double Axmin, double Axmax, double Aymin, double Aymax, double Bxmin, double Bxmax, double Bymin, double Bymax);

/**
 * @brief Converts a floating-point number to the nearest integer.
 * Converts a floating-point number to the nearest integer.
 * The function rounds the value to the nearest integer, rounding halfway cases away from zero.
 * @param value The floating-point number to convert.
 * @return The nearest integer.
 */
template <class T> int ftoi(T value) {
	return (value >= 0 ? static_cast<int>(value + 0.5)
		: static_cast<int>(value - 0.5));
}
template int ftoi<float>(float value);
template int ftoi<double>(double value);

/**
 * @brief Returns the sign of a number.
 * Returns the sign of a number.
 */
template <class T> __host__ __device__ T signof(T a)
{
	
	return a > T(0.0) ? T(1.0) : T(-1.0);
}
template int signof(int a);
template float signof(float a);
template double signof(double a);
