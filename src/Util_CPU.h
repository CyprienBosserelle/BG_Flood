
#ifndef UTILCPU_H
#define UTILCPU_H

#include "General.h"
#include "Param.h"

// The small generic helpers below (and calcres, minmod2, memloc in MemManagement.h) are defined in the header (inline)
// so that they are inlined in every kernel. With separate compilation (-rdc=true, no -dlto) a device function defined in
// another .cu file is a real function call, and for max/min (arguments by reference) the values also go through local memory.
namespace utils {
	/**! \fn template <class T> T sq(T a)
	 * @brief Generic squaring function
	 */
	template <class T> __host__ __device__ inline T sq(T a) {
		return (a*a);
	}

	/**! \fn template <class T> const T& max(const T& a, const T& b)
	 * @brief Generic max function
	 */
	template <class T> __host__ __device__ inline const T& max(const T& a, const T& b) {
		return (a<b) ? b : a;     // or: return comp(a,b)?b:a; for version (2)
	}

	/**! \fn template <class T> const T& min(const T& a, const T& b)
	 * @brief Generic min function
	 */
	template <class T> __host__ __device__ inline const T& min(const T& a, const T& b) {
		return !(b<a) ? a : b;     // or: return comp(a,b)?b:a; for version (2)
	}

	/**! \fn template <class T> const T& nearest(const T& a, const T& b, const T& c)
	 * @brief Generic nearest value function to a given value c
	 */
    template <class T> __host__ __device__ inline const T& nearest(const T& a, const T& b, const T& c) {
		return abs(b - c) > abs(a - c) ? a : b;     // Nearest element to c
	}
     /**
     * @brief Generic nearest value function to 0.0 between 2 parameter
     */
	template <class T> __host__ __device__ inline const T& nearest(const T& a, const T& b) {
		return abs(b) > abs(a) ? a : b;     // Nearest element to 0.0
	}
/*
	template <class T> __host__ __device__ inline const T& floor(const T& a) {
		return abs(b) > abs(a) ? a : b;
	}
*/
}


unsigned int nextPow2(unsigned int x);

double interptime(double next, double prev, double timenext, double time);

template <class T>  __host__ __device__ T BilinearInterpolation(T q11, T q12, T q21, T q22, T x1, T x2, T y1, T y2, T x, T y);
template <class T>  __host__ __device__ T BarycentricInterpolation(T q1, T x1, T y1, T q2, T x2, T y2, T q3, T x3, T y3, T x, T y);

// calcres and minmod2 are defined in the header (inline) so that they are inlined in every kernel: with separate
// compilation (-rdc=true) a function defined in another .cu file is a real function call on the GPU.
template <class T> __host__ __device__ inline T calcres(T dx, int level)
{
	return  level < 0 ? dx * (1 << abs(level)) : dx / (1 << level);
	//should be 1<< -level
}

template <class T> __host__ __device__ inline T minmod2(T theta, T s0, T s1, T s2)
{
	//theta should be used as a global var
	// can be used to tune the limiting (theta=1
	//gives minmod, the most dissipative limiter and theta = 2 gives
	//	superbee, the least dissipative).
	//float theta = 1.3f;
	if (s0 < s1 && s1 < s2) {
		T d1 = theta * (s1 - s0);
		T d2 = (s2 - s0) / T(2.0);
		T d3 = theta * (s2 - s1);
		if (d2 < d1) d1 = d2;
		return min(d1, d3);
	}
	if (s0 > s1 && s1 > s2) {
		T d1 = theta * (s1 - s0), d2 = (s2 - s0) / T(2.0), d3 = theta * (s2 - s1);
		if (d2 > d1) d1 = d2;
		return max(d1, d3);
	}
	return T(0.0);
}

template <class T> __host__  __device__  bool OBBdetect(T Axmin, T Axmax, T Aymin, T Aymax, T Bxmin, T Bxmax, T Bymin, T Bymax);

template <class T> __host__ __device__ T signof(T a);

template <class T> int ftoi(T value);
// End of global definition
#endif
