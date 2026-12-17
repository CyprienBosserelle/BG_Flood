//////////////////////////////////////////////////////////////////////////////////
//BG_Flood Main function						                                    //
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
//////////////////////////////////////////////////////////////////////////////////

// Wave group resolving model (wavemodel = 3, similar to the XBeach surfbeat model):
// - wave group generation at the wave group boundaries (wave boundary type 3)
// - bound infragravity wave imposed on the flow boundaries along the wave group boundaries
// - roller energy balance

#include "WaveGroup.h"


/**
 * @brief Inverse of the standard normal cumulative distribution (bisection on erfc, only used at initialisation).
 */
static double WaveGroupInvNormal(double q)
{
	double lo = -10.0, hi = 10.0;
	for (int it = 0; it < 100; it++)
	{
		double mid = 0.5 * (lo + hi);
		double cdf = 0.5 * erfc(-mid / sqrt(2.0));
		if (cdf < q)
		{
			lo = mid;
		}
		else
		{
			hi = mid;
		}
	}
	return 0.5 * (lo + hi);
}


/**
 * @brief Bound wave transfer function D of a pair of wave components (see WaveBoundIG). Angles in radians (cartesian).
 */
double WaveBoundTransfer(double g, double h, double w1, double k1, double t1, double w2, double k2, double t2)
{
	if (k1 <= 0.0 || k2 <= 0.0)
	{
		return 0.0;
	}
	double n1 = WaveGroupVelocity(w1, k1, h) * k1 / w1;
	double n2 = WaveGroupVelocity(w2, k2, h) * k2 / w2;
	double n = 0.5 * (n1 + n2);
	double e1x = cos(t1), e1y = sin(t1), e2x = cos(t2), e2y = sin(t2);
	double emx = e1x + e2x, emy = e1y + e2y;
	double em = sqrt(emx * emx + emy * emy);
	if (em < 1.0e-6)
	{
		return 0.0; // opposing components
	}
	emx = emx / em; emy = emy / em;
	double dkx = k2 * e2x - k1 * e1x, dky = k2 * e2y - k1 * e1y;
	double dk2 = dkx * dkx + dky * dky;
	double dw = w2 - w1;
	double dke = dkx * emx + dky * emy;
	double den = g * h * dk2 - dw * dw;
	// guard against the (shallow water) resonance where the bound wave travels at the free long wave speed
	den = std::max(den, 0.1 * g * h * dk2);
	if (den <= 0.0)
	{
		return 0.0;
	}
	return -g * (n * dke * dke + (n - 0.5) * dk2) / den;
}


/**
 * @brief Random integer in [0, n), n >= 1, from one or more 32 bit draws of rng (rejection sampling, no bias).
 *
 * Only the output of std::mt19937 is fixed by the C++ standard: std::shuffle and std::uniform_real_distribution are
 * implemented differently by each standard library, so the same seed gave different wave groups on Windows (MSVC) and
 * Linux (GCC). WaveRngIndex, WaveRngShuffle and WaveRngUniform reproduce the algorithms of the MSVC standard library
 * (_Rng_from_urng, std::shuffle, generate_canonical), so the realisations of the Windows builds are unchanged and
 * every platform now gives the same wave groups for a given waveseed.
 */
static unsigned WaveRngIndex(std::mt19937& rng, unsigned n)
{
	const unsigned long long mask = 0xFFFFFFFFull;
	const unsigned long long nn = n;
	for (;;)
	{
		unsigned long long v = (unsigned long long)(rng() - std::mt19937::min());
		if (v / nn < mask / nn || mask % nn == nn - 1)
		{
			return unsigned(v % nn);
		}
	}
}

/**
 * @brief Random permutation of v (Fisher-Yates, same order of draws as the MSVC std::shuffle).
 */
static void WaveRngShuffle(std::vector<double>& v, std::mt19937& rng)
{
	for (size_t i = 1; i < v.size(); i++)
	{
		unsigned j = WaveRngIndex(rng, unsigned(i + 1));
		if (j != i)
		{
			std::swap(v[i], v[j]);
		}
	}
}

/**
 * @brief Random number in [0, 1] from two 32 bit draws: (u1 + u2 2^32) / 2^64 (as generate_canonical<double, 53>).
 */
static double WaveRngUniform(std::mt19937& rng)
{
	double u1 = double(rng() - std::mt19937::min());
	double u2 = double(rng() - std::mt19937::min());
	return (u1 + u2 * 4294967296.0) / 18446744073709551616.0;
}

/**
 * @brief Select the forcing record for this time and build its random wave components when it changes.
 * @return true if a new set of components was made
 */
static bool WaveGroupSetRecord(WaveGroupGen* gen, double time)
{
	int nrec = int(gen->data.size());
	int r = 0;
	for (int n = 0; n < nrec; n++)
	{
		if (gen->data[n].time <= time)
		{
			r = n;
		}
	}
	if (r == gen->irec)
	{
		return false;
	}
	gen->irec = r;

	const WaveBndIn& b = gen->data[r];
	const WaveParam& wp = gen->wp;
	double gam = (b.gamma < 0.0) ? wp.gammajsp : b.gamma;
	double Hs = b.Hs, Tp = b.Tp;
	double fp = 1.0 / std::max(Tp, 1.0e-3);
	double df = 1.0 / wp.wavegrouptrec;
	gen->df = df;

	int nlo = std::max(1, int(ceil(wp.wavegroupflo * fp / df)));
	int nhi = std::max(nlo, int(floor(wp.wavegroupfhi * fp / df)));
	int ncomp = nhi - nlo + 1;
	gen->ncomp = ncomp;
	gen->amp.assign(ncomp, 0.0); gen->freq.assign(ncomp, 0.0); gen->dir.assign(ncomp, 0.0);
	gen->kx.assign(ncomp, 0.0); gen->ky.assign(ncomp, 0.0); gen->phase.assign(ncomp, 0.0); gen->kn.assign(ncomp, 0.0);
	gen->nidx.assign(ncomp, 0); gen->bin.assign(ncomp, 0);

	// JONSWAP variance density of the components, scaled to m0 = Hs^2/16
	double Ssum = 0.0;
	for (int i = 0; i < ncomp; i++)
	{
		double f = double(nlo + i) * df;
		double sj = (f <= fp) ? 0.07 : 0.09;
		double S = pow(f, -5.0) * exp(-1.25 * pow(fp / f, 4.0)) * pow(gam, exp(-(f - fp) * (f - fp) / (2.0 * sj * sj * fp * fp)));
		gen->nidx[i] = nlo + i;
		gen->freq[i] = f;
		gen->amp[i] = S;
		Ssum += S * df;
	}

	// Random phases and directions. The directions are the quantiles of a normal distribution of standard
	// deviation Dspr (stratified sampling, so the directional distribution is the same in every realisation),
	// randomly assigned to the frequencies.
	// (portable draws: WaveRngShuffle / WaveRngUniform, the same realisation for a given seed on every platform)
	std::mt19937 rng(unsigned(wp.waveseed) + 7919u * unsigned(r));
	std::vector<double> z(ncomp);
	for (int i = 0; i < ncomp; i++)
	{
		z[i] = WaveGroupInvNormal((double(i) + 0.5) / double(ncomp));
	}
	WaveRngShuffle(z, rng);

	double thm = (270.0 - b.Dir) * pi / 180.0;
	double sdir = b.Dspr * pi / 180.0;
	double m0 = Hs * Hs / 16.0;
	double Eout = 0.0, Etot = 0.0;
	for (int i = 0; i < ncomp; i++)
	{
		double S = (Ssum > 0.0) ? gen->amp[i] * m0 / Ssum : 0.0;
		gen->amp[i] = sqrt(2.0 * S * df);
		gen->phase[i] = 2.0 * pi * WaveRngUniform(rng);
		double th = thm + sdir * z[i];
		gen->dir[i] = th;
		double w = 2.0 * pi * gen->freq[i];
		double k = WaveDispersion(w, gen->h0, gen->g);
		gen->kn[i] = k;
		gen->kx[i] = k * cos(th);
		gen->ky[i] = k * sin(th);

		// nearest directional bin of the model
		int best = 0;
		double dbest = 1.0e30;
		for (int d = 0; d < gen->ndir; d++)
		{
			double dd = fabs(remainder(th - gen->theta[d], 2.0 * pi));
			if (dd < dbest)
			{
				dbest = dd;
				best = d;
			}
		}
		gen->bin[i] = best;

		// directional sector: the components outside the sector are not in the model
		if (wp.dirsector)
		{
			double lo = gen->theta[0] - 0.5 * wp.dtheta;
			double off = fmod(th - lo, 2.0 * pi);
			off = (off < 0.0) ? off + 2.0 * pi : off;
			if (off > double(gen->ndir) * wp.dtheta)
			{
				Eout += gen->amp[i] * gen->amp[i];
				gen->amp[i] = 0.0;
			}
		}
		Etot += S * df;
	}
	if (Eout > 0.0)
	{
		log("WARNING: wave groups (wave boundary segment " + std::to_string(gen->iseg) + "): " + std::to_string(100.0 * 0.5 * Eout / std::max(Etot, 1.0e-30)) + "% of the wave energy is outside the directional sector and is ignored");
	}

	// Complex amplitude of the components at the boundary faces
	gen->cf.assign(size_t(gen->nface) * size_t(ncomp), std::complex<double>(0.0, 0.0));
	for (int f = 0; f < gen->nface; f++)
	{
		double x = gen->fx[f] - gen->xref, y = gen->fy[f] - gen->yref;
		for (int i = 0; i < ncomp; i++)
		{
			gen->cf[size_t(f) * size_t(ncomp) + i] = std::polar(gen->amp[i], gen->phase[i] - gen->kx[i] * x - gen->ky[i] * y);
		}
	}

	// the envelope frames must be recalculated
	gen->tf0 = -1.0e30;
	gen->tf1 = -1.0e30;
	gen->tlast = -1.0e30;

	log("Wave groups (wave boundary segment " + std::to_string(gen->iseg) + "): new realisation from t = " + std::to_string(b.time) + " s: Hs = " + std::to_string(Hs) + " m, Tp = " + std::to_string(Tp) + " s, " + std::to_string(ncomp) + " components, repeats every " + std::to_string(wp.wavegrouptrec) + " s");
	return true;
}


/**
 * @brief Incoming action density of each directional bin at each boundary face at a given time (envelope of the wave groups).
 */
static void WaveGroupFrame(WaveGroupGen* gen, double t, std::vector<float>& Nout)
{
	int ncomp = gen->ncomp;
	int ndir = gen->ndir;
	Nout.assign(size_t(gen->nface) * size_t(ndir), 0.0f);
	std::vector<std::complex<double>> e(ncomp);
	for (int i = 0; i < ncomp; i++)
	{
		e[i] = std::polar(1.0, 2.0 * pi * gen->freq[i] * t);
	}
	double fac = 0.5 / (gen->sigrep * gen->dsig * gen->wp.dtheta);
	std::vector<std::complex<double>> A(ndir);
	for (int f = 0; f < gen->nface; f++)
	{
		std::fill(A.begin(), A.end(), std::complex<double>(0.0, 0.0));
		const std::complex<double>* c = &gen->cf[size_t(f) * size_t(ncomp)];
		for (int i = 0; i < ncomp; i++)
		{
			A[gen->bin[i]] += c[i] * e[i];
		}
		for (int d = 0; d < ndir; d++)
		{
			Nout[size_t(f) * size_t(ndir) + d] = float(std::norm(A[d]) * fac);
		}
	}
}


/**
 * @brief Update the incoming action density of the wave groups on the faces of a wave group boundary (host arrays,
 * copied to the GPU if the model runs on the GPU). Does nothing if already done for this time.
 */
void WaveGroupUpdate(WaveGroupGen* gen, double time)
{
	if (gen == nullptr || time == gen->tlast)
	{
		return;
	}
	WaveGroupSetRecord(gen, time);
	int ndir = gen->ndir;
	size_t nval = size_t(gen->nface) * size_t(ndir);
	std::vector<float> Nt;
	double dtbc = gen->wp.wavedtbc;
	if (dtbc <= 0.0)
	{
		WaveGroupFrame(gen, time, Nt);
	}
	else
	{
		double ta = floor(time / dtbc) * dtbc;
		double tb = ta + dtbc;
		if (ta != gen->tf0)
		{
			if (ta == gen->tf1)
			{
				gen->N0.swap(gen->N1);
			}
			else
			{
				WaveGroupFrame(gen, ta, gen->N0);
			}
			gen->tf0 = ta;
			WaveGroupFrame(gen, tb, gen->N1);
			gen->tf1 = tb;
		}
		double w = (time - ta) / dtbc;
		Nt.resize(nval);
		for (size_t n = 0; n < nval; n++)
		{
			Nt[n] = float((1.0 - w) * gen->N0[n] + w * gen->N1[n]);
		}
	}
	for (int s = 0; s < 4; s++)
	{
		int nf = gen->sideoff[s + 1] - gen->sideoff[s];
		if (nf > 0)
		{
			memcpy(gen->Nh[s], &Nt[size_t(gen->sideoff[s]) * size_t(ndir)], size_t(nf) * size_t(ndir) * sizeof(float));
			if (gen->gpu)
			{
				CUDA_CHECK(cudaMemcpy(gen->Ng[s], gen->Nh[s], size_t(nf) * size_t(ndir) * sizeof(float), cudaMemcpyHostToDevice));
			}
		}
	}
	gen->tlast = time;
}


/**
 * @brief Coefficients B_m of the bound infragravity wave at the faces of a flow boundary (for the current record).
 */
static void WaveBoundIGSetup(WaveBoundIG* ig)
{
	WaveGroupGen* gen = ig->gen;
	int ncomp = gen->ncomp;
	double fp = 1.0 / std::max(gen->data[gen->irec].Tp, 1.0e-3);
	int mmax = std::min(int(floor(gen->wp.wavegroupflo * fp / gen->df)), ncomp - 1);
	mmax = std::max(mmax, 0);
	ig->mmax = mmax;
	ig->irec = gen->irec;
	ig->B.assign(size_t(ig->nface) * size_t(std::max(mmax, 1)), std::complex<double>(0.0, 0.0));
	if (mmax == 0)
	{
		return;
	}

	// Transfer function of each pair (i, i+m)
	std::vector<double> D(size_t(ncomp) * size_t(mmax), 0.0);
	for (int i = 0; i < ncomp; i++)
	{
		for (int m = 1; m <= mmax && i + m < ncomp; m++)
		{
			int j = i + m;
			D[size_t(i) * size_t(mmax) + m - 1] = WaveBoundTransfer(gen->g, gen->h0, 2.0 * pi * gen->freq[i], gen->kn[i], gen->dir[i], 2.0 * pi * gen->freq[j], gen->kn[j], gen->dir[j]);
		}
	}

	std::vector<std::complex<double>> c(ncomp);
	for (int f = 0; f < ig->nface; f++)
	{
		double x = ig->fx[f] - gen->xref, y = ig->fy[f] - gen->yref;
		for (int i = 0; i < ncomp; i++)
		{
			c[i] = std::polar(gen->amp[i], gen->phase[i] - gen->kx[i] * x - gen->ky[i] * y);
		}
		std::complex<double>* Bf = &ig->B[size_t(f) * size_t(mmax)];
		for (int i = 0; i < ncomp; i++)
		{
			std::complex<double> ci = std::conj(c[i]);
			const double* Di = &D[size_t(i) * size_t(mmax)];
			int mlim = std::min(mmax, ncomp - 1 - i);
			for (int m = 1; m <= mlim; m++)
			{
				Bf[m - 1] += Di[m - 1] * (c[i + m] * ci);
			}
		}
	}
}


/**
 * @brief Bound infragravity water level at the faces of a flow boundary at a given time (host arrays, copied to the GPU
 * if the model runs on the GPU). Does nothing if already done for this time.
 */
void WaveBoundIGUpdate(WaveBoundIG* ig, double time)
{
	if (ig == nullptr || time == ig->tlast)
	{
		return;
	}
	WaveGroupGen* gen = ig->gen;
	WaveGroupSetRecord(gen, time);
	if (ig->irec != gen->irec)
	{
		WaveBoundIGSetup(ig);
	}
	int mmax = ig->mmax;
	std::complex<double> z = std::polar(1.0, 2.0 * pi * gen->df * time);
	for (int s = 0; s < 4; s++)
	{
		for (int f = ig->sideoff[s]; f < ig->sideoff[s + 1]; f++)
		{
			double zeta = 0.0;
			std::complex<double> p = z;
			const std::complex<double>* Bf = &ig->B[size_t(f) * size_t(std::max(mmax, 1))];
			for (int m = 0; m < mmax; m++)
			{
				zeta += std::real(Bf[m] * p);
				p *= z;
			}
			ig->zh[s][f - ig->sideoff[s]] = float(ig->fac * zeta);
		}
		int nf = ig->sideoff[s + 1] - ig->sideoff[s];
		if (ig->gpu && nf > 0)
		{
			CUDA_CHECK(cudaMemcpy(ig->zg[s], ig->zh[s], size_t(nf) * sizeof(float), cudaMemcpyHostToDevice));
		}
	}
	ig->tlast = time;
}


/**
 * @brief Position of the faces of the sides of a boundary segment (same convention as the boundary functions) and
 * mean water depth in the cells next to them.
 *
 * The positions are in metres relative to the origin of the model. On a spherical grid they are projected on a plane with
 * the scale in x of the latitude of the middle of the domain (the same for all the segments, so that the wave groups and the
 * bound wave are consistent).
 */
template <class T> static void WaveGroupFaces(Param XParam, WaveParam XWaveParam, const bndsegmentside* sides[4], Model<T>& XModel, int sideoff[5], std::vector<double>& fx, std::vector<double>& fy, double& hmean)
{
	int bw = XParam.blkwidth;
	fx.clear(); fy.clear();
	double hsum = 0.0;
	int nh = 0;
	double scaley = XParam.spherical ? XParam.Radius * pi / 180.0 : 1.0;
	double scalex = XParam.spherical ? scaley * cos(0.5 * (XParam.yo + XParam.ymax) * pi / 180.0) : 1.0;
	sideoff[0] = 0;
	for (int s = 0; s < 4; s++)
	{
		const bndsegmentside& side = *sides[s];
		for (int ibl = 0; ibl < side.nblk; ibl++)
		{
			int ib = side.blk[ibl];
			double delta = calcres(XParam.dx, XModel.blocks.level[ib]);
			for (int tx = 0; tx < bw; tx++)
			{
				int ix = (side.isright == 0) ? tx : ((side.isright < 0) ? 0 : bw);
				int iy = (side.isright == 0) ? ((side.istop < 0) ? 0 : bw) : tx;
				fx.push_back((double(XModel.blocks.xo[ib]) + ix * delta) * scalex);
				fy.push_back((double(XModel.blocks.yo[ib]) + iy * delta) * scaley);
				int ixin = (side.isright > 0) ? bw - 1 : ((side.isright < 0) ? 0 : tx);
				int iyin = (side.istop > 0) ? bw - 1 : ((side.istop < 0) ? 0 : tx);
				int i = memloc(XParam.halowidth, XParam.blkmemwidth, ixin, iyin, ib);
				double h = double(XModel.evolv.zs[i]) - double(XModel.zb[i]);
				if (h > XWaveParam.wavedepthmin)
				{
					hsum += h;
					nh++;
				}
			}
		}
		sideoff[s + 1] = int(fx.size());
	}
	hmean = (nh > 0) ? hsum / nh : 0.0;
}


/**
 * @brief Set up the wave group generators of the wave group boundaries (type 3) and the bound infragravity wave on the
 * flow boundaries (type 2 or 3) that share boundary blocks with them.
 */
template <class T> void InitWaveGroups(Param XParam, WaveParam XWaveParam, Forcing<float>& XForcing, Model<T>& XModel, WaveModel<T>& XWave)
{
	if (XWaveParam.wavemodel != 3)
	{
		return;
	}
	for (int iseg = 0; iseg < XForcing.wavebndseg.size(); iseg++)
	{
		wavebndsegment& seg = XForcing.wavebndseg[iseg];
		if (seg.type != 3)
		{
			continue;
		}
		WaveGroupGen* gen = new WaveGroupGen();
		gen->wp = XWaveParam;
		gen->g = XParam.g;
		gen->iseg = iseg;
		gen->ndir = XWaveParam.ndir;
		gen->theta.resize(XWaveParam.ndir);
		for (int d = 0; d < XWaveParam.ndir; d++)
		{
			gen->theta[d] = double(XWave.spec.theta[d]);
		}
		gen->sigrep = double(XWave.spec.sigma[0]);
		gen->dsig = double(XWave.spec.dsigma[0]);
		gen->data = seg.data;

		const bndsegmentside* sides[4] = { &seg.left, &seg.right, &seg.top, &seg.bot };
		double hmean;
		WaveGroupFaces(XParam, XWaveParam, sides, XModel, gen->sideoff, gen->fx, gen->fy, hmean);
		gen->nface = int(gen->fx.size());
		gen->h0 = std::max(hmean, XWaveParam.wavedepthmin);
		bndsegmentside* wsides[4] = { &seg.left, &seg.right, &seg.top, &seg.bot };
		for (int s = 0; s < 4; s++)
		{
			int nf = gen->sideoff[s + 1] - gen->sideoff[s];
			AllocateCPU(std::max(nf, 1), XWaveParam.ndir, wsides[s]->Nbnd);
			FillCPU(std::max(nf, 1), XWaveParam.ndir, 0.0f, wsides[s]->Nbnd);
			gen->Nh[s] = wsides[s]->Nbnd;
		}
		seg.grp = gen;
		log("\tWave group boundary " + std::to_string(iseg) + ": " + std::to_string(gen->nface) + " faces, reference depth " + std::to_string(gen->h0) + " m");
		WaveGroupSetRecord(gen, XParam.totaltime);

		// Bound infragravity wave on the flow boundaries along this wave boundary
		if (!(XWaveParam.waveboundig && XParam.flowmodel))
		{
			continue;
		}
		int nattached = 0;
		for (int jseg = 0; jseg < XForcing.bndseg.size(); jseg++)
		{
			bndsegment& fseg = XForcing.bndseg[jseg];
			if (fseg.ig != nullptr || (fseg.type != 2 && fseg.type != 3))
			{
				continue;
			}
			bndsegmentside* fsides[4] = { &fseg.left, &fseg.right, &fseg.top, &fseg.bot };
			bool shared = false;
			for (int s = 0; s < 4 && !shared; s++)
			{
				for (int a = 0; a < fsides[s]->nblk && !shared; a++)
				{
					for (int b = 0; b < wsides[s]->nblk; b++)
					{
						if (fsides[s]->blk[a] == wsides[s]->blk[b])
						{
							shared = true;
							break;
						}
					}
				}
			}
			if (!shared)
			{
				continue;
			}
			WaveBoundIG* ig = new WaveBoundIG();
			ig->gen = gen;
			const bndsegmentside* cfsides[4] = { &fseg.left, &fseg.right, &fseg.top, &fseg.bot };
			double hf;
			WaveGroupFaces(XParam, XWaveParam, cfsides, XModel, ig->sideoff, ig->fx, ig->fy, hf);
			ig->nface = int(ig->fx.size());
			for (int s = 0; s < 4; s++)
			{
				int nf = ig->sideoff[s + 1] - ig->sideoff[s];
				AllocateCPU(std::max(nf, 1), 1, fsides[s]->zsig);
				FillCPU(std::max(nf, 1), 1, 0.0f, fsides[s]->zsig);
				ig->zh[s] = fsides[s]->zsig;
			}
			if (fseg.type == 3)
			{
				double sig = 2.0 * pi / XWaveParam.wavetrep;
				double kr = WaveDispersion(sig, gen->h0, gen->g);
				ig->fac = 1.0 + WaveGroupVelocity(sig, kr, gen->h0) / sqrt(gen->g * gen->h0);
			}
			fseg.ig = ig;
			WaveBoundIGSetup(ig);
			nattached++;
			log("\tBound infragravity wave imposed on flow boundary segment " + std::to_string(jseg) + " (" + fseg.polyfile + "): " + std::to_string(ig->nface) + " faces, " + std::to_string(ig->mmax) + " difference frequencies");
		}
		if (nattached == 0)
		{
			log("WARNING: no flow boundary of type 2 or 3 along the wave group boundary " + std::to_string(iseg) + ": the bound infragravity wave is not imposed (use an absorbing-generating flow boundary, type 3, on the same side)");
		}
	}
}
template void InitWaveGroups<float>(Param XParam, WaveParam XWaveParam, Forcing<float>& XForcing, Model<float>& XModel, WaveModel<float>& XWave);
template void InitWaveGroups<double>(Param XParam, WaveParam XWaveParam, Forcing<float>& XForcing, Model<double>& XModel, WaveModel<double>& XWave);


/**
 * @brief Device copies of the wave group boundary arrays (incoming action density and bound infragravity water level).
 */
void SetupWaveGroupsGPU(Param XParam, WaveParam XWaveParam, Forcing<float>& XForcing)
{
	if (XWaveParam.wavemodel != 3 || XParam.GPUDEVICE < 0)
	{
		return;
	}
	for (int iseg = 0; iseg < XForcing.wavebndseg.size(); iseg++)
	{
		wavebndsegment& seg = XForcing.wavebndseg[iseg];
		if (seg.grp == nullptr)
		{
			continue;
		}
		WaveGroupGen* gen = seg.grp;
		bndsegmentside* sides[4] = { &seg.left, &seg.right, &seg.top, &seg.bot };
		for (int s = 0; s < 4; s++)
		{
			int nf = gen->sideoff[s + 1] - gen->sideoff[s];
			AllocateGPU(std::max(nf, 1), XWaveParam.ndir, sides[s]->Nbnd_g);
			CopytoGPU(std::max(nf, 1), XWaveParam.ndir, sides[s]->Nbnd, sides[s]->Nbnd_g);
			gen->Ng[s] = sides[s]->Nbnd_g;
		}
		gen->gpu = true;
	}
	for (int jseg = 0; jseg < XForcing.bndseg.size(); jseg++)
	{
		bndsegment& fseg = XForcing.bndseg[jseg];
		if (fseg.ig == nullptr)
		{
			continue;
		}
		WaveBoundIG* ig = fseg.ig;
		bndsegmentside* sides[4] = { &fseg.left, &fseg.right, &fseg.top, &fseg.bot };
		for (int s = 0; s < 4; s++)
		{
			int nf = ig->sideoff[s + 1] - ig->sideoff[s];
			AllocateGPU(std::max(nf, 1), 1, sides[s]->zsig_g);
			CopytoGPU(std::max(nf, 1), 1, sides[s]->zsig, sides[s]->zsig_g);
			ig->zg[s] = sides[s]->zsig_g;
		}
		ig->gpu = true;
	}
}


//==============================================================================
// Roller energy balance
//==============================================================================

/**
 * @brief Upwind flux of roller energy through a face between two cells (a: left/bottom, b: right/top).
 */
template <class T> __host__ __device__ inline T WaveRollerFaceFlux(T ca, T cb, T Ea, T Eb)
{
	T cf = T(0.5) * (ca + cb);
	return (cf > T(0.0)) ? cf * Ea : cf * Eb;
}

/**
 * @brief Mean wave direction (unit vector) of the action density in a cell.
 */
template <class T> __host__ __device__ inline void WaveRollerDir(int i, int nspec, int ndir, int stride, const T* costh, const T* sinth, const T* N, T& ex, T& ey)
{
	T sx = T(0.0), sy = T(0.0);
	for (int ispec = 0; ispec < nspec; ispec++)
	{
		int idir = ispec % ndir;
		T Ns = N[specloc(stride, ispec, i)];
		sx += Ns * costh[idir];
		sy += Ns * sinth[idir];
	}
	T s = sqrt(sx * sx + sy * sy);
	ex = (s > T(0.0)) ? sx / s : T(0.0);
	ey = (s > T(0.0)) ? sy / s : T(0.0);
}

/**
 * @brief Roller advection velocity: phase speed in the mean wave direction plus the current.
 * The velocity is limited to the CFL condition of the first order upwind scheme (|cx| + |cy|) dt/dx <= 0.9.
 */
template <class T> __host__ __device__ void WaveRollerVelCell(int ix, int iy, int ib, T dt, int halowidth, int blkmemwidth, int nspec, int ndir, int stride, T wavedepthmin, T delta, WaveMetric<T> wm, const T* sigma, const T* costh, const T* sinth, const T* N, const T* k, const T* h, const T* u, const T* v, T* cx, T* cy)
{
	int i = memloc(halowidth, blkmemwidth, ix, iy, ib);
	T cxc = T(0.0), cyc = T(0.0);
	T k0 = k[specloc(stride, 0, i)];
	if (h[i] > wavedepthmin && k0 > T(0.0))
	{
		T c = sigma[0] / k0;
		T ex, ey;
		WaveRollerDir(i, nspec, ndir, stride, costh, sinth, N, ex, ey);
		cxc = c * ex + u[i];
		cyc = c * ey + v[i];
		T cfl = (fabs(cxc) + fabs(cyc)) * dt / (wm.cm * delta);
		if (cfl > T(0.9))
		{
			cxc = cxc * T(0.9) / cfl;
			cyc = cyc * T(0.9) / cfl;
		}
	}
	cx[i] = cxc;
	cy[i] = cyc;
}
template __host__ __device__ void WaveRollerVelCell<float>(int ix, int iy, int ib, float dt, int halowidth, int blkmemwidth, int nspec, int ndir, int stride, float wavedepthmin, float delta, WaveMetric<float> wm, const float* sigma, const float* costh, const float* sinth, const float* N, const float* k, const float* h, const float* u, const float* v, float* cx, float* cy);
template __host__ __device__ void WaveRollerVelCell<double>(int ix, int iy, int ib, double dt, int halowidth, int blkmemwidth, int nspec, int ndir, int stride, double wavedepthmin, double delta, WaveMetric<double> wm, const double* sigma, const double* costh, const double* sinth, const double* N, const double* k, const double* h, const double* u, const double* v, double* cx, double* cy);

/**
 * @brief Roller energy update (Reniers et al. 2004, XBeach):
 *    dEr/dt + d(cx Er)/dx + d(cy Er)/dy = Dw - Dr,   Dr = 2 beta g Er / c
 * Dw is the wave breaking dissipation. First order upwind advection (with the metric terms of a spherical grid, see
 * WaveMetric), implicit dissipation.
 */
template <class T> __host__ __device__ void WaveRollerUpdateCell(int ix, int iy, int ib, T dt, int halowidth, int blkmemwidth, int stride, T wavedepthmin, T delta, WaveMetric<T> wm, T g, T rollerbeta, const T* sigma, const T* k, const T* h, const T* Dbr, const T* Er, const T* cx, const T* cy, T* Ern, T* Dr)
{
	int hw = halowidth, mw = blkmemwidth;
	int i = memloc(hw, mw, ix, iy, ib);
	T k0 = k[specloc(stride, 0, i)];
	if (!(h[i] > wavedepthmin && k0 > T(0.0)))
	{
		Ern[i] = T(0.0);
		Dr[i] = T(0.0);
		return;
	}
	int il = memloc(hw, mw, ix - 1, iy, ib);
	int ir = memloc(hw, mw, ix + 1, iy, ib);
	int ibo = memloc(hw, mw, ix, iy - 1, ib);
	int it = memloc(hw, mw, ix, iy + 1, ib);
	const T* E = Er;
	T div = (WaveRollerFaceFlux(cx[i], cx[ir], E[i], E[ir]) - WaveRollerFaceFlux(cx[il], cx[i], E[il], E[i])
		+ wm.fmt * WaveRollerFaceFlux(cy[i], cy[it], E[i], E[it]) - wm.fmb * WaveRollerFaceFlux(cy[ibo], cy[i], E[ibo], E[i])) / (wm.cm * delta);

	T c = sigma[0] / k0;
	T a = T(2.0) * rollerbeta * g / c;
	T Ernc = (E[i] + dt * (Dbr[i] - div)) / (T(1.0) + dt * a);
	Ernc = utils::max(Ernc, T(0.0));
	Ern[i] = Ernc;
	Dr[i] = a * Ernc;
}
template __host__ __device__ void WaveRollerUpdateCell<float>(int ix, int iy, int ib, float dt, int halowidth, int blkmemwidth, int stride, float wavedepthmin, float delta, WaveMetric<float> wm, float g, float rollerbeta, const float* sigma, const float* k, const float* h, const float* Dbr, const float* Er, const float* cx, const float* cy, float* Ern, float* Dr);
template __host__ __device__ void WaveRollerUpdateCell<double>(int ix, int iy, int ib, double dt, int halowidth, int blkmemwidth, int stride, double wavedepthmin, double delta, WaveMetric<double> wm, double g, double rollerbeta, const double* sigma, const double* k, const double* h, const double* Dbr, const double* Er, const double* cx, const double* cy, double* Ern, double* Dr);

/**
 * @brief Store the new roller energy and add the roller contribution to the radiation stresses:
 *    Sxx += Er cos^2, Sxy += Er cos sin, Syy += Er sin^2 (mean wave direction).
 */
template <class T> __host__ __device__ void WaveRollerStressCell(int i, int nspec, int ndir, int stride, const T* costh, const T* sinth, const T* N, const T* Ern, T* Er, T* Sxx, T* Sxy, T* Syy)
{
	T Erc = Ern[i];
	Er[i] = Erc;
	if (Erc > T(0.0))
	{
		T ex, ey;
		WaveRollerDir(i, nspec, ndir, stride, costh, sinth, N, ex, ey);
		Sxx[i] += Erc * ex * ex;
		Sxy[i] += Erc * ex * ey;
		Syy[i] += Erc * ey * ey;
	}
}
template __host__ __device__ void WaveRollerStressCell<float>(int i, int nspec, int ndir, int stride, const float* costh, const float* sinth, const float* N, const float* Ern, float* Er, float* Sxx, float* Sxy, float* Syy);
template __host__ __device__ void WaveRollerStressCell<double>(int i, int nspec, int ndir, int stride, const double* costh, const double* sinth, const double* N, const double* Ern, double* Er, double* Sxx, double* Sxy, double* Syy);


/**
 * @brief Roller energy balance (CPU). Needs the breaking dissipation and the radiation stresses of the current step (bulk).
 */
template <class T> void WaveRollerCPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int bw = XParam.blkwidth;
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		T delta = calcres(T(XParam.delta), XBlock.level[ib]);
		T ybo = T(XParam.yo + XBlock.yo[ib]);
		for (int iy = 0; iy < bw; iy++)
		{
			WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, ybo, iy);
			for (int ix = 0; ix < bw; ix++)
			{
				WaveRollerVelCell(ix, iy, ib, dt, XParam.halowidth, XParam.blkmemwidth, XWaveParam.nspec, XWaveParam.ndir, XWaveParam.specstride, T(XWaveParam.wavedepthmin), delta, wm, XWave.spec.sigma, XWave.spec.costh, XWave.spec.sinth, XWave.action.N, XWave.kin.k, XWave.medium.h, XWave.medium.u, XWave.medium.v, XWave.roller.cx, XWave.roller.cy);
			}
		}
	}
	fillHaloC(XParam, XBlock, XWave.roller.Er);
	fillHaloC(XParam, XBlock, XWave.roller.cx);
	fillHaloC(XParam, XBlock, XWave.roller.cy);
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		T delta = calcres(T(XParam.delta), XBlock.level[ib]);
		T ybo = T(XParam.yo + XBlock.yo[ib]);
		for (int iy = 0; iy < bw; iy++)
		{
			WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, ybo, iy);
			for (int ix = 0; ix < bw; ix++)
			{
				WaveRollerUpdateCell(ix, iy, ib, dt, XParam.halowidth, XParam.blkmemwidth, XWaveParam.specstride, T(XWaveParam.wavedepthmin), delta, wm, T(XParam.g), T(XWaveParam.rollerbeta), XWave.spec.sigma, XWave.kin.k, XWave.medium.h, XWave.dissip.Dbr, XWave.roller.Er, XWave.roller.cx, XWave.roller.cy, XWave.roller.Ern, XWave.roller.Dr);
			}
		}
	}
	for (int ibl = 0; ibl < XParam.nblk; ibl++)
	{
		int ib = XBlock.active[ibl];
		for (int iy = 0; iy < bw; iy++)
		{
			for (int ix = 0; ix < bw; ix++)
			{
				WaveRollerStressCell(memloc(XParam.halowidth, XParam.blkmemwidth, ix, iy, ib), XWaveParam.nspec, XWaveParam.ndir, XWaveParam.specstride, XWave.spec.costh, XWave.spec.sinth, XWave.action.N, XWave.roller.Ern, XWave.roller.Er, XWave.force.Sxx, XWave.force.Sxy, XWave.force.Syy);
			}
		}
	}
}
template void WaveRollerCPU<float>(Param XParam, WaveParam XWaveParam, float dt, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveRollerCPU<double>(Param XParam, WaveParam XWaveParam, double dt, BlockP<double> XBlock, WaveModel<double> XWave);


template <class T> __global__ void WaveRollerVelGPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib = XBlock.active[blockIdx.x];
	T delta = calcres(T(XParam.delta), XBlock.level[ib]);
	WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, T(XParam.yo + XBlock.yo[ib]), int(threadIdx.y));
	WaveRollerVelCell(int(threadIdx.x), int(threadIdx.y), ib, dt, XParam.halowidth, XParam.blkmemwidth, XWaveParam.nspec, XWaveParam.ndir, XWaveParam.specstride, T(XWaveParam.wavedepthmin), delta, wm, XWave.spec.sigma, XWave.spec.costh, XWave.spec.sinth, XWave.action.N, XWave.kin.k, XWave.medium.h, XWave.medium.u, XWave.medium.v, XWave.roller.cx, XWave.roller.cy);
}
template <class T> __global__ void WaveRollerUpdateGPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib = XBlock.active[blockIdx.x];
	T delta = calcres(T(XParam.delta), XBlock.level[ib]);
	WaveMetric<T> wm = WaveMetricCell(XParam.spherical, T(XParam.Radius), delta, T(XParam.yo + XBlock.yo[ib]), int(threadIdx.y));
	WaveRollerUpdateCell(int(threadIdx.x), int(threadIdx.y), ib, dt, XParam.halowidth, XParam.blkmemwidth, XWaveParam.specstride, T(XWaveParam.wavedepthmin), delta, wm, T(XParam.g), T(XWaveParam.rollerbeta), XWave.spec.sigma, XWave.kin.k, XWave.medium.h, XWave.dissip.Dbr, XWave.roller.Er, XWave.roller.cx, XWave.roller.cy, XWave.roller.Ern, XWave.roller.Dr);
}
template <class T> __global__ void WaveRollerStressGPU(Param XParam, WaveParam XWaveParam, BlockP<T> XBlock, WaveModel<T> XWave)
{
	int ib = XBlock.active[blockIdx.x];
	WaveRollerStressCell(memloc(XParam.halowidth, XParam.blkmemwidth, int(threadIdx.x), int(threadIdx.y), ib), XWaveParam.nspec, XWaveParam.ndir, XWaveParam.specstride, XWave.spec.costh, XWave.spec.sinth, XWave.action.N, XWave.roller.Ern, XWave.roller.Er, XWave.force.Sxx, XWave.force.Sxy, XWave.force.Syy);
}

/**
 * @brief Roller energy balance (GPU). See WaveRollerCPU.
 */
template <class T> void WaveRollerGPU(Param XParam, WaveParam XWaveParam, T dt, BlockP<T> XBlock, WaveModel<T> XWave)
{
	dim3 blockDim(XParam.blkwidth, XParam.blkwidth, 1);
	dim3 gridDim(XParam.nblk, 1, 1);
	WaveRollerVelGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, dt, XBlock, XWave);
	CUDA_CHECK(cudaGetLastError());
	fillHaloGPU(XParam, XBlock, XWave.roller.Er);
	fillHaloGPU(XParam, XBlock, XWave.roller.cx);
	fillHaloGPU(XParam, XBlock, XWave.roller.cy);
	WaveRollerUpdateGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, dt, XBlock, XWave);
	CUDA_CHECK(cudaGetLastError());
	WaveRollerStressGPU <<< gridDim, blockDim, 0 >>> (XParam, XWaveParam, XBlock, XWave);
	CUDA_CHECK(cudaGetLastError());
}
template void WaveRollerGPU<float>(Param XParam, WaveParam XWaveParam, float dt, BlockP<float> XBlock, WaveModel<float> XWave);
template void WaveRollerGPU<double>(Param XParam, WaveParam XWaveParam, double dt, BlockP<double> XBlock, WaveModel<double> XWave);
