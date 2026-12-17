#!/usr/bin/env python
"""
wave_shoaling_refraction.py: wave model shoaling and refraction, BG_Flood vs linear theory
==========================================================================================

    python wave_shoaling_refraction.py --bgflood /path/to/BG_Flood
    python wave_shoaling_refraction.py --bgflood ./BG_Flood --workdir runs --outdir figures --gpu 0

The script builds two cases on a planar slope (20 m to 3 m depth over 1280 m),
runs them with the implicit (wavemodel = 1) and the explicit (wavemodel = 2)
spectral engines and compares the steady state with linear wave theory:

  1. Shoaling: waves at normal incidence. Conservation of the energy flux gives
         H / H0 = sqrt(cg0 / cg)
  2. Refraction: waves at 30 degrees. The wave direction follows Snell's law
         sin(theta) / c = sin(theta0) / c0
     and the wave height includes the refraction coefficient
         H / H0 = sqrt(cg0 cos(theta0) / (cg cos(theta)))

A single frequency (T = 8 s) and a narrow directional spreading (2 deg) are
used so the model is comparable with the monochromatic theory.

Outputs (in --outdir):
  Wave_shoaling.png     Hs vs cross-shore distance (and depth profile)
  Wave_refraction.png   wave direction and Hs vs distance, and Hs map

Requirements: numpy, netCDF4, matplotlib
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
import netCDF4
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

G = 9.81

# Colors (categorical slots 1 and 2, validated for colour vision deficiency; marker shapes add a second encoding)
C_IMPLICIT = "#257de0"
C_EXPLICIT = "#f47230"
C_THEORY = "#191919"
C_GRID = "#e5e5e5"
C_TEXT2 = "#666666"


# ---------------------------------------------------------------------------
# Linear wave theory
# ---------------------------------------------------------------------------
def wavenumber(sig, h):
    """Dispersion relation sig^2 = g k tanh(k h) (Newton)."""
    k = sig * sig / G / math.sqrt(math.tanh(sig * sig * h / G))
    for _ in range(50):
        t = math.tanh(k * h)
        f = G * k * t - sig * sig
        df = G * t + G * k * h * (1.0 - t * t)
        k -= f / df
    return k


def celerities(sig, h):
    k = wavenumber(sig, h)
    c = sig / k
    n = 0.5 * (1.0 + 2.0 * k * h / math.sinh(2.0 * k * h))
    return c, n * c


# ---------------------------------------------------------------------------
# Model runs
# ---------------------------------------------------------------------------
def write_bathy(fname, x, y, z):
    with netCDF4.Dataset(fname, "w") as d:
        d.createDimension("x", len(x))
        d.createDimension("y", len(y))
        d.createVariable("x", "f8", ("x",))[:] = x
        d.createVariable("y", "f8", ("y",))[:] = y
        d.createVariable("z", "f4", ("y", "x"))[:] = z


def run_case(exe, wd, params):
    os.makedirs(wd, exist_ok=True)
    out = os.path.join(wd, "out.nc")
    if os.path.exists(out):
        os.remove(out)  # BG_Flood does not overwrite an existing output file
    with open(os.path.join(wd, "BG_param.txt"), "w") as f:
        f.write(params)
    r = subprocess.run([exe, "BG_param.txt"], cwd=wd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        print(r.stdout[-3000:])
        sys.exit("BG_Flood failed in " + wd)
    with netCDF4.Dataset(out) as d:
        res = {v[:-3]: np.array(d[v][-1]) for v in d.variables if v.endswith("_P0") and d[v].ndim == 3}
        res["x"] = np.array(d["xx_P0"][:])
        res["y"] = np.array(d["yy_P0"][:])
    return res


def setup_slope(wd, nx, ny, dx, hfun, Hs, Tp, Dir, Dspr):
    os.makedirs(wd, exist_ok=True)
    x = dx / 2 + dx * np.arange(nx)
    y = dx / 2 + dx * np.arange(ny)
    write_bathy(os.path.join(wd, "bathy.nc"), x, y, np.tile(-hfun(x), (ny, 1)))
    with open(os.path.join(wd, "waves.txt"), "w") as f:
        f.write("0.0 %g %g %g %g\n" % (Hs, Tp, Dir, Dspr))


def engine_params(engine, endtime_explicit):
    if engine == 1:
        return "wavemodel = 1\ndtcouple = 600\nendtime = 600\noutputtimestep = 600\n"
    return "wavemodel = 2\nendtime = %g\noutputtimestep = %g\n" % (endtime_explicit, endtime_explicit)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def style(ax):
    ax.grid(True, color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(C_TEXT2)
    ax.tick_params(colors=C_TEXT2)


def plot_model(ax, x, v, engine, every=2):
    if engine == 1:
        ax.plot(x[::every], v[::every], "o", ms=6, color=C_IMPLICIT, markeredgecolor="white", markeredgewidth=1.0, label="Implicit (wavemodel = 1)")
    else:
        ax.plot(x[1::every], v[1::every], "s", ms=6, color=C_EXPLICIT, markeredgecolor="white", markeredgewidth=1.0, label="Explicit (wavemodel = 2)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bgflood", required=True, help="path to the BG_Flood executable")
    p.add_argument("--workdir", default="wave_validation_runs", help="directory for the model runs")
    p.add_argument("--outdir", default=".", help="directory for the figures")
    p.add_argument("--gpu", type=int, default=-1, help="GPU device (-1: CPU)")
    a = p.parse_args()
    exe = os.path.abspath(a.bgflood)
    os.makedirs(a.outdir, exist_ok=True)

    T, H0 = 8.0, 1.0
    sig = 2.0 * math.pi / T
    nx, dx = 64, 20.0
    L = nx * dx
    hfun = lambda xx: 20.0 - 17.0 * np.asarray(xx) / L
    common = ("topo = bathy.nc?z\ngpudevice = %d\nzsinit = 0.0\nflowmodel = false\n"
              "nfreq = 1\nfmin = %g\nwaveleft = waves.txt,2\nwaveaoibnd = 1\n"
              "breaking = 0\nwavefriction = 0\nwhitecapping = 0\noutfile = out.nc\noutvars = Hs,Dir\n") % (a.gpu, 1.0 / T)

    xt = np.linspace(0.0, L, 400)
    c0, cg0 = celerities(sig, hfun(0.0))

    # -----------------------------------------------------------------------
    # 1. Shoaling
    # -----------------------------------------------------------------------
    ny = 16
    res = {}
    for engine in (1, 2):
        wd = os.path.join(a.workdir, "shoaling_wm%d" % engine)
        setup_slope(wd, nx, ny, dx, hfun, H0, T, 270.0, 2.0)
        print("Shoaling, wavemodel = %d ..." % engine)
        res[engine] = run_case(exe, wd, common + "ndir = 36\n" + engine_params(engine, 400.0))

    Hth = np.array([H0 * math.sqrt(cg0 / celerities(sig, h)[1]) for h in hfun(xt)])
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(xt, Hth, "-", color=C_THEORY, lw=2, label="Linear theory")
    for engine in (1, 2):
        r = res[engine]
        plot_model(ax, r["x"], r["Hs"][ny // 2], engine)
    ax.set_ylabel("Hs (m)")
    ax.set_title("Shoaling at normal incidence (T = %g s, H0 = %g m)" % (T, H0), loc="left")
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    axb.fill_between(xt, -hfun(xt), -22, color="#d9d9d9")
    axb.plot(xt, -hfun(xt), color=C_TEXT2, lw=1.5)
    axb.axhline(0.0, color=C_IMPLICIT, lw=1, alpha=0.5)
    axb.set_ylim(-21, 1)
    axb.set_ylabel("Bed (m)")
    axb.set_xlabel("Distance from the wave boundary (m)")
    style(axb)
    fig.tight_layout()
    f1 = os.path.join(a.outdir, "Wave_shoaling.png")
    fig.savefig(f1, dpi=150)
    plt.close(fig)

    for engine in (1, 2):
        r = res[engine]
        Hm = r["Hs"][ny // 2]
        Ha = np.array([H0 * math.sqrt(cg0 / celerities(sig, h)[1]) for h in hfun(r["x"])])
        print("  wavemodel = %d: max |Hs model / theory - 1| = %.2f %%" % (engine, 100 * np.max(np.abs(Hm / Ha - 1))))

    # -----------------------------------------------------------------------
    # 2. Refraction
    # -----------------------------------------------------------------------
    th0 = 30.0
    ny = 64
    res = {}
    for engine in (1, 2):
        wd = os.path.join(a.workdir, "refraction_wm%d" % engine)
        setup_slope(wd, nx, ny, dx, hfun, H0, T, 270.0 - th0, 2.0)
        print("Refraction, wavemodel = %d ..." % engine)
        res[engine] = run_case(exe, wd, common + "ndir = 72\n" + engine_params(engine, 600.0))

    def theory(h):
        c, cg = celerities(sig, h)
        th = math.asin(math.sin(math.radians(th0)) * c / c0)
        return math.degrees(th), H0 * math.sqrt(cg0 * math.cos(math.radians(th0)) / (cg * math.cos(th)))

    tt = np.array([theory(h) for h in hfun(xt)])
    jrow = int(0.75 * ny)  # a row away from the lateral boundaries, downwave of the left corner
    fig = plt.figure(figsize=(12, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
    axd = fig.add_subplot(gs[0, 0])
    axh = fig.add_subplot(gs[1, 0], sharex=axd)
    axm = fig.add_subplot(gs[:, 1])

    axd.plot(xt, tt[:, 0], "-", color=C_THEORY, lw=2, label="Snell's law")
    axh.plot(xt, tt[:, 1], "-", color=C_THEORY, lw=2, label="Linear theory")
    for engine in (1, 2):
        r = res[engine]
        plot_model(axd, r["x"], 270.0 - r["Dir"][jrow], engine)
        plot_model(axh, r["x"], r["Hs"][jrow], engine)
    axd.set_ylabel("Wave direction from shore normal (deg)")
    axd.set_title("Refraction on a planar slope (T = %g s, %g deg incidence)" % (T, th0), loc="left")
    axd.legend(frameon=False, loc="upper right")
    axh.set_ylabel("Hs (m)")
    axh.set_xlabel("Distance from the wave boundary (m)")
    axh.legend(frameon=False, loc="upper left")
    style(axd)
    style(axh)

    r = res[1]
    X, Y = np.meshgrid(r["x"], r["y"])
    pc = axm.pcolormesh(X, Y, r["Hs"], cmap="Blues", vmin=0.8, vmax=1.2, shading="auto")
    s = 6
    th = np.radians(270.0 - r["Dir"])
    axm.quiver(X[s // 2::s, s // 2::s], Y[s // 2::s, s // 2::s], np.cos(th)[s // 2::s, s // 2::s], np.sin(th)[s // 2::s, s // 2::s],
               color=C_THEORY, scale=25, width=0.004)
    axm.axhline(r["y"][jrow], color=C_EXPLICIT, lw=1, ls="--")
    axm.text(r["x"][2], r["y"][jrow] + 15, "profile", color=C_TEXT2, fontsize=9)
    axm.set_aspect("equal")
    axm.set_xlabel("x (m)")
    axm.set_ylabel("y (m)")
    axm.set_title("Hs and mean direction (implicit)", loc="left")
    cb = fig.colorbar(pc, ax=axm, shrink=0.8)
    cb.set_label("Hs (m)")
    fig.tight_layout()
    f2 = os.path.join(a.outdir, "Wave_refraction.png")
    fig.savefig(f2, dpi=150)
    plt.close(fig)

    for engine in (1, 2):
        r = res[engine]
        ta = np.array([theory(h) for h in hfun(r["x"])])
        print("  wavemodel = %d: max |direction error| = %.2f deg, max |Hs model / theory - 1| = %.2f %%"
              % (engine, np.max(np.abs(270.0 - r["Dir"][jrow] - ta[:, 0])), 100 * np.max(np.abs(r["Hs"][jrow] / ta[:, 1] - 1))))
    print("Figures: %s, %s" % (f1, f2))


if __name__ == "__main__":
    main()
