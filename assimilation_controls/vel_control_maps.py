"""TPOSE-Vel control-adjustment maps (NOT differences): surface-forcing (atmos)
and initial-condition adjustments, as 4-variable x 4-season maps, in BOTH sigma
units (xx) and physical units (xx * sigma). Replaces the top-level figures

    rms_atmos_controls[.|_physical].png
    rms_initial_controls_map_300mAvg[.|_physical].png
    rms_initial_controls_map_signed_300mAvg[.|_physical].png

at assimilation_controls/ level. Subdirectory figures are left untouched.
Layout/cmaps/vlims match the original tpose_vel_controls.ipynb cells (pcolormesh)
so the sigma figures reproduce as before; physical versions are new.

Run: ~/miniforge3/envs/tpose/bin/python vel_control_maps.py
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find diff_triptychs

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cmocean
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from mitgcm_assim.ctrls import load_controls_and_sensitivities
import diff_triptychs as dt          # reuse VEL paths, GRID, tao moorings, sigma weights

OUTDIR = dt.HERE                      # assimilation_controls/ (top level)
GRID = dt.GRID
tao = dt.tao
HILITE = {(220, 0), (190, 0), (250, 0)}
PROJ = ccrs.PlateCarree(central_longitude=180)
ZTOP = slice(0, 39)                   # upper ~300 m

# sigma = 1/sqrt(weight). diff_triptychs.SIGMA covers atmos + theta/salt; add the
# velocity-IC weights (TAO-based, Vel only) that it doesn't carry.
_VW = '/home/edavenport/analysis/TPOSE6_VelocityAssim'


def _sig3(path):
    wt = np.fromfile(path, dtype='>f4').reshape((dt._NX, dt._NY, dt._NZ),
                                                order='F').transpose(2, 1, 0)
    return np.where(wt > 0, 1.0 / np.sqrt(wt), np.nan)


SIGMA = dict(dt.SIGMA)
SIGMA['xx_uvel'] = _sig3(f'{_VW}/TAO_uvel_wt_tp6.bin')
SIGMA['xx_vvel'] = _sig3(f'{_VW}/TAO_vvel_wt_tp6.bin')

UNITS = {'xx_theta': '$^\\circ$C', 'xx_salt': 'psu', 'xx_uvel': 'm/s', 'xx_vvel': 'm/s',
         'xx_precip': 'm/s', 'xx_uwind': 'm/s', 'xx_vwind': 'm/s', 'xx_swdown': 'W/m$^2$'}

ATMOS = {'xx_precip': ('Precip.', cmocean.cm.rain), 'xx_uwind': ('U Wind', cmocean.cm.speed),
         'xx_vwind': ('V Wind', cmocean.cm.speed), 'xx_swdown': ('Shortwave Rad.', cmocean.cm.solar)}
IC_SEQ = {'xx_theta': ('Initial T', cmocean.cm.thermal), 'xx_salt': ('Initial S', cmocean.cm.haline),
          'xx_uvel': ('Initial U', cmocean.cm.ice), 'xx_vvel': ('Initial V', cmocean.cm.ice)}
IC_BAL = {v: (lbl, cmocean.cm.balance) for v, (lbl, _) in IC_SEQ.items()}


def load():
    want = set(ATMOS) | set(IC_SEQ)
    out = {}
    for s, (d, it) in dt.VEL.items():                 # Sep/Nov/Jan/Mar diags runs
        ds = load_controls_and_sensitivities(d, GRID, it)
        out[s] = ds[[v for v in ds.data_vars if str(v) in want]]
    return out


def base(ds, var, physical):
    da = ds[var]
    return da.copy(data=da.values * SIGMA[var]) if physical else da


# reductions / colorbar limits (match the notebook)
def rms_time(da):  return np.sqrt((da ** 2).mean(dim='time'))
def rms_z(da):     return np.sqrt((da.isel(Z=ZTOP) ** 2).mean(dim='Z'))
def mean_z(da):    return da.isel(Z=ZTOP).mean(dim='Z')
def vlim_pos(ms):  return (0.0, max(float(np.nanpercentile(m.values, 98)) for m in ms))
def vlim_sym(ms):
    a = max(float(np.nanpercentile(m.values, 99)) for m in ms)   # signed 99th pct, as in cell 9
    return (-a, a)


def _grid_fig(datasets, variables, reduce_fn, vlim_fn, cbar_label, figsize, physical, out):
    maps = {var: {lab: reduce_fn(base(ds, var, physical)) for lab, ds in datasets.items()}
            for var in variables}
    vlims = {var: vlim_fn(list(maps[var].values())) for var in variables}
    nr, nc = len(variables), len(datasets)
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(nr, nc + 1, width_ratios=[1] * nc + [0.03], wspace=0.15, hspace=0.12)
    for row, (var, (title, cmap)) in enumerate(variables.items()):
        vmin, vmax = vlims[var]
        cax = fig.add_subplot(gs[row, nc])
        for col, (lab, m) in enumerate(maps[var].items()):
            ax = fig.add_subplot(gs[row, col], projection=PROJ)
            ax.set_aspect('auto')
            ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='black')
            ax.add_feature(cfeature.LAND, facecolor='lightgray', zorder=1)
            ax.set_extent([float(m.XC.min()), float(m.XC.max()), -17, 17], crs=ccrs.PlateCarree())
            im = m.plot(ax=ax, add_colorbar=False, cmap=cmap, vmin=vmin, vmax=vmax,
                        transform=ccrs.PlateCarree(), x='XC', y='YC')
            for lon, lat in tao:
                ax.plot(lon, lat, marker='o', color='red' if (lon, lat) in HILITE else 'white',
                        markersize=4, markeredgecolor='black', markeredgewidth=0.5,
                        transform=ccrs.PlateCarree(), zorder=5)
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray', alpha=0.5,
                              linestyle='--', crs=ccrs.PlateCarree())
            gl.left_labels = (col == 0)
            gl.right_labels = gl.top_labels = False
            gl.bottom_labels = (row == nr - 1)
            gl.xlabel_style = gl.ylabel_style = {'size': 12}
            ax.set_title(lab if row == 0 else '', fontsize=14, fontweight='bold')
            if col == 0:
                ax.text(0.02, 0.97, title, transform=ax.transAxes, fontsize=12, fontweight='bold',
                        va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                        alpha=1.0, edgecolor='gray', linewidth=0.5))
        fig.colorbar(im, cax=cax, label=cbar_label(var))
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print('wrote', out, flush=True)


if __name__ == '__main__':
    datasets = load()
    for physical in (False, True):
        uf = '_physical' if physical else ''
        rlab = (lambda var: f'RMS ({UNITS[var]})') if physical else (lambda var: 'RMS (units of $\\sigma$)')
        mlab = (lambda var: UNITS[var]) if physical else (lambda var: 'units of $\\sigma$')
        _grid_fig(datasets, ATMOS, rms_time, vlim_pos, rlab, (17, 9), physical,
                  f'{OUTDIR}/rms_atmos_controls{uf}.png')
        _grid_fig(datasets, IC_SEQ, rms_z, vlim_pos, rlab, (17, 10.5), physical,
                  f'{OUTDIR}/rms_initial_controls_map_300mAvg{uf}.png')
        _grid_fig(datasets, IC_BAL, mean_z, vlim_sym, mlab, (17, 10.5), physical,
                  f'{OUTDIR}/rms_initial_controls_map_signed_300mAvg{uf}.png')
