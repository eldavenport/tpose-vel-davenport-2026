"""Table 1 (RMSD / correlation, TPOSE-Vel vs TPOSE-noVel) writer.

Notebooks (vel_time_series, mean_shear_prof, correlation) each call
update({(lon, var, metric): (noVel, Vel), ...}); values are merged into
table1_stats.json and Table1.txt is rewritten from everything stored so far.
lon in LONS, var in VARS, metric in ('rmsd', 'corr').
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = os.path.join(HERE, 'table1_stats.json')
OUT = os.path.join(HERE, 'Table1.txt')

LONS = ['170W', '140W', '110W']
VARS = {'u': 'Zonal Velocity (m/s)',
        'v': 'Meridional Velocity (m/s)',
        'dudz': 'Zonal Shear (s$^{-1}$)',
        'dvdz': 'Meridional Shear (s$^{-1}$)'}

HEADER = r"""\begin{table}[htbp]
\caption{RMSD and correlation comparison between TPOSE-Vel, TPOSE-noVel, and velocity observations at the three ADCP locations. The change between the TPOSE simulations, $\Delta$(T-Vel, T-noVel), is shown in the third and sixth columns. Negative RMSD delta values indicate decreased RMSD in TPOSE-Vel relative to TPOSE-noVel, and positive correlation delta indicates increased model-data correlation in TPOSE-Vel.}
\label{table:results}
\begin{center}
\begin{tabular}{lcccccc}
\hline\hline
 & \multicolumn{3}{c}{RMSD} & \multicolumn{3}{c}{Correlation} \\
 & TPOSE-noVel & TPOSE-Vel & $\Delta$(T-Vel, T-noVel) & TPOSE-noVel & TPOSE-Vel & $\Delta$(T-Vel, T-noVel) \\
 & (m/s or s$^{-1}$) & (m/s or s$^{-1}$) & (\% change) & (—) & (—) & (\% change) \\
\hline
"""
FOOTER = r"""\end{tabular}
\end{center}
\end{table}
"""


def _val(x, sci):
    if sci:  # shear: 2 significant figures, e.g. $7.9 \times 10^{-3}$
        e = math.floor(math.log10(abs(x)))
        m = round(x / 10**e, 1)
        if abs(m) >= 10:
            m, e = m / 10, e + 1
        return rf'${m:.1f} \times 10^{{{e}}}$'
    return f'{x:.2f}'


def _pct(new, old):
    p = round(100 * (new - old) / old)
    return f'$-${-p}' if p < 0 else f'{p}'


def _cells(pair, sci):
    if pair is None:
        return ['--'] * 3
    old, new = pair
    return [_val(old, sci), _val(new, sci), _pct(new, old)]


def render(stats):
    lines = [HEADER]
    for lon in LONS:
        lines.append(rf'\multicolumn{{7}}{{l}}{{\textit{{0$^{{\circ}}$N, {lon[:-1]}$^{{\circ}}$W}}}} \\' + '\n\\hline\n')
        for var, label in VARS.items():
            sci = var.startswith('d')
            row = (_cells(stats.get(f'{lon}/{var}/rmsd'), sci)
                   + _cells(stats.get(f'{lon}/{var}/corr'), False))
            lines.append(f'{label:<29} & ' + ' & '.join(row) + ' \\\\\n')
        lines.append('\\hline\n')
    lines.append(FOOTER)
    return ''.join(lines)


def update(new):
    """new: {(lon, var, metric): (noVel, Vel)}; numbers may be 0-d xarray/numpy."""
    stats = json.load(open(STATS)) if os.path.exists(STATS) else {}
    for (lon, var, metric), (old, vel) in new.items():
        assert lon in LONS and var in VARS and metric in ('rmsd', 'corr'), (lon, var, metric)
        stats[f'{lon}/{var}/{metric}'] = [float(old), float(vel)]
    with open(STATS, 'w') as f:
        json.dump(stats, f, indent=1, sort_keys=True)
    with open(OUT, 'w') as f:
        f.write(render(stats))
    print('wrote', OUT)


if __name__ == '__main__':  # self-check of formatting
    assert _val(7.923e-3, True) == r'$7.9 \times 10^{-3}$'
    assert _val(9.96e-3, True) == r'$1.0 \times 10^{-2}$'
    assert _pct(0.103, 0.279) == '$-$63' and _pct(0.97, 0.78) == '24'
    assert _val(0.2794, False) == '0.28'
    print(render({'170W/u/rmsd': [0.279, 0.103]}))
