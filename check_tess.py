# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "numpy", "astropy"]
# ///
# Looks for the signal in the TESS light curve without being told the period: a box search (BLS) in each sector on its own.
# uv run check_tess.py
from pathlib import Path
import numpy as np, pandas as pd
from astropy.timeseries import BoxLeastSquares

D = pd.read_csv(Path(__file__).resolve().parent / 'data' / 'tess_lightcurve.csv.gz')
mad = lambda a: 1.4826 * np.median(np.abs(a - np.median(a)))
periods = np.exp(np.linspace(np.log(1), np.log(9), 40000))
print('sector  period, d   depth, %   S/N')
for sector, d in D.groupby('sector'):
    d = d[d.background < d.background.median() + 8 * mad(d.background) + 40]
    b = np.floor(d.btjd_tdb * 48)                                        # half-hour bins
    g = d.groupby(b).agg(t=('btjd_tdb', 'mean'), f=('flux', 'median'))
    trend = np.array([np.median(g.f[np.abs(g.t - x) < .6]) for x in g.t])  # slow changes of the star, window 1.2 d
    y = g.f.values / trend - 1
    ok = y < 4 * mad(y)
    r = BoxLeastSquares(g.t.values[ok], y[ok], np.full(ok.sum(), mad(y))).power(periods, [.0625, .0833, .1042], objective='snr')
    i = int(np.argmax(r.power))
    print('%4d   %9.4f   %7.2f   %5.1f' % (sector, r.period[i], 100 * r.depth[i], r.depth_snr[i]))
print('\nThe joint fit of all sectors with ZTF and Gaia gives 2.6787521 d.')
