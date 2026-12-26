# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "numpy", "requests"]
# ///
# The simplest check of TIC 72896214 with public ZTF data: subtract the median of every series, fold with the period and epoch of the joint fit, where TESS dominates.
# uv run check_ztf.py               downloads the light curve from IRSA (no login)
# uv run check_ztf.py --local       uses data/ztf.csv.gz (neighbouring stars in it are dropped)
import io, sys
from pathlib import Path
import numpy as np, pandas as pd

P, T0 = 2.6787521, 2459745.01820          # days, BJD; ZTF gives HJD, the difference does not matter for a two-hour dip
RA, DEC = 274.33821, 14.50032
URL = (f'https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?POS=CIRCLE+{RA}+{DEC}+0.0006'
       '&BAD_CATFLAGS_MASK=32768&FORMAT=csv')
if '--local' in sys.argv:
    d = pd.read_csv(Path(__file__).resolve().parent / 'data' / 'ztf.csv.gz')
    pos = d.groupby('oid')[['ra', 'dec']].transform('median')
    d = d[np.hypot((pos.ra - RA) * np.cos(np.radians(DEC)), pos.dec - DEC) < 0.0006]
else:
    import requests
    r = requests.get(URL, timeout=180)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
d = d[d.catflags == 0].copy()
d['dm'] = d.mag - d.groupby('oid').mag.transform('median')
s = 1.4826 * np.median(np.abs(d.dm - d.dm.median()))
d = d[np.abs(d.dm) < 6 * s]
hours = lambda shift=0.: ((d.hjd - T0 - shift * P + P / 2) % P - P / 2) * 24
d['h'] = hours()
out = np.abs(d.h) > 1.5
ppt = lambda m: 1000 * (1 - 10 ** (-0.4 * m))

def depth(sel, ref):
    m, e = d.dm[sel].mean(), d.dm[ref].std() / np.sqrt(sel.sum())
    return ppt(m), 921 * e, m / e, int(sel.sum())

print(len(d), 'points in', d.oid.nunique(), 'series')
for name, k in [('g', d.filtercode == 'zg'), ('r', d.filtercode == 'zr'), ('all', d.filtercode != '')]:
    print('%-4s dip %.1f ± %.1f ppt, %.1f sigma, %d points inside' % ((name,) + depth(k & (np.abs(d.h) < .75), k & out)))
z = np.array([depth((np.abs(hours(i / 60)) < .75) & out, out)[2] for i in range(2, 59)])
print('57 false phases: scatter %.2f sigma, the deepest %.1f sigma' % (z.std(), z.max()))
print('\nhours   change, ppt')
for x in np.arange(-6, 6, .75):
    j = (d.h >= x) & (d.h < x + .75)
    v = -ppt(d.dm[j].mean())
    print('%+5.1f  %6.1f ± %.1f  %s' % (x + .375, v, 921 * d.dm[out].std() / np.sqrt(j.sum()), '#' * int(max(0, -v))))
