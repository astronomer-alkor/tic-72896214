# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "astropy"]
# ///
# Five figures for checking TIC 72896214 by eye. Run: uv run figures.py [figure numbers, e.g. 135]
# Input: TESS pixel cutouts (data/cutouts), PRF photometry made from them (data/tess_lightcurve.csv.gz), ZTF curves (data/ztf.csv.gz). Two real false alarms are shown for comparison (data/false_alarms).
import sys, warnings; warnings.simplefilter('ignore')
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from astropy.wcs import WCS
H = Path(__file__).resolve().parent; DA = H/'data'; O = H/'figures'; FA = DA/'false_alarms'; O.mkdir(exist_ok=True)
P, T0, DUR = 2.6787521, 2745.01820, 2.114
PC, TC, DC = 2.0524736, 1766.19135, 5.06            # false alarm 1: a neighbour 29″ away is the one that dims
PE, TE, DE = 1.6703081, 1712.96313, 2.3             # false alarm 2: TIC 352913458, an eclipsing binary with two unequal dips
YEAR = {26: 'June 2020', 40: 'July 2021', 53: 'June 2022', 80: 'July 2024'}
BAD = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 4096
BL, OR, SEC, GRID, AQ = '#257de0', '#f47230', '#666666', '#e7e7e7', '#00a184'
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial'], 'font.size': 14, 'axes.edgecolor': '#c2c2c2', 'xtick.color': SEC, 'ytick.color': SEC, 'axes.labelcolor': SEC,
                     'text.color': '#191919', 'axes.spines.top': False, 'axes.spines.right': False, 'xtick.major.size': 0, 'ytick.major.size': 0, 'figure.facecolor': 'white'})
CM = matplotlib.colormaps['Blues_r'].copy(); CM.set_bad('#f6e3d3')
fold = lambda t, p, t0: ((t - t0)/p - np.round((t - t0)/p))*p*24
num = lambda v, _=None: '0' if abs(v) < 1e-9 else f'{v:+g}'.replace('-', '−')
mad = lambda a: 1.4826*np.nanmedian(np.abs(a - np.nanmedian(a)))
def fig(title, sub, foot):
    f = plt.figure(figsize=(16, 9), dpi=120); f.text(.045, .965, title, fontsize=23, fontweight='bold', va='top'); f.text(.045, .905, sub, fontsize=14.5, color=SEC, va='top', linespacing=1.35); f.text(.045, .02, foot, fontsize=12, color=SEC, va='bottom', linespacing=1.35); return f
def name(a, t, s='', y=1.03):
    b = a.get_position(); a.figure.text(b.x0, b.y1 + (.034 if s else .01), t, fontsize=15, fontweight='bold', va='bottom')
    if s: a.figure.text(b.x0, b.y1 + .01, s, fontsize=12.5, color=SEC, va='bottom')
def bins(x, y, w, h, lo, hi):
    e = np.arange(lo, hi + h/2, h); i = np.digitize(x, e) - 1; q = (i >= 0) & (i < len(e) - 1) & np.isfinite(y); n = len(e) - 1
    W = np.bincount(i[q], w[q], n); W[W == 0] = np.nan; return e[:-1] + h/2, np.bincount(i[q], (w*y)[q], n)/W, W**-.5
def smooth(t, f, out, win=.9):
    # slow changes of the star: running median over the points OUTSIDE the expected dip
    g = np.arange(t[0], t[-1] + .1, .1); to, fo = t[out], f[out]; m = np.array([np.median(fo[np.abs(to - v) < win/2]) if (np.abs(to - v) < win/2).sum() > 6 else np.nan for v in g]); q = np.isfinite(m)
    near = np.min(np.abs(t[:, None] - g[q][None]), 1) < .15; return np.where(near, f/np.interp(t, g[q], m[q]) - 1, np.nan)
def star():
    D = pd.read_csv(DA/'tess_lightcurve.csv.gz').rename(columns=dict(btjd_tdb='t', flux='f', background='bg', sector='sec')); R = []
    for s, d in D.groupby('sec'):
        d = d.sort_values('t'); d = d[d.bg < np.median(d.bg) + 8*mad(d.bg) + 40]; h = fold(d.t.values, P, T0); r = smooth(d.t.values, d.f.values, np.abs(h) > DUR/2*1.25)*100; sg = mad(r)
        # outliers are removed only outside the dip, otherwise its deepest points are lost
        k = np.isfinite(r) & ((np.abs(r) < 6*sg) | (np.abs(h) < DUR/2*1.25)); R.append(pd.DataFrame(dict(sec=s, t=d.t.values[k], pct=r[k], h=h[k], w=1/sg**2, n=np.round((d.t.values[k] - T0)/P).astype(int))))
    return pd.concat(R, ignore_index=True)
D = star()

def f1():
    f = fig('1. The light curve before any folding', 'TIC 72896214, four TESS sectors. Each point is a one-hour mean, the vertical axis is the change of brightness in percent.\nArrows mark where a dip should be for a period of 2.6788 days. Blue points fall at those moments',
            'Slow changes of the star itself, longer than a day, are removed. Grey arrow: no data at that moment. Gaps: downlink breaks and frames with scattered light.'); T = []
    for j, (s, d) in enumerate(D.groupby('sec')):
        a = f.add_axes([.145, .688 - j*.187, .825, .145]); t0 = np.floor(d.t.min()); b = np.floor(d.t*24); g = d.groupby(b).agg(t=('t', 'mean'), y=('pct', 'mean'), n=('t', 'size')); g = g[g.n >= .4*g.n.max()]; ins = np.abs(fold(g.t.values, P, T0)) < .85
        a.plot(g.t - t0, g.y, 'o', ms=3.4, color='#9aa7b5', mew=0); a.plot(g.t[ins] - t0, g.y[ins], 'o', ms=6.5, color=BL, mew=0); a.set(xlim=(-.3, 29.3), ylim=(-3.6, 2.4)); a.axhline(0, color=GRID, lw=1, zorder=0); a.axhline(-2, color=GRID, lw=1, zorder=0); a.set_yticks([-2, 0, 2]); a.yaxis.set_major_formatter(num)
        for n in range(int(np.ceil((d.t.min() - T0)/P)), int((d.t.max() - T0)/P) + 1):
            x = T0 + n*P - t0; has = (np.abs(g.t[ins] - T0 - n*P) < .05).any(); a.annotate('', (x, -2.75), (x, -3.6), arrowprops=dict(arrowstyle='-|>', color=OR if has else '#cccccc', lw=1.6))
        a.text(-.1/.825, .72, f'Sector {s}', transform=a.transAxes, fontsize=14, fontweight='bold'); a.text(-.1/.825, .5, YEAR[s], transform=a.transAxes, fontsize=12, color=SEC); g['sector'] = s; g['inside'] = ins; T.append(g)
        if j == 3: a.set_xlabel('Days from the start of the sector')
    f.savefig(O/'1_light_curve.png'); pd.concat(T).rename(columns=dict(t='btjd', y='percent'))[['sector', 'btjd', 'percent', 'inside']].round(5).to_csv(O/'1_light_curve.csv', index=False)

def f2():
    f = fig('2. Every transit on its own', 'Each row is one orbit, 37 transits from 2020 to 2024. The darker the cell, the fainter the star at that moment',
            'One cell is half an hour. Beige cells: no data. The period, 2.6788 days, is the same for all rows. On the right is another part of the same light curve.'); empty = P*.25
    for j, (p, t, s) in enumerate([(0., 'When the dip should happen', 'a dark column in every row'), (empty, 'The same star a quarter of an orbit later', 'no dip here, only noise')]):
        a = f.add_axes([.075 + j*.44, .13, .40, .66]); h = fold(D.t.values, P, T0 + p); n = np.round((D.t.values - T0 - p)/P).astype(int); rows = [m for m in np.unique(n) if (np.abs(h[n == m]) < 1).sum() >= 2]; M = np.array([bins(h[n == m], D.pct.values[n == m], D.w.values[n == m], .5, -8.25, 8.25)[1] for m in rows]); x = np.arange(-8, 8.1, .5)
        im = a.imshow(M, aspect='auto', cmap=CM, vmin=-2.4, vmax=.6, extent=(-8.25, 8.25, len(rows), 0), interpolation='nearest'); name(a, t, s, 1.015); a.set_xticks([-6, -3, 0, 3, 6]); a.xaxis.set_major_formatter(num); a.set_xlabel('Hours from the predicted middle of the dip' if j == 0 else 'Hours from the chosen moment'); a.set_yticks([]); print('river', p, len(rows))
        sec = np.array([D.sec.values[n == m][0] for m in rows])
        for q in np.unique(sec):
            i = np.where(sec == q)[0]; a.axhline(i[0], color=OR, lw=1.2) if i[0] else None
            if j == 0: a.text(-.012, 1 - (i.mean() + .5)/len(rows), f'S{q}\n{YEAR[q][-4:]}', transform=a.transAxes, ha='right', va='center', fontsize=12.5, color=SEC)
        if j == 0: pd.DataFrame(M, index=[f'S{a_} n={b_}' for a_, b_ in zip(sec, rows)], columns=x).round(3).to_csv(O/'2_all_transits.csv')
    c = f.add_axes([.932, .13, .012, .66]); b = f.colorbar(im, cax=c, ticks=[-2, -1, 0]); b.ax.yaxis.set_major_formatter(num); b.outline.set_visible(False); c.set_title('%', fontsize=12, color=SEC); f.savefig(O/'2_all_transits.png')

def eb():
    E = pd.read_csv(FA/'E.csv').dropna(); R = []
    for s, d in E.groupby('sec'):
        d = d.sort_values('t'); h = fold(d.t.values, PE, TE); h2 = fold(d.t.values, PE, TE + PE/2); r = smooth(d.t.values, d.f.values, (np.abs(h) > DE/2*1.25) & (np.abs(h2) > DE/2*1.25))*100; sg = mad(r[np.abs(h) > 2]); k = np.isfinite(r) & (r < 5*sg) & (r > -14) & ((r > -6*sg) | (np.abs(h) < DE/2*1.25) | (np.abs(h2) < DE/2*1.25)); R.append(pd.DataFrame(dict(t=d.t.values[k], pct=r[k], w=1/sg**2)))
    return pd.concat(R)

def f3():
    f = fig('3. Could it be two stars eclipsing each other?', 'In an eclipsing binary neighbouring dips can differ, and there can be a second, weaker dip halfway between them, when the hot star covers the faint one',
            'Each point is a half-hour mean. Bottom: TIC 352913458 from the same search. Its odd and even dips are almost equal, but the second dip gives it away. Same scale on the right.'); T = []
    for j, (d, p, t0, du, nm) in enumerate([(D, P, T0, DUR, 'TIC 72896214, the candidate'), (eb(), PE, TE, DE, 'False alarm: an eclipsing binary')]):
        n = np.round((d.t.values - t0)/p).astype(int); h = fold(d.t.values, p, t0); y0 = .535 - j*.4
        a = f.add_axes([.075, y0, .40, .265]); name(a, nm, 'the dip itself, even and odd transits separately')
        for od, c, l, dx in ((0, BL, 'even', -.05), (1, AQ, 'odd', .05)):
            q = n % 2 == od; x, y, e = bins(h[q], d.pct.values[q], d.w.values[q], .5, -5.25, 5.25); a.errorbar(x + dx, y, e, fmt='o' if od == 0 else 's', ms=7, color=c, mec='white', mew=1, elinewidth=1.4, label=l); T += [(nm, l, *v) for v in zip(x, y, e)]
        a.legend(frameon=False, loc='lower right', fontsize=13); a.set(xlim=(-5.3, 5.3), ylim=((-2.9, .7) if j == 0 else (-8.6, 1.6)), ylabel='Brightness, %')
        a2 = f.add_axes([.555, y0, .415, .265]); name(a2, 'Exactly halfway between the dips', 'the companion is behind the star, its light would be missing' if j == 0 else 'there is a second dip: the companion shines, so it is a star')
        x, y, e = bins(fold(d.t.values, p, t0 + p/2), d.pct.values, d.w.values, .5, -5.25, 5.25); a2.errorbar(x, y, e, fmt='o', ms=7, color=BL, mec='white', mew=1, elinewidth=1.4); a2.set(xlim=(-5.3, 5.3), ylim=(-1.15, .55)); a2.set_yticks([-1, -.5, 0, .5]); T += [(nm, 'halfway', *v) for v in zip(x, y, e)]
        for b in (a, a2): b.axhline(0, color='#c2c2c2', lw=1, zorder=0); b.axvspan(-du/2, du/2, color=OR, alpha=.09, lw=0); b.xaxis.set_major_formatter(num); b.yaxis.set_major_formatter(num); b.set_xticks([-4, -2, 0, 2, 4])
        if j: a.set_xlabel('Hours from the middle of the dip'); a2.set_xlabel('Hours from the point halfway between dips')
    f.savefig(O/'3_two_stars.png'); pd.DataFrame(T, columns=['object', 'set', 'hours', 'percent', 'err']).round(4).to_csv(O/'3_two_stars.csv', index=False)

def diff(file, ra, dec, p, t0, du, marks):
    # frames before and after the dip minus frames during it, transit by transit, with no model and no photometry
    z = np.load(file); x = z['x'].astype(float); t = z['t']; ok = ((z['q'].astype(int) & BAD) == 0) & np.isfinite(t) & np.isfinite(x).all((1, 2)) & (x.sum((1, 2)) > 0); x, t = x[ok], t[ok]; bg = np.median(x.reshape(len(x), -1), 1); k = bg < np.median(bg) + 6*mad(bg) + 30; x, t = x[k], t[k]
    h = fold(t, p, t0); n = np.round((t - t0)/p).astype(int); L = []; W_ = []
    for m in np.unique(n):
        i = (n == m) & (np.abs(h) < du*.36); a, b = [(n == m) & (s*h > du/2 + .3) & (s*h < du/2 + 3) for s in (-1, 1)]
        if i.sum() >= .5*du*.72/(np.median(np.diff(t))*24) and a.sum() > 2 and b.sum() > 2: dd = (x[a].mean(0) + x[b].mean(0))/2 - x[i].mean(0); L.append(dd - np.median(dd)); W_.append(i.sum())
    A = np.average(L, 0, weights=W_); w = WCS(fits.Header.fromstring(str(z['hdr']))); xy = [w.all_world2pix([[r_, d_]], 0)[0] - [int(z['x0']), int(z['y0'])] for r_, d_ in [(ra, dec)] + marks]; return np.median(x, 0), A, xy, len(L)

def f4():
    f = fig('4. Which star dims?', 'Frames taken during the dip are subtracted from frames before and after it. The blue spot is where the light went missing',
            'One cell is a TESS pixel, 21″. Straight from the TESS frames, without the photometry used elsewhere. Bottom: a false alarm from the same search. The dip was first\nassigned to the star under the cross, but the neighbour 29″ away is the one that dims. A star on the border of two pixels gives a spot in both.'); RA, DE_ = 274.33820611, 14.50032142; T = []
    def show(a, A, xy, ttl, s, c=None):
        cx, cy = np.round(xy[0]).astype(int); r = 4; a.imshow(A/np.nanmax(A[cy-r:cy+r+1, cx-r:cx+r+1]), cmap='Blues', vmin=-.12, vmax=1, origin='lower'); a.set(xlim=(cx - r - .5, cx + r + .5), ylim=(cy - r - .5, cy + r + .5)); a.set_xticks([]); a.set_yticks([]); [q.set_visible(True) for q in a.spines.values()]; a.plot(*xy[0], '+', ms=24, mew=3.2, color=OR)
        if len(xy) > 1: a.plot(*xy[1], 'o', ms=30, mfc='none', mec=AQ, mew=3)
        a.text(0, 1.10, ttl, transform=a.transAxes, fontsize=14.5, fontweight='bold', va='bottom'); a.text(0, 1.025, s, transform=a.transAxes, fontsize=12.5, color=SEC, va='bottom')
    s_ = .30*9/16
    for j, s in enumerate((26, 40, 53, 80)):
        M, A, xy, n = diff(DA/f'cutouts/sector_{s}.npz', RA, DE_, P, T0, DUR, []); show(f.add_axes([.045 + j*.205, .505, s_, .30]), A, xy, f'The candidate, sector {s}', f'{YEAR[s]}, transits: {n}'); print('difference', s, n, 'peak', np.unravel_index(np.argmax(A[2:-2, 2:-2]), A[2:-2, 2:-2].shape), xy[0] - 2); T += [(f'S{s}', y, x, A[y, x], M[y, x]) for y in range(13) for x in range(13)]
    for j, s in enumerate((17, 57)):
        M, A, xy, n = diff(FA/f'C_{s}.npz', 22.21213144, 34.25045409, PC, TC, DC, [(22.21213144 - 4.849/3600/np.cos(np.radians(34.25)), 34.25045409 + 28.725/3600)]); show(f.add_axes([.045 + j*.205, .095, s_, .30]), A, xy, f'False alarm, sector {s}', f'transits: {n}'); print('false alarm', s, n, xy); T += [(f'false alarm S{s}', y, x, A[y, x], M[y, x]) for y in range(13) for x in range(13)]
    for y, m, c, tx in ((.30, '+', OR, 'the star the dip was assigned to'), (.245, 'o', AQ, 'the neighbour that really dims')): f.add_artist(plt.Line2D([.48], [y], marker=m, ms=17, mew=3, color=c, mfc='none', lw=0)); f.text(.50, y, tx, fontsize=14.5, va='center')
    f.text(.472, .185, 'The candidate has the spot under the cross in every sector.\nIn the false alarm the darkest pixel is under the ring, next to the cross.', fontsize=14.5, color=SEC, va='top', linespacing=1.4)
    f.savefig(O/'4_which_star.png'); pd.DataFrame(T, columns=['image', 'row', 'col', 'lost_light', 'mean_frame']).round(3).to_csv(O/'4_which_star.csv', index=False)

def f5():
    f = fig('5. The same from the ground', 'The ZTF survey at Palomar Observatory separates stars 2″ apart. Here every star has its own light curve',
            'Filters g and r together, each point is a 45-minute mean of all observations from 2018 to 2025. The period and epoch come from the joint fit, where TESS dominates.'); Z = pd.read_csv(DA/'ztf.csv.gz'); Z = Z[Z.catflags == 0]; c = np.cos(np.radians(14.5)); T = []
    def one(x, y):
        m = Z.groupby('oid').agg(r=('ra', 'median'), d=('dec', 'median')); o = m.index[np.hypot((m.r - 274.33821)*c*3600 - x, (m.d - 14.50032)*3600 - y) < 1]; d = Z[Z.oid.isin(o) & Z.filtercode.isin(['zg', 'zr'])].copy(); d['y'] = (10**(-.4*(d.mag - d.groupby('oid').mag.transform('median'))) - 1)*100; d['w'] = 1/d.groupby('oid').y.transform(mad)**2; h = fold(d.hjd.values - 2457000, P, T0); k = (np.abs(d.y)*d.w**.5 < 5) | (np.abs(h) < DUR/2); d = d[k]; return h[k], d.y.values, d.w.values
    def fromlog(n): d = pd.read_csv(FA/n); d = d[d.band.isin(['zg', 'zr'])]; y = d.dflux_ppt.values/10; w = 100/d.err_ppt.values**2; h = fold(d.bjd_tdb_minus_2457000.values, PC, TC); k = (np.abs(y - np.median(y))*w**.5 < 6) | (np.abs(h) < DC/2); return h[k], y[k], w[k]
    G = [(one(0, 0), DUR, (-3.2, 1.6), 'The candidate', 'dims by 2% at the same moments as in TESS'), (one(14.52, -11.41), DUR, (-3.2, 1.6), 'Its neighbour 18″ away', 'does not dim. To fake the signal it would have to dim by about 17%'), (fromlog('ztf_fold_C.csv'), DC, (-8, 2.6), 'False alarm: the star under the cross', 'does not dim'), (fromlog('ztf_fold_C_neighbour_317272605705829376.csv'), DC, (-8, 2.6), 'False alarm: its neighbour 29″ away', 'this is the one that dims')]
    for j, ((h, y, w), du, yl, t, s) in enumerate(G):
        a = f.add_axes([.075 + (j % 2)*.475, .535 - (j//2)*.4, .42, .265]); name(a, t, s); x, v, e = bins(h, y, w, .75, -7.125, 7.125); o = np.abs(x) > du/2 + .4; e = e*max(1, np.sqrt(np.nanmean(((v - np.average(v[o], weights=1/e[o]**2))/e)[o]**2))); v = v - np.average(v[o], weights=1/e[o]**2)
        a.errorbar(x, v, e, fmt='o', ms=7.5, color=BL, mec='white', mew=1, elinewidth=1.5); a.axhline(0, color='#c2c2c2', lw=1, zorder=0); a.axvspan(-du/2, du/2, color=OR, alpha=.09, lw=0); a.set(xlim=(-7.3, 7.3), ylim=yl); a.set_xticks([-6, -3, 0, 3, 6]); a.xaxis.set_major_formatter(num); a.yaxis.set_major_formatter(num); T += [(t, *q) for q in zip(x, v, e)]
        if j % 2 == 0: a.set_ylabel('Brightness, %')
        if j > 1: a.set_xlabel('Hours from the predicted middle')
        print(t, 'in the dip', np.round(np.average(y[np.abs(h) < du*.35], weights=w[np.abs(h) < du*.35]), 2), 'n', (np.abs(h) < du*.35).sum())
    f.savefig(O/'5_ground_ztf.png'); pd.DataFrame(T, columns=['object', 'hours', 'percent', 'err']).round(4).to_csv(O/'5_ground_ztf.csv', index=False)
for k in (sys.argv[1] if len(sys.argv) > 1 else '12345'): globals()['f' + k]()
