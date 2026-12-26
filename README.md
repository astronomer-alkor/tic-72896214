# TIC 72896214: a transiting planet candidate

Every 2.6788 days the star TIC 72896214 in Hercules gets 2% fainter for two hours. If a planet does this, it is about the size of Jupiter and circles its star at 0.036 au. **It is a candidate, not a confirmed planet:** nobody has measured its mass, and a brown dwarf would look the same.

![The dips in four TESS sectors, before any folding](figures/1_light_curve.png)

This repository holds the data behind the signal, two short scripts that check it, and the code that found it.

## Who reported it first

The first public report we know of is the [Ogiebo Survey](https://github.com/ogienet/ogiebo-survey), Data Release 5, published on 26 December 2026 at 20:09 UTC. Its table `data_release_5/signals_255.csv` lists this star with a period of 2.678759 days as an open signal, "planet odds below the bar", not as one of its 114 candidates.

We found the signal on our own on 26 December, before that release, so the two searches agree without having seen each other's result. Both used light curves of TESS sector 26, and both were run by Claude Opus 5.6. When we checked on 27 December 2026, the star was not in the TOI and CTOI lists or in the NASA Exoplanet Archive, and we found no paper about it.

## Who did what

Claude Opus 5.6, an AI model made by Anthropic, designed and ran the search, did the analysis and wrote the code and this text at the request of the owner of this repository. **No professional astronomer has checked the work.** If you find a mistake, please open an issue.

## The numbers

| | |
|---|---|
| Star | TIC 72896214, Gaia DR3 4497641309447712768 |
| Position (J2000) | 18h17m21.2s +14°30′01″ |
| Brightness | T = 13.78, G = 14.41 |
| Type | orange dwarf, K2.5 to K3 V, 4937 ± 81 K |
| Radius and mass | 0.81 ± 0.03 and 0.82 ± 0.05 of the Sun |
| Distance | 455 ± 3 pc |
| Period | 2.6787521 ± 0.0000022 d |
| Middle of a transit | BJD 2459745.0182 ± 0.0004 (TDB) |
| Depth | 2.06%, with a 5% uncertainty of the scale |
| Duration | 2.11 ± 0.04 h |
| Impact parameter | 0.59 ± 0.05 |
| Radius of the companion | 12.1 ± 0.4 Earth radii (1.08 Jupiter radii) |
| Transits seen by TESS | 37 |
| Signal to noise | 52 from the formal errors, 38 from the scatter at false phases |
| Mass of the companion | not measured. Below 55 Jupiter masses at 97.5% if the orbit is circular |

The joint fit of TESS, ZTF and Gaia is in [`data/fit.json`](data/fit.json).

## Why it looks like a planet

- **It comes back on time.** The search used only sector 26 from 2020. The dip is there with the same depth in 2021, 2022 and 2024. The transits of 2020 to 2022 predict those of 2024 to within 3.5 minutes, and the nine dips of 2024 are off by 0.3 ± 3.7 minutes.
- **Three telescopes see it.** The dip is there in the ground survey ZTF (about 9σ) and in three measurements of the Gaia satellite (about 10σ). The depth is the same from blue to red within the errors.
- **The star itself dims.** In the TESS frames the light goes missing at its position in all four sectors, and ZTF and Gaia separate it from its neighbours.
- **It does not look like two similar stars.** Odd and even dips are 2.04 ± 0.06% and 2.04 ± 0.05% deep. Halfway between them nothing happens: 0.03 ± 0.04%.
- **The companion seems too light for a star.** 55 single spectra of Gaia DR4 give a velocity amplitude of 2 ± 3 km/s for a circular orbit. The lightest star would give about 13. Gaia itself marks most of these epochs as unreliable.

![All 37 transits, one per row, and the same star a quarter of an orbit later](figures/2_all_transits.png)

The other figures are in [`figures/`](figures), each with its numbers in a CSV file:

- [odd and even dips](figures/3_two_stars.png), next to a real eclipsing binary from the same search
- [which star dims](figures/4_which_star.png), next to a false alarm where a neighbour dims
- [the dip in ZTF](figures/5_ground_ztf.png)

## Weak points

- **The mass is unknown.** We put the chance of a brown dwarf at 4 to 5%, and that estimate may be wrong by a factor of two or three. On an elongated orbit the mass limit is weaker, 85 Jupiter masses for an eccentricity of 0.5, and that no longer rules out a star.
- **It is not statistically validated.** TRICERATOPS gives a false positive probability of 0.045 ± 0.010, and the usual threshold is 0.015. The run used an earlier depth of 1.93%. The Ogiebo Survey, with another method and without the masses from the Gaia spectra, puts the odds of a planet at 48%, or 30% on cautious assumptions.
- **There are no sharp images and no precise velocities.** A hidden second star is possible, at about 10%.
- **The field is crowded.** Neighbours add light to the TESS pixels, so the depth depends on the photometry. An early version gave 1.93% because of two errors that a second AI agent found, and 2.06% is the value after the fix.
- **Not all rules were fixed in advance.** The thresholds were written down before the search, and some were changed on the way. Turned upside down, light curves pass the automatic cuts even more often than real ones, so passing them proves nothing. The case rests on the later sectors, ZTF and Gaia.
- **The star is active.** Gaia DR4 lists it as a solar-like variable. Spots do not explain a two-hour dip every 2.68 days, but they can change its depth a little.

## What is needed

Two to four spectra with a precision of 0.3 to 0.5 km/s at phases 0.25 and 0.75 would tell a planet from a brown dwarf. A planet of one Jupiter mass moves the star by 0.17 km/s, a brown dwarf of 30 Jupiter masses by 5 km/s. TESS is due to observe the field again in sector 118, in June 2027.

## Check it yourself

You need [uv](https://docs.astral.sh/uv/), which installs the rest.

```
uv run check_ztf.py
uv run check_tess.py
uv run figures.py
```

`check_ztf.py` downloads the ZTF light curve and folds it with the period of the joint fit, where TESS dominates. The dip is 2.06 ± 0.17% deep, and none of the 57 false phases comes close. `check_tess.py` is not told the period: it searches every TESS sector on its own and finds 2.678 to 2.680 days four times. Its depths come out smaller because it uses a plain box. `figures.py` draws the figures again from the files in `data/`.

## How it was found

The search went through 842,462 TGLC light curves of 344 thousand K dwarfs in TESS sectors 14 to 26 and looked for dips that repeat. The survivors were checked with ZTF, where in 102 cases a neighbour turned out to be the one that dims, and then with Gaia and the TESS pixels.

The scripts are in [`pipeline/`](pipeline) as they were run, so they expect a working folder that is not here and will not start without changes.

| Files | Job |
|---|---|
| `ccdg.py`, `fnt.py`, `frun.py` | download the light curves of one CCD, clean them, search for repeating dips |
| `fone.py`, `tm.py`, `vpix.py` | look at one signal in all its sectors |
| `cube.py`, `pixp.py` | cut pixels out of the TESS frames and find which star dims |
| `lcp.py`, `injlcp.py` | measure the star with the official TESS PRFs, test it with artificial dips |
| `fztf.py` | ZTF curves of the star and its neighbours |
| `joint.py`, `qt.py` | joint fit of TESS, ZTF and Gaia |
| `rvsk.py`, `rvfin.py` | mass limit from the Gaia DR4 spectra |

## Data

- `tess_lightcurve.csv.gz`: our photometry. `btjd_tdb` is BJD − 2457000 in TDB, `flux` is the main version, `flux_backup` and `flux_aperture` are two others, `background` is the sky level
- `cutouts/`: 13 × 13 pixels around the star from the TESS full-frame images, one file per sector
- `ztf.csv.gz`: ZTF measurements of the star and its neighbours
- `fit.json`: result of the joint fit. `P`, `T0`, `k`, `b` and similar entries are the 16th, 50th and 84th percentiles, `T0` is BJD − 2457000, depths are in parts per thousand
- `gaia/`: epoch photometry, velocities and spectra from Gaia DR4
- `false_alarms/`: the two comparison objects

This work uses data from the TESS mission, funded by NASA's Science Mission Directorate and obtained from MAST at STScI, and [TGLC](https://archive.stsci.edu/hlsp/tglc) light curves (Han & Brandt 2023). ZTF is based on observations with the 48-inch Samuel Oschin Telescope at Palomar Observatory and is served by IRSA. Gaia is a mission of the European Space Agency, and its data are processed by the Gaia DPAC.

The code is under the [MIT licence](LICENSE). The data belong to the missions and surveys above and follow their terms.
