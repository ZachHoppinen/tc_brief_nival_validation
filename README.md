# tc_brief_nival_validation

Self-contained reproduction of the **NISAR L-band InSAR SWE vs NIVAL lidar snow depth**
comparison at Mores Creek Summit, Idaho, over winter 2025-26 (NISAR ascending track 077, frame 024).

The analysis reads the **operational NISAR L2 GUNWs** of the seven consecutive track-077 pairs
from Nov 3 to Mar 15 (`NISAR_L2_GUNW_PROVISIONAL_V1`, 80 m unwrapped posting). Two of the seven
(Dec 21 to Jan 14 and Jan 14 to Feb 7) are GUNWs we produced ourselves with Hyp3-Isce3 from a
refocused Jan 14 RSLC. Each pair has the GUNW's own ionosphere and troposphere screens removed
and its phase referenced to SNOTEL 637, and is converted to SWE change (dSWE). The paper
compares:

- each pair's dSWE with the lidar snow-depth change (dHS) of the matched flights, for the five
  pairs that have them (Fig. 2, Table 1): r = 0.53 to 0.80 for the three accumulation pairs
- the dSWE summed over the seven pairs with the lidar snow depth on Mar 15 (Fig. 3, Table S1):
  r = 0.86 over 5090 pixels

## Install (two steps)

conda for the geospatial + isce3 stack, then one source-only package with `pip --no-deps`
(conda already provides its deps; a plain pip install can pull an uncompilable PyPI gdal and a
numpy 2 that breaks isce3):

```bash
conda env create -f environment.yml && conda activate nival
pip install --no-deps nisar_pytools
python -c "import isce3, snaphu, nisar.workflows.unwrap, nisar_pytools.utils.local_incidence_angle; print('env OK')"
```

## Credentials

The fresh downloads need this auth file in your home directory (public sources -- SNOTEL,
WorldCover, MTBS, Pioneer Fire -- need nothing):

- **`~/.netrc`** -- NASA Earthdata Login; covers earthaccess (NIVAL lidar, the GUNW)
  and CDDIS (IONEX ionosphere). One line, then `chmod 600 ~/.netrc`:
  ```
  machine urs.earthdata.nasa.gov login <user> password <pass>
  ```
  Register at <https://urs.earthdata.nasa.gov>.

## Run

```bash
python src/nival/run_paper_workflow.py           # download -> process -> stats -> figures -> supplement
```

Start here: `run_paper_workflow.py` runs the five stages in order. Each stage's module also runs on its own:

```bash
python src/nival/download_paper_data.py      # 1. fetch remote data: ancillary layers, the track-077 GUNWs and lidar (about 13 GB)
python src/nival/build_multipair.py          # 2. one dSWE/dHS product per track-077 pair
python src/nival/paper_stats.py              # 3. every number the manuscript cites -> outputs/paper_stats.md
python src/nival/paper_figures.py            # 4. the three paper figures -> figures/
python src/nival/supplement/supplement_figures.py   # 5. figS1, figS2, figS3, figS4
```

Everything is fetched fresh from its authoritative source **except** four hand-staged inputs
that are not distributed anywhere. Copy them in by hand before running; without them the
workflow stops at the figure that needs them.

- `data/met/` (tracked): the on-site Freeman and Pilot Peak station CSVs. Fig. 1 reads them.
- `data/gunw_refocused/` (not tracked): the Hyp3-Isce3 GUNW crops we formed from the refocused
  Jan 14 RSLC. Figs. 2, 3, S3 and S4 and Table 1 need the two track-077 ones (Dec 21 to Jan 14
  and Jan 14 to Feb 7).
- `data/rslc_windows/` (not tracked): four HH amplitude windows over the AOI cut from the
  production and refocused RSLCs, `<track>_<date>_{production,refocus}.npz`. Fig. S1 reads them.
- `data/l0b_stamps/` (not tracked): the pulse time stamps (`UTCtime`, `radarTime`,
  `rangeLineIndex` of each transmit group) of the Dec 21, Jan 14 and Feb 7 track-077 raw (L0B)
  granules, one npz per granule named after it. Fig. S2 reads them.

`data/` is gitignored except the met CSVs. The three untracked inputs are available from the
authors on request.

## Layout

```
src/nival/
  run_paper_workflow.py   START HERE: the whole pipeline -- download, process, stats, figures, supplement
  paths.py                every path + campaign config, repo-relative (portable)
  pairs.py                the candidate NISAR pairs and the lidar flights around them
  download_paper_data.py  RUN: fetch the ancillary layers, the track-077 GUNWs and their lidar flights
  retrieval.py            operational GUNW + lidar -> dSWE/dHS/coherence/elevation NetCDF (load-bearing)
  build_multipair.py      RUN: that product for every track-077 pair -> outputs/retrieval_multipair/
  paper_stats.py          RUN: products -> outputs/paper_stats.md
  paper_figures.py        RUN: the three paper figures (plus draw helpers, met readers, study-area map)
  supplement/             supplement_figures.py (RUN: figS1, figS2, figS3, figS4), remove_extra_stamps.py,
                          wetness.py and download_supplement_data.py (only the retired pair census needs these two)
old/       retired code and figures: the single-pair results figure, the pair census table, the 20 m unwrap
           and the 20 m Fig. 3, the all-track timeline, press figures
outputs/   paper_stats.md, table_s2.tex (the Supplement's Table S1), retrieval/dswe_dhs_operational.nc (the
           Feb 7 to Feb 19 product), retrieval_multipair/ (one product per pair)
figures/   fig1_context, fig2_pair_timeline, fig3_season_totals and supplement/ (the deliverables)
```

## Processing

The analysis product is the operational L2 GUNW as delivered: 5x6 looks for the wrapped
interferogram (20 m), unwrapped at 13x16 looks and geocoded to 80 m, with the ionosphere,
troposphere and solid-earth-tide screens carried as separate layers. Those screens are
**not** applied to the delivered unwrapped phase, despite the `*CorrectionApplied` metadata
flags reading `True`. `retrieval.py` clips the full ~360 x 356 km frame to the Mores AOI on
read, and the per-pair products it writes (the lidar dHS, coherence and elevation on the 80 m
grid) carry the phase as delivered.

The paper's SWE change (Figs. 2 and 3, Table 1, Table S1) is computed from those GUNWs in
`paper_figures._swe_change`. Each pair's unwrapped phase has its ionosphere and
troposphere screens removed (`nisar_pytools` `correct_atmosphere`), is shifted so the SNOTEL 637
pixel carries the phase of the station's own SWE change over that pair, and is then converted
to SWE change with the same per-pixel sensitivity as the retrieval.

An earlier version of this analysis self-processed the same pair from the RSLCs with isce3
over a 20/40/60/80 m multilook sweep (`generate_gunw.py`, now only in the git history).
Its 80 m output reproduces the operational product closely (r = 0.84 vs
0.82, median coherence 0.275 vs 0.263, pixel-matched r = 0.92 with a median difference of
0.1 mm SWE), so the operational granule was adopted and the sweep dropped.
