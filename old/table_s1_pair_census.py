"""RETIRED: the track-077 pair census table that was Table S1 -> outputs/table_s1.tex.

One row per candidate pair: interval, perpendicular baseline, coherence, which acquisition was
wet, SNOTEL SWE change and r. The paper's Table 1 (nival.paper_stats.pair_table) replaced it.

    conda run -n nival python old/table_s1_pair_census.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nival import paths   # noqa: E402
from nival.build_multipair import PRODUCTS   # noqa: E402
from nival.pairs import ANALYSED, label, on_track   # noqa: E402
from nival.paper_figures import _snotel_swe, _swe_change   # noqa: E402
from nival.supplement import wetness   # noqa: E402
from nival.supplement.supplement_figures import _perpendicular_baseline, nice   # noqa: E402


def census(track="077"):
    """One row per candidate pair: interval, baseline, coherence, wetness, accumulation, r."""
    rep = pd.read_csv(paths.OUTPUTS / "multipair_stats.csv").set_index("pair") \
        if (paths.OUTPUTS / "multipair_stats.csv").exists() else None
    wet_ends = wetness.acquisition_table().set_index(["pair", "end"])
    from nival.download_paper_data import pair_gunw
    swe = _snotel_swe()
    rows = []
    for pair in on_track(track):
        t, ref, sec = pair[0], pair[1], pair[2]
        name = f"{t} {ref[4:]}-{sec[4:]}"
        path = PRODUCTS / f"{label(pair)}.nc"
        if not path.exists():
            continue
        ds = xr.open_dataset(path)
        # NISAR SWE change as the pair timeline draws it: ionosphere and troposphere screens removed, referenced to SNOTEL 637
        dswe, xs, ys, _, _ = _swe_change(pair_gunw(pair), ref, sec, swe)
        assert np.allclose(ds.x.values, xs) and np.allclose(ds.y.values, ys), "NISAR and lidar maps share one grid"
        dhs = ds["dhs"].values
        good = np.isfinite(dswe) & np.isfinite(dhs)
        days = (pd.Timestamp(sec) - pd.Timestamp(ref)).days
        bperp = _perpendicular_baseline(pair, ds)
        print(f"  {name}: perpendicular baseline min {np.nanmin(bperp):+.1f} mean {np.nanmean(bperp):+.1f} "
              f"max {np.nanmax(bperp):+.1f} m over {int(np.isfinite(bperp).sum())} of {bperp.size} pixels")
        rows.append(dict(
            name=name, key=label(pair), lab=f"{nice(ref)}--{nice(sec)}", days=days,
            bperp_m=float(np.nanmean(bperp)),
            coh=float(np.nanmedian(ds["coherence"].values)),
            r=float(np.corrcoef(dhs[good], dswe[good])[0, 1]),
            dhs_cm=float(np.nanmean(dhs[good]) * 100),
            dswe_mm=(swe.get(pd.Timestamp(sec), np.nan) - swe.get(pd.Timestamp(ref), np.nan)) * 1000,
            snotel_ref=wet_ends.loc[(name, "ref"), "snotel_top_c"],
            snotel_sec=wet_ends.loc[(name, "sec"), "snotel_top_c"],
            freeman_ref=wet_ends.loc[(name, "ref"), "freeman_top_c"],
            freeman_sec=wet_ends.loc[(name, "sec"), "freeman_top_c"],
            wet_ref=bool(wet_ends.loc[(name, "ref"), "wet"]),
            wet_sec=bool(wet_ends.loc[(name, "sec"), "wet"]),
            wet=bool(wet_ends.loc[(name, "ref"), "wet"] or wet_ends.loc[(name, "sec"), "wet"]),
            analysed=(pair[:3] == ANALYSED)))
    return pd.DataFrame(rows)      # on_track() already returns them in date order


def table_s1(frame):
    """One column naming which acquisition was wet, rather than four temperature columns."""
    def wet_at(x):
        return {(True, True): "both", (True, False): "first",
                (False, True): "second", (False, False): "--"}[(x["wet_ref"], x["wet_sec"])]

    lines = [r"\begin{tabular}{lrrrlrr}", r"\hline",
             r"Pair & $\Delta t$ (d) & $B_\perp$ (m) & $\bar{\gamma}$ & wet at & $\Delta$SWE (mm) & $r$ \\",
             r"\hline"]
    for _, x in frame.iterrows():
        bold = r"\textbf{" if x["analysed"] else ""
        end = "}" if bold else ""
        lines.append(f"{bold}{x['lab']}{end} & {x['days']} & ${x['bperp_m']:+.0f}$ & {x['coh']:.2f} & "
                     f"{wet_at(x)} & ${x['dswe_mm']:+.0f}$ & ${x['r']:+.2f}$ \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    out = paths.OUTPUTS / "table_s1.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    frame = census()
    print(f"{len(frame)} track-077 pairs; {int((~frame.wet).sum())} dry at both stations")
    print(frame[["lab", "days", "coh", "r", "wet", "analysed"]].to_string(index=False))
    table_s1(frame)
