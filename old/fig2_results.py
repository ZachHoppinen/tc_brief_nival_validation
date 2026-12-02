"""RETIRED: the single-pair results figure that was Fig. 2 -> old/figures/fig2_results.png.

Maps of NISAR dSWE and lidar dHS for the Feb 7 to Feb 19 pair beside their density scatter, on
the delivered 80 m operational product. The paper now shows every pair (Fig. 2, the pair
timeline) and the season totals (Fig. 3) in its place.

    conda run -n nival python old/fig2_results.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nival.paper_figures import *   # noqa: E402,F401,F403  the shared draw helpers, colour caps and imports
from nival.paper_figures import _save_print, _snotel_swe   # noqa: E402


def _draw_map(ax, field, valid, elev, shade, caps, extent, posting, frame, contour_index, title, left=True):
    """One map in the shared Fig. 1 frame: hillshade and contours where `shade`, the field on
    top where `valid`, and the lidar footprint outlined. `extent` is the UTM extent of the
    arrays. Returns the field image for its colour bar."""
    cmap = cmocean.cm.ice.copy(); cmap.set_bad("none")         # nodata shows whatever is beneath
    setup_map_axes(ax, frame)                                  # Fig. 1 projection + bounds
    ax.set_facecolor("white")
    finite_elev = np.isfinite(elev)
    hillshade = LS.hillshade(np.where(finite_elev, elev, np.nanmedian(elev[finite_elev])),
                             vert_exag=1.5, dx=posting, dy=posting)
    ax.imshow(np.where(shade, hillshade, np.nan), extent=extent, cmap="gray", vmin=0, vmax=1, origin="upper")
    lo, hi = np.nanpercentile(elev[finite_elev], [2, 98])
    levels = np.arange(np.ceil(lo / contour_index) * contour_index, hi, contour_index)
    add_contours(ax, np.where(shade, elev, np.nan), extent, levels, contour_index * 5)
    image = ax.imshow(np.where(valid, field, np.nan), extent=extent, cmap=cmap,
                      vmin=caps[0], vmax=caps[1], alpha=0.85, origin="upper")
    # the lidar coverage outline, drawn as in Fig. 1
    ax.contour(frame["lidar_mask"], levels=[0.5], extent=frame["lidar_extent"], origin="upper",
               colors=LIDAR_OUTLINE_C, linewidths=2.6)
    ax.set_title(title, fontsize=13)
    if not left:                                               # the right map shares the left one's northing axis
        ax.set_ylabel(""); ax.set_yticklabels([])
    return image


TITLE_PAD = 22          # points between a Fig. 2 panel and its title: room for a line of dates


def results_figure():
    """Maps + density hexbin, all three panels on the delivered 80 m operational product."""
    product = retrieval.load_product()
    dswe, dhs, coh, elev = product["dswe"], product["dhs"], product["coherence"], product["elevation"]
    posting = float(abs(product["xs"][1] - product["xs"][0]))   # grid posting (m), from the product

    dswe = dswe * 1000                                         # metres -> mm, the unit NISAR SWE is shown in
    common = np.isfinite(dswe) & np.isfinite(dhs)
    r_all = np.corrcoef(dswe[common], dhs[common])[0, 1]
    high = common & (coh > 0.5)
    r_high = np.corrcoef(dswe[high], dhs[high])[0, 1]
    xlim = np.nanpercentile(dhs[common], [0.5, 99.5])
    ylim = np.nanpercentile(dswe[common], [0.5, 99.5])
    print(f"all r={r_all:.2f} n={int(common.sum())}; high-coh r={r_high:.2f} n={int(high.sum())}")

    # every panel on one grid: the maps read the same 80 m arrays the scatter does, drawn
    # north-up in the Fig. 1 map frame. xs / ys are pixel centres, so the raster's outer
    # edge sits half a posting beyond them.
    frame = map_frame()
    xs, ys = product["xs"], product["ys"]
    extent = [xs.min() - posting / 2, xs.max() + posting / 2, ys.min() - posting / 2, ys.max() + posting / 2]
    frame_aspect = (frame["extent"][3] - frame["extent"][2]) / (frame["extent"][1] - frame["extent"][0])

    # headline layout: two prominent maps + a compact density panel, packed tight by
    # constrained_layout so colorbars and labels never collide
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(14, 5.4), constrained_layout=True)
    fig.get_layout_engine().set(wspace=0.07)                   # air between a map's colour bar label and the next panel's axis label
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1])
    ax_sdswe, ax_sdhs, ax_hall = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # NISAR fills the frame wherever it has a value; the lidar covers only its footprint, so
    # the hillshade carries the rest of that panel
    has_dswe = np.isfinite(dswe)
    img_dswe = _draw_map(ax_sdswe, dswe, has_dswe, elev, has_dswe, (DSWE_VMIN * 1000, DSWE_VMAX * 1000), extent,
                         posting, frame, 100, SWE_CHANGE)
    img_dhs = _draw_map(ax_sdhs, dhs, common, elev, np.isfinite(elev), (DHS_VMIN, DHS_VMAX), extent,
                        posting, frame, 100, DEPTH_CHANGE, left=False)

    # the dates each map spans, in lighter type between its title and the map
    span = lambda a, b: (f"{pd.Timestamp(a):%b} {pd.Timestamp(a).day} to {pd.Timestamp(b):%b} {pd.Timestamp(b).day}, "
                         f"{pd.Timestamp(b).year}")
    for ax, (first, second) in ((ax_sdswe, (paths.NISAR_A, paths.NISAR_B)), (ax_sdhs, paths.LIDAR_DATES)):
        ax.set_title(ax.get_title(), fontsize=13, pad=TITLE_PAD)
        ax.text(0.5, 1.012, span(first, second), transform=ax.transAxes, ha="center", va="bottom", fontsize=11)

    # density of NISAR dSWE against NIVAL dHS, in the scatter style Fig. 3 shares
    hb = density_scatter(ax_hall, dhs, dswe, (xlim[0], xlim[1], ylim[0], ylim[1]))
    density_fit(ax_hall, dhs, dswe, "upper left")
    ax_hall.set_box_aspect(frame_aspect)                      # same box shape as the maps -> equal heights
    ax_hall.set_xlabel(DEPTH_CHANGE_LABEL); ax_hall.set_ylabel(SWE_CHANGE_LABEL)
    ax_hall.set_title(ax_hall.get_title(), pad=TITLE_PAD)      # level with the two map titles

    # colorbars attached to each panel; constrained_layout keeps them snug and overlap-free
    fig.colorbar(img_dswe, ax=ax_sdswe, fraction=0.05, pad=0.02).set_label(SWE_CHANGE_LABEL)
    fig.colorbar(img_dhs, ax=ax_sdhs, fraction=0.05, pad=0.02).set_label(DEPTH_CHANGE_LABEL)
    count_colorbar(fig.colorbar(hb, ax=ax_hall, fraction=0.05, pad=0.02))

    out = Path(__file__).resolve().parent / "figures" / "fig2_results.png"
    paths.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _save_print(fig, out, 18)
    print("saved ->", out)


if __name__ == "__main__":
    results_figure()
