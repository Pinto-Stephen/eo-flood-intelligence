"""Phase 4 demo video: 1920x1080 slides and a flood-season animation rendered with matplotlib, joined with ffmpeg.

Silent by design: narration can be recorded over it (docs/video_script.md). Needs ffmpeg: on PATH, or `pip install imageio-ffmpeg`.
"""

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

NAVY, PERI, BLUE, INK, OBS, PRED = "#13246E", "#6F8CF8", "#3355F5", "#1C1C28", "#DC3220", "#E66100"
W, H, DPI = 19.2, 10.8, 100
# seconds per slide, timed to docs/video_script.md at ~110 words a minute plus a pause; change both together
PACE = dict(
    title=18,
    area=30,
    events={"2024-06-29": 28, "2024-07-04": 18, "2024-07-11": 26},
    frame=1.15,
    last_frame=3,
    validation=29,
    method=44,
    skill=37,
    maps=33,
    value=33,
    limits=32,
    close=26,
)


def _ffmpeg():
    """ffmpeg on PATH if it runs, else the binary bundled with imageio-ffmpeg (dev-only, not in requirements.txt)."""
    exe = shutil.which("ffmpeg")
    if exe and subprocess.run([exe, "-version"], capture_output=True).returncode == 0:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _fig(bg="white"):
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=bg)
    return fig


def _save(fig, path):
    fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _header(fig, title, kicker):
    fig.text(0.06, 0.92, kicker.upper(), color=BLUE, fontsize=16, weight="bold")
    fig.text(0.06, 0.86, title, color=NAVY, fontsize=34, weight="bold")
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.06, 0.06], color=NAVY, lw=1.5))
    fig.text(0.06, 0.03, "EO Flood Intelligence · Assam 2024", color=BLUE, fontsize=13)


def title_slide(path, title, lines):
    fig = _fig(NAVY)
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.88, 0.88], color=PERI, lw=1.2))
    fig.text(0.06, 0.62, title, color=PERI, fontsize=72, family="serif", va="bottom", linespacing=1.0)
    fig.add_artist(plt.Line2D([0.06, 0.09], [0.50, 0.50], color="white", lw=3))
    fig.text(0.06, 0.46, "\n".join(lines), color="white", fontsize=22, va="top", linespacing=1.6)
    return _save(fig, path)


def bullet_slide(path, kicker, title, bullets, note=None):
    fig = _fig()
    _header(fig, title, kicker)
    y = 0.74
    for b in bullets:
        fig.text(0.08, y, "•", color=NAVY, fontsize=26, va="top")
        fig.text(0.10, y, b, color=INK, fontsize=24, va="top", wrap=True)
        y -= 0.1
    if note:
        fig.text(0.06, 0.1, note, color="#5A6699", fontsize=16, style="italic")
    return _save(fig, path)


def image_slide(path, kicker, title, image, caption):
    fig = _fig()
    _header(fig, title, kicker)
    ax = fig.add_axes([0.06, 0.14, 0.88, 0.68])
    ax.imshow(mpimg.imread(image))
    ax.axis("off")
    fig.text(0.06, 0.09, caption, color=NAVY, fontsize=17)
    return _save(fig, path)


def table_slide(path, kicker, title, df, note=None):
    fig = _fig()
    _header(fig, title, kicker)
    ax = fig.add_axes([0.06, 0.2, 0.88, 0.58])
    ax.axis("off")
    t = ax.table(cellText=df.values, colLabels=list(df.columns), loc="upper left", cellLoc="left", colLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(20)
    t.scale(1, 3.2)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor("#C9CDD8")
        cell.visible_edges = "B"
        if r == 0:
            cell.set_text_props(weight="bold", color=NAVY)
            cell.set_edgecolor(BLUE)
            cell.set_linewidth(2.5)
    if note:
        fig.text(0.06, 0.1, note, color="#5A6699", fontsize=17, style="italic")
    return _save(fig, path)


def season_frames(cfg, outdir):
    """One frame per 2024 Sentinel-1 scene: observed flood fraction map + running flooded share."""
    lab = xr.open_dataset(Path(cfg["paths"]["data"]) / "labels" / "labels.nc").load()
    k = np.where(lab.split.values == "test")[0]
    t = pd.to_datetime(lab.time.values[k])
    ff, vf = lab.flood_frac.values[k], lab.valid_frac.values[k]
    share = np.array([np.nansum(f * v) / np.nansum(np.where(np.isfinite(f), v, 0)) * 100 for f, v in zip(ff, vf, strict=True)])
    ext = np.array([lab.x.min(), lab.x.max(), lab.y.min(), lab.y.max()]) / 1000
    cmap = ListedColormap(["#F1F2F6"] + [plt.cm.Reds(x) for x in np.linspace(0.35, 1, 255)])
    paths = []
    for i in range(len(k)):
        fig = _fig()
        _header(fig, "The 2024 monsoon, as Sentinel-1 saw it", "Observed")
        ax = fig.add_axes([0.06, 0.16, 0.6, 0.64])
        img = np.where(np.isfinite(ff[i]), np.clip(ff[i], 0, 1), np.nan)
        ax.imshow(img, extent=ext, cmap=cmap, vmin=0, vmax=0.6, interpolation="nearest")
        ax.set_facecolor("#DADDE6")
        ax.set_xlabel("UTM 46N easting (km)", fontsize=13)
        ax.set_ylabel("northing (km)", fontsize=13)
        ax.text(
            0.01,
            0.97,
            f"OBSERVED · {t[i]:%d %b %Y %H:%M} UTC · orbit {int(lab.orbit.values[k[i]])}",
            transform=ax.transAxes,
            fontsize=18,
            weight="bold",
            color=OBS,
            va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
        )
        bx = fig.add_axes([0.71, 0.3, 0.25, 0.45])
        bx.plot(t[: i + 1], share[: i + 1], color=OBS, lw=2.5, marker="o", ms=5)
        bx.set_xlim(t.min() - pd.Timedelta(days=3), t.max() + pd.Timedelta(days=3))
        bx.set_ylim(0, max(10, np.nanmax(share) * 1.15))
        bx.axvline(pd.Timestamp("2024-07-05"), color=NAVY, ls="--", lw=1)
        bx.text(pd.Timestamp("2024-07-06"), bx.get_ylim()[1] * 0.95, "ASDMA peak\n5 Jul", color=NAVY, fontsize=12, va="top")
        bx.set_title("Imaged area newly flooded (%)", fontsize=16, color=NAVY, loc="left")
        bx.tick_params(labelsize=11)
        for s in ("top", "right"):
            bx.spines[s].set_visible(False)
        bx.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
        bx.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        fig.text(
            0.71, 0.2, "Each frame is one satellite pass.\nCoverage differs by orbit; grey = not imaged.", fontsize=14, color="#5A6699"
        )
        paths.append(_save(fig, outdir / f"season_{i:02d}.png"))
    return paths


def run(cfg):
    out = Path(cfg["paths"]["outputs"]) / "video"
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for p in frames.glob("*"):  # clear files, not the folder: OneDrive may lock the folder itself
        p.unlink()
    o = Path(cfg["paths"]["outputs"])
    seq = []  # (png, seconds)

    seq.append(
        (
            title_slide(
                frames / "00.png",
                "EO Flood\nIntelligence",
                [
                    "Sentinel-1 flood detection and 72-hour flood likelihood",
                    "Central Assam, Brahmaputra floods, June–July 2024",
                    "Predictions are experimental, not official warnings",
                ],
            ),
            PACE["title"],
        )
    )
    seq.append(
        (
            bullet_slide(
                frames / "01.png",
                "Study area and event",
                "Central Assam, 22,000 km² of the Brahmaputra valley",
                [
                    "Second flood wave peaked 3–6 July 2024: 24.2 lakh people affected (ASDMA, 5 Jul)",
                    "Barpeta and Morigaon, two of the worst-hit districts, lie inside the box",
                    "Sentinel-1 images it ~35 days per monsoon from four orbits",
                    "Open data only: Sentinel-1/2, DEM, JRC water, IMERG, GFS, GloFAS, SMAP",
                ],
            ),
            PACE["area"],
        )
    )
    for d, orb in cfg["detection"]["events"]:
        stats = json.loads((o / "detection" / f"stats_{d}_o{orb}.json").read_text())
        seq.append(
            (
                image_slide(
                    frames / f"02_{d}.png",
                    "Observed · Sentinel-1 change detection",
                    f"{pd.Timestamp(stats['acquisition_utc']):%d %b %Y %H:%M} UTC, orbit {orb}",
                    o / "detection" / f"flood_{d}_o{orb}.png",
                    f"Reference · event · classes. New flood {stats['flood_km2']:,.0f} km² (red), pre-event water blue, hills grey.",
                ),
                PACE["events"][d],
            )
        )
    seq += [(p, PACE["frame"]) for p in season_frames(cfg, frames)]
    seq[-1] = (seq[-1][0], PACE["last_frame"])

    val = json.loads((o / "evaluation" / "detection_vs_s2_2023-09-03_o41.json").read_text())
    df = pd.DataFrame(
        [
            [name, *(f"{val[key][m]:.2f}" for m in ("precision", "recall", "f1", "iou"))]
            for name, key in (("All water", "all_water"), ("New water (flood)", "new_water_flood"), ("500 balanced points", "points"))
        ],
        columns=["Layer", "Precision", "Recall", "F1", "IoU"],
    )
    seq.append(
        (
            table_slide(
                frames / "03.png",
                "Validation",
                "Against same-day Sentinel-2 (3 Sep 2023)",
                df,
                "Precise but conservative: misses flooded vegetation; wet sandbars confuse it during recession.",
            ),
            PACE["validation"],
        )
    )

    metrics = o / "prediction" / "metrics_2024.csv"
    if metrics.exists():
        g = pd.read_csv(metrics).set_index(["horizon_h", "method"]).pr_auc
        seq.append(
            (
                bullet_slide(
                    frames / "035.png",
                    "Predicted · how the forecast works",
                    "Issue time → valid time, 6 to 72 hours ahead",
                    [
                        "Observed inputs: recent flooding (Sentinel-1), rain so far (IMERG), soil moisture (SMAP)",
                        "Forecast and map inputs: rain forecast (GFS), river forecast (GloFAS), terrain, land cover",
                        "Each input used only if it was available at the issue time: checked by a test",
                        "Gradient-boosted trees, trained on the 2023 and 2025 monsoons",
                        "Tested on 2024, which the model never saw",
                    ],
                ),
                PACE["method"],
            )
        )
        seq.append(
            (
                image_slide(
                    frames / "04.png",
                    "Predicted · experimental",
                    "Flood likelihood on the held-out 2024 monsoon",
                    o / "prediction" / "pr_auc_by_horizon.png",
                    f"PR-AUC at +24 h: model {g[24, 'model']:.2f}, persistence {g[24, 'persistence']:.2f}, "
                    "no skill 0.09. Inputs only as available at issue time.",
                ),
                PACE["skill"],
            )
        )
        for png in sorted((o / "prediction").glob("likelihood_*.png")):
            seq.append(
                (
                    image_slide(
                        frames / f"05_{png.stem}.png",
                        "Predicted · experimental",
                        "Issue time → valid time",
                        png,
                        "Orange: predicted likelihood. Compare with the observed outcome.",
                    ),
                    PACE["maps"],
                )
            )
        on = pd.read_csv(o / "prediction" / "metrics_onset_recession_2024.csv").query("case == 'onset' and horizon_h == 24")
        on = on.set_index("method")
        seq.append(
            (
                bullet_slide(
                    frames / "06.png",
                    "Predicted · where it adds value",
                    "Predicting new flooding",
                    [
                        f"Cells dry at the last satellite pass: only {on.base_rate['model']:.0%} flood by the next one",
                        f"The model ranks them at PR-AUC {on.pr_auc['model']:.2f}, about "
                        f"{on.pr_auc['model'] / on.base_rate['model']:.0f}× chance ({on.base_rate['model']:.2f})",
                        f"Persistence: {on.pr_auc['persistence']:.2f}. Copying the last map cannot predict new water",
                        "Likelihoods are calibrated: 20 % predicted ≈ 20 % flooded",
                    ],
                ),
                PACE["value"],
            )
        )
    seq.append(
        (
            bullet_slide(
                frames / "07.png",
                "Limitations",
                "What this prototype does not do",
                [
                    "Labels come from radar: flooding under crops and vegetation is under-counted",
                    "Weather and river forecasts are single runs: no ensemble spread",
                    "Only three monsoons of forecast archive; no depth or damage estimates",
                    "Experimental estimates, not official flood warnings",
                ],
            ),
            PACE["limits"],
        )
    )

    seq.append(
        (
            title_slide(
                frames / "99.png",
                "Reproducible\nend to end",
                [
                    "python -m floodintel <step>  ·  notebooks/demo.ipynb  ·  outputs/demo/flood_map.html",
                    "Observed and predicted layers are always kept separate",
                    "Predictions are experimental, not official warnings",
                ],
            ),
            PACE["close"],
        )
    )

    lst = frames / "list.txt"
    lst.write_text("".join(f"file '{p.name}'\nduration {s}\n" for p, s in seq) + f"file '{seq[-1][0].name}'\n")
    mp4 = out / "flood_intel_demo.mp4"
    subprocess.run(
        [
            _ffmpeg(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            "-vf",
            "fps=25,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "23",
            "-t",
            str(sum(s for _, s in seq)),  # the concat demuxer would otherwise hold the last slide twice
            str(mp4),
        ],
        check=True,
    )
    for p in frames.glob("*"):
        p.unlink()
    return mp4, sum(s for _, s in seq)
