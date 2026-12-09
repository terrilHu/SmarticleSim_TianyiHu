"""
sweep_example_snapshots.py
--------------------------
First and last frame of chosen gait-sweep cells, one trial per cell, drawn the way
render_snapshots.py draws them (body coloured by group size class, grey arms, ring).
Meant for the example cells marked on the amplitude x frequency heat maps
(plot_sweep_heatmaps.py), so each title gives the gait and the largest group.

Each cell may use its own trial (the one nearest that cell's mean); one crop is shared
by every image so the scale matches.

A run with no *_render.npz is drawn bodies only, unless --infer-arms names a run of the
same gait that has one: every robot then gets that run's swarm-wide arm angle at the
same point of the cycle (synchronous gaits only; robots follow it to ~4 deg median,
~10 deg p90, checked on a862 N=500), and the ring is the nominal polygon centred on the
arena (t = 0) or on the robots' centroid (later; ~4-17 px off, deformation not shown).

Output (in --out-dir):
    <exp>_<trial>_t<sec>s.png              one per cell and frame; the drawing only
    sweep_examples.png / _bare.png         cells as columns, start (top) and end (bottom)
    sweep_examples.csv                     per frame: largest group, share >= 6 / >= 3

Usage:
    python sweep_example_snapshots.py --out-dir DIR LABEL=EXP_DIR:TRIAL [LABEL=EXP_DIR:TRIAL ...]
e.g. "Example (1)=E:\\1107_baseline\\sync\\a816:trial_0001"
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import catalyst_radial_figs as crf
from sweep_stats import decode
from render_snapshots import CLASS_COLORS, SURFACE, check_resources, draw, load_run

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pygame


def arm_table(calib_dir, last_s=100.0):
    """Swarm-wide arm angle per step of the gait cycle, from a run of the same gait that saved render state.
    Returns (period in steps, (period, 2) median over robots and cycles of the last `last_s` s,
    (2,) median at step 0). Robots of a synchronous gait follow this to ~4 deg (median) after the first
    second, so it stands in for the arm angles a run without render.npz did not save."""
    cfg = json.load(open(os.path.join(calib_dir, "config_snapshot.json"), encoding="utf-8"))
    fps = cfg.get("RENDER_FPS_HEADLESS", 60)
    _, _, _, fhz = decode(os.path.basename(os.path.normpath(calib_dir)).split("_")[0])
    period = fps / fhz
    if abs(period - round(period)) > 1e-9:
        raise SystemExit(f"--infer-arms: a {fhz} Hz cycle is not a whole number of {fps} fps steps")
    period = int(round(period))
    tabs, first = [], []
    for npz in sorted(glob.glob(os.path.join(calib_dir, "trial_*", "trial_*_render.npz"))):
        with np.load(npz) as z:
            stride = int(z["stride"])
            arms = z["arms"]
            k0 = max(1, len(arms) - int(last_s * fps / stride))
            a = (arms[k0:].astype(float) + np.pi) % (2 * np.pi) - np.pi
            first.append(np.median(arms[0].astype(float), axis=0))
        ph = (np.arange(k0, k0 + len(a)) * stride) % period
        tabs.append(np.stack([np.median(a[ph == p].reshape(-1, 2), axis=0) if (ph == p).any()
                              else np.full(2, np.nan) for p in range(period)]))
        print(f"  arm calibration: {npz}", flush=True)
    if not tabs:
        raise SystemExit(f"--infer-arms: no *_render.npz under {calib_dir}")
    return cfg, period, np.nanmedian(np.stack(tabs), axis=0), np.median(np.stack(first), axis=0)


def infer_frames(snap, frames, steps, calib):
    """Fill in arms (calibrated swarm-wide angle) and ring (nominal polygon) for frames with none saved.
    The ring is centred on the arena at step 0 and on the robots' centroid later: a movable ring drifts
    (~40 px over 500 s at N=500) and deforms (+-35 px), and only the drift can be recovered."""
    ccfg, period, tab, first = calib
    for k in ("RENDER_FPS_HEADLESS", "WARMUP_STEPS", "SIM_DT", "KP_NOM", "ARM_LEN", "MASS_ARM", "RUNTIME_GAIT_SWITCH_MODE"):
        if snap.get(k) != ccfg.get(k):
            print(f"  warning: {k} differs from the arm calibration run ({snap.get(k)} vs {ccfg.get(k)})")
    W, H, R, ns = float(snap["W"]), float(snap["H"]), float(snap["INNER_R"]), int(snap["RING_N_SIDES"])
    ang = 2 * np.pi * np.arange(ns) / ns
    for f, s in zip(frames, steps):
        if f["arms"] is None:
            a = first if s == 0 else tab[s % period]
            f["arms"] = np.tile(a, (len(f["xyt"]), 1))
        if f["ring"] is None:
            c = np.array([W / 2, H / 2]) if s == 0 else f["xyt"][:, :2].mean(0)
            f["ring"] = np.c_[c[0] + R * np.cos(ang), c[1] + R * np.sin(ang)]
        f["inferred"] = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", metavar="LABEL=EXP_DIR:TRIAL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-dist", default="65")
    ap.add_argument("--margin", type=int, default=80)
    ap.add_argument("--suptitle", default="gait-sweep examples")
    ap.add_argument("--infer-arms", metavar="CALIB_EXP_DIR", default=None,
                    help="for a run with no render.npz: arms from this same-gait run's swarm-wide arm angle "
                         "at the same point of the cycle, ring as the nominal polygon (see infer_frames)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    calib = arm_table(a.infer_arms) if a.infer_arms else None

    pygame.init()
    runs = []
    for x in a.cells:
        label, rest = x.split("=", 1)
        d, trial = rest.rsplit(":", 1)
        name = os.path.basename(os.path.normpath(d))
        cfg = json.load(open(os.path.join(d, "config_snapshot.json"), encoding="utf-8"))
        fps = cfg.get("RENDER_FPS_HEADLESS", 60)
        T = int(pd.read_csv(os.path.join(d, f"{name}_trial_stats.csv")).set_index("trial").loc[trial, "frames"])
        npz = os.path.join(d, trial, f"{trial}_render.npz")
        if os.path.exists(npz):
            with np.load(npz) as r:
                stride = int(r["stride"])
        else:
            stride = 2      # as render_snapshots.py: a run with no render state is drawn bodies only
        steps = [0, (T - 1) // stride * stride]     # first frame, last step that also has render state
        check_resources(a.out_dir)
        snap, frames = load_run(os.path.join(d, trial), steps, a.max_dist)
        _, _, adeg, fhz = decode(name.split("_")[0])     # a862_1000 -> a862
        gait = f"{adeg:g}°, {fhz:g} Hz"
        if calib is not None and not os.path.exists(npz):
            cname = os.path.basename(os.path.normpath(a.infer_arms)).split("_")[0]
            if cname[-2:] != name.split("_")[0][-2:]:
                raise SystemExit(f"--infer-arms: {cname} is not the gait of {name}")
            infer_frames(snap, frames, steps, calib)
        print(f"{label}: {name}/{trial} steps {steps}", flush=True)
        runs.append(dict(label=label, name=name, trial=trial, snap=snap, frames=frames, secs=[s / fps for s in steps], gait=gait))

    pts = np.vstack([np.vstack([f["xyt"][:, :2]] + ([f["ring"]] if f["ring"] is not None else []))
                     for r in runs for f in r["frames"]])
    W, H = int(runs[0]["snap"]["W"]), int(runs[0]["snap"]["H"])
    x0, y0 = (np.floor(pts.min(0)) - a.margin).astype(int)
    x1, y1 = (np.ceil(pts.max(0)) + a.margin).astype(int)
    crop = (max(0, x0), max(0, y0), min(W, x1), min(H, y1))
    ds = int(runs[0]["snap"].get("VIDEO_DOWNSCALE", 1))

    fig, axes = plt.subplots(2, len(runs), figsize=(max(4.2 * len(runs), 5.6), 10.4 + (0.5 if len(runs) < 3 else 0)), facecolor=SURFACE,
                             layout="constrained", squeeze=False)
    rows = []
    for j, r in enumerate(runs):
        for i, (f, sec) in enumerate(zip(r["frames"], r["secs"])):
            img = draw(r["snap"], f, crop, ds, bodies_only=False)
            pygame.image.save(img, os.path.join(a.out_dir, f"{r['name']}_{r['trial']}_t{sec:03.0f}s.png"))
            ax = axes[i, j]
            ax.imshow(pygame.surfarray.array3d(img).swapaxes(0, 1))
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color("#d0cfca")
            ax.set_title(f"{r['label']}: {r['name']} ({r['gait']}), {r['trial']}, t = {sec:.0f} s\n"
                         f"largest group {f['largest']} · ≥6: {f['share6'] * 100:.0f}% · ≥3: {f['share3'] * 100:.0f}%"
                         + ("\narms and ring inferred (not saved by this run)" if f.get("inferred") else ""),
                         fontsize=9.5, fontweight="normal")
            rows.append(dict(label=r["label"], exp=r["name"], trial=r["trial"], t_s=sec, largest=f["largest"],
                             share_ge6=f["share6"], n_ge6=f["n6"], share_ge3=f["share3"]))
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "sweep_examples.csv"), index=False)
    fig.legend(handles=[Patch(color=c, label=f"robot in a group of size {k}") for k, c in CLASS_COLORS.items()],
               loc="outside lower center", ncol=3 if len(runs) >= 3 else 1, frameon=False, fontsize=9.5)
    fig.suptitle(f"{a.suptitle}:{' ' if len(runs) >= 3 else chr(10)}start (top) and end (bottom)",
                 fontsize=11, fontweight="normal")
    fig.savefig(os.path.join(a.out_dir, "sweep_examples.png"), dpi=170, facecolor=SURFACE)
    crf.strip_text(fig)
    for ax in axes.ravel():
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(os.path.join(a.out_dir, "sweep_examples_bare.png"), dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    pygame.quit()
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
