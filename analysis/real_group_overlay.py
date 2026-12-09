"""
real_group_overlay.py
---------------------
Re-render the hardware overlay videos from the recorded ArUco detections, in
the simulation snapshot style: no text, one dot per robot centre, a line for
every within-group link, coloured by the size of the robot's group:

    size 1-2   grey        #c4c4c4
    size 3-5   light blue  #9ecae1
    size >= 6  dark blue   #2171b5

(the CLASS_COLORS of analysis/render_snapshots.py).

Usage:
    python analysis/real_group_overlay.py D:/UMich-Smarticles/videos/1105_sim2real_exp/11_12
    python analysis/real_group_overlay.py <dir> --stamps 1112_185734 --jobs 1
    python analysis/real_group_overlay.py <dir> --preview 3000   # one PNG, no video
    # cropped, denoised, smaller file in one pass (-> <stamp>_group_overlay_crop.mp4),
    # as used for D:/UMich-Smarticles/videos/supplementary (pile of parked robots at x>1450
    # left out of the window; the cut-off timestamp at the top left is inpainted):
    python analysis/real_group_overlay.py <dir> --crop 1200:1080:160:0 --inpaint 0:8:125:32 \
        --vf hqdn3d=3:3:6:6 --crf 26 --preset slow

Output: <dir>/group_overlay/<stamp>_group_overlay.mp4 (same size/fps as the source),
H.264 through ffmpeg (libx264 if that ffmpeg has it, otherwise Windows'
h264_mf at --bitrate). Written to a .part file first and renamed when done, so
a failed run leaves the previous video in place. --codec mp4v gives the old
OpenCV mp4v output (no ffmpeg needed, ~1 GB per 8 min).

Every source frame is first brightened by one fixed gain (--gain, default
1.25: the 11_12 floor sits at grey ~190 and goes to ~237), the same for all
trials, then the overlay is drawn on top so its colours are unchanged.
The old look: --gain 1 --dot-r 9 --line-w 4 --outline-w 1.5 --codec mp4v.

Where everything comes from
===========================
* Positions: record<stamp>.csv, one row per recognised frame (row r <-> video
  frame r * DETECT_EVERY_N, exactly as the hardware render_overlay_video maps
  them). A robot that was not detected is written as 0,0,0 and is not drawn.
* Groups and links are recomputed from those positions with the hardware rule
  (grouping.py): Delaunay edges no longer than GROUP_MAX_DIST pixels, groups
  are connected components. The links drawn are therefore exactly the edges
  that put robots in the same group, not a cosmetic spanning tree. The
  recomputed partition is checked against group<stamp>.csv and the agreement
  is printed -- it should be 100%.
* Frames between two recognised frames are filled the way the original overlay
  does it (OVERLAY_INTERP): positions are interpolated linearly, while
  membership and links stay those of the earlier recognised frame, so no split
  or merge is drawn that was not measured. Gaps longer than
  OVERLAY_INTERP_MAX_GAP frames hold the last recognised frame.

DETECT_EVERY_N, GROUP_MAX_DIST and OVERLAY_INTERP_MAX_GAP are read from
config<stamp>.txt. The source video's timestamp watermark (top left) is part of
the recorded pixels and stays.
"""

import argparse
import glob
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

# Size classes: (lowest size in class, BGR colour)
def _bgr(hexstr):
    h = hexstr.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))

CLASSES = [(1, _bgr("#c4c4c4")), (3, _bgr("#9ecae1")), (6, _bgr("#2171b5"))]
OUTLINE = _bgr("#3a3a3a")
SHIFT = 4                       # cv2 sub-pixel drawing: coords * 2**SHIFT
SCALE = 1 << SHIFT


def class_of(size):
    c = 0
    for k, (lo, _col) in enumerate(CLASSES):
        if size >= lo:
            c = k
    return c


# -----------------------------------------------------------------------------
# Inputs
# -----------------------------------------------------------------------------

def read_config(path):
    """The few run parameters this needs, from config<stamp>.txt."""
    cfg = {"DETECT_EVERY_N": 2, "GROUP_MAX_DIST": 100.0,
           "OVERLAY_INTERP_MAX_GAP": 6, "marker_to_index": None}
    if not os.path.isfile(path):
        return cfg
    txt = open(path, encoding="utf-8").read()
    for key, typ in (("DETECT_EVERY_N", int), ("GROUP_MAX_DIST", float),
                     ("OVERLAY_INTERP_MAX_GAP", int)):
        m = re.search(rf"^\s*{key}\s+([-\d.]+)\s*$", txt, re.M)
        if m:
            cfg[key] = typ(float(m.group(1)))
    m = re.search(r"marker id -> .*?\]\s*\n\s*(.+)", txt)
    if m:
        cfg["marker_to_index"] = {int(a): int(b) for a, b in
                                  re.findall(r"(\d+)->(\d+)", m.group(1))}
    return cfg


def load_record(path):
    """-> (row index array, xy (rows, robots, 2) with NaN where undetected)."""
    df = pd.read_csv(path)
    idx = df.iloc[:, 0].to_numpy(int)
    xcols = [c for c in df.columns if re.fullmatch(r"\d+_\d+x", str(c))]
    ycols = [c.replace("x", "y") for c in xcols]
    xy = np.stack([df[xcols].to_numpy(float), df[ycols].to_numpy(float)], axis=2)
    missing = ~np.isfinite(xy).all(axis=2) | ((xy[..., 0] == 0) & (xy[..., 1] == 0))
    xy[missing] = np.nan
    return idx, xy


def group_frame(xy, max_dist):
    """
    Hardware grouping on one frame.
    -> (robot indices present, their xy, edges as index pairs into that list,
        group size per present robot)
    """
    present = np.where(np.isfinite(xy).all(axis=1))[0]
    pts = xy[present]
    n = len(pts)
    edges = np.zeros((0, 2), int)
    if n >= 2:
        try:
            s = Delaunay(pts).simplices
            e = np.sort(np.concatenate((s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]])), axis=1)
            e = np.unique(e, axis=0)
            d = np.hypot(*(pts[e[:, 0]] - pts[e[:, 1]]).T)
            edges = e[d <= max_dist]
        except Exception:          # too few / collinear points: no edges, like grouping.py
            pass
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(a) for a in range(n)], int)
    _, inv, counts = np.unique(roots, return_inverse=True, return_counts=True)
    return present, pts, edges, counts[inv], inv


def check_against_groups(group_csv, keys, marker_to_index):
    """Fraction of recognised frames whose recomputed partition equals the csv's."""
    if not os.path.isfile(group_csv):
        return None
    g = pd.read_csv(group_csv, usecols=["Step", "member_ids"], dtype={"member_ids": str})
    m2i = marker_to_index or {}
    rec = {}
    for step, mem in zip(g["Step"].to_numpy(), g["member_ids"].to_numpy()):
        rec.setdefault(int(step), set()).add(
            frozenset(m2i.get(int(x), int(x)) for x in mem.split()))
    same = total = 0
    for step, (present, _pts, _e, _sz, lab) in keys.items():
        mine = {}
        for r, l in zip(present, lab):
            mine.setdefault(int(l), set()).add(int(r))
        mine = {frozenset(v) for v in mine.values()}
        theirs = rec.get(step, set())
        if not mine and not theirs:
            continue
        total += 1
        same += mine == theirs
    return same, total


# -----------------------------------------------------------------------------
# Drawing
# -----------------------------------------------------------------------------

def draw(frame, pts, edges, sizes, dot_r, line_w, outline_w):
    """Lines under dots; within each layer small classes first so big groups sit on top."""
    cls = np.array([class_of(int(s)) for s in sizes], int)
    P = np.round(pts * SCALE).astype(np.int32)
    for c in range(len(CLASSES)):
        col = CLASSES[c][1]
        for a, b in edges:
            if cls[a] == c:
                cv2.line(frame, tuple(P[a]), tuple(P[b]), col, line_w,
                         cv2.LINE_AA, SHIFT)
    r_out = int(round((dot_r + outline_w) * SCALE))
    r_in = int(round(dot_r * SCALE))
    for c in range(len(CLASSES)):
        col = CLASSES[c][1]
        for i in np.where(cls == c)[0]:
            if outline_w > 0:
                cv2.circle(frame, tuple(P[i]), r_out, OUTLINE, -1, cv2.LINE_AA, SHIFT)
            cv2.circle(frame, tuple(P[i]), r_in, col, -1, cv2.LINE_AA, SHIFT)
    return frame


def keyframe_table(record_csv, cfg):
    """-> (sorted video frame numbers, {step: grouped frame}, {video frame: step})"""
    idx, xy = load_record(record_csv)
    every = cfg["DETECT_EVERY_N"]
    keys, vidx, step_of = {}, [], {}
    for r, row in zip(idx, xy):
        if not np.isfinite(row).all(axis=1).any():
            continue                       # nothing recognised: a gap, like the original
        keys[int(r)] = group_frame(row, cfg["GROUP_MAX_DIST"])
        v = int(r) * every
        vidx.append(v)
        step_of[v] = int(r)
    return vidx, keys, step_of


def frame_geometry(k, idx, vidx, keys, step_of, max_gap):
    """Positions/edges/sizes to draw at video frame idx, given current keyframe k."""
    present, pts, edges, sizes, _lab = keys[step_of[vidx[k]]]
    gap = vidx[k + 1] - vidx[k] if k + 1 < len(vidx) else 0
    if gap > 0 and idx > vidx[k] and (max_gap <= 0 or gap <= max_gap):
        t = (idx - vidx[k]) / gap
        p1, x1 = keys[step_of[vidx[k + 1]]][:2]
        where1 = {int(r): j for j, r in enumerate(p1)}
        pts = pts.copy()
        for i, r in enumerate(present):
            j = where1.get(int(r))
            if j is not None:
                pts[i] = (1 - t) * pts[i] + t * x1[j]
    return pts, edges, sizes


# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------

def find_ffmpeg(explicit=None):
    """--ffmpeg, else PATH, else imageio-ffmpeg, else any conda env's copy."""
    if explicit:
        return explicit
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    envs = os.path.dirname(sys.prefix)            # .../miniconda3/envs
    for pat in (os.path.join(envs, "*", "Library", "bin", "ffmpeg.exe"),
                os.path.join(os.path.dirname(envs), "Library", "bin", "ffmpeg.exe"),
                os.path.join(envs, "*", "bin", "ffmpeg")):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def pick_h264(ffmpeg, bitrate, crf=20, preset="medium"):
    """-> encoder arguments for the best H.264 encoder this ffmpeg has."""
    enc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True,
                         text=True).stdout
    if re.search(r"^\s*V\S*\s+libx264\s", enc, re.M):
        return ["-c:v", "libx264", "-preset", preset, "-crf", f"{crf:g}", "-pix_fmt", "yuv420p"]
    if re.search(r"^\s*V\S*\s+h264_mf\s", enc, re.M):
        return ["-c:v", "h264_mf", "-b:v", bitrate, "-pix_fmt", "nv12"]
    raise RuntimeError(f"{ffmpeg} has neither libx264 nor h264_mf")


class FFmpegWriter:
    """Raw BGR frames piped into ffmpeg; same write/isOpened/release as cv2.VideoWriter."""

    def __init__(self, path, fps, size, ffmpeg, enc_args, vf=None):
        w, h = size
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
               *(["-vf", vf] if vf else []), *enc_args,
               "-r", f"{fps:g}", "-movflags", "+faststart", "-f", "mp4", path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def isOpened(self):
        return self.p.poll() is None

    def write(self, frame):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def release(self):
        if self.p.stdin and not self.p.stdin.closed:
            self.p.stdin.close()
        rc = self.p.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with {rc}")


def gain_lut(gain):
    return np.clip(np.arange(256) * gain, 0, 255).round().astype(np.uint8)


def parse_box(s):
    """'A:B:C:D' -> tuple of 4 ints, or None."""
    if not s:
        return None
    v = tuple(int(x) for x in s.split(":"))
    if len(v) != 4:
        raise ValueError(f"need 4 numbers A:B:C:D, got {s!r}")
    return v


def inpaint_rect(frame, rect, pad=12):
    """Fill rect (x, y, w, h) from the pixels around it (hides a burned-in watermark)."""
    x, y, w, h = rect
    H, W = frame.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    roi = frame[y0:y1, x0:x1]
    mask = np.zeros(roi.shape[:2], np.uint8)
    mask[y - y0:y - y0 + h, x - x0:x - x0 + w] = 255
    frame[y0:y1, x0:x1] = cv2.inpaint(roi, mask, 5, cv2.INPAINT_TELEA)
    return frame


def finish(frame, opts):
    """Crop to the output window, then inpaint (rect is in output coordinates)."""
    if opts.get("crop"):
        cw, ch, cx, cy = opts["crop"]
        frame = np.ascontiguousarray(frame[cy:cy + ch, cx:cx + cw])
    if opts.get("inpaint"):
        inpaint_rect(frame, opts["inpaint"])
    return frame


def render(job):
    (stamp, exp_dir, out_dir, opts) = job
    src = os.path.join(exp_dir, f"{stamp}.mp4")
    cfg = read_config(os.path.join(exp_dir, f"config{stamp}.txt"))
    vidx, keys, step_of = keyframe_table(os.path.join(exp_dir, f"record{stamp}.csv"), cfg)
    chk = check_against_groups(os.path.join(exp_dir, f"group{stamp}.csv"), keys,
                               cfg["marker_to_index"])
    chk_s = (f"partition matches group csv in {chk[0]}/{chk[1]} frames"
             if chk else "no group csv to check against")
    if not vidx:
        return f"{stamp}: no recognised frames, skipped"

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return f"{stamp}: cannot open {src}"
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    s = w / 1920.0
    dot_r = opts["dot_r"] * s
    line_w = max(1, int(round(opts["line_w"] * s)))
    outline_w = opts["outline_w"] * s
    max_gap = cfg["OVERLAY_INTERP_MAX_GAP"]
    lut = gain_lut(opts["gain"]) if opts["gain"] != 1 else None

    if opts["preview"] is not None:
        f_no = int(opts["preview"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_no)
        ok, frame = cap.read()
        cap.release()
        if lut is not None:
            frame = cv2.LUT(frame, lut)
        k = max(0, int(np.searchsorted(vidx, f_no, side="right")) - 1)
        if opts["overlay"]:
            draw(frame, *frame_geometry(k, f_no, vidx, keys, step_of, max_gap),
                 dot_r, line_w, outline_w)
        out = os.path.join(out_dir, f"{stamp}_preview_{f_no}.png")
        cv2.imwrite(out, finish(frame, opts))
        return f"{stamp}: {chk_s}; preview -> {out}"

    name = f"{stamp}{'_group_overlay' if opts['overlay'] else ''}{opts['suffix']}"
    out = os.path.join(out_dir, f"{name}.mp4")
    part = os.path.join(out_dir, f"{name}.part.mp4")
    ow, oh = (opts["crop"][0], opts["crop"][1]) if opts.get("crop") else (w, h)
    if opts["enc_args"] is None:
        wr = cv2.VideoWriter(part, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    else:
        wr = FFmpegWriter(part, fps, (ow, oh), opts["ffmpeg"], opts["enc_args"], opts["vf"])
    if not wr.isOpened():
        cap.release()
        return f"{stamp}: cannot create {part}"
    t0 = time.perf_counter()
    idx = k = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if lut is not None:
                frame = cv2.LUT(frame, lut)
            while k + 1 < len(vidx) and vidx[k + 1] <= idx:
                k += 1
            if opts["overlay"]:
                draw(frame, *frame_geometry(k, idx, vidx, keys, step_of, max_gap),
                     dot_r, line_w, outline_w)
            wr.write(finish(frame, opts))
            idx += 1
    finally:
        wr.release()
        cap.release()
    chk_out = cv2.VideoCapture(part)
    n_out = int(chk_out.get(cv2.CAP_PROP_FRAME_COUNT))
    chk_out.release()
    if abs(n_out - idx) > 1:
        return f"{stamp}: wrote {idx} frames but {part} has {n_out}; kept as .part"
    os.replace(part, out)
    return (f"{stamp}: {chk_s}; {idx} frames in {time.perf_counter() - t0:.0f}s,"
            f" {os.path.getsize(out) / 1e6:.0f} MB -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp_dir")
    ap.add_argument("--stamps", nargs="+", default=None,
                    help="only these trials (default: every record<stamp>.csv with a video)")
    ap.add_argument("--out", default=None, help="default <exp_dir>/group_overlay")
    ap.add_argument("--jobs", type=int, default=3, help="videos rendered at once")
    ap.add_argument("--dot-r", type=float, default=18.0,
                    help="dot radius, px at 1920 wide (in-group neighbours sit ~67 px apart)")
    ap.add_argument("--line-w", type=float, default=9.0, help="link width, px at 1920 wide")
    ap.add_argument("--outline-w", type=float, default=3.0,
                    help="dark rim around dots so grey stays visible on white markers; 0 = none")
    ap.add_argument("--gain", type=float, default=1.25,
                    help="brightness gain applied to every source pixel before drawing; 1 = none")
    ap.add_argument("--codec", choices=["h264", "mp4v"], default="h264")
    ap.add_argument("--bitrate", default="6M",
                    help="h264_mf target bitrate (ignored when ffmpeg has libx264, which uses --crf)")
    ap.add_argument("--crf", type=float, default=20, help="libx264 CRF")
    ap.add_argument("--preset", default="medium", help="libx264 preset")
    ap.add_argument("--vf", default=None,
                    help="ffmpeg filter applied to the output frames, e.g. hqdn3d=3:3:6:6")
    ap.add_argument("--crop", default=None, metavar="W:H:X:Y",
                    help="write only this window of the frame (overlay is drawn first)")
    ap.add_argument("--inpaint", default=None, metavar="X:Y:W:H",
                    help="fill this rectangle of the OUTPUT frame from its surroundings,"
                         " e.g. a cut-off timestamp watermark")
    ap.add_argument("--no-overlay", action="store_true",
                    help="same gain/crop/inpaint/encoding but draw nothing (-> <stamp><suffix>.mp4)")
    ap.add_argument("--suffix", default=None,
                    help="appended to <stamp>_group_overlay (default '_crop' with --crop, else '')")
    ap.add_argument("--ffmpeg", default=None, help="ffmpeg executable (default: searched)")
    ap.add_argument("--preview", type=int, default=None, metavar="FRAME",
                    help="write one annotated PNG of this video frame instead of the video")
    args = ap.parse_args()

    stamps = args.stamps or sorted(
        os.path.basename(p)[len("record"):-len(".csv")]
        for p in glob.glob(os.path.join(args.exp_dir, "record*.csv"))
        if os.path.isfile(os.path.join(args.exp_dir,
                                       os.path.basename(p)[len("record"):-len(".csv")] + ".mp4")))
    out_dir = args.out or os.path.join(args.exp_dir, "group_overlay")
    os.makedirs(out_dir, exist_ok=True)
    ffmpeg, enc_args = None, None
    if args.codec == "h264" and args.preview is None:
        ffmpeg = find_ffmpeg(args.ffmpeg)
        if ffmpeg is None:
            sys.exit("no ffmpeg found: pass --ffmpeg <path>, install imageio-ffmpeg, "
                     "or use --codec mp4v")
        enc_args = pick_h264(ffmpeg, args.bitrate, args.crf, args.preset)
        print(f"ffmpeg: {ffmpeg}\n  encoder: {' '.join(enc_args)}")
    opts = {"dot_r": args.dot_r, "line_w": args.line_w, "outline_w": args.outline_w,
            "gain": args.gain, "preview": args.preview,
            "ffmpeg": ffmpeg, "enc_args": enc_args, "vf": args.vf,
            "crop": parse_box(args.crop), "inpaint": parse_box(args.inpaint),
            "overlay": not args.no_overlay,
            "suffix": args.suffix if args.suffix is not None else ("_crop" if args.crop else "")}
    jobs = [(s, args.exp_dir, out_dir, opts) for s in stamps]
    print(f"{len(jobs)} trials: {' '.join(stamps)}")
    n = min(max(1, args.jobs), len(jobs))
    if n > 1:
        with mp.Pool(n) as pool:
            for msg in pool.imap_unordered(render, jobs):
                print(" ", msg, flush=True)
    else:
        for j in jobs:
            print(" ", render(j), flush=True)


if __name__ == "__main__":
    main()
