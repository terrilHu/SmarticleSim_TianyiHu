"""
interaction_clips.py
--------------------
Simulated counterparts of the hardware clips of SM3 (individual interaction
modes, D:/UMich-Smarticles/figure/supplementary/*.mp4): two or three robots on
an open floor (no ring), started from the hardware clip's first frame, run for
the clip's length, and drawn on the clip's own 1080 x 1080 frame in the style of
the simulation's group videos (analysis/render_group_video.py): each body filled
by its group's size class (grey 1-2, light blue 3-5, dark blue 6+), grey arms.

Physics is the simulation's, step for step: Smarticle3Link bodies, gait
commands applied by gait.apply_command, and the loop of
TrialRunner._run_frames (PD + feed-forward, tanh rate clamp, V_MAX / W_MAX
caps, per-step LIN_DAMP / ANG_DAMP, dt = 1/180 s, 60 solver iterations).
Differences from a trial: no ring, no warm-up ramp (the arms start straight,
which is where the hardware clips start too, and every gait here has phase
slot 8, i.e. theta = A sin(omega t) from t = 0), and no random initial impulse,
so each clip is deterministic. Each hardware clip starts 0.16-0.25 s before its
robots move (START, measured from the arm turnarounds); the simulated robots
wait as long, so the arms swing in step with the clip.

Gaits: trans = 861 (joints in phase, 90 deg, 0.5 Hz), cis = -851 (antiphase,
75 deg, 0.5 Hz).

Placement is read off the hardware clip (centres from the overlay dots, headings
from the arms) and then adjusted by hand for the qualitative outcome; this is a
qualitative comparison, not a reconstruction. Coordinates are clip pixels
(x right, y down), heading in degrees in the same frame (atan2(dy, dx) of the
body's +x end, the end that carries joint 2). Pymunk coordinates are used as
screen coordinates without a flip, as in the simulation's own videos, so arm
rotation directions match the hardware: for theta > 0 a trans robot's joint-1
arm swings toward the body's -y side, and a cis robot opens its "U" toward -y.

Grouping is the analysis rule: robots whose centres are <= 65 sim px apart are
linked, groups are the connected components.

Usage:
    python interaction_clips.py                      # all clips
    python interaction_clips.py trans-cis_split --sheet   # one clip, + contact sheet
    python interaction_clips.py --list

Output (default --out-dir D:/UMich-Smarticles/figure/supplementary/sim):
    <name>_sim.mp4             simulation alone, same size / fps / length as the clip
    <name>_real_vs_sim.mp4     hardware | simulation side by side (with --pair, default on)
    <name>_sheet.png           with --sheet: 2 rows x 9 frames, hardware over simulation
"""

import argparse
import math
import os
import shutil
import subprocess
import sys

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame
import pymunk
import cv2

import config as cfg
from config import RATE_LIM, V_MAX, W_MAX, LIN_DAMP, ANG_DAMP, SPACE_DAMP
from smarticle import Smarticle3Link
from gait import GaitState, apply_command
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

REAL_DIR = "D:/UMich-Smarticles/figure/supplementary"
OUT_DIR = os.path.join(REAL_DIR, "sim")

TRANS, CIS = 861, -851
K = 2.72            # clip px per sim px: a touching stacked pair is 112 px apart in the clips, 41 in the sim
DT = 1.0 / 180.0
MAX_DIST = 65.0     # sim px, the analysis grouping threshold

# name -> robots as (x_px, y_px, heading_deg, command), clip coordinates.
#
# "measured" = read off the hardware clip's first frame. Where the value used differs, it was
# chosen by scanning small offsets of that robot (a few sim px, 5-20 deg) and taking the nearest
# start that gives the hardware outcome with a single change of grouping:
#   * a trans pair is started 4.4 sim px apart instead of touching in the two split clips and in
#     trans-cis_none (kept the same there, so "none" vs "split" differ only in the cis robot).
#     Touching sim bodies lock (body-body friction 10 x 10 = 100), so a touching pair turns as one
#     rigid unit and cannot be pried apart, while the hardware pair counter-rotates within 0.5 s.
#     With the gap, trans-cis_none still does not split for any of 100 cis poses around the
#     measured one (x -45..+15 px, y -15..+30 px, -20..+20 deg). At the measured pose of the third
#     robot neither split clip splits, with or without the gap.
#   * cis-cis_align and trans-trans_merge end in a staggered stack whose centre spacing is right
#     at the 65 px threshold, in the sim (64.5-69 px) as on hardware (~65 and ~62 px), so whether
#     the link shows is decided by a few px of the start.
SCENARIOS = {
    "cis-cis_align": [
        (497, 627, 180, CIS),
        (621, 549, 200, CIS),       # measured (633, 537, 205): ends 69 px apart, ungrouped
    ],
    "cis-cis_push": [
        (493, 630, 0, CIS),
        (614, 524, 189, CIS),
    ],
    "trans-trans_merge": [
        (535, 728, 0, TRANS),
        (540, 614, 0, TRANS),
        (649, 472, 12, TRANS),      # measured (655, 466, 32): ends stacked 68 px apart, ungrouped
    ],
    "trans-trans_split": [
        (373, 686, 0, TRANS),
        (378, 560, 0, TRANS),       # measured (378, 572): touching
        (780, 490, -25, TRANS),     # measured (810, 460, -45): pair never splits
    ],
    "trans-cis_none": [
        (342, 634, 0, TRANS),
        (336, 508, 0, TRANS),       # measured (336, 520): touching
        (789, 481, 160, CIS),
    ],
    "trans-cis_split": [
        (351, 638, 0, TRANS),
        (349, 512, 0, TRANS),       # measured (349, 524): touching
        (767, 458, -18, CIS),       # measured (812, 458, -28): pair never splits
    ],
    "trans-cis_push": [
        # the cis robot's U opens downward at the first turnaround, so heading 163, not -17 (-17
        # pushes it off only at 1.46 s, the hardware at 0.5 s)
        (522, 419, 163, CIS),       # measured (522, 422): all three in one group for a frame at 0.46 s
        (538, 562, -3, TRANS),
        (561, 749, -2, TRANS),
    ],
    # a single robot, one gait each (centre and heading from the arm tips in the first frame)
    "trans": [
        (550, 564, -1.3, TRANS),
    ],
    "cis": [
        (550, 564, 178.7, CIS),     # its U opens downward on the first swing, hence 180 rather than 0
    ],
}

# Clip time (s) at which the hardware gait starts; until then the robots sit still with straight arms.
# Fitted to the arm turnarounds (least red-pixel change between successive content frames; the clips
# hold each frame twice, i.e. 12 fps content): they are 1.00 s apart in every clip, as 0.5 Hz gives,
# and the first, theta = A, comes 0.5 s after the start. Each value was then checked by overlaying the
# simulated arms on the clip (mid-swing frames are the most sensitive; trans and cis were set that way).
# find_start_delay(), printed on each run, agrees to within one content frame (0.04-0.08 s, it tends
# to read late); a one-frame difference does not show in the video.
START = {
    "cis-cis_align": 0.19,
    "cis-cis_push": 0.25,
    "trans-trans_merge": 0.25,
    "trans-trans_split": 0.16,
    "trans-cis_none": 0.25,
    "trans-cis_split": 0.25,
    "trans-cis_push": 0.20,
    "trans": 0.25,
    "cis": 0.25,
}

# ── drawing ─────────────────────────────────────────────────────────────────
# The style of the simulation's own group videos (analysis/render_group_video.py, via
# render_snapshots.draw): each body filled with its group's size-class colour, arms in neutral grey,
# larger classes drawn on top, no outlines and no overlay.
BG = (255, 255, 255)
CLASS_RGB = {1: (0xc4, 0xc4, 0xc4), 3: (0x9e, 0xca, 0xe1), 6: (0x21, 0x71, 0xb5)}
ARM_RGB = (0x8a, 0x89, 0x84)
SS = 2                                    # supersampling factor


def size_class_rgb(size):
    return CLASS_RGB[6] if size >= 6 else CLASS_RGB[3] if size >= 3 else CLASS_RGB[1]


def find_ffmpeg():
    for p in (shutil.which("ffmpeg"),
              os.path.expandvars(r"%LOCALAPPDATA%\Programs\Python\Python312\Lib\site-packages"
                                 r"\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe")):
        if p and os.path.exists(p):
            return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("no ffmpeg found")


# ── simulation ──────────────────────────────────────────────────────────────
def build(robots):
    space = pymunk.Space()
    space.damping = SPACE_DAMP
    space.iterations = 60
    space.collision_slop = 0.06
    sms = []
    for i, (x, y, hdg, cmd) in enumerate(robots):
        s = Smarticle3Link(space)
        s.id = i
        s.set_folded_pose(pymunk.Vec2d(x / K, y / K), math.radians(hdg), 0.0, 0.0)
        s.gait = GaitState(i)
        apply_command(s, s.gait, cmd, t=0.0, mode="initial")
        s.warmup_steps = 0
        sms.append(s)
    # report any overlap at t = 0
    for s in sms:
        for sh in s.shapes():
            for hit in space.shape_query(sh):
                if hit.shape.body not in s.bodies() and hit.contact_point_set.points:
                    d = min(p.distance for p in hit.contact_point_set.points)
                    if d < -0.5:
                        print(f"  warning: robot {s.id} overlaps another by {-d:.1f} px at t=0")
    return space, sms


def state(sms):
    return np.array([[s.main_body.position.x, s.main_body.position.y, s.main_body.angle,
                      s.left_body.angle - s.main_body.angle, s.right_body.angle - s.main_body.angle]
                     for s in sms])


def simulate(robots, n_frames, fps, t0=0.0):
    """States (n_frames, n, 5): x, y, psi, thL, thR. Frame k is clip time k / fps; the gait starts at
    clip time t0, so frame k is sampled at the first step with gait time t >= k / fps - t0 (frames
    before t0 hold the initial state)."""
    space, sms = build(robots)
    out = np.empty((n_frames, len(sms), 5))
    t, k = 0.0, 0
    while k < n_frames:
        if t >= k / fps - t0 - 1e-9:
            out[k] = state(sms)
            k += 1
            continue
        for s in sms:     # TrialRunner._run_frames, per step
            s.step_control(t)
            s.motor_L.rate = RATE_LIM * math.tanh(s.motor_L.rate / RATE_LIM)
            s.motor_R.rate = RATE_LIM * math.tanh(s.motor_R.rate / RATE_LIM)
            mb = s.main_body
            v = mb.velocity
            if v.length > V_MAX:
                v = v.normalized() * V_MAX
            mb.velocity = v * LIN_DAMP
            av = mb.angular_velocity
            if abs(av) > W_MAX:
                av = max(-W_MAX, min(W_MAX, av))
            mb.angular_velocity = av * ANG_DAMP
        space.step(DT)
        t += DT
    return out


def groups(xy):
    """(group size per robot, links). Components of the graph of centre pairs <= MAX_DIST: the
    components frame_group_columns finds (see its docstring), computed directly because with fewer
    than 3 robots its Delaunay path finds no edges at all."""
    n = len(xy)
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    links = [(i, j) for i in range(n) for j in range(i + 1, n) if d[i, j] <= MAX_DIST]
    _, labels = connected_components(csr_matrix(d <= MAX_DIST), directed=False)
    return np.bincount(labels)[labels], links


# ── rendering ───────────────────────────────────────────────────────────────
def _box(cx, cy, ang, ln, w):
    c, s = math.cos(ang), math.sin(ang)
    return [(cx + c * dx - s * dy, cy + s * dx + c * dy)
            for dx, dy in ((-ln / 2, -w / 2), (ln / 2, -w / 2), (ln / 2, w / 2), (-ln / 2, w / 2))]


def render(st, W, H):
    surf = pygame.Surface((W * SS, H * SS))
    surf.fill(BG)
    f = K * SS
    ml, mw, al, aw = cfg.MAIN_LEN, cfg.MAIN_W, cfg.ARM_LEN, cfg.ARM_W
    xy, psi = st[:, :2], st[:, 2]
    size, _ = groups(xy)
    P = lambda pts: [(x * f, y * f) for x, y in pts]
    # as render_snapshots.draw: robot by robot, arms then body, larger size classes on top
    for i in np.argsort(np.minimum(size, 6), kind="stable"):
        x, y, th, aL, aR = st[i]
        for sign, a in ((-1, aL), (1, aR)):
            hx, hy = sign * ml / 2 * math.cos(th), sign * ml / 2 * math.sin(th)
            ang = th + a
            ox, oy = sign * al / 2 * math.cos(ang), sign * al / 2 * math.sin(ang)
            pygame.draw.polygon(surf, ARM_RGB, P(_box(x + hx + ox, y + hy + oy, ang, al, aw)))
        pygame.draw.polygon(surf, size_class_rgb(size[i]), P(_box(x, y, th, ml, mw)))
    surf = pygame.transform.smoothscale(surf, (W, H))
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)    # (H, W, 3) RGB


# ── i/o ─────────────────────────────────────────────────────────────────────
def read_real(name):
    cap = cv2.VideoCapture(os.path.join(REAL_DIR, name + ".mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im[:, :, ::-1])
    return np.array(frames), fps


def encode(frames, fps, path, ffmpeg, crf=18):
    h, w = frames[0].shape[:2]
    tmp = path + ".part.mp4"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
           "-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit(f"ffmpeg failed on {path}")
    os.replace(tmp, path)


def find_start_delay(real, fps, half_period=1.0, quarter=0.5):
    """Clip time at which the gait starts, from the arm turnarounds of a hardware clip (real: (n, H, W,
    3) RGB). The clips hold each frame twice (12 fps content), so arm motion at frame k is the count of
    red pixels that differ from frame k - 2, which always spans one content change, centred on k - 1.
    Turnarounds are its minima (the smallest value within +-8 frames, well under the typical motion);
    they come every half_period s, the first one quarter s after the start."""
    hsv = np.array([cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2HSV) for f in real])
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h < 10) | (h > 170)) & (s > 120) & (v > 90)
    n = len(red)
    m = np.array([0, 0] + [int((red[k] ^ red[k - 2]).sum()) for k in range(2, n)], float)
    onset = int(np.argmax(m > 0.25 * m.max()))  # first frame of arm motion
    typ = np.median(m[onset:])
    turns = []
    for k in range(onset + 4, n - 2):
        w = m[max(onset + 2, k - 8):k + 9]
        if m[k] == w.min() and m[k] < 0.5 * typ and (not turns or k - turns[-1] > 8):
            turns.append(k)
    if not turns:
        return None
    # centre of each valley: a content change shows on two successive frames with nearly equal counts
    centre = []
    for k in turns:
        idx = np.arange(max(onset + 2, k - 3), min(n, k + 4))
        centre.append(idx[m[idx] < m[k] + 0.1 * typ].mean())
    t = (np.array(centre) - 1) / fps
    j = np.round((t - t[0]) / half_period)
    return float(np.mean(t - quarter - j * half_period))


def sheet(real, sim, path, cols=9):
    idx = np.linspace(0, len(sim) - 1, cols).round().astype(int)
    th = 240
    rows = [np.hstack([cv2.resize(src[i], (th, th), interpolation=cv2.INTER_AREA) for i in idx])
            for src in (real, sim)]
    cv2.imwrite(path, np.vstack(rows)[:, :, ::-1])


def timeline(st, fps):
    """Group-size history as text: one entry per change."""
    out, last = [], None
    for k, s in enumerate(st):
        size, _ = groups(s[:, :2])
        key = tuple(int(v) for v in size)
        if key != last:
            out.append(f"{k / fps:.2f}s {list(key)}")
            last = key
    return "  ".join(out)


def run(name, args, ffmpeg):
    real, fps = read_real(name)
    n, H, W = len(real), real.shape[1], real.shape[2]
    st = simulate(SCENARIOS[name], n, fps, START[name])
    d = find_start_delay(real, fps)
    print(f"{name}: {n} frames @ {fps:.3f} fps, gait from {START[name]:.2f} s "
          f"(measured {d:.2f} s)  groups: {timeline(st, fps)}")
    sim = np.array([render(s, W, H) for s in st])
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.sheet_only:
        encode(sim, fps, os.path.join(args.out_dir, f"{name}_sim.mp4"), ffmpeg)
        if args.pair:
            encode(np.concatenate([real, sim], axis=2), fps,
                   os.path.join(args.out_dir, f"{name}_real_vs_sim.mp4"), ffmpeg, crf=20)
    if args.sheet or args.sheet_only:
        sheet(real, sim, os.path.join(args.out_dir, f"{name}_sheet.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="scenarios (default: all)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--no-pair", dest="pair", action="store_false", help="skip the side-by-side video")
    ap.add_argument("--sheet", action="store_true", help="also write a contact sheet")
    ap.add_argument("--sheet-only", action="store_true", help="contact sheet only, no video")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for k, v in SCENARIOS.items():
            print(k, v)
        return
    names = args.names or list(SCENARIOS)
    bad = [x for x in names if x not in SCENARIOS]
    if bad:
        sys.exit(f"unknown scenario(s) {bad}; choose from {list(SCENARIOS)}")
    pygame.init()
    ffmpeg = None if args.sheet_only else find_ffmpeg()
    for name in names:
        run(name, args, ffmpeg)


if __name__ == "__main__":
    main()
