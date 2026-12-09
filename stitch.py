"""
stitch.py  ─  Join a chain of branches into one ordinary trial folder.

    python stitch.py <branch folder> [--out DIR] [--csv] [--render [render_trial args]]

Walks from the given branch up to its root trial and keeps, from each folder,
only the part before the next branch point:

    root     Steps 0 .. s1
    b1       Steps s1+1 .. s2          (b1 = root/branches/bNNN_..., and so on)
    leaf     Steps sk+1 .. end

and writes them as one trial on the root's time axes:

    trial_XXXX_POS_ALL.npz   (or .csv with --csv)
    trial_XXXX_render.npz    arm angles + ring outline, for render_trial.py
    trial_XXXX_gait_log.csv  each segment's rows from its own start onwards
    trial_XXXX_coverage.csv
    trial_XXXX_alignment.csv
    config_snapshot.json     the leaf's config (the root's arena and robots)
    segments.json            each segment's folder, Step / time range and
                             intervention -- the record of who changed what when

The result reads like any trial: batch_group_plots, group_persistence and
render_trial take the folder directly. Legacy pair-metric files (_impacts,
_GRs*) are not stitched.

    snapshots/               the chain's snapshots in time order (the root run's
                             up to the first branch point, then each branch's
                             from its branch point on), snapshots.csv as the
                             index, snapshots_sheet.png as a contact sheet

Default output folder: <leaf>/stitched/.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pos_all_io
from branch import read_branch_json, parent_of


def chain(leaf):
    """[(folder, branch_json or None)] from root to leaf."""
    out, f = [], os.path.abspath(leaf)
    while True:
        bj = read_branch_json(f)
        out.append((f, bj))
        if bj is None:
            break
        f = parent_of(f)
    return out[::-1]


def describe_intervention(iv, short=False):
    """One line for a segment: 'recorded', or what its branch changed."""
    if iv is None:
        return "recorded"
    if iv.get("continue"):
        return "continued"
    parts = []
    conf = iv.get("config")
    if conf:
        parts.append(f"config {os.path.splitext(os.path.basename(conf['file']))[0]}")
    fr = iv.get("cmd_a_fraction")
    if fr:
        parts.append(f"CMD_A_FRACTION {fr['fraction']:g} ({fr['cmd_a']:+d}: "
                     f"{fr['a_before']}->{fr['a_after']})")
    if iv.get("spec") is not None:
        roles = [r.get("selector", "?") for r in (iv["spec"].get("roles") or [])]
        parts.append("strategy" + (f" [{', '.join(roles)}]" if roles else ""))
    if iv.get("controller") and str(iv["controller"]).lower() == "none":
        parts.append("control off")
    if iv.get("cmd"):
        parts.append(f"cmd {iv['cmd']}")
    if iv.get("switch_mode"):
        parts.append(f"switch {iv['switch_mode']}")
    if short and conf:
        parts = parts[:2]
    return ", ".join(parts) or "branch"


# =============================================================================
# Snapshots
# =============================================================================

_ROOT_SNAP = re.compile(r"snapshot_(\d+)of(\d+)_t([0-9.]+)s\.png$")
_BR_SNAP   = re.compile(r"snapshot_t([0-9.]+)s(_branchpoint)?\.png$")


def find_root_snapshots(root_dir, tid, given=None):
    """
    The root run's snapshot folder. A run writes it next to its video, under
    videos/<experiment name>/ relative to the directory it was started from
    (the code directory when launched by experiments.py), not in the data
    folder -- so look in the likely places.
    """
    if given:
        return given if os.path.isdir(given) else None
    exp = os.path.basename(os.path.dirname(root_dir))
    sub = os.path.join("videos", exp, f"trial_{tid:04d}_snapshots")
    up1 = os.path.dirname(os.path.dirname(root_dir))
    for base in (HERE, os.getcwd(), up1, os.path.dirname(up1)):
        p = os.path.join(base, sub)
        if os.path.isdir(p):
            return p
    return None


def collect_snapshots(segs, out, tid, leaf_bj, root_snap_dir=None, sheet_cols=4):
    """
    One time-ordered snapshot set for the chain, in <out>/snapshots/:

        NN_t<sim>s_<segment>[_branchpoint].png   copies, in time order
        snapshots.csv                            time (sim and recorded),
                                                 segment, kind, source file
        snapshots_sheet.png                      contact sheet

    Each segment contributes the snapshots inside its own time span -- the
    root up to the first branch point, each branch from its branch point to
    the next -- so the set shows what actually happened along this chain.
    """
    fps = float(leaf_bj["fps"])
    t_rec0 = float(leaf_bj["t_rec0"])
    half = 0.5 / fps
    entries = []
    for i, (f, bj) in enumerate(segs):
        lo = None if bj is None else float(bj["t_sim"])
        hi = float(segs[i + 1][1]["t_sim"]) if i + 1 < len(segs) else None
        if bj is None:
            d = find_root_snapshots(f, tid, root_snap_dir)
            label, desc = "root", "recorded"
            if d is None:
                print("[stitch] [WARN] root run's snapshots not found (it may not have "
                      "taken any); pass --root-snapshots to include them")
                continue
            files = [(m, n) for n in os.listdir(d) for m in [_ROOT_SNAP.match(n)] if m]
            got = [(float(m.group(3)), "grid", os.path.join(d, n)) for m, n in files]
        else:
            d = os.path.join(f, (bj.get("snapshots") or {}).get("dir", "snapshots"))
            label = os.path.basename(f)[:4]
            desc = describe_intervention(bj["intervention"], short=True)
            if not os.path.isdir(d):
                print(f"[stitch] [WARN] {os.path.basename(f)} has no snapshots")
                continue
            got = []
            for n in os.listdir(d):
                m = _BR_SNAP.match(n)
                if m:
                    got.append((float(m.group(1)),
                                "branchpoint" if m.group(2) else "grid", os.path.join(d, n)))
            if not any(k == "branchpoint" for _, k, _ in got):
                print(f"[stitch] [WARN] {os.path.basename(f)}: no branch-point snapshot")
        for t, kind, p in got:
            if lo is not None and t < lo - half:
                continue
            if hi is not None and t > hi - half:
                continue                 # the next segment's branch point covers it
            entries.append({"t_sim": t, "t_rel": t - t_rec0, "segment": label,
                            "desc": desc, "kind": kind, "source": p})
    if not entries:
        print("[stitch] no snapshots to collect")
        return
    entries.sort(key=lambda e: (e["t_sim"], e["kind"] != "branchpoint"))

    sdir = os.path.join(out, "snapshots")
    if os.path.isdir(sdir):
        shutil.rmtree(sdir)
    os.makedirs(sdir)
    for i, e in enumerate(entries):
        name = (f"{i:02d}_t{e['t_sim']:07.2f}s_{e['segment']}"
                + ("_branchpoint" if e["kind"] == "branchpoint" else "") + ".png")
        shutil.copy2(e["source"], os.path.join(sdir, name))
        e["file"] = name
    pd.DataFrame(entries)[["file", "t_sim", "t_rel", "segment", "kind", "desc", "source"]] \
        .round({"t_sim": 4, "t_rel": 4}) \
        .to_csv(os.path.join(sdir, "snapshots.csv"), index=False)
    print(f"[stitch] {len(entries)} snapshots -> {sdir}")
    if sheet_cols:
        contact_sheet(entries, sdir, sheet_cols)


def contact_sheet(entries, sdir, cols, thumb_w=520):
    """A grid of the snapshots, captioned with time and segment; a coloured
    frame per segment, and a thick one on each branch point."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.init()
    font = pygame.font.Font(None, 26)
    palette = [(120, 120, 120), (31, 119, 180), (255, 127, 14), (44, 160, 44),
               (214, 39, 40), (148, 103, 189), (140, 86, 75), (227, 119, 194)]
    # One crop for every thumbnail -- the union of what is drawn in any of
    # them -- so the arena keeps the same scale and position across the sheet.
    imgs = [pygame.image.load(e["source"]) for e in entries]
    box = None
    for img in imgs:
        a = pygame.surfarray.pixels3d(img)
        ink = np.argwhere((a < 245).any(axis=2))
        del a
        if len(ink):
            (x0, y0), (x1, y1) = ink.min(0), ink.max(0)
            box = (x0, y0, x1, y1) if box is None else (
                min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1))
    if box is not None and len({img.get_size() for img in imgs}) == 1:
        m = 10
        W, H = imgs[0].get_size()
        r = pygame.Rect(max(0, box[0] - m), max(0, box[1] - m), 0, 0)
        r.width = min(W, box[2] + m + 1) - r.x
        r.height = min(H, box[3] + m + 1) - r.y
        imgs = [img.subsurface(r).copy() for img in imgs]

    seg_color, thumbs = {}, []
    for e, img in zip(entries, imgs):
        w, h = img.get_size()
        th = max(1, round(h * thumb_w / w))
        thumbs.append(pygame.transform.smoothscale(img, (thumb_w, th)))
        seg_color.setdefault(e["segment"], palette[len(seg_color) % len(palette)])
    cap_h, pad = 56, 12
    cell_h = max(t.get_height() for t in thumbs) + cap_h
    rows = math.ceil(len(thumbs) / cols)
    sheet = pygame.Surface((pad + cols * (thumb_w + pad), pad + rows * (cell_h + pad)))
    sheet.fill((255, 255, 255))
    for i, (e, t) in enumerate(zip(entries, thumbs)):
        x = pad + (i % cols) * (thumb_w + pad)
        y = pad + (i // cols) * (cell_h + pad)
        col = seg_color[e["segment"]]
        bp = e["kind"] == "branchpoint"
        sheet.blit(font.render(f"t = {e['t_rel']:.1f} s" + ("   branch point" if bp else ""),
                               True, col if bp else (20, 20, 20)), (x, y + 4))
        sheet.blit(font.render(f"{e['segment']}: {e['desc']}"[:52], True, col), (x, y + 28))
        sheet.blit(t, (x, y + cap_h))
        pygame.draw.rect(sheet, col, (x - 2, y + cap_h - 2, thumb_w + 4, t.get_height() + 4),
                         6 if bp else 2)
    path = os.path.join(sdir, "snapshots_sheet.png")
    pygame.image.save(sheet, path)
    print(f"[stitch] contact sheet -> {path}")


def one(folder, suffix):
    hits = [os.path.join(folder, n) for n in sorted(os.listdir(folder))
            if n.startswith("trial_") and n.endswith(suffix)]
    return hits[0] if hits else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("leaf", help="branch folder (the last segment)")
    ap.add_argument("--out", default=None, help="output folder (default <leaf>/stitched)")
    ap.add_argument("--csv", action="store_true", help="write POS_ALL as CSV instead of npz")
    ap.add_argument("--no-snapshots", action="store_true",
                    help="do not collect the segments' snapshots")
    ap.add_argument("--root-snapshots", default=None,
                    help="the root run's trial_XXXX_snapshots folder, if not found "
                         "under videos/<experiment>/")
    ap.add_argument("--sheet-cols", type=int, default=4,
                    help="columns of the snapshot contact sheet (0 = no sheet)")
    ap.add_argument("--render", nargs=argparse.REMAINDER, default=None,
                    help="then run analysis/render_trial.py on the result; "
                         "anything after --render is passed through to it")
    args = ap.parse_args(argv)

    segs = chain(args.leaf)
    if len(segs) < 2:
        sys.exit(f"{args.leaf} is not a branch folder (no branch.json)")
    out = os.path.abspath(args.out or os.path.join(args.leaf, "stitched"))
    os.makedirs(out, exist_ok=True)

    root_dir = segs[0][0]
    leaf_bj  = segs[-1][1]
    tid      = int(leaf_bj["trial_id"])
    prefix   = os.path.join(out, f"trial_{tid:04d}")

    # Segment bounds on the Step axis: folder i keeps [first_i, next_branch_step]
    bounds = []
    for i, (f, bj) in enumerate(segs):
        lo = 0 if bj is None else int(bj["first_step"])
        hi = int(segs[i + 1][1]["branch_step"]) if i + 1 < len(segs) else None
        bounds.append((lo, hi))

    # ── POS_ALL ──────────────────────────────────────────────────────────────
    # Written one segment at a time, so memory stays at one segment however
    # long the chain is (N=10000 x 500 s would be ~3.6 GB of float32 to hold,
    # and twice that while concatenating). Pass 1 reads only the npz headers
    # to size the output; pass 2 loads, slices and writes each segment.
    cuts = []                                   # (path, a, b) rows of each file
    n = None
    for (f, bj), (lo, hi) in zip(segs, bounds):
        path = pos_all_io.find_pos_all(f)
        if path is None:
            sys.exit(f"no POS_ALL in {f}")
        if path.endswith(".npz"):
            (n_rows, n_here, _), _dt = pos_all_io.npz_member_shape(path, "pos")
            with np.load(path) as z:
                s0 = int(z["step0"])
        else:                                   # a CSV root: load once to size it
            _pos, s0 = pos_all_io.load_array(path)
            n_rows, n_here = _pos.shape[:2]
            del _pos
        n = n_here if n is None else n
        if n_here != n:
            sys.exit(f"{path} has {n_here} robots, the chain has {n}")
        a = lo - s0
        b = (hi - s0 + 1) if hi is not None else n_rows
        if a != 0 and bj is not None:
            sys.exit(f"{path} starts at Step {s0}, expected {lo}")
        if b > n_rows or b <= a:
            sys.exit(f"{path} has Steps {s0}..{s0 + n_rows - 1}, need {lo}..{hi}")
        cuts.append((path, a, b))
    n_frames = sum(b - a for _, a, b in cuts)

    def pos_chunks():
        for path, a, b in cuts:
            print(f"[stitch] reading {path}", flush=True)
            pos, _ = pos_all_io.load_array(path)
            yield pos[a:b]
            del pos

    if args.csv:
        pos_path = prefix + "_POS_ALL.csv"
        with open(pos_path, "w", newline="") as fh:
            fh.write("Step,Agent_ID,X,Y,Theta\r\n")
            step = 0
            for part in pos_chunks():
                for s in range(0, len(part), 2000):
                    blk = part[s:s + 2000]
                    fh.write("".join(
                        f"{step + s + i},{j + 1},{r[0]:.4f},{r[1]:.4f},{r[2]:.4f}\r\n"
                        for i, fr in enumerate(blk) for j, r in enumerate(fr)))
                step += len(part)
    else:
        pos_path = prefix + "_POS_ALL.npz"
        pos_all_io.write_npz_streamed(
            pos_path, [("pos", (n_frames, n, 3), np.float32, pos_chunks())],
            scalars={"step0": np.int64(0)})
    print(f"[stitch] POS_ALL: {n_frames} frames x {n} robots -> {pos_path}")

    # ── Render state ─────────────────────────────────────────────────────────
    # Render frame r is Step r*stride. Each file starts at render_first
    # (0 for the root). Streamed like POS_ALL: arms first, then the ring.
    rcuts, fps, stride, rshape = [], None, None, {}
    for (f, bj), (lo, hi) in zip(segs, bounds):
        p = one(f, "_render.npz")
        if p is None:
            rcuts = None
            print(f"[stitch] no render state in {f}; skipping render.npz")
            break
        with np.load(p) as z:
            fps    = float(z["fps"]) if fps is None else fps
            stride = int(z["stride"]) if stride is None else stride
        (n_arm_rows, *arm_tail), arm_dt = pos_all_io.npz_member_shape(p, "arms")
        (_, *ring_tail), ring_dt = pos_all_io.npz_member_shape(p, "ring")
        rshape.setdefault("arms", (tuple(arm_tail), arm_dt))
        rshape.setdefault("ring", (tuple(ring_tail), ring_dt))
        r0 = 0 if bj is None else int(bj["render_first"])
        r_lo = math.ceil(lo / stride)
        r_hi = (hi // stride) if hi is not None else r0 + n_arm_rows - 1
        # clamped the way a slice would clamp, so the header count is exact
        a = min(max(0, r_lo - r0), n_arm_rows)
        rcuts.append((p, a, max(a, min(r_hi - r0 + 1, n_arm_rows))))
    if rcuts:
        n_render = sum(b - a for _, a, b in rcuts)

        def render_chunks(key):
            for p, a, b in rcuts:
                with np.load(p) as z:
                    yield z[key][a:b]

        pos_all_io.write_npz_streamed(
            prefix + "_render.npz",
            [(k, (n_render, *rshape[k][0]), rshape[k][1], render_chunks(k))
             for k in ("arms", "ring")],
            scalars={"fps": np.float32(fps), "stride": np.int32(stride)})

    # ── Time-keyed tables ────────────────────────────────────────────────────
    # gait_log time is on the recorded axis (t_rel); coverage time is raw sim
    # time (t_sim). A segment owns (its branch time, next branch time].
    def cut(col_time, key):
        rows = []
        for i, (f, bj) in enumerate(segs):
            p = one(f, key)
            if p is None:
                return None
            df = pd.read_csv(p)
            lo_t = None if bj is None else bj[col_time]
            hi_t = segs[i + 1][1][col_time] if i + 1 < len(segs) else None
            m = np.ones(len(df), bool)
            if lo_t is not None:
                # A branch's own log repeats everything it inherited; from
                # its branch time on, its rows are what happened. Rows at
                # exactly t* (decisions taken in frame s, and any --cmd)
                # are kept from both sides and de-duplicated below.
                m &= df["time"].to_numpy() >= lo_t - 1e-6 if key.endswith("gait_log.csv") \
                    else df["time"].to_numpy() > lo_t + 1e-9
            if hi_t is not None:
                m &= df["time"].to_numpy() <= hi_t + (1e-6 if key.endswith("gait_log.csv") else 1e-9)
            rows.append(df[m])
        return pd.concat(rows, ignore_index=True)

    g = cut("t_rel", "_gait_log.csv")
    if g is not None:
        g = g.sort_values("time", kind="stable")
        keep, last = [], {}
        for idx, rid, cmd in zip(g.index, g["robot_id"], g["command"]):
            if last.get(rid) != cmd:
                last[rid] = cmd
                keep.append(idx)
        g = g.loc[keep]
        with open(prefix + "_gait_log.csv", "w", newline="", encoding="utf-8") as fh:
            fh.write("time,robot_id,command,source\r\n")
            fh.write("".join(f"{t:.6f},{r},{c},{s}\r\n" for t, r, c, s in
                             zip(g["time"], g["robot_id"], g["command"], g["source"])))

    c = cut("t_sim", "_coverage.csv")
    if c is not None:
        with open(prefix + "_coverage.csv", "w", newline="", encoding="utf-8") as fh:
            fh.write("time,k,A_union,A0_sum,overlap,k_naive\r\n")
            fh.write("".join(f"{r[0]:.6f},{r[1]:.6f},{r[2]:.2f},{r[3]:.2f},{r[4]:.6f},{r[5]:.6f}\r\n"
                             for r in c.itertuples(index=False)))

    # Alignment is per Step: concatenate by Step range.
    al = []
    for (f, bj), (lo, hi) in zip(segs, bounds):
        p = one(f, "_alignment.csv")
        if p is None:
            al = None
            break
        df = pd.read_csv(p)
        m = df["Step"] >= lo
        if hi is not None:
            m &= df["Step"] <= hi
        al.append(df[m])
    if al:
        pd.concat(al, ignore_index=True).to_csv(prefix + "_alignment.csv", index=False)

    # ── Config and segment record ────────────────────────────────────────────
    shutil.copy2(os.path.join(segs[-1][0], "config_snapshot.json"),
                 os.path.join(out, "config_snapshot.json"))
    t_rec0 = leaf_bj["t_rec0"]
    seg_rec = []
    for (f, bj), (lo, hi) in zip(segs, bounds):
        hi_step = hi if hi is not None else n_frames - 1
        seg_rec.append({
            "folder": f, "steps": [lo, hi_step],
            "t_rel": [lo / leaf_bj["fps"] if bj is None else bj["t_rel"],
                      hi_step / leaf_bj["fps"]],
            "intervention": None if bj is None else bj["intervention"],
        })
    with open(os.path.join(out, "segments.json"), "w", encoding="utf-8") as fh:
        json.dump({"trial_id": tid, "root": root_dir, "t_rec0": t_rec0,
                   "segments": seg_rec}, fh, indent=2, default=str)
    print(f"[stitch] {len(segs)} segments -> {out}")
    for s in seg_rec:
        print(f"         Steps {s['steps'][0]:>6}..{s['steps'][1]:<6} "
              f"t {s['t_rel'][0]:8.3f}..{s['t_rel'][1]:8.3f}  "
              f"{describe_intervention(s['intervention'])}")

    if not args.no_snapshots:
        collect_snapshots(segs, out, tid, leaf_bj, args.root_snapshots,
                          sheet_cols=args.sheet_cols)

    if args.render is not None:
        cmd = [sys.executable, os.path.join(HERE, "analysis", "render_trial.py"), out] + args.render
        print("[stitch] " + " ".join(cmd))
        subprocess.call(cmd)
    return out


if __name__ == "__main__":
    main()
