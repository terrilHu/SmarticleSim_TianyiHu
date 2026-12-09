"""
segmented_run.py  ─  Run one long experiment as a chain of short segments, each
in its own process, so memory never has to hold the whole run.

    python segmented_run.py E:/1208_more/batch_config/a862_N10000.json --segment 50
    python segmented_run.py <config> --segment 50 --stitch
    python segmented_run.py <config> --segment 50 --list        # plan only

Why
===
A trial keeps everything it records in memory until it ends: POS_ALL as
float32 and the render state (arm angles per drawn frame). At N=10000 that
grows by ~30 MB per simulated second, so a 500 s run needs ~15 GB -- more than
the machine has. Splitting the run caps that at one segment.

How
===
1. Segment 1: simulation.py runs the config as given, but with
   MAX_RUNTIME = the first segment's end and checkpoints on, POS_ALL as npz,
   no video and no snapshots. Every trial of the config is run. By default
   the only checkpoints are at t = 0 and at each segment's end (one at
   N=10000 is several MB and seconds); --ckpt-every adds a grid in between,
   e.g. to branch from mid-segment later.
2. Segments 2..k: for each trial, `branch.py <previous segment> --continue
   --until <end>` loads the previous segment's last checkpoint in a fresh
   interpreter and carries the run on unchanged. The segments are ordinary
   branch folders, <trial>/branches/bNNN[_from_bMMM]_t<T>_segKK, so stitch.py,
   render_trial and further branching all work on them.
3. --stitch: stitch.py joins each trial's chain into
   <OUT_ROOT>/<EXP_NAME>_stitched/trial_XXXX/, an ordinary trial folder.
   stitch writes one segment at a time, but the analysis scripts load a whole
   POS_ALL, so a stitched N=10000 x 500 s trial (~3.6 GB float32) is about as
   much as this machine can analyse in one piece.

Re-running the same command resumes: finished segments are kept, a segment
that died part-way is moved aside (folder renamed *_incomplete) and redone.
The plan is recorded in <OUT_ROOT>/<EXP_NAME>/segmented_run/plan.json and a
re-run with a different --segment or MAX_RUNTIME is refused.

Physics
=======
A run with checkpoints on continues from the reloaded checkpoint at every
checkpoint (checkpoint.py: pymunk's pickle drops the contact cache), and so
does each new segment. A segmented run is therefore a different realisation
from an unsegmented one -- statistically equivalent, not byte-identical, the
same as any two unseeded runs. Checked at N=500: a segment continued from the
same checkpoint is bit-identical however often it is rerun, and a 3 -> 9 s
continuation in one piece matches the 3 -> 6 -> 9 s chain exactly up to the
cut at 6 s, where the chain's reload starts the contact solver cold.

A segment ends one frame after its nominal end (MAX_RUNTIME is checked after
the frame), so segment 2 of --segment 50 starts at 50.017 s sim.

Times are simulation seconds (MAX_RUNTIME's axis). The recorded axis used by
branch.py --at / --until starts after the warm-up, WARMUP_STEPS/180 s later.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# =============================================================================
# Config
# =============================================================================

_PROBE_KEYS = ("MAX_RUNTIME", "EXP_NAME", "OUT_ROOT", "INIT_FILE", "ALREADY_SPWANED",
               "N_SMARTICLES", "CHECKPOINT_EVERY", "RENDER_FPS_HEADLESS")


def probe_config(cfg_path):
    """Effective values of a few settings, from config.py in a fresh interpreter."""
    code = ("import json,sys\n"
            f"sys.path.insert(0, {HERE!r})\n"
            "import config as c\n"
            f"print('@@'+json.dumps({{k: getattr(c, k, None) for k in {_PROBE_KEYS!r}}}, "
            "default=str))\n")
    env = dict(os.environ, SMARTICLE_CONFIG=os.path.abspath(cfg_path),
               PYTHONIOENCODING="utf-8", SDL_VIDEODRIVER="dummy")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, cwd=HERE)
    line = next((l for l in (r.stdout or "").splitlines() if l.startswith("@@")), None)
    if line is None:
        sys.exit(f"could not load {cfg_path}:\n{r.stdout}\n{r.stderr}")
    return json.loads(line[2:])


def segment_ends(total, seg, min_tail):
    """[seg, 2*seg, ..., total]; a last piece shorter than min_tail joins the one before."""
    ends, k = [], 1
    while k * seg < total - 1e-9:
        ends.append(round(k * seg, 9))
        k += 1
    ends.append(float(total))
    if len(ends) > 1 and ends[-1] - ends[-2] < min_tail:
        del ends[-2]
    return ends


def write_root_config(src_path, out_path, overrides):
    """The user's config with the segment-1 overrides, INIT_FILE made absolute."""
    from config import _load_override_file
    settings, meta = _load_override_file(src_path)
    settings.pop("INIT_FILE_REL", None)
    settings.update(overrides)
    settings.update(meta)                    # keeps a _snapshot marker, if any
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)


# =============================================================================
# State of the folders
# =============================================================================

def read_json(path):
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def trial_dirs(exp_dir):
    return sorted(os.path.join(exp_dir, d) for d in os.listdir(exp_dir)
                  if d.startswith("trial_") and os.path.isdir(os.path.join(exp_dir, d)))


def ended(folder):
    """The folder's run reached its end: it holds the final (not running) checkpoint."""
    import checkpoint as ckpt
    metas = ckpt.list_checkpoints(folder) if os.path.isdir(os.path.join(folder, "checkpoints")) else []
    return any(not m.get("running", True) for m in metas)


def t_rec0_of(folder):
    """Sim time of the first recorded frame, from the folder's checkpoint headers."""
    import checkpoint as ckpt
    for m in ckpt.list_checkpoints(folder):
        if m.get("t_rec0") is not None:
            return float(m["t_rec0"])
    sys.exit(f"no checkpoint in {folder} records t_rec0 (did the segment pass the warm-up?)")


def find_segment(trial_dir, parent, tag):
    """(folder, done) of the branch named *_<tag> made from parent, or (None, False)."""
    bdir = os.path.join(trial_dir, "branches")
    if not os.path.isdir(bdir):
        return None, False
    for d in sorted(os.listdir(bdir)):
        if not d.endswith("_" + tag):
            continue
        f = os.path.join(bdir, d)
        bj = read_json(os.path.join(f, "branch.json"))
        if bj is None:
            continue
        p = os.path.normcase(os.path.normpath(os.path.join(f, bj["parent"])))
        if p == os.path.normcase(os.path.normpath(parent)):
            return f, ("summary" in bj and ended(f))
    return None, False


def move_aside(folder):
    dst = folder + "_incomplete"
    if os.path.exists(dst):
        dst += time.strftime("_%Y%m%d_%H%M%S")
    os.rename(folder, dst)
    print(f"[seg] moved an unfinished segment aside: {dst}")


# =============================================================================
# Main
# =============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="the experiment's config file (.json / .py), as for simulation.py")
    ap.add_argument("--segment", type=float, required=True,
                    help="segment length, simulated seconds")
    ap.add_argument("--ckpt-every", type=float, default=None,
                    help="extra checkpoint grid, simulated seconds (default: none -- "
                         "checkpoints only at t = 0 and the segment ends)")
    ap.add_argument("--stitch", action="store_true",
                    help="join each trial's segments into <OUT_ROOT>/<EXP_NAME>_stitched/")
    ap.add_argument("--list", action="store_true", help="show the plan and what is done, then exit")
    args = ap.parse_args(argv)

    os.environ.pop("SMARTICLE_CONFIG", None)
    cfg_path = os.path.abspath(args.config)
    eff = probe_config(cfg_path)
    total = float(eff["MAX_RUNTIME"])
    fps = float(eff["RENDER_FPS_HEADLESS"])
    exp = eff["EXP_NAME"] or os.path.splitext(os.path.basename(cfg_path))[0]
    out_root = eff["OUT_ROOT"]
    if not os.path.isabs(out_root):
        out_root = os.path.join(HERE, out_root)      # simulation.py runs with cwd=HERE
    out_root = os.path.normpath(out_root)
    exp_dir = os.path.join(out_root, exp)
    seg_dir = os.path.join(exp_dir, "segmented_run")
    # No grid by default: a spacing far beyond any run leaves only the t = 0
    # and end-of-segment checkpoints, which are all a continuation needs.
    ckpt_every = float(args.ckpt_every) if args.ckpt_every else 1e9

    if args.segment < 2.0:
        sys.exit("--segment must be at least 2 s (the first second is warm-up)")
    ends = segment_ends(total, args.segment, min_tail=2.0 / fps)
    plan = {"config": cfg_path, "exp_name": exp, "out_root": out_root,
            "MAX_RUNTIME": total, "segment": args.segment, "ckpt_every": args.ckpt_every,
            "ends_sim": ends, "N": eff["N_SMARTICLES"]}

    old = read_json(os.path.join(seg_dir, "plan.json"))
    if old is not None:
        for k in ("ends_sim", "ckpt_every", "MAX_RUNTIME"):
            if old.get(k) != plan[k]:
                sys.exit(f"{exp_dir} was started with {k} = {old.get(k)}, now {plan[k]}. "
                         f"Use another EXP_NAME, or the original settings to resume.")

    print(f"[seg] {exp}: N={eff['N_SMARTICLES']}, {total:g} s in {len(ends)} segment(s) "
          f"ending at {', '.join(f'{e:g}' for e in ends)} s (sim); checkpoints "
          + (f"every {args.ckpt_every:g} s" if args.ckpt_every else "at segment ends only"))
    print(f"[seg] output: {exp_dir}")

    root_done = (os.path.isfile(os.path.join(out_root, exp + "_summary.csv"))
                 and os.path.isdir(exp_dir) and trial_dirs(exp_dir)
                 and all(ended(t) for t in trial_dirs(exp_dir)))
    if args.list:
        print(f"[seg] segment 1 (simulation.py): {'done' if root_done else 'to run'}")
        if root_done:
            for t in trial_dirs(exp_dir):
                prev, line = t, []
                for i, e in enumerate(ends[1:], start=2):
                    f, done = find_segment(t, prev, f"seg{i:02d}")
                    line.append(f"seg{i:02d}:{'done' if done else ('partial' if f else '-')}")
                    if not done:
                        break
                    prev = f
                print(f"         {os.path.basename(t)}  " + "  ".join(line))
        return 0

    os.makedirs(seg_dir, exist_ok=True)
    with open(os.path.join(seg_dir, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    log = read_json(os.path.join(seg_dir, "log.json")) or {"segments": []}

    def record(entry):
        log["segments"].append(entry)
        with open(os.path.join(seg_dir, "log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)

    env = dict(os.environ, PYTHONIOENCODING="utf-8", SDL_VIDEODRIVER="dummy")

    # ── Segment 1 ───────────────────────────────────────────────────────────
    if root_done:
        print("[seg] segment 1 already done")
    else:
        if os.path.isdir(exp_dir) and any(
                os.path.isdir(os.path.join(t, "branches")) for t in trial_dirs(exp_dir)):
            sys.exit(f"segment 1 of {exp_dir} is unfinished but later segments exist; "
                     f"rerunning it would orphan them. Move the experiment folder away first.")
        root_cfg = os.path.join(seg_dir, "segment01_config.json")
        write_root_config(cfg_path, root_cfg, {
            "MAX_RUNTIME": ends[0], "CHECKPOINT_ENABLED": True,
            "CHECKPOINT_EVERY": ckpt_every, "POS_ALL_FORMAT": "npz",
            "RECORD_VIDEO": False, "SNAPSHOT_DIVISIONS": 0,
            "EXP_NAME": exp, "OUT_ROOT": out_root, "INIT_FILE": eff["INIT_FILE"]})
        print(f"\n[seg] segment 1: 0 -> {ends[0]:g} s  (simulation.py, {root_cfg})", flush=True)
        w = time.time()
        rc = subprocess.run([sys.executable, "simulation.py"], cwd=HERE,
                            env=dict(env, SMARTICLE_CONFIG=root_cfg)).returncode
        wall = time.time() - w
        record({"segment": 1, "trial": "all", "end_sim": ends[0], "rc": rc,
                "wall_s": round(wall, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        trials = trial_dirs(exp_dir) if os.path.isdir(exp_dir) else []
        if rc != 0 or not trials or not all(ended(t) for t in trials):
            sys.exit(f"[seg] segment 1 failed (exit {rc})")
        print(f"[seg] segment 1 done in {wall:.0f} s", flush=True)

    # ── Segments 2..k, trial by trial ───────────────────────────────────────
    leaves = {}
    for t in trial_dirs(exp_dir):
        t_rec0 = t_rec0_of(t)
        prev = t
        for i, e in enumerate(ends[1:], start=2):
            tag = f"seg{i:02d}"
            f, done = find_segment(t, prev, tag)
            if done:
                prev = f
                continue
            if f is not None:
                move_aside(f)
            print(f"\n[seg] {os.path.basename(t)} {tag}: {ends[i - 2]:g} -> {e:g} s", flush=True)
            w = time.time()
            rc = subprocess.run(
                [sys.executable, os.path.join(HERE, "branch.py"), prev, "--continue",
                 "--until", repr(e - t_rec0), "--name", tag, "--no-snapshots"],
                cwd=HERE, env=env).returncode
            wall = time.time() - w
            f, done = find_segment(t, prev, tag)
            record({"segment": i, "trial": os.path.basename(t), "end_sim": e, "rc": rc,
                    "folder": f, "wall_s": round(wall, 1),
                    "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
            if rc != 0 or not done:
                sys.exit(f"[seg] {os.path.basename(t)} {tag} failed (exit {rc}); "
                         f"run the same command again to resume")
            print(f"[seg] {os.path.basename(t)} {tag} done in {wall:.0f} s", flush=True)
            prev = f
        leaves[t] = prev

    print(f"\n[seg] all {len(ends)} segment(s) done for {len(leaves)} trial(s)")
    for t, leaf in leaves.items():
        print(f"         {os.path.basename(t)}: {leaf}")

    # ── Stitch ──────────────────────────────────────────────────────────────
    if args.stitch:
        st_dir = os.path.join(out_root, exp + "_stitched")
        for t, leaf in leaves.items():
            if leaf == t:
                print(f"[seg] {os.path.basename(t)}: one segment only, nothing to stitch")
                continue
            dst = os.path.join(st_dir, os.path.basename(t))
            print(f"\n[seg] stitching {os.path.basename(t)} -> {dst}", flush=True)
            rc = subprocess.run([sys.executable, os.path.join(HERE, "stitch.py"), leaf,
                                 "--out", dst, "--no-snapshots"], cwd=HERE, env=env).returncode
            if rc != 0:
                sys.exit(f"[seg] stitching {os.path.basename(t)} failed (exit {rc})")
        snap = os.path.join(next(iter(leaves.values())), "config_snapshot.json")
        if os.path.isdir(st_dir) and os.path.isfile(snap):
            import shutil
            shutil.copy2(snap, os.path.join(st_dir, "config_snapshot.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
