"""
composition_delta_pooled.py
---------------------------
Same chart as composition_delta_bars.py (change in group-size composition,
strategy - baseline, per size class 1-2 / 3-5 / 6+), but for conditions whose
trials are spread over several batch directories (e.g. ICs 11-15 and 16-20 run
separately). Several strategies are compared against one shared baseline.

Trials are paired by initial-condition index (config_snapshot INIT_INDICES[k]
for trial_000k), so batches can be listed in any order. Per-trial shares come
from trial_*/*_groups_d<max_dist>.csv via strategy_hypotheses.trial_metrics.

Usage:
    python composition_delta_pooled.py --out OUT_DIR \\
        --baseline BASE_DIR [BASE_DIR ...] \\
        --strategy LABEL DIR [DIR ...]  --strategy LABEL DIR [DIR ...] ... \\
        [--window last100] [--name NAME] [--bare] [--ylim LO HI]
"""

import argparse
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from composition_delta_bars import GAIT_COLORS, draw  # noqa: E402
from strategy_hypotheses import trial_metrics  # noqa: E402


def load_pool(dirs, last, grouped, large, max_dist):
    """Per-IC share_ge<grouped> / share_ge<large>, pooled over batch directories."""
    rows = []
    for d in dirs:
        cfg = json.load(open(os.path.join(d, "config_snapshot.json"), encoding="utf-8"))
        n, fps, ics = cfg["N_SMARTICLES"], cfg.get("RENDER_FPS_HEADLESS", 60), cfg["INIT_INDICES"]
        for csv in sorted(glob.glob(os.path.join(d, "trial_*", f"*_groups_d{max_dist}.csv"))):
            trial = os.path.basename(os.path.dirname(csv))
            m, _, _, T, t0 = trial_metrics(csv, n, fps, 0.0, large, grouped, last)
            rows.append(dict(ic=ics[int(trial.split("_")[1])], src=d, trial=trial,
                             duration_s=T / fps, n_robots=n, **m))
            print(f"  {d} {trial} (IC {rows[-1]['ic']}): {T / fps:.0f} s", flush=True)
    t = pd.DataFrame(rows)
    if t.ic.duplicated().any():
        raise SystemExit(f"duplicate IC indices in {dirs}: {sorted(t.ic[t.ic.duplicated()])}")
    return t.set_index("ic").sort_index()


def classes(t, grouped, large):
    g, l = t[f"share_ge{grouped}"], t[f"share_ge{large}"]
    return pd.DataFrame({f"1-{grouped - 1}": 1 - g, f"{grouped}-{large - 1}": g - l, f"{large}+": l})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", nargs="+")
    ap.add_argument("--strategy", nargs="+", action="append", metavar="LABEL DIR",
                    help="a label followed by one or more batch directories; repeat per strategy")
    ap.add_argument("--from-trials", default=None, metavar="CSV",
                    help="redraw from a *_trials.csv this script wrote (no group CSVs are read; "
                         "--baseline/--strategy are not needed, --window/--grouped/--large must match)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--color", default=None, help="one fill colour for all bars (hex, or a gait name such as a834)")
    ap.add_argument("--hatches", nargs="+", default=None,
                    help="matplotlib hatch per strategy, in --strategy order; 'none' = solid")
    ap.add_argument("--subject", default=None, help="appended to the title, e.g. 'gait a834, strategies compared'")
    ap.add_argument("--window", default="last100", help="lastN (seconds)")
    ap.add_argument("--grouped", type=int, default=3)
    ap.add_argument("--large", type=int, default=6)
    ap.add_argument("--max-dist", default="65")
    ap.add_argument("--name", default="composition_delta")
    ap.add_argument("--bare", action="store_true")
    ap.add_argument("--ylim", nargs=2, type=float, default=None, metavar=("LO", "HI"))
    args = ap.parse_args()
    if not args.window.startswith("last"):
        raise SystemExit("--window must be lastN")
    last = float(args.window[4:])
    G, L = args.grouped, args.large
    os.makedirs(args.out, exist_ok=True)

    if args.from_trials:
        saved = pd.read_csv(args.from_trials).set_index("ic")
        need = {f"share_ge{G}", f"share_ge{L}"} - set(saved.columns)
        if need:
            raise SystemExit(f"{args.from_trials} has no {sorted(need)}")
        pools = [(c, lambda c=c: saved[saved.condition == c].drop(columns="condition"))
                 for c in saved.condition.unique()]
    else:
        if not (args.baseline and args.strategy):
            raise SystemExit("--baseline and --strategy are required without --from-trials")
        pools = [("baseline", lambda: load_pool(args.baseline, last, G, L, args.max_dist))] + \
                [(lab, lambda d=dirs: load_pool(d, last, G, L, args.max_dist)) for lab, *dirs in args.strategy]
    if pools[0][0] != "baseline":
        raise SystemExit("the first condition must be the baseline")

    print("baseline")
    base = pools[0][1]()
    pooled = [base.assign(condition="baseline")]
    labels, series = [], []
    for label, get in pools[1:]:
        print(label)
        s = get()
        if list(s.index) != list(base.index):
            raise SystemExit(f"{label}: ICs {list(s.index)} do not match the baseline's {list(base.index)}")
        if (s.n_robots != base.n_robots).any() or ((s.duration_s - base.duration_s).abs() > 1).any():
            raise SystemExit(f"{label}: N or run length differs from the baseline")
        pooled.append(s.assign(condition=label))
        labels.append(label)
        series.append((classes(s, G, L) - classes(base, G, L)) * 100)

    out = os.path.join(args.out, f"{args.name}_{args.window}")
    colors = [GAIT_COLORS.get(args.color, args.color)] * len(series) if args.color else None
    hatches = None
    if args.hatches:
        if len(args.hatches) != len(series):
            raise SystemExit(f"--hatches needs {len(series)} entries, one per strategy")
        hatches = [None if h == "none" else h for h in args.hatches]
    res = draw(series, labels, out, args.window, bare=args.bare, ylim=args.ylim, pairing="IC-matched",
               colors=colors, hatches=hatches, subject=args.subject)
    rows = [dict(strategy=lab, **r) for lab, rr in zip(labels, res) for r in rr]
    pd.DataFrame(rows).to_csv(out + ("_bare" if args.bare else "") + ".csv", index=False)
    if not args.from_trials:
        pd.concat(pooled).reset_index().to_csv(out + "_trials.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"wrote {out}{'_bare' if args.bare else ''}.png / .svg / .csv"
          + ("" if args.from_trials else f" and {out}_trials.csv"))


if __name__ == "__main__":
    main()
