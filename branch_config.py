"""
branch_config.py  ─  Turn a whole config file into a branch intervention
(branch.py --config FILE).

The file is loaded exactly as a run would load it -- config.py in a fresh
interpreter with SMARTICLE_CONFIG=FILE, so defaults, derived quantities and
INIT_FILE_REL all resolve the normal way -- and the resulting config is
compared, key by key, with the config of the run being branched. Every
difference falls in one of these classes:

  strategy   ENABLE_RUNTIME_GAIT_CONTROL / RUNTIME_GAIT_CONTROLLER /
             STRATEGY_SPEC  -> --controller / --spec (hysteresis inherited)
  mix        CMD_A / CMD_B / CMD_A_FRACTION  -> --cmd-a-fraction, incremental;
             a changed CMD_A or CMD_B also moves the robots on the old one to
             the new one ("relabel")
  live       RUNTIME_GAIT_SWITCH_MODE / _POLL_EVERY / _VERBOSE / _SCRIPT,
             applied as they are
  end        MAX_RUNTIME  -> where the branch stops (unless --until is given)
  ignored    run bookkeeping and outputs (names, IC choice, video, snapshots,
             checkpoint schedule, render stride, POS_ALL format, coverage
             sampling): a branch keeps its own / its parent's, so these are
             reported and left alone
  refused    everything else -- geometry, physics, robot count, the robots'
             starting layout or bodies: fixed once the trial has started, so
             the branch is not made and the keys are listed

COMMAND_ARRAY is only compared through the CMD_A / CMD_B / CMD_A_FRACTION mix
(its order is a random shuffle). A file that sets COMMAND_ARRAY explicitly,
not via the mix, is refused: which robot gets which command is not something
a mid-run switch can reproduce from it.
"""

import json
import os
import subprocess
import sys
import tempfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))

STRATEGY_KEYS = {"ENABLE_RUNTIME_GAIT_CONTROL", "RUNTIME_GAIT_CONTROLLER", "STRATEGY_SPEC"}
MIX_KEYS      = {"CMD_A", "CMD_B", "CMD_A_FRACTION", "COMMAND_ARRAY"}
LIVE_KEYS     = {"RUNTIME_GAIT_SWITCH_MODE", "RUNTIME_GAIT_POLL_EVERY",
                 "RUNTIME_GAIT_VERBOSE", "RUNTIME_GAIT_SCRIPT"}
END_KEYS      = {"MAX_RUNTIME"}
IGNORED_KEYS  = {
    # bookkeeping
    "EXP_NAME", "OUT_ROOT", "INIT_FILE", "INIT_FILE_REL", "INIT_SELECTION",
    "INIT_INDICES", "N_TRIALS_GLOBAL", "TRIAL_SEED_BASE", "PARALLEL_WORKERS",
    "PREVIEW", "USE_PRESET",
    # outputs and sampling, which a branch fixes itself
    "RECORD_VIDEO", "RECORD_POLICY", "RECORD_EVERY_K", "RECORD_FIRST_N",
    "VIDEO_FPS", "VIDEO_STRIDE", "VIDEO_CODEC", "VIDEO_DOWNSCALE",
    "SNAPSHOT_DIVISIONS", "SAVE_RENDER_STATE", "POS_ALL_FORMAT",
    "CHECKPOINT_ENABLED", "CHECKPOINT_EVERY", "CHECKPOINT_COMPRESS_LEVEL",
    "LEGACY_PAIR_METRICS", "SAVE_NPY", "SCORE_VALID", "COVERAGE_ENABLED",
    "COVERAGE_CELL", "COVERAGE_EVERY", "RENDER_FPS_PREVIEW",
    # the 9YZ generator continues from the checkpoint, so a branch is
    # reproducible without it
    "RUNTIME_GAIT_REPHASE_SEED",
}


def _norm(v):
    """JSON-ish value with tuples as lists and every number as float, so
    0 == 0.0 and (3, 7) == [3, 7]."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in v.items()}
    return v


def _same(a, b):
    return json.dumps(_norm(a), sort_keys=True) == json.dumps(_norm(b), sort_keys=True)


def effective_config(path):
    """The full config a run of `path` would use, as save_config_snapshot sees it."""
    fd, out = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    env = dict(os.environ, SMARTICLE_CONFIG=os.path.abspath(path),
               SDL_VIDEODRIVER="dummy", PYTHONIOENCODING="utf-8")
    code = ("import json, sys, simulation\n"
            "snap, _ = simulation._config_snapshot_dict()\n"
            "json.dump(snap, open(sys.argv[1], 'w', encoding='utf-8'))\n")
    try:
        r = subprocess.run([sys.executable, "-c", code, out], cwd=HERE, env=env,
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"--config {path}: config.py rejected it:\n"
                     + "\n".join(r.stderr.strip().splitlines()[-6:]))
        with open(out, encoding="utf-8") as f:
            return json.load(f)
    finally:
        try:
            os.remove(out)
        except OSError:
            pass


def _mix(conf, recorded_keys, n, like=None):
    """
    (A, B, F) of a config. A snapshot written before config exposed CMD_A /
    CMD_B publicly does not record them; its mix is then read off the
    COMMAND_ARRAY counts, using `like` = (A, B) of the other side as a guide.
    """
    if {"CMD_A", "CMD_B", "CMD_A_FRACTION"} <= recorded_keys:
        return int(conf["CMD_A"]), int(conf["CMD_B"]), float(conf["CMD_A_FRACTION"])
    counts = Counter(int(c) for c in conf["COMMAND_ARRAY"])
    a = like[0] if like else min(counts, key=counts.get)
    rest = Counter({c: k for c, k in counts.items() if c != a})
    b = rest.most_common(1)[0][0] if rest else (like[1] if like else a)
    return a, b, counts.get(a, 0) / n


def _explicit_array(conf, a, b, f, n):
    """True when COMMAND_ARRAY is not what the A/B/fraction mix would give."""
    k = int(round(n * f))
    want = Counter([a] * k + [b] * (n - k))
    return Counter(int(c) for c in conf["COMMAND_ARRAY"]) != want


def plan_from_config(path, parent, parent_recorded, derived):
    """
    Compare the config `path` would run with against `parent` (the branched
    run's config) -> (plan, lines). plan has the keys branch.py applies:
    spec, controller, fraction, switch_mode, poll_every, verbose, script,
    end_sim. Exits listing the keys when anything cannot change mid-run.
    """
    new = effective_config(path)
    n = int(parent["N_SMARTICLES"])
    plan = {"spec": None, "controller": None, "fraction": None, "switch_mode": None,
            "poll_every": None, "verbose": None, "script": None, "end_sim": None}
    lines, ignored, refused = [], {}, {}

    keys = (set(parent) | set(new)) - set(derived) - {"BODY_ASSIGNMENT"}
    changed = {k for k in keys if not k.startswith("_")
               and not _same(parent.get(k), new.get(k))}
    if Counter(map(str, parent.get("BODY_ASSIGNMENT") or [])) != \
            Counter(map(str, new.get("BODY_ASSIGNMENT") or [])):
        changed.add("BODY_ASSIGNMENT")

    # ── Mix ──────────────────────────────────────────────────────────────────
    na, nb, nf = int(new["CMD_A"]), int(new["CMD_B"]), float(new["CMD_A_FRACTION"])
    if _explicit_array(new, na, nb, nf, int(new["N_SMARTICLES"])):
        refused["COMMAND_ARRAY"] = ("(parent's)", "set explicitly, not via CMD_A/CMD_B/CMD_A_FRACTION")
    pa, pb, pf = _mix(parent, parent_recorded, n, like=(na, nb))
    mix_differs = (pa, pb) != (na, nb) or round(n * pf) != round(n * nf)
    # A parent that ran runtime control (a strategy, a script, --cmd under
    # one) leaves its robots on whatever that control sent last, which the
    # recorded mix knows nothing about: e.g. CMD_A_FRACTION still reads 1.0
    # while the robots run the strategy's 34 / -52. Its mix is therefore
    # applied to the robots' actual commands whatever the recorded one says;
    # it is a no-op when they already match.
    parent_controlled = bool(parent["ENABLE_RUNTIME_GAIT_CONTROL"])
    if mix_differs or parent_controlled:
        relabel = {}
        if pa != na:
            relabel[pa] = na
        if pb != nb:
            relabel[pb] = nb
        plan["fraction"] = {"f": nf, "cmd_a": na, "cmd_b": nb, "relabel": relabel}
        lines.append(f"mix  A={pa:+d} B={pb:+d} F={pf:g}  ->  A={na:+d} B={nb:+d} F={nf:g}"
                     + (f"  (relabel {relabel})" if relabel else "")
                     + ("" if mix_differs else
                        "  (recorded mix unchanged, but the parent ran runtime control:"
                        " applied to the robots' actual commands)"))
    changed -= MIX_KEYS

    # ── Strategy / controller ────────────────────────────────────────────────
    p_on, n_on = bool(parent["ENABLE_RUNTIME_GAIT_CONTROL"]), bool(new["ENABLE_RUNTIME_GAIT_CONTROL"])
    p_ctl, n_ctl = parent["RUNTIME_GAIT_CONTROLLER"], new["RUNTIME_GAIT_CONTROLLER"]
    spec_changed = not _same(parent["STRATEGY_SPEC"], new["STRATEGY_SPEC"])
    if p_on and not n_on:
        plan["controller"] = "none"
        lines.append("runtime control  on -> off  (robots keep their commands)")
    elif n_on:
        if not p_on or p_ctl != n_ctl:
            plan["controller"] = n_ctl
            lines.append(f"runtime control  {p_ctl if p_on else 'off'} -> {n_ctl}")
        uses_spec = str(n_ctl).replace(".", ":").endswith("gait_control:strategy")
        if uses_spec and (spec_changed or not p_on or p_ctl != n_ctl):
            plan["spec"] = new["STRATEGY_SPEC"]
            plan["controller"] = n_ctl
            lines.append("STRATEGY_SPEC  -> the file's" + ("" if spec_changed else " (same spec, started now)"))
    elif spec_changed:
        lines.append("STRATEGY_SPEC differs, but runtime control is off in both: no effect")
    changed -= STRATEGY_KEYS

    # A LayeredStrategy commands every robot from its first tick (anyone not
    # claimed by a rule or role gets leave_command), so a mix change next to
    # it would only queue switches that are overridden a moment later.
    if (n_on and plan["fraction"] is not None
            and str(n_ctl).replace(".", ":").endswith("gait_control:strategy")):
        plan["fraction"] = None
        lines = [l for l in lines if not l.startswith("mix ")]
        lines.append(f"mix change not applied: the strategy commands every robot "
                     f"(leave_command {new['STRATEGY_SPEC'].get('leave_command')}) "
                     f"from its first tick")

    # ── Live settings, end time ──────────────────────────────────────────────
    for k, slot in (("RUNTIME_GAIT_SWITCH_MODE", "switch_mode"),
                    ("RUNTIME_GAIT_POLL_EVERY", "poll_every"),
                    ("RUNTIME_GAIT_VERBOSE", "verbose"),
                    ("RUNTIME_GAIT_SCRIPT", "script")):
        if k in changed:
            plan[slot] = new[k]
            lines.append(f"{k}  {parent.get(k)!r} -> {new[k]!r}")
    changed -= LIVE_KEYS
    if "MAX_RUNTIME" in changed:
        plan["end_sim"] = float(new["MAX_RUNTIME"])
        lines.append(f"MAX_RUNTIME  {parent['MAX_RUNTIME']} -> {new['MAX_RUNTIME']}")
    changed -= END_KEYS

    for k in sorted(changed & IGNORED_KEYS):
        ignored[k] = (parent.get(k), new.get(k))
    for k in sorted(changed - IGNORED_KEYS):
        refused[k] = (parent.get(k), new.get(k))
    if ignored:
        lines.append("ignored (outputs / bookkeeping): " + ", ".join(sorted(ignored)))
    if refused:
        msg = [f"--config {path}: these cannot change in the middle of a run:"]
        for k, (a, b) in sorted(refused.items()):
            msg.append(f"    {k}: {str(a)[:60]}  ->  {str(b)[:60]}")
        msg.append("Make them match the parent run's config, or start a new run.")
        sys.exit("\n".join(msg))
    if not lines or all(l.startswith("ignored") or "no effect" in l for l in lines):
        sys.exit(f"--config {path}: nothing that a branch can change differs from the parent run.")
    plan["_config"] = {"file": os.path.abspath(path), "changes": lines,
                       "ignored": {k: [str(a), str(b)] for k, (a, b) in ignored.items()}}
    return plan, lines
