#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25k visits that are most
likely to pass 100k visits within the next 30 days.

Approach: gradient-boosted trees (fitted offline on the 12 public practice
snapshots and exported to weights.json) score each game from per-game
growth features, and a platform-drift gate returns an empty list on
nothing-weeks, when the platform's daily visits drifted down and the share
of steady smooth growers is low.

Reads one snapshot from $MAKEFUN_INPUT_DIR/<id>.in and writes the ranked
list to $MAKEFUN_OUTPUT_DIR/<id>.out. Pure standard library, deterministic.
"""
import json
import math
import os
import sys

# ---------------------------------------------------------------- features

FEATURES = [
    "slope14", "r2_14", "slope7", "r2_7", "slope_sm", "r2_sm",
    "growth3", "g7", "runrate", "runrate_fit", "fav_ratio", "sess",
    "log_dsr", "spike", "last_vs_fit", "last3_vs_fit", "nz_days",
    "log_pred", "rec_share",
    "slope3", "frac_up", "is_nz1", "is_new", "nz1_logv", "log_last3",
    "log_visits", "slope_x_r2", "slope_x_fav", "slope_x_sess", "growth_x_r2",
    "z_slope_sm", "z_growth3", "z_runrate", "z_log_pred", "z_fav_ratio", "z_sess",
]

# Nothing-week gate: the platform drift and the share of strong smooth
# growers. The share counts smooth growers at slope_sm > 0.05 (not 0.10):
# at 0.10 the share does not separate the practice weeks at all -- a quiet
# week can sit below a nothing-week (p03 0.068 vs p10 0.087) -- while at
# 0.05 it does, with a clear gap (nothing-weeks 0.081-0.091, breakout weeks
# 0.144 and up). The gate threshold sits mid-gap.
DRIFT_GATE = 1.075
STRONG_GATE = 0.117
PICK_THRESHOLD = 0.25
MIN_PICKS = 3
MAX_PICKS = 10


def _loglin(y):
    """Log-linear fit of y (list of floats). Returns (slope, r2, fitted last)."""
    nz = [i for i, v in enumerate(y) if v > 0]
    if len(nz) < 3:
        return 0.0, 0.0, float(y[-1]) if y else 0.0
    xs = [float(i) for i in nz]
    ys = [math.log(y[i]) for i in nz]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, 0.0, float(y[-1])
    sxy = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys))
    s = sxy / sxx
    b = my - s * mx
    ss_tot = sum((yy - my) ** 2 for yy in ys)
    ss_res = sum((yy - (s * x + b)) ** 2 for x, yy in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    fit_last = math.exp(s * (len(y) - 1) + b)
    return s, r2, fit_last


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def game_features(g):
    d = [float(v) for v in g["daily_visits"]]
    n = len(d)
    visits = g["visits"]
    sm = [(d[i] + d[i + 1] + d[i + 2]) / 3.0 for i in range(n - 2)] if n >= 3 else list(d)
    s14, r2_14, fit14 = _loglin(d)
    s7, r2_7, fit7 = _loglin(d[-7:])
    s_sm, r2_sm, fit_sm = _loglin(sm)
    last3 = _mean(d[-3:])
    prev = _mean(d[:-3]) if n > 3 else 0.0
    last7 = _mean(d[-7:])
    first7 = _mean(d[:7])
    need = (100000 - visits) / 30.0
    tot14 = sum(d)
    nz_days = sum(1 for v in d if v > 0)
    f = {
        "slope14": s14, "r2_14": r2_14, "slope7": s7, "r2_7": r2_7,
        "slope_sm": s_sm, "r2_sm": r2_sm,
        "growth3": math.log1p(max(last3, 0.0)) - math.log1p(max(prev, 0.0)),
        "g7": math.log1p(max(last7, 0.0)) - math.log1p(max(first7, 0.0)),
        "runrate": last3 / (need + 1.0),
        "runrate_fit": fit14 / (need + 1.0),
        "fav_ratio": g["favorites"] / max(visits, 1),
        "sess": g["avg_session_min"],
        "dsr": g["days_since_release"],
        "log_dsr": math.log(g["days_since_release"]),
        "spike": max(d) / max(tot14, 1.0),
        "last_vs_fit": d[-1] / max(fit14, 1.0),
        "last3_vs_fit": last3 / max(fit14, 1.0),
        "nz_days": nz_days,
        "visits": visits,
        "tot14": tot14,
        "rec_share": tot14 / max(visits, 1),
    }
    s = min(max(s_sm, -0.05), 0.25)
    base = fit_sm
    if s > 0.005:
        fut = base * math.exp(s) * (math.exp(30 * s) - 1) / (math.exp(s) - 1)
    else:
        fut = 30.0 * base
    f["pred_total"] = visits + fut
    f["log_pred"] = math.log(max(visits + fut, 1.0))
    # extra features
    nzsm = [i for i, v in enumerate(sm) if v > 0]
    if len(nzsm) >= 2:
        xs = nzsm[-3:]
        ys = [math.log(sm[i]) for i in xs]
        span = xs[-1] - xs[0]
        s3 = (ys[-1] - ys[0]) / span if span else 0.0
    else:
        s3 = 0.0
    nzfull = [v for v in d if v > 0]
    if len(nzfull) > 2:
        frac_up = sum(1 for a, b in zip(nzfull, nzfull[1:]) if b > a) / (len(nzfull) - 1)
    else:
        frac_up = 0.0
    f["slope3"] = s3
    f["frac_up"] = frac_up
    f["is_nz1"] = 1.0 if nz_days == 1 else 0.0
    f["is_new"] = 1.0 if nz_days <= 4 else 0.0
    f["nz1_logv"] = f["is_nz1"] * math.log(max(visits, 1))
    f["log_last3"] = math.log1p(last3)
    f["log_visits"] = math.log(max(visits, 1))
    f["slope_x_r2"] = s_sm * r2_sm
    f["slope_x_fav"] = s_sm * f["fav_ratio"]
    f["slope_x_sess"] = s_sm * f["sess"] / 20.0
    f["growth_x_r2"] = f["growth3"] * r2_sm
    return f


def snapshot_stats(games, feats):
    """Platform drift + share of strong smooth growers (eligible games).

    A strong smooth grower is a game whose smoothed log-slope exceeds 0.05
    a day with a clean fit (r2 > 0.8): steady growth, not a spike. In a
    week where nothing breaks out the whole platform grows slower, so this
    share runs low (0.081-0.091 on the practice nothing-weeks, 0.144 and up
    on every breakout week); the 0.10 slope cutoff the first version used
    counted too few growers to tell the kinds of week apart.
    """
    first = _mean([sum(g["daily_visits"][:7]) for g in games])
    last = _mean([sum(g["daily_visits"][-7:]) for g in games])
    drift = last / max(first, 1.0)
    strong = _mean([1.0 if (f["slope_sm"] > 0.05 and f["r2_sm"] > 0.8) else 0.0
                    for f in feats])
    return drift, strong


# ------------------------------------------------------------------- model

def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def predict_prob(model, x):
    s = model["baseline"]
    for tree in model["trees"]:
        i = 0
        while True:
            nd = tree[i]
            if nd[5]:
                s += nd[4]
                break
            v = x[nd[0]]
            if v != v:  # NaN -> missing
                i = nd[2] if nd[6] else nd[3]
            elif v <= nd[1]:
                i = nd[2]
            else:
                i = nd[3]
    if s >= 0:
        return 1.0 / (1.0 + math.exp(-s))
    e = math.exp(s)
    return e / (1.0 + e)


# -------------------------------------------------------------------- main

def rank_snapshot(snap, model):
    games = snap["games"]
    n_days = len(games[0]["daily_visits"]) if games else 0
    elig = [g for g in games if g["visits"] < 25000]
    feats = [game_features(g) for g in elig]
    # within-snapshot z-scores (eligible games only)
    for nm in ("slope_sm", "growth3", "runrate", "log_pred", "fav_ratio", "sess"):
        vals = [f[nm] for f in feats]
        mu = _mean(vals)
        var = _mean([(v - mu) ** 2 for v in vals])
        sd = math.sqrt(var) or 1.0
        for f in feats:
            f["z_" + nm] = (f[nm] - mu) / sd
    # Nothing-week gate: only when the series is a full 14 days. Both legs
    # must agree the week is dead -- the platform drifted down (drift below
    # 1.075) and almost no game is growing steadily (strong-grower share
    # below 0.117). The share leg is what keeps a low-drift quiet week from
    # being emptied by mistake: quiet weeks keep a healthy share of steady
    # growers, nothing-weeks do not.
    if n_days >= 14:
        drift, strong = snapshot_stats(games, feats)
        if drift < DRIFT_GATE and strong < STRONG_GATE:
            return []
    scored = []
    for g, f in zip(elig, feats):
        x = [f[nm] for nm in FEATURES]
        scored.append((predict_prob(model, x), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    picks = [gid for p, gid in scored if p >= PICK_THRESHOLD][:MAX_PICKS]
    if len(picks) < MIN_PICKS:
        picks = [gid for _, gid in scored[:MIN_PICKS]]
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not ins:
        raise SystemExit("no .in file in %s" % in_dir)
    in_path = os.path.join(in_dir, ins[0])
    case_id = ins[0][:-3]
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    model = load_weights()
    ranked = rank_snapshot(snap, model)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
