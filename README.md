# Roblox Breakout Radar

Forecasts which Roblox games under 25,000 visits will pass 100,000 visits
within the next 30 days, from a single snapshot of daily visits, favorites,
session length and release age.

`main.py` (pure Python 3.13 standard library, no network, deterministic)
reads one snapshot from `$MAKEFUN_INPUT_DIR/<id>.in` and writes a ranked
shortlist of at most 10 eligible game ids to `$MAKEFUN_OUTPUT_DIR/<id>.out`.

Method: gradient-boosted trees over per-game growth features — log-linear
trend and fit quality of daily visits, recent-vs-earlier growth, run-rate
against the visits still needed to reach 100k, favorites share, session
length and new-launch signals — fitted offline on the 12 public practice
snapshots and shipped as `weights.json`. A platform-drift gate (whole
platform's daily visits, last 7 days vs first 7, plus the share of steady
smooth growers — smoothed log-slope above 0.05 a day with a clean fit)
outputs an empty list on weeks where nothing breaks out. The grower share
is counted at a 0.05 slope cutoff, not 0.10: at 0.10 it does not separate
the practice weeks at all (quiet week p03 sits at 0.068, below nothing-week
p10 at 0.087), while at 0.05 nothing-weeks run 0.081–0.091 and every
breakout week 0.144 and up, so the gate fires only when a week is genuinely
dead and never empties a low-drift quiet week by mistake.

Practice results (official checker): 13/13 dev examples pass, mean score
0.87 in-sample; leave-one-snapshot-out mean 0.72, 11/12 above the 0.4 bar
(the one miss is p01, a 2-breakout quiet week whose breakouts the refit
model ranks 11th and 17th — a model failure no ranking policy recovers).
The ranking policy was checked end to end and left as fitted: the model is
well calibrated in every feature bucket, and threshold / forced-pick /
favorites-dampener variants all lower the leave-one-out mean, so the only
change in this revision is the nothing-week gate above, which keeps every
dev and leave-one-out score exactly where it was while fixing a gate leg
that did not discriminate.
