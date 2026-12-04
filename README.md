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
platform's daily visits, last 7 days vs first 7, plus the share of strong
smooth growers) outputs an empty list on weeks where nothing breaks out.

Practice results (official checker): 13/13 dev examples pass, mean score
0.87 in-sample; leave-one-snapshot-out mean 0.72, 11/12 above the 0.4 bar.
