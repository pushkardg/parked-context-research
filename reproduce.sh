#!/usr/bin/env sh
# Reproduce every number, table and figure in the letter.
# Needs data/sessions_claude-45sonnet-10132025.json.gz (see README) and
# numpy, matplotlib and pytest. Takes roughly 15 minutes on a laptop.
set -e
python -m pytest -q tests                                     # simulator correctness tests
T=data/sessions_claude-45sonnet-10132025.json.gz
OUT=${1:-out}
O=data/sessions_openhands.json.gz                             # second workload (scripts/fetch_openhands.py)
OTHER=""; [ -f "$O" ] && OTHER="--other $O"
python scripts/run_all.py          --traj "$T" --out "$OUT" $OTHER   # Table 1, Fig. 1
python scripts/review_analyses.py  --traj "$T" --out "$OUT"   # Table 2, Table 3a, bootstrap CIs
python scripts/review_extra.py     --traj "$T" --out "$OUT"   # per-seed thresholds, Table 3b, sensitivities
python scripts/review_cancel_pool.py --traj "$T" --prev "$OUT/results_review.json" --out "$OUT"
python scripts/review_sensitivity.py --traj "$T" --prev "$OUT/results_review.json" --out "$OUT"   # link efficiency, setup latency
python scripts/verify_concurrency.py --traj "$T" --out "$OUT"   # C* search vs exhaustive scan
python scripts/review_policy_placement.py --traj "$T" --prev "$OUT/results_review.json" --out "$OUT"   # TTL vs oracle, MLA striping
python scripts/review_slo_overlap_predict.py --traj "$T" --prev "$OUT/results_review.json" --out "$OUT"   # objective, overlap, predictor
python scripts/fig_policy_placement.py --out "$OUT"           # Fig. 2
if [ -f "$O" ]; then python scripts/cross_workload.py --traj "$T" --other openhands="$O" --out "$OUT"; fi
python scripts/make_tables.py --out "$OUT"                     # final Table 2 and Table 3b rows, as printed
echo "Results in $OUT/"
