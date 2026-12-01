"""Check the binary-search concurrency C* against an exhaustive scan.

For every model, seed and policy (no parking, TTL 2 s), replays every
concurrency from 1 to C*+10 and records the p99 per-GPU HBM occupancy. Reports
  c_search      what safe_concurrency (exponential + binary search) returns,
  c_prefix      the largest c such that every c' <= c fits (conservative),
  c_any         the largest c in the scanned range that fits.
The search assumes occupancy grows with c; replay noise can break that near the
budget, which this script exposes.

  python scripts/verify_concurrency.py --traj data/sessions_claude-45sonnet-10132025.json.gz --out out
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import argparse
import json
import os

from kvpark.hw import MODELS, H100
from kvpark.workload import load_sessions_json, load_traj_dir
from kvpark.replay import replay, safe_concurrency, _prep
from review_analyses import DEPLOY, ORDER, HOST, TTL, KV_FRAC, SEEDS, per_gpu_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True); ap.add_argument("--out", default="out")
    ap.add_argument("--horizon", type=float, default=2 * 3600)
    ap.add_argument("--margin", type=int, default=10)
    a = ap.parse_args()
    sess = load_sessions_json(a.traj) if a.traj.endswith(".json.gz") else load_traj_dir(a.traj)
    out = {}
    for name in ORDER:
        m, d = MODELS[name], DEPLOY[name]
        g = d["gpus"]; wg = per_gpu_weights(d)
        pre = _prep(m, sess, g, 0.03)
        budget = H100.hbm_gb * KV_FRAC - wg
        rows = []
        for sd in SEEDS:
            for lab, ttl in (("inf", 1e12), ("ttl", TTL)):
                c, _ = safe_concurrency(m, sess, ttl, g, wg * g, HOST.bw_gbs, seed=sd,
                                        horizon=a.horizon, prep=pre)
                occ = [replay(m, sess, k, ttl, g, HOST.bw_gbs, seed=sd, horizon=a.horizon,
                              prep=pre)["hbm_p99_gb"] for k in range(1, c + a.margin + 1)]
                fits = [o <= budget for o in occ]
                prefix = next((i for i, f in enumerate(fits) if not f), len(fits))
                anyc = max((i + 1 for i, f in enumerate(fits) if f), default=0)
                rows.append(dict(seed=sd, policy=lab, c_search=c, c_prefix=prefix, c_any=anyc,
                                 occ_gb=[round(o, 3) for o in occ]))
                print(name, sd, lab, "search", c, "prefix", prefix, "any", anyc, flush=True)
        out[name] = dict(budget_gb=budget, runs=rows)
    agree = sum(r["c_search"] == r["c_prefix"] == r["c_any"] for v in out.values() for r in v["runs"])
    total = sum(len(v["runs"]) for v in out.values())
    out["summary"] = dict(agree=agree, total=total)
    print("search == exhaustive in", agree, "of", total, "cases")
    with open(os.path.join(a.out, "concurrency_check.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
