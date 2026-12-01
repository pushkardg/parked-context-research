"""Transfer-efficiency and per-transfer setup-latency sensitivity.

At each model's p99-provisioned C* (per seed, TTL 2 s), replays resumes over a
nominal PCIe 5.0 x16 link (64 GB/s) with link efficiency eta in 0.5..0.9, and
with a fixed per-transfer setup latency of 0..500 us at eta = 0.8.

  python scripts/review_sensitivity.py --traj data/sessions_claude-45sonnet-10132025.json.gz \
      --prev out/results_review.json --out out
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import argparse
import json
import os

from kvpark.hw import MODELS
from kvpark.workload import load_sessions_json, load_traj_dir
from kvpark.replay import replay, _prep
from review_analyses import DEPLOY, ORDER, TTL, SEEDS

ETAS = [0.5, 0.6, 0.7, 0.8, 0.9]
SETUP_US = [0, 10, 50, 100, 500]
NOMINAL = 64.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True); ap.add_argument("--prev", required=True)
    ap.add_argument("--out", default="out"); ap.add_argument("--horizon", type=float, default=2 * 3600)
    a = ap.parse_args()
    sess = load_sessions_json(a.traj) if a.traj.endswith(".json.gz") else load_traj_dir(a.traj)
    prov = {p["model"]: p for p in json.load(open(a.prev))["provision"]}
    R = dict(eta={}, setup={})
    for name in ORDER:
        m, g = MODELS[name], DEPLOY[name]["gpus"]
        pre = _prep(m, sess, g, 0.03)
        cs = [r["c_ttl"] for r in prov[name]["runs"]]
        def p99(sd, c, **kw):
            r = replay(m, sess, c, TTL, g, NOMINAL, seed=sd, horizon=a.horizon, prep=pre, **kw)
            return r["stall_p99_ms"]
        R["eta"][name] = {str(e): [p99(sd, c, eff=e) for sd, c in zip(SEEDS, cs)] for e in ETAS}
        R["setup"][name] = {str(u): [p99(sd, c, setup_s=u * 1e-6) for sd, c in zip(SEEDS, cs)]
                            for u in SETUP_US}
        print(name, "eta", {e: [round(x) for x in v] for e, v in R["eta"][name].items()},
              "setup", {u: [round(x, 1) for x in v] for u, v in R["setup"][name].items()}, flush=True)
    with open(os.path.join(a.out, "results_sensitivity.json"), "w") as f:
        json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
