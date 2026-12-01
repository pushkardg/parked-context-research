"""Policy frontier (TTL vs. an offline oracle) and controlled MLA placement.

1) Llama-3.1-70B, eight GPUs, PCIe 5.0: for TTL policies, an oracle that
   offloads every pause longer than a threshold at its start, and the same
   oracle with prefetch (the reload lands as the tool returns), report the
   share of idle KV byte-seconds moved out of HBM, offload+reload traffic,
   p99 resume stall and p99-provisioned C*, over five seeds.
2) DeepSeek-V3, sixteen GPUs, data-parallel attention: hold the model and
   workload fixed and stripe each parked latent over K = 1, 2, 4, 8, 16 GPUs'
   links (scatter/gather over NVLink at 360 GB/s effective). Reports p99
   stall at C*, HBM p99 (helpers hold parts in flight), and the smallest
   tested effective per-link bandwidth meeting a 100 ms p99 resume stall,
   plus maximum HBM and the time above the KV budget, since helper GPUs hold
   parts in flight. Each GPU's NVLink ingress and egress are separate FIFOs.

  python scripts/review_policy_placement.py --traj data/sessions_claude-45sonnet-10132025.json.gz \
      --prev out/results_review.json --out out
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import argparse
import json
import os

from kvpark.hw import MODELS, H100, EFF
from kvpark.workload import load_sessions_json
from kvpark.replay import replay, safe_concurrency, _prep
from review_analyses import DEPLOY, HOST, TTL, KV_FRAC, SEEDS, per_gpu_weights

TTLS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
THRESH = [0.0, 1.0, 2.0, 5.0, 10.0, 23.0, 60.0]
STRIPES = [1, 2, 4, 8, 16]
BW_GRID = [16, 24, 32, 40, 48, 51.2, 56, 64, 72, 80]
SLO = 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True); ap.add_argument("--prev", required=True)
    ap.add_argument("--out", default="out"); ap.add_argument("--horizon", type=float, default=2 * 3600)
    a = ap.parse_args()
    sess = load_sessions_json(a.traj)
    prov = {p["model"]: p for p in json.load(open(a.prev))["provision"]}
    R = {}

    # ---- 1) policy frontier, Llama-3.1-70B -----------------------------------
    name = "Llama-3.1-70B"; m, d = MODELS[name], DEPLOY[name]; g = d["gpus"]
    wg = per_gpu_weights(d); pre = _prep(m, sess, g, 0.03)
    policies = [("never", dict(ttl=1e12))]
    policies += [(f"ttl{t:g}", dict(ttl=t)) for t in TTLS]
    policies += [(f"oracle{t:g}", dict(ttl=1e12, oracle_thresh=t)) for t in THRESH]
    policies += [(f"oracle{t:g}+pf", dict(ttl=1e12, oracle_thresh=t, prefetch=True)) for t in THRESH]
    front = {}
    for lab, pol in policies:
        ttl = pol.pop("ttl")
        rows = []
        for sd in SEEDS:
            c, _ = safe_concurrency(m, sess, ttl, g, wg * g, HOST.bw_gbs, seed=sd,
                                    horizon=a.horizon, prep=pre, **pol)
            cref = prov[name]["runs"][sd]["c_ttl"]          # common load: TTL-2 s C*
            r = replay(m, sess, cref, ttl, g, HOST.bw_gbs, seed=sd, horizon=a.horizon, prep=pre, **pol)
            rows.append(dict(c_star=c, freed=r["idle_freed_actual"], traffic_gbs=r["traffic_gbs"],
                             stall_p99_ms=r["stall_p99_ms"], reload_frac=r["reload_frac"],
                             off_p99_gb=r["off_p99_gb"], hbm_p99_gb=r["hbm_p99_gb"]))
        front[lab] = rows
        f = [x["freed"] for x in rows]; tr = [x["traffic_gbs"] for x in rows]
        print(lab, "C*", [x["c_star"] for x in rows], "freed %.3f-%.3f" % (min(f), max(f)),
              "traffic %.2f-%.2f" % (min(tr), max(tr)),
              "stall", [round(x["stall_p99_ms"]) for x in rows], flush=True)
    R["policy"] = front

    # ---- 2) controlled MLA placement, DeepSeek-V3 ----------------------------
    name = "DeepSeek-V3"; m, d = MODELS[name], DEPLOY[name]; g = d["gpus"]
    pre = _prep(m, sess, g, 0.03)
    budget = H100.hbm_gb * KV_FRAC - per_gpu_weights(d)
    place = {}
    for K in STRIPES:
        rows = []
        for sd in SEEDS:
            c = prov[name]["runs"][sd]["c_ttl"]
            r = replay(m, sess, c, TTL, g, HOST.bw_gbs, seed=sd, horizon=a.horizon, prep=pre, stripe=K,
                       budget_gb=budget)
            hit = None
            for b in BW_GRID:
                if replay(m, sess, c, TTL, g, b / EFF, seed=sd, horizon=a.horizon, prep=pre,
                          stripe=K)["stall_p99_ms"] <= SLO:
                    hit = b; break
            rows.append(dict(c=c, stall_p99_ms=r["stall_p99_ms"], stall_p50_ms=r["stall_p50_ms"],
                             hbm_p99_gb=r["hbm_p99_gb"], hbm_max_gb=r["hbm_max_gb"],
                             frac_over_budget=r["frac_time_over_budget"],
                             over_budget=r["hbm_p99_gb"] > budget,
                             bw_slo=hit))
        place[str(K)] = rows
        print("stripe", K, "stall", [round(x["stall_p99_ms"]) for x in rows],
              "hbm", [round(x["hbm_p99_gb"], 1) for x in rows], "bw", [x["bw_slo"] for x in rows], flush=True)
    R["placement"] = dict(budget_gb=budget, rows=place)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results_policy_placement.json"), "w") as f:
        json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
