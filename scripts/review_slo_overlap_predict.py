"""Sensitivity of the bandwidth requirements and the TTL comparison.

1) For each model and seed at its C* (TTL 2 s), the smallest tested effective
   per-link bandwidth meeting a p99 resume objective of 50, 100, 200 or
   500 ms, with serial reloads and with ideal layer-wise overlap of the
   reload with the next step's prefill (`overlap=True`).
2) DeepSeek-V3 unstriped (K = 1, at 51.2 and 16 GB/s) and striped over K = 8 links
   at 16 GB/s effective: mean and p99 (plus a shared-pool limit on the striped case)
   link busy fraction, to show the links are not near saturation.
3) Llama-3.1-70B: an online predictor that offloads at the pause start when
   the session's previous pause exceeded a threshold, else falls back to a
   2 s TTL; compared with the TTL and the oracle at C*.

  python scripts/review_slo_overlap_predict.py --traj data/sessions_claude-45sonnet-10132025.json.gz \
      --prev out/results_review.json --out out
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import argparse
import json
import os

from kvpark.hw import MODELS, EFF
from kvpark.workload import load_sessions_json
from kvpark.replay import replay, safe_concurrency, _prep
from review_analyses import DEPLOY, ORDER, HOST, TTL, SEEDS, per_gpu_weights

GRID = [8, 12, 16, 24, 32, 40, 48, 51.2, 56, 64, 72, 80, 96, 112, 128, 144, 160, 192, 224, 256]
SLOS = [50, 100, 200, 500]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True); ap.add_argument("--prev", required=True)
    ap.add_argument("--out", default="out"); ap.add_argument("--horizon", type=float, default=2 * 3600)
    a = ap.parse_args()
    sess = load_sessions_json(a.traj)
    prov = {p["model"]: p for p in json.load(open(a.prev))["provision"]}
    R = dict(slo={})

    # 1) objective and overlap sensitivity
    for name in ORDER:
        m, g = MODELS[name], DEPLOY[name]["gpus"]
        pre = _prep(m, sess, g, 0.03)
        res = {}
        for ov in (False, True):
            per_seed = []
            for sd in SEEDS:
                c = prov[name]["runs"][sd]["c_ttl"]
                need = {s: None for s in SLOS}
                for b in GRID:
                    st = replay(m, sess, c, TTL, g, b / EFF, seed=sd, horizon=a.horizon, prep=pre,
                                overlap=ov)["stall_p99_ms"]
                    for s in SLOS:
                        if need[s] is None and st <= s:
                            need[s] = b
                    if need[min(SLOS)] is not None:
                        break
                per_seed.append(need)
            res["overlap" if ov else "serial"] = {str(s): [x[s] for x in per_seed] for s in SLOS}
        p99 = {}
        for ov in (False, True):
            p99["overlap" if ov else "serial"] = [
                replay(m, sess, prov[name]["runs"][sd]["c_ttl"], TTL, g, HOST.bw_gbs, seed=sd,
                       horizon=a.horizon, prep=pre, overlap=ov)["stall_p99_ms"] for sd in SEEDS]
        res["p99_pcie_ms"] = p99
        R["slo"][name] = res
        print(name, json.dumps(res), flush=True)

    # step and pause scale behind the 100 ms objective (Llama-3.1-70B, 30 ms/token)
    import numpy as _np
    lp = _prep(MODELS["Llama-3.1-70B"], sess, DEPLOY["Llama-3.1-70B"]["gpus"], 0.03)
    steps = _np.concatenate([t[2] for t in lp]); pauses = _np.concatenate([t[1] for t in lp])
    pauses = pauses[_np.isfinite(pauses) & (pauses > 0)]
    R["scale"] = dict(step_median_s=float(_np.median(steps)), pause_median_s=float(_np.median(pauses)))
    print("scale", R["scale"], flush=True)

    # 2) striped DeepSeek-V3 link utilization at 16 GB/s effective
    name = "DeepSeek-V3"; m, g = MODELS[name], DEPLOY[name]["gpus"]
    pre = _prep(m, sess, g, 0.03)
    util = []
    for sd in SEEDS:
        c = prov[name]["runs"][sd]["c_ttl"]
        for K, bw in ((1, HOST.bw_gbs), (1, 16 / EFF), (8, 16 / EFF)):
            r = replay(m, sess, c, TTL, g, bw, seed=sd, horizon=a.horizon, prep=pre, stripe=K)
            util.append(dict(seed=sd, K=K, bw_eff=bw * EFF, util_mean=r["util_mean"],
                             util_p99=r["util_p99"], stall_p99_ms=r["stall_p99_ms"],
                             wait_p99_ms=r["wait_p99_ms"]))
    R["stripe_util"] = util
    # pool limit on the striped case (K = 8, 16 GB/s effective per link; pool reads + writes)
    pool = []
    for sd in SEEDS:
        c = prov[name]["runs"][sd]["c_ttl"]
        for A in (None, 256, 128, 96, 64):
            r = replay(m, sess, c, TTL, g, 16 / EFF, seed=sd, horizon=a.horizon, prep=pre, stripe=8, pool_gbs=A)
            pool.append(dict(seed=sd, pool_gbs=A, stall_p99_ms=r["stall_p99_ms"], traffic_gbs=r["traffic_gbs"]))
    R["stripe_pool"] = pool
    print("stripe pool", [(x["pool_gbs"], round(x["stall_p99_ms"])) for x in pool], flush=True)
    print("stripe util", [(u["K"], round(u["util_mean"], 3), round(u["util_p99"], 3)) for u in util], flush=True)

    # 3) history predictor, Llama-3.1-70B
    name = "Llama-3.1-70B"; m, d = MODELS[name], DEPLOY[name]; g = d["gpus"]
    wg = per_gpu_weights(d); pre = _prep(m, sess, g, 0.03)
    pred = {}
    for th in (1.0, 2.0, 5.0, 10.0):
        rows = []
        for sd in SEEDS:
            c, _ = safe_concurrency(m, sess, TTL, g, wg * g, HOST.bw_gbs, seed=sd, horizon=a.horizon,
                                    prep=pre, predict_thresh=th)
            cref = prov[name]["runs"][sd]["c_ttl"]
            r = replay(m, sess, cref, TTL, g, HOST.bw_gbs, seed=sd, horizon=a.horizon, prep=pre,
                       predict_thresh=th)
            rows.append(dict(c_star=c, freed=r["idle_freed_actual"], traffic_gbs=r["traffic_gbs"],
                             stall_p99_ms=r["stall_p99_ms"], cancelled=r["cancelled"], returns=r["returns"]))
        pred[str(th)] = rows
        print("predict", th, [(x["c_star"], round(x["freed"], 3), round(x["traffic_gbs"], 1)) for x in rows], flush=True)
    R["predictor"] = pred
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results_slo_overlap_predict.json"), "w") as f:
        json.dump(R, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main()
