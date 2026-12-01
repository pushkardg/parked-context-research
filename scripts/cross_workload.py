"""Repeat the headline analyses on a second, independent agent workload.

For each workload (the SWE-agent traces and any others given): pause
distribution, idle-KV concentration with a session-bootstrap CI, idle share of
KV byte-seconds, and, for Llama-3.1-70B on eight GPUs, the TTL-2 s replay at
the p99-provisioned C* (five seeds): idle KV moved off HBM, tool returns that
reload, paired C* gain, p99 stall and off-HBM capacity.

  python scripts/cross_workload.py --traj data/sessions_claude-45sonnet-10132025.json.gz \
      --other openhands=data/sessions_openhands.json.gz --out out
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import argparse
import json
import os

import numpy as np

from kvpark.hw import MODELS, H100
from kvpark.workload import load_sessions_json
from kvpark.replay import replay, safe_concurrency, _prep
from kvpark.sim import flatten
from review_analyses import DEPLOY, HOST, TTL, KV_FRAC, SEEDS, per_gpu_weights


def concentration(m, sess, g):
    B, P, D, sid, *_ = flatten(m, sess, g, 0.03)
    starts = np.searchsorted(sid, np.arange(len(sess))); ends = np.append(starts[1:], len(sid))

    def stats(idx):
        sl = np.concatenate([np.arange(starts[i], ends[i]) for i in idx])
        b, p, d = B[sl], P[sl], D[sl]
        keep = p > 0; bs = (b * p)[keep]; o = np.argsort(-p[keep])
        k2 = max(1, int(0.02 * keep.sum())); k10 = max(1, int(0.10 * keep.sum()))
        return (bs[o][:k2].sum() / bs.sum(), bs[o][:k10].sum() / bs.sum(),
                (b * p).sum() / (b * (p + d)).sum())
    point = stats(np.arange(len(sess)))
    rng = np.random.default_rng(7)
    boots = np.array([stats(rng.integers(len(sess), size=len(sess))) for _ in range(300)])
    ci = lambda j: [float(np.percentile(boots[:, j], q)) for q in (2.5, 97.5)]
    return dict(top2=float(point[0]), top2_ci=ci(0), top10=float(point[1]),
                idle_share=float(point[2]), idle_share_ci=ci(2))


def analyze(sess, horizon):
    pauses = np.concatenate([s["pause"][:-1] for s in sess])
    out = dict(tasks=len(sess), steps=int(sum(len(s["ctx"]) for s in sess)),
               pause_median=float(np.median(pauses)), pause_p90=float(np.percentile(pauses, 90)),
               pause_p99=float(np.percentile(pauses, 99)),
               tool_s_per_task=float(np.mean([s["pause"].sum() for s in sess])),
               tokens_per_call=float(np.concatenate([s["ctx"] for s in sess]).mean()))
    name = "Llama-3.1-70B"; m, d = MODELS[name], DEPLOY[name]; g = d["gpus"]
    out.update(concentration(m, sess, g))
    wg = per_gpu_weights(d); pre = _prep(m, sess, g, 0.03)
    runs = []
    for sd in SEEDS:
        ci, _ = safe_concurrency(m, sess, 1e12, g, wg * g, HOST.bw_gbs, seed=sd, horizon=horizon, prep=pre)
        ct, _ = safe_concurrency(m, sess, TTL, g, wg * g, HOST.bw_gbs, seed=sd, horizon=horizon, prep=pre)
        r = replay(m, sess, ct, TTL, g, HOST.bw_gbs, seed=sd, horizon=horizon, prep=pre)
        runs.append(dict(c_inf=ci, c_ttl=ct, freed=r["idle_freed_actual"], reload_frac=r["reload_frac"],
                         stall_p99_ms=r["stall_p99_ms"], off_p99_gb=r["off_p99_gb"]))
    out["llama70b"] = runs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--other", action="append", default=[], help="name=path.json.gz")
    ap.add_argument("--out", default="out"); ap.add_argument("--horizon", type=float, default=2 * 3600)
    a = ap.parse_args()
    R = {}
    for lab, path in [("swe-agent", a.traj)] + [x.split("=", 1) for x in a.other]:
        R[lab] = analyze(load_sessions_json(path), a.horizon)
        x = R[lab]; rr = x["llama70b"]
        print(lab, "tasks", x["tasks"], "steps", x["steps"],
              "pause med/p90/p99 %.2f/%.1f/%.0f" % (x["pause_median"], x["pause_p90"], x["pause_p99"]),
              "top2 %.3f %s top10 %.3f idle %.3f" % (x["top2"], [round(v, 3) for v in x["top2_ci"]], x["top10"], x["idle_share"]),
              "C*", [(r["c_inf"], r["c_ttl"]) for r in rr],
              "freed", [round(r["freed"], 3) for r in rr], "reload", [round(r["reload_frac"], 3) for r in rr],
              flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results_cross_workload.json"), "w") as f:
        json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
