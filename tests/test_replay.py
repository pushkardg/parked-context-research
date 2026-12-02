"""Deterministic correctness tests for the replay simulator.

Each test builds tiny synthetic sessions whose transfer times, queueing and
occupancy can be computed by hand, and checks the simulator against them.
Run:  python -m pytest -q tests
"""
import numpy as np
import pytest

from kvpark.hw import MODELS
from kvpark.replay import replay, safe_concurrency

L70, QWEN, DS = MODELS["Llama-3.1-70B"], MODELS["Qwen3-235B-A22B"], MODELS["DeepSeek-V3"]
GB = 1e9
EFF = 0.8


def sess(B, D, P):
    """One synthetic session as the (bytes, pauses, step durations) triple the
    replay consumes; the pause after the last step is ignored."""
    return (np.asarray(B, float), np.asarray(P, float), np.asarray(D, float))


def run(model, pre, conc, ttl, gpus, bw, horizon=200.0, **kw):
    kw.setdefault("warm", 0.0)          # every slot starts at t = 0
    return replay(model, None, conc, ttl, gpus, bw, horizon=horizon, prep=pre, trace=True, **kw)


def link_s(nbytes, bw_nominal):
    return nbytes / (bw_nominal * GB * EFF)


# --------------------------------------------------------------------------
def test_single_uncontended_reload_matches_analytic():
    B = 8 * GB                                      # 8 shards of 1 GB on 8 GPUs
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(L70, pre, 1, 2.0, 8, 64)
    t = link_s(B / 8, 64)
    assert r["resumes"] > 0
    assert np.allclose(r["_stalls"], t, rtol=1e-9)
    assert np.allclose(r["_waits"], 0.0)


def test_two_simultaneous_reloads_queue_fifo():
    B = 8 * GB
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(L70, pre, 2, 2.0, 8, 64)
    t = link_s(B / 8, 64)
    # the first pair of resumes is simultaneous; afterwards the slots are offset
    first = np.sort(r["_stalls"][:2])
    assert np.allclose(first, [t, 2 * t], rtol=1e-9)  # second waits one transfer
    assert np.allclose(np.sort(r["_waits"][:2]), [0, t], rtol=1e-9)


def test_return_before_ttl_moves_nothing_and_holds_hbm():
    B = 8 * GB
    pre = [sess([B, B], [1, 1], [1.5, 0])]           # pause shorter than TTL
    r = run(L70, pre, 1, 2.0, 8, 64)
    assert r["offloads"] == 0 and r["resumes"] == 0 and r["cancelled"] == 0
    assert r["hbm_mean_gb"] == pytest.approx(B / 8 / GB)   # cache always resident
    assert r["off_mean_gb"] == 0.0


@pytest.mark.parametrize("preempt", [True, False])
def test_return_during_offload_cancels_and_keeps_hbm(preempt):
    B = 8 * GB
    bw = (B / 8) / GB / EFF                           # offload takes exactly 1 s
    pre = [sess([B, B], [1, 1], [2.5, 0])]            # returns 0.5 s into the copy
    r = run(L70, pre, 1, 2.0, 8, bw, preempt_inflight=preempt)
    assert r["offloads"] == 0 and r["resumes"] == 0 and r["cancelled"] > 0
    assert r["hbm_mean_gb"] == pytest.approx(B / 8 / GB)   # never left HBM
    assert r["wasted_copies"] == (0 if preempt else r["cancelled"])


def test_return_before_queued_offload_starts():
    B = 8 * GB
    bw = (B / 8) / GB / EFF                           # each offload takes 1 s
    pre = [sess([B, B], [1, 1], [2.5, 0])]
    r = run(L70, pre, 2, 2.0, 8, bw)                  # second offload queues behind first
    # first copy is aborted at the return (t = 3.5); the second could only start
    # then, which is its own return time, so it never starts
    assert r["offloads"] == 0 and r["cancelled"] == 2 * (r["cancelled"] // 2)
    assert r["hbm_mean_gb"] == pytest.approx(2 * B / 8 / GB)


def test_parked_beyond_horizon_counted_until_horizon():
    B, H = 8 * GB, 100.0
    t = link_s(B / 8, 64)
    pre = [sess([B, B], [1, 1], [1000, 0])]           # tool returns long after H
    r = run(L70, pre, 1, 2.0, 8, 64, horizon=H)
    # host copy reserved from the offload start (t = 3) to the horizon
    assert r["off_mean_gb"] == pytest.approx((B / GB / 8) * (H - 3.0) / H)
    # HBM: step [0, 1] plus TTL [1, 3] plus the copy [3, 3 + t]
    assert r["hbm_mean_gb"] == pytest.approx((B / 8 / GB) * (3.0 + t) / H)
    assert r["offloads"] == 1 and r["resumes"] == 0   # reload after H is not a measured resume


def test_offload_in_flight_at_horizon_holds_hbm():
    B, H = 8 * GB, 10.0
    bw = (B / 8) / GB / EFF / 20                      # offload takes 20 s
    pre = [sess([B, B], [1, 1], [1000, 0])]
    r = run(L70, pre, 1, 2.0, 8, bw, horizon=H)
    assert r["hbm_mean_gb"] == pytest.approx((B / 8 / GB) * 1.0)   # resident throughout
    assert r["off_mean_gb"] == pytest.approx((B / GB / 8) * (H - 3.0) / H)


@pytest.mark.parametrize("mode", ["fifo", "fluid"])
def test_shared_pool_limits_aggregate_bandwidth(mode):
    B, G = 8 * GB, 8
    pool = 25.6                                        # GB/s, binding
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(L70, pre, 1, 2.0, G, 64, pool_gbs=pool, pool_mode=mode)
    # every replica reads its 1 GB shard: 8 GB through the pool
    assert np.allclose(r["_stalls"], (B / G) * G / (pool * GB), rtol=1e-6)


@pytest.mark.parametrize("mode", ["fifo", "fluid"])
def test_unlimited_pool_matches_independent_links(mode):
    rng = np.random.default_rng(1)
    pre = [sess(rng.uniform(1, 8, 12) * GB, rng.uniform(0.1, 2, 12), rng.exponential(5, 12))
           for _ in range(10)]
    a = replay(L70, None, 12, 2.0, 8, 32, horizon=600, prep=pre, seed=3)
    b = replay(L70, None, 12, 2.0, 8, 32, horizon=600, prep=pre, seed=3, pool_gbs=1e9, pool_mode=mode)
    for k in ("hbm_p99_gb", "off_p99_gb", "stall_p99_ms", "resumes", "offloads", "cancelled"):
        assert a[k] == pytest.approx(b[k], rel=1e-6, abs=1e-6), k


def test_fluid_and_fifo_agree_without_pool():
    rng = np.random.default_rng(2)
    pre = [sess(rng.uniform(1, 8, 12) * GB, rng.uniform(0.1, 2, 12), rng.exponential(5, 12))
           for _ in range(10)]
    a = replay(L70, None, 12, 2.0, 8, 32, horizon=600, prep=pre, seed=4)
    b = replay(L70, None, 12, 2.0, 8, 32, horizon=600, prep=pre, seed=4, pool_mode="fluid")
    for k in ("hbm_p99_gb", "hbm_max_gb", "off_p99_gb", "stall_p99_ms", "resumes", "offloads", "cancelled"):
        assert a[k] == pytest.approx(b[k], rel=1e-6, abs=1e-6), k


def test_replicated_gqa_shard_volumes():
    # Qwen3 on 8 GPUs: 4 KV heads -> 4 unique shards, each on 2 GPUs.
    B, G, pool = 8 * GB, 8, 25.6
    assert QWEN.kv_shards(G) == 4 and QWEN.kv_replication(G) == 2
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(QWEN, pre, 1, 2.0, G, 64, pool_gbs=pool)
    # reload: each of 8 GPUs reads its 2 GB shard -> 16 GB through the pool
    assert np.allclose(r["_stalls"], (B / 4) * G / (pool * GB), rtol=1e-6)
    # HBM per GPU holds one shard (B/4); host stores one copy of the KV (B)
    assert r["hbm_max_gb"] == pytest.approx(B / 4 / GB)
    off = run(QWEN, pre, 1, 2.0, G, 64)               # no pool: offload of 4 unique shards
    t_off = link_s(B / 4, 64)
    ot = sorted(off["_off_ev"])[0]
    assert ot[0] == pytest.approx(3.0) and ot[1] == pytest.approx(B)   # one host copy
    assert off["offloads"] > 0 and t_off < 7.0


def test_mla_data_parallel_per_gpu_occupancy():
    B, G = 2 * GB, 16
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(DS, pre, 2, 2.0, G, 64)                   # two slots -> GPUs 0 and 1
    assert r["hbm_max_gb"] == pytest.approx(B / GB)   # one whole latent cache per GPU
    assert np.allclose(r["_stalls"], link_s(B, 64), rtol=1e-9)   # whole cache over one link
    used = [i for i, e in enumerate(r["_ev"]) if e]
    assert used == [0, 1]


def test_memory_conservation_random_workload():
    rng = np.random.default_rng(5)
    pre = [sess(rng.uniform(1, 8, 20) * GB, rng.uniform(0.05, 3, 20), rng.lognormal(0.5, 1.5, 20))
           for _ in range(15)]
    for model, G in [(L70, 8), (DS, 16)]:
        r = replay(model, None, 20, 1.0, G, 16, horizon=900, prep=pre, seed=6, trace=True)
        for e in r["_ev"] + [r["_off_ev"]]:
            if not e:
                continue
            a = np.asarray(e)
            assert abs(a[:, 1].sum()) < 1.0                 # every allocation released
            o = np.lexsort((a[:, 1], a[:, 0]))
            assert np.cumsum(a[o, 1]).min() > -1.0          # never negative
        cap = 20 * 8 * GB / (G if model is L70 else 1)
        assert r["hbm_max_gb"] * GB <= cap + 1.0            # no double counting


def test_setup_latency_adds_once_per_transfer():
    B = 8 * GB
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(L70, pre, 1, 2.0, 8, 64, setup_s=100e-6)
    assert np.allclose(r["_stalls"], link_s(B / 8, 64) + 100e-6, rtol=1e-9)


def test_concurrency_search_matches_exhaustive():
    rng = np.random.default_rng(7)
    pre = [sess(rng.uniform(0.5, 4, 15) * GB, rng.exponential(3, 15), rng.lognormal(0.3, 1.2, 15))
           for _ in range(20)]
    weight = 141.1 * 8 / 8 + 8 * 40                  # total GB; leaves ~14 GB/GPU of KV budget
    for ttl in (1e12, 2.0):
        c, budget = safe_concurrency(L70, None, ttl, 8, weight, 64, prep=pre, horizon=900, seed=0)
        assert 5 < c < 400
        occ = [replay(L70, None, k, ttl, 8, 64, prep=pre, horizon=900, seed=0)["hbm_p99_gb"]
               for k in range(1, c + 12)]
        fits = [o <= budget for o in occ]
        assert all(fits[:c]) and not any(fits[c:]), (ttl, c, occ)


def test_destination_buffers_reserved_at_copy_start():
    # One cycle: step [0,1], TTL [1,3], offload [3,3+t], tool returns at 11,
    # reload [11,11+t], step [11+t,12+t]. HBM is held until the offload lands
    # and again from the reload's start; the host copy is held from the
    # offload's start until the reload lands.
    B = 8 * GB
    t = link_s(B / 8, 64)
    H = 12.0 + t
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(L70, pre, 1, 2.0, 8, 64, horizon=H)
    assert r["hbm_mean_gb"] == pytest.approx((B / 8 / GB) * (4.0 + 2 * t) / H)
    assert r["off_mean_gb"] == pytest.approx((B / 8 / GB) * (8.0 + t) / H)


def test_mla_striped_reload_adds_gather():
    B, K = 2 * GB, 8
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(DS, pre, 1, 2.0, 16, 64, stripe=K, gather_gbs=360)
    expect = link_s(B / K, 64) + B * (1 - 1 / K) / (360 * GB)
    assert np.allclose(r["_stalls"], expect, rtol=1e-9)
    # helper GPUs 1..7 hold one part each while it moves; GPU 8+ are untouched
    used = [i for i, e in enumerate(r["_ev"]) if e]
    assert used == list(range(K))


def test_oracle_offloads_at_pause_start_and_prefetch_hides_reload():
    B = 8 * GB
    t = link_s(B / 8, 64)
    pre = [sess([B, B], [1, 1], [10, 0])]
    H = 11.0 + t + 1.0
    r = run(L70, pre, 1, 2.0, 8, 64, horizon=H, oracle_thresh=5.0)
    # offload [1, 1+t]; reload [11, 11+t]; step [11+t, 12+t]
    assert r["hbm_mean_gb"] == pytest.approx((B / 8 / GB) * (1 + t + 1 + t) / H)
    assert np.allclose(r["_stalls"], t, rtol=1e-9)
    p = run(L70, pre, 1, 2.0, 8, 64, horizon=12.0, oracle_thresh=5.0, prefetch=True)
    assert np.allclose(p["_stalls"], 0.0, atol=1e-12)            # lands as the tool returns
    # reload [11-t, 11] then step [11, 12]: the same HBM time, finished t earlier
    assert p["hbm_mean_gb"] == pytest.approx((B / 8 / GB) * (2 + 2 * t) / 12.0)
    short = run(L70, pre, 1, 2.0, 8, 64, horizon=H, oracle_thresh=20.0)
    assert short["offloads"] == 0 and short["resumes"] == 0      # 10 s pause below threshold


def test_traffic_counts_offload_and_reload_bytes():
    B, H = 8 * GB, 100.0
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(L70, pre, 1, 2.0, 8, 64, horizon=H)
    cycles = r["resumes"]
    assert r["traffic_gbs"] == pytest.approx(2 * cycles * B / H / GB, rel=0.2)


def test_openhands_parser(tmp_path):
    """Synthetic OpenHands output.jsonl: two LLM responses, the first with two
    parallel tool calls, then a finish."""
    import json
    from kvpark.openhands import load_openhands
    T = lambda s: f"2025-01-01T00:00:{s:06.3f}"
    hist = [
        dict(id=0, timestamp=T(0), source="user", action="message", args=dict(content="x" * 400)),
        dict(id=1, timestamp=T(1), source="agent", action="run", args=dict(command="ls"),
             tool_call_metadata=dict(model_response=dict(id="r1", usage=dict(prompt_tokens=1000, completion_tokens=50)))),
        dict(id=2, timestamp=T(1.1), source="agent", action="read", args=dict(path="a.py"),
             tool_call_metadata=dict(model_response=dict(id="r1", usage=dict(prompt_tokens=1000, completion_tokens=50)))),
        dict(id=3, timestamp=T(3), source="environment", observation="run", cause=1, content="out"),
        dict(id=4, timestamp=T(4), source="environment", observation="read", cause=2, content="src"),
        dict(id=5, timestamp=T(10), source="agent", action="run", args=dict(command="pytest"),
             tool_call_metadata=dict(model_response=dict(id="r2", usage=dict(prompt_tokens=1500, completion_tokens=30)))),
        dict(id=6, timestamp=T(40), source="environment", observation="run", cause=5, content="ok"),
        dict(id=7, timestamp=T(45), source="agent", action="finish", args=dict(),
             tool_call_metadata=dict(model_response=dict(id="r3", usage=dict(prompt_tokens=1600, completion_tokens=10)))),
    ]
    p = tmp_path / "output.jsonl"
    p.write_text(json.dumps(dict(instance_id="t", history=hist)) + "\n")
    stats = {}
    s = load_openhands(str(p), stats=stats)[0]
    assert np.allclose(s["pause"], [3.0, 30.0, 0.0])        # 1 -> 4 s, 10 -> 40 s, last step 0
    assert np.allclose(s["ctx"], [1050, 1530, 1610])
    assert np.allclose(s["new"], [1000, 500, 100])
    assert stats == dict(steps=3, timed=2, usage=3)


def test_nvlink_ports_serialize_overlapping_gathers():
    # Two DeepSeek-V3 sessions on GPUs 0 and 1, striped over 4 links, share
    # helper GPUs (1-3 and 2-4). Their gathers cannot overlap on a shared
    # helper's egress or on an owner's ingress, so the second finishes one
    # gather later than the first.
    B, K = 2 * GB, 4
    pre = [sess([B, B], [1, 1], [10, 0])]
    r = run(DS, pre, 2, 2.0, 16, 64, stripe=K, gather_gbs=360)
    first = np.sort(r["_stalls"][:2])
    host = B / K / (64 * GB * EFF); g = B * (1 - 1 / K) / (360 * GB)
    # both slots share lanes 1-3, so their host reads also queue
    assert first[0] == pytest.approx(host + g, rel=1e-9)
    assert first[1] >= first[0] + g - 1e-12


def test_overlap_hides_reload_behind_prefill():
    B = 8 * GB
    t = link_s(B / 8, 64)
    D = np.array([1.0, 1.0])
    for fp, expect in [(t / 2, t / 2), (2 * t, 0.0)]:
        pre = [(np.array([B, B]), np.array([10.0, 0.0]), D, np.array([0.0, fp]))]
        r = run(L70, pre, 1, 2.0, 8, 64, overlap=True)
        assert np.allclose(r["_stalls"], expect, atol=1e-12)
        r0 = run(L70, pre, 1, 2.0, 8, 64)
        assert np.allclose(r0["_stalls"], t, rtol=1e-9)       # no overlap: full reload


def test_history_predictor_offloads_after_a_long_pause():
    B = 8 * GB
    # pauses 10, 10, 0.5: the second and third pauses follow a long one, so the
    # predictor offloads them at once; the third returns before its copy lands
    pre = [sess([B] * 4, [1] * 4, [10, 10, 0.005, 0])]
    r = run(L70, pre, 1, 2.0, 8, 64, predict_thresh=5.0, horizon=40.0)
    base = run(L70, pre, 1, 2.0, 8, 64, horizon=40.0)
    assert r["cancelled"] >= 1 and base["cancelled"] == 0
    assert r["idle_freed_actual"] > base["idle_freed_actual"]
