# parked-context

Memory-tier capacity and bandwidth analysis for **paused KV caches in agentic LLM serving**.

When an LLM agent calls a tool, its KV cache sits idle until the tool returns. This
repository models where that idle KV cache should live (HBM, host DRAM, CXL memory,
Grace LPDDR5X over NVLink-C2C, or NVMe), and what each choice costs in capacity, link
bandwidth and resume latency. The models covered are seven open LLMs with different
attention designs (GQA, MLA, sliding-window, MoE).

## What it computes

| Output | Description |
|---|---|
| KV geometry | Bytes per token and per context for each model, including MLA latents and sliding-window layers |
| Reload vs. recompute | Time to reload from each tier vs. re-running prefill, and the break-even link bandwidth (shard-aware) |
| Idle-KV concentration | How idle KV byte-seconds are spread across tool pauses |
| TTL sweep | For a time-to-live policy: idle KV left in HBM vs. moved off it, link traffic, and resume stalls |
| Provisioning | Sessions per replica, p99 off-HBM capacity per GPU, and p99 resume stall per model and tier |

## Layout

```
kvpark/
  hw.py          model configs, memory tiers, reload/recompute and break-even models
  workload.py    SWE-agent .traj parser, reduced-trace loader, calibrated synthetic workload
  sim.py         TTL park-or-offload replay and closed-loop occupancy timeline
  replay.py      event-driven, contention-aware replay used for every provisioning result
tests/
  test_replay.py deterministic simulator correctness tests (pytest)
scripts/
  run_all.py     produces all figures (PDF), table_models.tex and results.json
  reduce_traj.py shrinks raw .traj files to compact per-step records (.json.gz)
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_all.py --out out          # calibrated synthetic workload
```

The synthetic workload is only for development. Its tool-pause distribution is fitted
to published aggregate statistics, not replayed from per-step traces.

## Running on real agent traces

Easiest (no AWS CLI, about 12 GB streamed but never stored):

```bash
python scripts/fetch_and_reduce.py            # writes data/sessions_claude-45sonnet-10132025.json.gz
python scripts/run_all.py --traj data/sessions_claude-45sonnet-10132025.json.gz --out out
```

Or with the AWS CLI:

The SWE-Bench Pro trajectories released by Scale AI record the tool execution time of
every step:

```bash
aws s3 cp s3://scaleapi-results/swe-bench-pro/claude-45sonnet-10132025/ data/claude45/ \
    --recursive --no-sign-request --exclude "*" --include "*.traj"
python scripts/reduce_traj.py data/claude45 data/sessions_claude45.json.gz
python scripts/run_all.py --traj data/sessions_claude45.json.gz --out out
```

`run_all.py` also accepts a directory of `.traj` files directly (`--traj data/claude45`).

## Reproduce the paper

With the reduced trace file in `data/` (see above), one command regenerates
every number, table and figure in the letter (about 10 minutes on a laptop).
It runs the simulator tests first and stops if any fail:

```bash
sh reproduce.sh out
```

The last step, `scripts/make_tables.py`, writes `table_provision.tex` and
`table_pool.tex` exactly as printed in the letter (Table 2 with per-seed
bandwidth thresholds; Table 3b with in-order and fluid pools). Reference
outputs from a full run are committed in `out/`.

## Simulator correctness

```bash
pip install pytest
python -m pytest -q tests
```

The tests build small synthetic sessions whose results can be computed by
hand and check the replay against them: a single uncontended reload, two
simultaneous reloads queueing in order, a tool return before the TTL, a return
during an offload (aborted or run to completion), a return before a queued
offload starts, caches parked or in flight at the simulation horizon, a
saturated shared pool (in-order and fluid), an unlimited pool matching
independent links, the in-order and fluid engines agreeing without a pool,
replicated GQA shard volumes, MLA data-parallel per-GPU occupancy, HBM and host
buffers reserved at copy start, memory
conservation on a random workload, per-transfer setup latency, and the
concurrency search against an exhaustive scan.

`scripts/verify_concurrency.py` repeats the last check on the real trace: for
every model, seed and policy it replays every concurrency up to C*+10 and
writes `concurrency_check.json` (the search matches the exhaustive scan in all
70 cases).

Two replay details matter for these checks. Each session slot draws from its
own random stream, seeded by (seed, slot), so adding a slot leaves the others
unchanged and occupancy across concurrencies is compared on paired draws.
No new step starts after the horizon, but pauses that began earlier are still
resolved, so caches parked or in flight at the horizon are counted until it.

## Contention-aware provisioning

`kvpark/replay.py` is an event-driven replay with per-link FIFO transfer queues
(offload and reload directions separate), offload completion and cancellation,
and per-GPU HBM tracking. `scripts/review_analyses.py` uses it for p99-safe
concurrency, bandwidth sensitivity (4–51.2 GB/s), prefill-utilization
sensitivity, session-bootstrap confidence intervals and context-window checks:

```bash
python scripts/review_analyses.py --traj data/sessions_claude-45sonnet-10132025.json.gz --out out
```

It also models a memory pool shared by all of a replica's links (`pool_gbs`),
either in order (`pool_mode="fifo"`) or as a work-conserving fluid that shares
the pool max-min fairly among active transfers (`pool_mode="fluid"`). HBM and
off-HBM occupancy are tracked exactly as step functions, so maxima and
time-weighted percentiles have no sampling error; the replay reports how often
occupancy exceeds the KV budget and how much idle KV it actually frees.

`scripts/review_extra.py` (run after `review_analyses.py`) adds per-seed
bandwidth thresholds, a shared-pool sweep with and without offload writes on
the pool, idle-KV concentration for every model, provisioning at
mean/p95/p99/p99.9/max occupancy, usable-HBM sensitivity, the share of all
tool returns over 100 ms, per-seed pool thresholds (in-order and fluid), TPOT
and token-count sensitivity, and a 128k-context feasibility check.
`scripts/review_cancel_pool.py` compares aborting an in-flight offload with
letting it finish (`preempt_inflight=False`) and reports per-seed p99 stalls
for shared pools of 320--512 GB/s. `scripts/review_sensitivity.py` replays every
model at its C* with link efficiency 0.5--0.9 and a fixed per-transfer setup
latency of 0--500 us (`setup_s`).

## Policy frontier and controlled placement

`scripts/review_policy_placement.py` compares TTL parking with an offline
oracle that knows each pause's length (`oracle_thresh`: offload at the start
of every pause longer than the threshold), with and without prefetch
(`prefetch=True`: the reload lands as the tool returns), for Llama-3.1-70B. It
also holds DeepSeek-V3 and the workload fixed and stripes each parked latent
over 1-16 GPUs' links (`stripe`, scatter/gather over NVLink at `gather_gbs`).
`scripts/fig_policy_placement.py` draws Fig. 2 from its output.

## Objective, overlap and predictor sensitivity

`scripts/review_slo_overlap_predict.py` reports, for every model and seed at
its C*, the smallest tested per-link bandwidth meeting p99 resume objectives
of 50, 100, 200 and 500 ms, with serial reloads and with ideal layer-wise
overlap of a reload with the next step's prefill (`overlap=True`); the link
utilization of DeepSeek-V3 unstriped (K = 1, at 51.2 and 16 GB/s) and striped
over eight links at 16 GB/s, also under a shared in-order pool of 64-256 GB/s;
the median Llama-3.1-70B step and tool pause behind
the 100 ms objective; and an online
predictor that offloads at the pause start when the session's previous pause
exceeded a threshold (`predict_thresh`), falling back to the TTL.

## Second workload (OpenHands)

`kvpark/openhands.py` parses OpenHands evaluation output (`output.jsonl`):
tool pauses come from event timestamps (first action of an LLM response to the
last observation answering it) and tokens from the response's usage. To fetch
and reduce a run from the public `OpenHands/openhands-evaluation-outputs`
dataset (needs access to huggingface.co):

```bash
pip install huggingface_hub
python scripts/fetch_openhands.py --list --pattern claude
python scripts/fetch_openhands.py --file <path from the list> --out data/sessions_openhands.json.gz
python scripts/cross_workload.py --traj data/sessions_claude-45sonnet-10132025.json.gz \
    --other openhands=data/sessions_openhands.json.gz --out out
```

`reproduce.sh` runs the cross-workload analysis whenever
`data/sessions_openhands.json.gz` exists.

The paper's second workload is one run from that dataset:
`outputs/SWE-bench_Lite-test/CodeActAgent/claude-3-5-sonnet-20241022_maxiter_100_N_v2.1-no-hint/output.jsonl`
(OpenHands CodeAct 2.1, Claude 3.5 Sonnet, SWE-bench Lite, at most 100
iterations). Reduction details:

- **Selection:** every task in the file (300), resolved or not; a task with
  fewer than two agent steps would be dropped (none were).
- **Steps:** one LLM response is one step; tool calls issued in the same
  response (same `tool_call_metadata.model_response.id`) form one step.
- **Pauses:** from the step's first action timestamp to the latest timestamp
  of the observations whose `cause` is one of its actions. The action event is
  written after the model responds, so the interval excludes model time.
  Actions that run no tool (`message`, `finish`, `think`, ...) contribute no
  pause; a step with no timed observation gets pause 0; the last step's pause
  is 0. Older pair-format histories match an action with the next observation.
- **Tokens:** context = `prompt_tokens + completion_tokens` from the response's
  `usage`; output = `completion_tokens`; new tokens = the increase in prompt
  tokens. Where usage is missing, text length / 4 is used instead.
- `python scripts/fetch_openhands.py --file <path>` prints how many steps have
  timing and usage; `tests/test_replay.py::test_openhands_parser` checks the
  parser on a synthetic file.

## GPU calibration

`scripts/gpu_calibrate.py` measures host-to-device and device-to-host copies of
KV-sized buffers (pinned and pageable, alone and concurrent) and, optionally,
prefill time, and compares them with the model's `B / (eta * BW)`:

```bash
pip install torch
python scripts/gpu_calibrate.py
```

## Assumptions to check

- **Model configs** in `kvpark/hw.py` (layers, KV heads, head dim, MLA rank, window,
  global layers) follow each model's public `config.json`.
- **Deployments** (`DEPLOY` in `scripts/run_all.py`): H100-80GB GPUs per replica and weight sizes.
- **KV placement**: GQA caches split across `min(GPUs, KV heads)` shards under tensor
  parallelism (replicated beyond that); MLA caches use data-parallel attention, so a
  session's KV lives on one GPU and reloads over one link.
- **Tier bandwidths** are nominal per-direction figures, scaled by `EFF = 0.8`.
- **Recompute** assumes 989 TFLOP/s BF16 dense at 50% utilization; decode uses a fixed TPOT of 30 ms.
  Attention FLOPs count QK^T and AV separately, so MLA (key width 192, value width 128) is not overcounted.

## License

MIT
