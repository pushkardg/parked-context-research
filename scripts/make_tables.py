"""Write the final LaTeX table rows used in the letter from the result JSON files.

Run after the four analysis scripts (reproduce.sh does this). Overwrites
table_provision.tex (Table 2, last column = per-seed bandwidth thresholds)
and table_pool.tex (Table 3b, in-order and fluid shared pool) so that every
generated table matches the manuscript exactly.
"""
import argparse
import json
import os


def rng(v, fmt="{:.0f}"):
    lo, hi = fmt.format(min(v)), fmt.format(max(v))
    return lo if lo == hi else f"{lo}--{hi}"


def ms(v):
    # A stall just under the 100 ms objective is shown to one decimal so it
    # does not round up to a value that looks like a miss.
    return f"{v:.1f}" if 99.5 <= v < 100 else f"{v:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    load = lambda n: json.load(open(os.path.join(a.out, n)))
    rev, ext, cp = load("results_review.json"), load("results_extra.json"), load("results_cancel_pool.json")

    # Table 2: provisioning, one row per model, ranges over five seeds.
    with open(os.path.join(a.out, "table_provision.tex"), "w") as f:
        for p in rev["provision"]:
            rs = p["runs"]; g = lambda k: [r[k] for r in rs]
            bw = ext["bw_slo_seeds"][p["model"]]
            f.write(f"{p['model']} & {p['prec']} & {p['w_gpu_gb']:.0f} & {p['budget_gb']:.0f} & "
                    f"{rng(g('c_inf'))}$\\to${rng(g('c_ttl'))} & {rng(g('off_p99_gb'))} & "
                    f"{rng([100 * x for x in g('util_p99')])} & "
                    f"{rng(g('stall_p99_ms'))} & {rng(g('stall_p99_ssd_ms'))} & "
                    f"{rng(bw, '{:g}')} \\\\\n")

    # Table 3b: shared pool for the eight-GPU Llama-3.1-70B replica (seed 0).
    # Columns: pool GB/s | in-order rw: p99 stall, p99 wait, >100 ms | in-order reads only p99 | fluid p99
    rows = {p["pool"]: p for p in ext["pool2"]}
    p352 = cp["pool352"]
    rows[352] = {"rw": p352["fifo"], "r": p352["fifo_r"], "fluid": p352["fluid"]}
    order = [128, 256, 320, 352, 384, 409.6, 512, None]
    with open(os.path.join(a.out, "table_pool.tex"), "w") as f:
        for k in order:
            p = rows[k]; rw = p["rw"]
            lab = "unlimited" if k is None else f"{k:g}"
            f.write(f"{lab} & {ms(rw['stall_p99_ms'])} & {rw['wait_p99_ms']:.0f} & "
                    f"{100 * rw['frac_stall_gt100']:.0f}\\% & {ms(p['r']['stall_p99_ms'])} & "
                    f"{ms(p['fluid']['stall_p99_ms'])} \\\\\n")
    print("wrote table_provision.tex and table_pool.tex in", a.out)


if __name__ == "__main__":
    main()
