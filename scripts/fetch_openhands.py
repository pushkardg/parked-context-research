"""Download OpenHands evaluation outputs and reduce them to replay sessions.

Run on a machine that can reach huggingface.co:

  pip install huggingface_hub numpy
  # 1) list candidate runs (output.jsonl files) whose path matches a pattern
  python scripts/fetch_openhands.py --list --pattern claude
  # 2) download one run, check that it has timing, and reduce it
  python scripts/fetch_openhands.py --file <path printed by --list> \
      --out data/sessions_openhands.json.gz

The source is the public Hugging Face dataset OpenHands/openhands-evaluation-outputs.
The reduction keeps only per-step numbers (context, output, new tokens, tool
pause); no prompt or code text is stored. The script prints how many steps
have timestamps and token usage; if few do, pick another run.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import argparse

import numpy as np

from kvpark.openhands import load_openhands, save_sessions

REPO = "OpenHands/openhands-evaluation-outputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--pattern", default="")
    ap.add_argument("--file", help="path inside the dataset repo, or a local output.jsonl")
    ap.add_argument("--out", default="data/sessions_openhands.json.gz")
    a = ap.parse_args()
    if a.list:
        from huggingface_hub import list_repo_files
        files = [f for f in list_repo_files(REPO, repo_type="dataset")
                 if f.endswith("output.jsonl") and a.pattern.lower() in f.lower()]
        for f in sorted(files):
            print(f)
        print(len(files), "files")
        return
    path = a.file
    if not _os.path.exists(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(REPO, a.file, repo_type="dataset")
    stats = {}
    sess = load_openhands(path, stats=stats)
    steps = stats.get("steps", 0)
    print(f"tasks {len(sess)}  steps {steps}  with timing {stats.get('timed', 0)}  "
          f"with token usage {stats.get('usage', 0)}")
    if not sess:
        raise SystemExit("no sessions parsed")
    pauses = np.concatenate([s["pause"][:-1] for s in sess])
    ctx = np.concatenate([s["ctx"] for s in sess])
    print("pause s: median %.2f  p90 %.2f  p99 %.1f;  tool s/task %.0f;  steps/task %.1f;  tokens/call %.0f"
          % (np.median(pauses), np.percentile(pauses, 90), np.percentile(pauses, 99),
             np.mean([s["pause"].sum() for s in sess]), np.mean([len(s["ctx"]) for s in sess]), ctx.mean()))
    _os.makedirs(_os.path.dirname(a.out) or ".", exist_ok=True)
    save_sessions(sess, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
