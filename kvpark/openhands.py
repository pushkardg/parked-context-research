"""Parse OpenHands evaluation output (output.jsonl) into replay sessions.

Each line of an OpenHands output.jsonl is one task with a `history` list of
events. Every event has an ISO `timestamp`; agent actions carry `source:
"agent"` and an `action` field, and observations carry `observation` and a
`cause` pointing at the action id they answer. Older files store history as
[action, observation] pairs, which are flattened here.

One LLM response is one step. Actions issued in the same response (parallel
tool calls) share `tool_call_metadata.model_response.id` and form one step.
The step's tool pause runs from its first action to the last observation that
answers it. Context and output tokens come from the response's `usage`
(prompt_tokens, completion_tokens) when present, otherwise from text length
(about four characters per token), as for the SWE-agent traces.

Output matches workload.load_sessions_json: dicts of numpy arrays ctx, pause,
out, new (one entry per step; the last step's pause is zero).
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime

import numpy as np

NON_TOOL = {"message", "finish", "think", "system", "recall", "condensation", "null", "change_agent_state"}


def _ts(e):
    t = e.get("timestamp")
    if not t:
        return None
    try:
        return datetime.fromisoformat(str(t).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _text(e) -> str:
    parts = []
    for k in ("content", "message", "thought"):
        v = e.get(k)
        if isinstance(v, str):
            parts.append(v)
    a = e.get("args")
    if isinstance(a, dict):
        for v in a.values():
            if isinstance(v, str):
                parts.append(v)
    return " ".join(parts)


def _usage(e):
    tcm = e.get("tool_call_metadata") or {}
    mr = tcm.get("model_response") or {}
    u = mr.get("usage") or {}
    rid = mr.get("id")
    p, c = u.get("prompt_tokens"), u.get("completion_tokens")
    return rid, (float(p) if p else None), (float(c) if c else None)


def _flatten(hist):
    if hist and isinstance(hist[0], (list, tuple)):
        out = []
        for pair in hist:
            for e in pair:
                if isinstance(e, dict) and e:
                    out.append(e)
        return out
    return [e for e in hist if isinstance(e, dict)]


def parse_task(obj: dict, stats: dict | None = None) -> dict | None:
    ev = _flatten(obj.get("history") or [])
    if not ev:
        return None
    by_cause = {}
    for i, e in enumerate(ev):
        if "observation" in e and e.get("cause") is not None:
            by_cause.setdefault(e["cause"], []).append(e)
    steps = []                         # list of (actions, observations)
    cur_rid, cur = None, None
    for i, e in enumerate(ev):
        if "action" not in e or e.get("source") != "agent":
            continue
        rid, _, _ = _usage(e)
        if cur is not None and rid is not None and rid == cur_rid:
            cur[0].append((i, e))
        else:
            cur = ([(i, e)], []); steps.append(cur); cur_rid = rid
    if not steps:
        return None
    chars_before = np.cumsum([len(_text(e)) for e in ev])
    ctx, pause, out, new = [], [], [], []
    prev_prompt = 0.0
    for acts, _ in steps:
        first_i, first = acts[0]
        last_i, _ = acts[-1]
        rid, ptok, ctok = _usage(first)
        resp_chars = sum(len(_text(a)) for _, a in acts)
        prompt = ptok if ptok else chars_before[first_i - 1] / 4.0 if first_i > 0 else 0.0
        resp = ctok if ctok else resp_chars / 4.0
        # tool pause: first action -> last observation answering any action of the step
        t0 = min([t for t in (_ts(a) for _, a in acts) if t is not None], default=None)
        obs = []
        for _, a in acts:
            if a.get("action") in NON_TOOL:
                continue
            obs += by_cause.get(a.get("id"), [])
            if not by_cause.get(a.get("id")) and last_i + 1 < len(ev) and "observation" in ev[last_i + 1]:
                obs.append(ev[last_i + 1])                 # pair format: the next event answers
        t1 = max([t for t in (_ts(o) for o in obs) if t is not None], default=None)
        p = max(t1 - t0, 0.0) if (t0 is not None and t1 is not None) else 0.0
        if stats is not None:
            stats["steps"] = stats.get("steps", 0) + 1
            stats["timed"] = stats.get("timed", 0) + int(t0 is not None and t1 is not None)
            stats["usage"] = stats.get("usage", 0) + int(ptok is not None)
        ctx.append(prompt + resp); out.append(resp); pause.append(p)
        new.append(max(prompt - prev_prompt, 0.0)); prev_prompt = prompt
    pause[-1] = 0.0
    return {k: np.asarray(v, dtype=float) for k, v in dict(ctx=ctx, pause=pause, out=out, new=new).items()}


def load_openhands(paths, limit: int | None = None, stats: dict | None = None) -> list[dict]:
    if isinstance(paths, str):
        paths = [paths]
    sess = []
    for path in paths:
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                s = parse_task(json.loads(line), stats)
                if s is not None and len(s["ctx"]) >= 2:
                    sess.append(s)
                if limit and len(sess) >= limit:
                    return sess
    return sess


def save_sessions(sess, path):
    with gzip.open(path, "wt") as f:
        json.dump([{k: [round(float(x), 3) for x in v] for k, v in s.items()} for s in sess], f)
