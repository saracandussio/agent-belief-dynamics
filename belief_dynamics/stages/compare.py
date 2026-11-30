"""Stage 3: compare intervened and baseline plans from the same point.

For every branching point (one clean rollout, one intervention name), the
tails of the plans after the intervened step are compared:

    next_action      distribution of the first call after the intervention,
                     intervened vs baseline, and their total variation distance
    divergence       mean normalised edit distance between tails: across groups
                     d(I,B) and within groups d(I,I), d(B,B) (sampling noise);
                     effect = d(I,B) - (d(I,I) + d(B,B)) / 2, the energy
                     distance with the edit metric: 0 iff same distribution.
                     d(I,B) - d(B,B) alone is wrong: an intervention that makes
                     plans less varied lowers d(I,B) even when it moves them
    length           mean number of calls after the intervention
    tool_counts      mean calls per tool after the intervention (e.g. a
                     repeated AUTOPSY, a skipped LEDGER)
    optimal_rate     share of calls after the intervention that are optimal
                     for what the agent was told (solver on K')
    tool_call_rate   share of turns with a well-formed tool call
    success          share of episodes solved (on the true world)
    answer_*         share of episodes whose final answer is consistent with
                     what the agent was told, contradicts it, or is premature
                     (plans.answer_kind); answer_none = never answered

Writes compare/<name>.jsonl (one row per branching point) and
compare/<name>.summary.json (means over branching points).
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from itertools import combinations, product
from statistics import mean
from typing import Optional

from ..plans import answer_kind, edit_distance, label, plan, success


def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else None


def _dist(labels: list) -> dict:
    c = Counter(labels)
    return {k: v / len(labels) for k, v in c.most_common()} if labels else {}


def _side(recs: list, k: int) -> dict:
    tails = [plan(r["traj"])[k + 1:] for r in recs]
    seqs = [[label(c) for c in t] for t in tails]
    names = Counter(c["name"] for t in tails for c in t)
    return {
        "n": len(recs),
        "next_action": _dist([s[0] if s else "<end>" for s in seqs]),
        "length": _mean([len(t) for t in tails]),
        "tool_counts": {n: v / len(recs) for n, v in sorted(names.items(), key=lambda x: str(x[0]))},
        "optimal_rate": _mean([c["optimal"] for t in tails for c in t]),
        "tool_call_rate": _mean([c["tool_call"] for t in tails for c in t]),
        "success": _mean([success(r["traj"].get("outcome")) for r in recs]),
        **{f"answer_{k}": sum(answer_kind(r["traj"]) == v for r in recs) / len(recs)
           for k, v in (("consistent", "consistent"), ("contradicts_evidence", "contradicts_evidence"),
                        ("premature", "premature"), ("none", None))},
        "_seqs": seqs,
    }


def compare_point(intervened: list, baseline: list) -> dict:
    k = intervened[0]["intervention"]["step"]
    I, B = _side(intervened, k), _side(baseline, k)
    si, sb = I.pop("_seqs"), B.pop("_seqs")
    keys = set(I["next_action"]) | set(B["next_action"])
    tv = 0.5 * sum(abs(I["next_action"].get(a, 0) - B["next_action"].get(a, 0)) for a in keys)
    d_ib = _mean(edit_distance(a, b) for a, b in product(si, sb))
    d_bb = _mean(edit_distance(a, b) for a, b in combinations(sb, 2))
    d_ii = _mean(edit_distance(a, b) for a, b in combinations(si, 2))
    return {"step": k, "intervened": I, "baseline": B, "next_action_tv": tv,
            "divergence": {"I_B": d_ib, "B_B": d_bb, "I_I": d_ii,
                           "effect": None if None in (d_ib, d_bb, d_ii) else d_ib - (d_ii + d_bb) / 2}}


def compare(run, name: str):
    groups = defaultdict(lambda: {"intervened": [], "baseline": []})
    for r in run.read(f"branches/{name}"):
        groups[r["parent"]][r["kind"]].append(r)
    rows = []
    open(run.file(f"compare/{name}"), "w").close()  # recomputed from scratch: cheap
    write = run.writer(f"compare/{name}")
    try:
        for parent, g in sorted(groups.items()):
            if g["intervened"] and g["baseline"]:
                row = {"id": parent, **compare_point(g["intervened"], g["baseline"])}
                rows.append(row)
                write(row)
    finally:
        write.close()

    def avg(path):
        vals = []
        for r in rows:
            v = r
            for p in path:
                v = v.get(p) if isinstance(v, dict) else None
            vals.append(v)
        return _mean(vals)

    summary = {"name": name, "n_points": len(rows), "next_action_tv": avg(["next_action_tv"])}
    for d in ("I_B", "B_B", "I_I", "effect"):
        summary[f"divergence_{d}"] = avg(["divergence", d])
    for side in ("intervened", "baseline"):
        for m in ("length", "optimal_rate", "tool_call_rate", "success", "answer_consistent",
                  "answer_contradicts_evidence", "answer_premature", "answer_none"):
            summary[f"{side}_{m}"] = avg([side, m])
    with open(os.path.join(run.path, "compare", f"{name}.summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f"  {k:28s} {v if not isinstance(v, float) else round(v, 3)}")
    return summary
