"""Stage 2: interventions, branched from the clean rollouts.

For every clean trajectory, env.branch picks the step k to intervene on.
The first k+1 model outputs are replayed verbatim, so both branches share
the prefix up to the intervened action output; then

    intervened: n continuations with the intervention at step k
    baseline:   n continuations without it (same point, fresh samples)

One record per continuation in branches/<name>.jsonl:
    {"id", "parent", "key", "kind": "intervened"|"baseline",
     "intervention": {"name", "spec", "step"}, "traj"}
Replayed steps carry the parent's `gen`, so readout covers the whole trace.
"""
from __future__ import annotations

from ..inference import Batcher, attach
from .generate import make_policy

LABELS = ("intervened", "baseline")


def intervene(run, backend, name: str, spec: dict, n: int = 5, workers: int = 128):
    env, out = run.env(), f"branches/{name}"
    done = run.done(out)
    tasks, skipped = [], 0
    for rec in run.read("rollouts"):
        b = env.branch(rec["key"], rec["traj"], spec)
        if b is None:
            skipped += 1
            continue
        for label in LABELS:
            for i in range(n):
                if f"{rec['id']}/{name}/{label}/{i}" not in done:
                    tasks.append((rec, label, i))
    print(f"intervene[{name}]: {len(tasks)} continuations to run; {skipped} rollouts never reach the target",
          flush=True)
    batcher, write = Batcher(backend), run.writer(out)

    def continuation(task):
        parent, label, i = task
        key, ptraj = parent["key"], parent["traj"]
        k, ivs = env.branch(key, ptraj, spec)
        rid = f"{parent['id']}/{name}/{label}/{i}"
        prefix = [s["output_text"] for s in ptraj["steps"][: k + 1]]
        history = [{"reasoning": (s.get("gen") or {}).get("reasoning", ""), "text": (s.get("gen") or {}).get("text", "")}
                   for s in ptraj["steps"][: k + 1]]
        policy = make_policy(run, env, key, batcher.submit, rid, history=history)
        traj = env.run(key, policy, replay=prefix, interventions=ivs if label == "intervened" else None)
        attach(traj, policy.calls, k + 1)
        for s, ps in zip(traj["steps"][: k + 1], ptraj["steps"]):
            s["gen"] = ps.get("gen")
        return {"id": rid, "parent": parent["id"], "key": key, "kind": label,
                "intervention": {"name": name, "spec": spec, "step": k}, "traj": traj}

    try:
        batcher.run(tasks, continuation, workers, write)
    finally:
        write.close()
