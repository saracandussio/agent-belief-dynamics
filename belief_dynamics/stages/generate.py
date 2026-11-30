"""Stage 1: clean rollouts. One record per episode in rollouts.jsonl:

    {"id", "key", "kind": "clean", "traj"}   traj["steps"][t]["gen"] = reasoning, tool call,
                                              raw completion, finish reason, token counts
"""
from __future__ import annotations

from ..inference import Batcher, ModelPolicy, attach


def make_policy(run, env, key, submit, seed_key: str, history=None) -> ModelPolicy:
    _, renderer, fmt = run.tokenizer
    return ModelPolicy(submit, renderer, fmt, run.spec, f"{run.config['model']}/{seed_key}",
                       env.tools(key), history)


def generate(run, backend, n_worlds: int, rollouts: int, workers: int = 128):
    env = run.env()
    done = run.done("rollouts")
    todo = [k for k in env.keys(n_worlds, rollouts, run.config["seed"]) if env.episode_id(k) not in done]
    print(f"generate: {len(todo)} episodes to run ({len(done)} done)", flush=True)
    batcher, write = Batcher(backend), run.writer("rollouts")

    def episode(key):
        eid = env.episode_id(key)
        policy = make_policy(run, env, key, batcher.submit, eid)
        return {"id": eid, "key": key, "kind": "clean", "traj": attach(env.run(key, policy), policy.calls)}

    def save(rec):
        write(rec)
        o = rec["traj"].get("outcome") or {}
        print(f"  {rec['id']} steps={len(rec['traj']['steps'])} status={o.get('status')} "
              f"correct={o.get('correct')}", flush=True)

    try:
        batcher.run(todo, episode, workers, save)
    finally:
        write.close()
