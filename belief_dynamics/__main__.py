"""Command line.

    python -m belief_dynamics generate  RUN --model gpt-oss-20b --n_worlds 10 --rollouts 10
    python -m belief_dynamics intervene RUN autopsy_cf --n 5 \
        --spec '{"tool": "AUTOPSY", "kind": "counterfactual", "world_overrides": {"weapon": "__other__"}}'
    python -m belief_dynamics compare   RUN autopsy_cf

generate creates RUN/config.json (environment, model, sampling, seed); the
other commands read it. Environment options go to generate as
--env_config '{"maps": ["map_a"], "transforms": ["id"]}' (the defaults).
vLLM options (tensor_parallel_size,
gpu_memory_utilization, max_model_len, quantization) go to generate and
intervene; sampling overrides (temperature, top_p, top_k) to generate.
"""
from __future__ import annotations

import json

import fire

from .run import Run

LLM_OPTS = ("tensor_parallel_size", "gpu_memory_utilization", "max_model_len", "quantization")


def _split(kw: dict) -> tuple[dict, dict]:
    return {k: kw.pop(k) for k in list(kw) if k in LLM_OPTS}, kw


def _json(x):
    return json.loads(x) if isinstance(x, str) else (x or {})


class CLI:
    def generate(self, run: str, model: str = "gpt-oss-20b", env: str = "cluedo", env_config=None,
                 n_worlds: int = 10, rollouts: int = 10, seed: int = 0, workers: int = 128, **kw):
        from .stages.generate import generate

        llm, sampling = _split(kw)
        r = Run.create(run, env, _json(env_config), model, sampling, seed)
        generate(r, r.backend(**llm), n_worlds, rollouts, workers)

    def intervene(self, run: str, name: str, spec, n: int = 5, workers: int = 128, **kw):
        from .stages.intervene import intervene

        r = Run(run)
        intervene(r, r.backend(**kw), name, _json(spec), n, workers)

    def compare(self, run: str, name: str):
        from .stages.compare import compare

        compare(Run(run), name)


def main():
    fire.Fire(CLI)


if __name__ == "__main__":
    main()
