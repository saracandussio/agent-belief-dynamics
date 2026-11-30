"""A run directory: the config written by `generate` and the files every
stage reads and writes. Later stages rebuild environment, model and prompt
from config.json, so they cannot drift from what generated the data.

    <run>/config.json
    <run>/rollouts.jsonl              generate
    <run>/branches/<name>.jsonl       intervene
    <run>/compare/<name>.jsonl        compare     (+ <name>.summary.json)
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from functools import cached_property

from .envs import get_env
from .models import MODELS, ModelSpec, load_tokenizer


class Run:
    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "config.json")) as f:
            self.config = json.load(f)

    @classmethod
    def create(cls, path: str, env: str, env_config: dict, model: str, sampling: dict, seed: int) -> "Run":
        spec = replace(MODELS[model], sampling={**MODELS[model].sampling, **sampling})
        cfg = {"env": env, "env_config": env_config, "model": model, "model_spec": asdict(spec), "seed": seed}
        p = os.path.join(path, "config.json")
        if os.path.exists(p):
            with open(p) as f:
                old = json.load(f)
            if old != cfg:
                raise ValueError(f"{path} exists with a different config; use a new run dir")
        os.makedirs(path, exist_ok=True)
        with open(p, "w") as f:
            json.dump(cfg, f, indent=2)
        return cls(path)

    # what the stages need -------------------------------------------------
    def env(self, **overrides):
        return get_env(self.config["env"], **{**self.config["env_config"], **overrides})

    @cached_property
    def spec(self) -> ModelSpec:
        return ModelSpec(**self.config["model_spec"])

    @cached_property
    def tokenizer(self):
        """(tokenizer, renderer, tool-call format)"""
        return load_tokenizer(self.spec)

    def backend(self, **llm_kwargs):
        from .inference import VLLMBackend

        return VLLMBackend(self.spec.hf, seed=self.config["seed"], **llm_kwargs)

    # files ----------------------------------------------------------------
    def file(self, name: str) -> str:
        p = os.path.join(self.path, name if name.endswith(".jsonl") else name + ".jsonl")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def read(self, name: str):
        p = self.file(name)
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    yield json.loads(line)

    def done(self, name: str) -> set:
        return {r["id"] for r in self.read(name)}

    def writer(self, name: str):
        """Append-only JSONL writer (resumable stages)."""
        f = open(self.file(name), "a")

        def write(rec):
            f.write(json.dumps(rec) + "\n")
            f.flush()

        write.close = f.close
        return write
