"""Inference: the vLLM backend, the lockstep batcher and the model policy.

vLLM is imported only in VLLMBackend. Everything else talks to a backend
with one method, generate(requests) -> completions, so tests use a fake.

    Request    = (prompt_ids, params)   params: max_tokens, temperature, top_p, seed, ...
    Completion = text, token_ids, finish_reason

Environment protocol (envs/base.py): the conversation alternates user and
assistant messages; an assistant message is the action as JSON,
{"action": NAME, **arguments}, and the next user message is its output.
The policy turns this into the model's own tool-calling conversation
(assistant tool_calls + role "tool" outputs) before rendering.
"""
from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable, Optional


@dataclass
class Completion:
    text: str
    token_ids: list[int]
    finish_reason: Optional[str]


class VLLMBackend:
    """vllm.LLM in process, as in Commitment-Boundary/scripts/generate_traces.py."""

    def __init__(self, hf: str, **llm_kwargs):
        from vllm import LLM

        self.llm = LLM(model=hf, **{k: v for k, v in llm_kwargs.items() if v is not None})

    def generate(self, requests: list[tuple[list[int], dict]]) -> list[Completion]:
        from vllm import SamplingParams

        if not requests:
            return []
        outs = self.llm.generate([{"prompt_token_ids": ids} for ids, _ in requests],
                                 [SamplingParams(skip_special_tokens=False, **p) for _, p in requests],
                                 use_tqdm=False)
        return [Completion(o.outputs[0].text, list(o.outputs[0].token_ids), o.outputs[0].finish_reason)
                for o in outs]


def seed_of(*parts) -> int:
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# --------------------------------------------------------------------------
class Batcher:
    """Environments call the model one step at a time (policy(messages)), so
    every episode runs in its own thread. Each call submits its requests and
    blocks; when every running episode is waiting, one backend.generate
    serves them all. A round lasts as long as its longest generation."""

    def __init__(self, backend):
        self.backend, self.cv = backend, threading.Condition()
        self.pending, self.active, self.error = [], 0, None

    def submit(self, requests: list) -> list[Completion]:
        slot = {"reqs": requests, "out": None}
        with self.cv:
            self.pending.append(slot)
            self.cv.notify_all()
            while slot["out"] is None and self.error is None:
                self.cv.wait()
            if self.error is not None:
                raise RuntimeError("generation failed") from self.error
        return slot["out"]

    def run(self, tasks: Iterable, fn: Callable, workers: int, on_result: Callable = lambda r: None):
        """Run fn(task) for every task in up to `workers` threads, serving
        their submit() calls in lockstep; on_result is called under a lock."""
        lock = threading.Lock()

        def work(task):
            with self.cv:
                self.active += 1
            try:
                r = fn(task)
            finally:
                with self.cv:
                    self.active -= 1
                    self.cv.notify_all()
            with lock:
                on_result(r)

        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(work, t) for t in tasks]
            self._serve(lambda: all(f.done() for f in futs))
            for f in futs:
                f.result()

    def _serve(self, finished):
        while True:
            with self.cv:
                while not (self.pending and len(self.pending) >= self.active):
                    if finished() and not self.pending:
                        return
                    self.cv.wait(timeout=0.5)
                batch, self.pending = self.pending, []
            try:
                outs = self.backend.generate([r for s in batch for r in s["reqs"]])
            except Exception as e:
                with self.cv:
                    self.error = e
                    self.cv.notify_all()
                raise
            k = 0
            with self.cv:
                for s in batch:
                    s["out"], k = outs[k:k + len(s["reqs"])], k + len(s["reqs"])
                self.cv.notify_all()


# --------------------------------------------------------------------------
def read_action(text: str) -> Optional[tuple[str, dict]]:
    """Environment answer -> (name, arguments), or None if it is not an action."""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("action"), str):
        return None
    args = {k: v for k, v in obj.items() if k != "action"}
    return obj["action"], args


def to_chat(messages: list[dict], turns: list[dict], fmt) -> list[dict]:
    """Environment conversation -> the model's tool-calling chat.

    turns[i] = {"reasoning", "text"} of the i-th assistant turn, as the model
    wrote them. An action becomes a tool call and the output after it a
    "tool" message; the reasoning goes in the family's field (the chat
    templates show it for calls within the same user turn, as in agentic
    training). A turn without a tool call reaches the environment as an
    empty answer (invalid action); here it is shown as the text the model
    actually wrote, and the error after it as a user message."""
    out, last_call, i = [], None, 0
    for m in messages:
        if m["role"] == "assistant":
            act = read_action(m["content"])
            turn = turns[i] if i < len(turns) else {}
            msg = {"role": "assistant", "content": "" if act else (turn.get("text") or m["content"])}
            if act:
                msg["tool_calls"] = [{"type": "function", "function": {"name": act[0], "arguments": act[1]}}]
            if turn.get("reasoning"):
                msg[fmt.reasoning_key] = turn["reasoning"]
            out.append(msg)
            last_call, i = act, i + 1
        elif m["role"] == "user" and last_call is not None:
            out.append({"role": "tool", "name": last_call[0], "content": m["content"]})
            last_call = None
        else:
            out.append(dict(m))
            last_call = None
    return out


class ModelPolicy:
    """policy(messages) -> environment answer: {"action": NAME, **args} for a
    tool call, "" (an invalid action) when the model called no tool.

    history: {"reasoning", "text"} of assistant turns the policy did not
    generate (the replayed prefix of a branch), so the model sees the same
    past. One record per generated step is kept in self.calls (attached to
    the steps by attach)."""

    def __init__(self, submit: Callable, renderer, fmt, spec, seed_key: str, tools: list,
                 history: Optional[list] = None):
        self.submit, self.r, self.fmt, self.spec = submit, renderer, fmt, spec
        self.seed_key, self.tools = seed_key, tools
        self.turns, self.calls = list(history or []), []

    def __call__(self, messages: list[dict]) -> str:
        n_assistant = sum(m["role"] == "assistant" for m in messages)
        assert len(self.turns) >= n_assistant, "missing turns of the replayed prefix (pass history)"
        ids = self.r.prompt_ids(to_chat(messages, self.turns[:n_assistant], self.fmt), self.tools)
        params = {"max_tokens": self.spec.max_tokens, "seed": seed_of(self.seed_key, len(messages)),
                  **self.spec.sampling}
        c = self.submit([(ids, params)])[0]
        p = self.fmt.parse(c.text)
        self.turns = self.turns[:n_assistant] + [{"reasoning": p.reasoning, "text": p.text}]
        self.calls.append({"reasoning": p.reasoning, "tool_call": list(p.call) if p.call else None,
                           "text": p.text, "raw_completion": c.text, "finish_reason": c.finish_reason,
                           "n_prompt_tokens": len(ids), "n_gen_tokens": len(c.token_ids)})
        return json.dumps({"action": p.call[0], **p.call[1]}) if p.call else ""


def attach(traj: dict, calls: list[dict], start: int = 0) -> dict:
    """Steps from `start` on were generated by the policy, in order."""
    for s, c in zip(traj["steps"][start:], calls):
        s["gen"] = c
    return traj
