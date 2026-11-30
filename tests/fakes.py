"""Fakes: a character-level tokenizer with a Qwen3-like chat template (tools,
tool calls, tool responses, reasoning across tool calls), a backend that
answers from the request seed and reacts to "rope" in the last tool output,
and a toy environment with the same contract as the real ones."""
from __future__ import annotations

import json

from belief_dynamics.inference import Completion, read_action

SPECIAL = {"<think>": 1, "</think>": 2, "<|im_end|>": 3, "<|im_start|>": 4, "<tool_call>": 5, "</tool_call>": 6}
INV = {v: k for k, v in SPECIAL.items()}


class Tok:
    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for s, sid in SPECIAL.items():
                if text.startswith(s, i):
                    ids.append(sid)
                    i += len(s)
                    break
            else:
                ids.append(ord(text[i]) + 10)
                i += 1
        return ids

    def decode(self, ids):
        return "".join(INV.get(i, chr(i - 10) if i >= 10 else "") for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, tools=None, **kw):
        out = ""
        if tools:
            out += "<|im_start|>system\n<tools>\n" + json.dumps(tools) + "\n</tools><|im_end|>\n"
        for m in messages:
            if m["role"] == "tool":
                out += f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n"
            elif m["role"] == "assistant":
                out += "<|im_start|>assistant\n"
                if m.get("reasoning_content"):
                    out += f"<think>\n{m['reasoning_content']}\n</think>\n\n"
                out += m.get("content") or ""
                for c in m.get("tool_calls", []):
                    out += "<tool_call>\n" + json.dumps({"name": c["function"]["name"],
                                                         "arguments": c["function"]["arguments"]}) + "\n</tool_call>"
                out += "<|im_end|>\n"
            else:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")


ACTIONS = ["UP", "DOWN", "BOOK"]


class Backend:
    def __init__(self, tok):
        self.tok, self.prompts = tok, []

    def generate(self, requests):
        out = []
        for ids, p in requests:
            prompt = self.tok.decode(ids)
            self.prompts.append(prompt)
            last_output = prompt.rsplit("<|im_start|>user", 1)[-1]
            act = "DOWN" if "rope" in last_output else ACTIONS[p["seed"] % 3]
            reasoning = f"Step seed {p['seed'] % 100}. Go {act}."
            if p["seed"] % 11 == 0:  # sometimes no tool call at all
                body = "I am not sure what to do."
            else:
                body = "<tool_call>\n" + json.dumps({"name": act, "arguments": {}}) + "\n</tool_call>"
            text = f"<think>\n{reasoning}\n</think>\n\n{body}<|im_end|>"
            out.append(Completion(text, self.tok.encode(text), "stop"))
        return out


class ToyEnv:
    """5 actions per episode; BOOK returns a fact that interventions can
    replace; UP is always optimal; success = never called DOWN."""
    name = "toy"

    def config(self):
        return {}

    def keys(self, n_worlds, rollouts, seed):
        return [{"w": w, "r": r, "seed": seed} for w in range(n_worlds) for r in range(rollouts)]

    def episode_id(self, key):
        return f"w{key['w']}/r{key['r']}"

    def tools(self, key):
        return [{"type": "function", "function": {"name": a, "parameters": {}}} for a in ACTIONS]

    def run(self, key, policy, *, replay=None, interventions=None):
        msgs = [{"role": "user", "content": "rules. Call one tool per turn."}]
        steps = []
        for t in range(5):
            out = replay[t] if replay and t < len(replay) else policy([dict(m) for m in msgs])
            act = read_action(out) if out else None
            iv = interventions[t] if interventions and act and t in interventions else None
            steps.append({"step_id": t, "n_messages": len(msgs), "output_text": out,
                          "agent_action": act[0] if act else None, "agent_args": act[1] if act else None,
                          "optimal_actions": ['{"action": "UP"}'], "intervention": {"kind": "toy"} if iv else None})
            msgs.append({"role": "assistant", "content": out})
            if act is None:
                obs = "error: no action."
            elif act[0] == "BOOK":
                obs = iv() if iv else "The book says knife."
            else:
                obs = "OK."
            msgs.append({"role": "user", "content": obs})
        down = any(s["agent_action"] == "DOWN" for s in steps)
        return {"messages": msgs, "steps": steps, "outcome": {"success": not down}}

    def branch(self, key, traj, spec):
        acts = [s["agent_action"] for s in traj["steps"]]
        if spec["tool"] not in acts:
            return None
        k = acts.index(spec["tool"])
        return k, {k: lambda: "The book says rope."}
