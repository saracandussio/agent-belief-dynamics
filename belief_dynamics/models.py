"""Models: presets, chat template, and how each family writes a tool call
(Qwen3: <tool_call>{"name", "arguments"}</tool_call>;
 gpt-oss/harmony: commentary to=functions.NAME ... <|call|>)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

FIXED_DATE = "2026-01-01"  # gpt-oss' chat template stamps today's date in the system message


@dataclass(frozen=True)
class ModelSpec:
    hf: str
    family: str  # "harmony" | "think"
    template_kwargs: dict = field(default_factory=dict)
    sampling: dict = field(default_factory=dict)
    max_tokens: int = 10000


# Sampling as in Arghal et al. (App. E.1): T=0.7, top_p=0.95, 10k tokens, gpt-oss effort "low".
MODELS = {
    "gpt-oss-20b": ModelSpec("openai/gpt-oss-20b", "harmony", {"reasoning_effort": "low"},
                             {"temperature": 0.7, "top_p": 0.95}),
    "qwen3-32b": ModelSpec("Qwen/Qwen3-32B", "think", {"enable_thinking": True},
                           {"temperature": 0.7, "top_p": 0.95}),
}


@dataclass
class Parsed:
    reasoning: str
    call: Optional[tuple[str, dict]]  # (name, arguments) of the first tool call, if any
    text: str                         # plain text the model wrote instead of / besides a call


def _args(x) -> dict:
    if isinstance(x, dict):
        return x
    try:
        v = json.loads(x) if x and x.strip() else {}
        return v if isinstance(v, dict) else {}
    except (TypeError, ValueError):
        return {}


class Format:
    """Family-specific parsing and the message field that carries reasoning
    in chat-template history."""

    reasoning_key: str

    def parse(self, text: str) -> Parsed:
        raise NotImplementedError


class Harmony(Format):
    reasoning_key = "thinking"

    def __init__(self, tok=None):
        pass

    def parse(self, text):
        r = re.search(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|$)", text, re.S)
        f = re.search(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", text, re.S)
        c = re.search(r"to=functions\.([\w\-]+).*?<\|message\|>(.*?)(?:<\|call\|>|<\|end\|>|$)", text, re.S)
        call = (c.group(1), _args(c.group(2))) if c else None
        return Parsed(r.group(1) if r else "", call, f.group(1).strip() if f else "")


class Think(Format):
    reasoning_key = "reasoning_content"

    def __init__(self, tok=None):
        pass

    def parse(self, text):
        m = re.search(r"<think>(.*?)</think>(.*)", text, re.S)
        if m:
            reasoning, rest = m.group(1).strip(), m.group(2)
        else:
            m = re.search(r"<think>(.*)", text, re.S)  # cut by max_tokens: no answer
            reasoning, rest = (m.group(1).strip(), "") if m else ("", text)
        rest = rest.replace("<|im_end|>", "")
        c = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", rest, re.S)
        call = None
        if c:
            obj = _args(c.group(1))
            if isinstance(obj.get("name"), str):
                call = (obj["name"], _args(obj.get("arguments")))
        text_out = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", rest, flags=re.S).strip()
        return Parsed(reasoning, call, text_out)


FORMATS = {"harmony": Harmony, "think": Think}


class Renderer:
    """The only place where chat templates are applied, with frozen kwargs and date."""

    def __init__(self, tok, template_kwargs: dict):
        self.tok, self.kw = tok, dict(template_kwargs)

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, **_):
        kw = dict(self.kw, **({"tools": tools} if tools else {}))
        text = self.tok.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=add_generation_prompt, **kw)
        return re.sub(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {FIXED_DATE}", text)

    def prompt_ids(self, messages, tools=None) -> list[int]:
        return self.tok.encode(self.apply_chat_template(messages, tools), add_special_tokens=False)


def load_tokenizer(spec: ModelSpec):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.hf)
    return tok, Renderer(tok, spec.template_kwargs), FORMATS[spec.family](tok)
