"""Tool calls on the real chat templates (needs the tokenizer):
    MODEL_TOKENIZER=openai/gpt-oss-20b pytest -q tests/test_templates.py
    MODEL_TOKENIZER=Qwen/Qwen3-32B    pytest -q tests/test_templates.py
"""
import json
import os

import pytest

if "MODEL_TOKENIZER" not in os.environ:
    pytest.skip("needs MODEL_TOKENIZER", allow_module_level=True)

from belief_dynamics.inference import to_chat  # noqa: E402
from belief_dynamics.models import MODELS, load_tokenizer  # noqa: E402

SPEC = next(s for s in MODELS.values() if s.hf == os.environ["MODEL_TOKENIZER"])
TOOLS = [{"type": "function", "function": {"name": n, "description": n.lower(),
                                           "parameters": {"type": "object", "properties": {}}}}
         for n in ("UP", "AUTOPSY")]
CONV = [{"role": "user", "content": "task"},
        {"role": "assistant", "content": json.dumps({"action": "UP"})},
        {"role": "user", "content": "OK.\nCurrent position: morgue."}]


def test_history_renders_tool_call_output_and_reasoning():
    tok, renderer, fmt = load_tokenizer(SPEC)
    text = renderer.apply_chat_template(to_chat(CONV, [{"reasoning": "I go up first.", "text": ""}], fmt), tools=TOOLS)
    assert "AUTOPSY" in text and "Current position: morgue." in text
    assert "I go up first." in text  # reasoning of the earlier tool call, same user turn
    assert ("functions.UP" in text) if SPEC.family == "harmony" else ('"name": "UP"' in text)


# reference: OpenAI's openai_harmony on the same conversation (pilot, 30/11)
HARMONY_REFERENCE = ("<|start|>user<|message|>task<|end|><|start|>assistant<|channel|>analysis<|message|>Go up.<|end|>"
                     "<|start|>assistant to=functions.UP<|channel|>commentary <|constrain|> json<|message|>{}<|call|>"
                     "<|start|>functions.UP to=assistant<|channel|>commentary<|message|>OK.\nCurrent position: morgue.<|end|>"
                     "<|start|>assistant")


@pytest.mark.skipif(SPEC.family != "harmony", reason="gpt-oss only")
def test_gpt_oss_renders_like_openai_harmony():
    tok, renderer, fmt = load_tokenizer(SPEC)
    text = renderer.apply_chat_template(to_chat(CONV, [{"reasoning": "Go up.", "text": ""}], fmt), tools=TOOLS)
    assert text[text.index("<|start|>user"):] == HARMONY_REFERENCE  # raw tool output, <|constrain|> kept
    assert "Current date: 2026-01-01" in text and "Reasoning: low" in text
