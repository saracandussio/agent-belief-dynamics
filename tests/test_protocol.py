import json

import pytest

from belief_dynamics.inference import ModelPolicy, read_action, to_chat
from belief_dynamics.models import Think

CONV = [
    {"role": "user", "content": "task"},
    {"role": "assistant", "content": json.dumps({"action": "LEDGER", "weapon": "rope"})},
    {"role": "user", "content": "rope belongs to Plum."},
    {"role": "assistant", "content": ""},  # no tool call: invalid action for the environment
    {"role": "user", "content": "error: no action."},
]
TURNS = [{"reasoning": "r1", "text": ""}, {"reasoning": "r2", "text": 'I am confused. {"action": "UP"}'}]


def test_read_action():
    assert read_action('{"action": "LEDGER", "weapon": "rope"}') == ("LEDGER", {"weapon": "rope"})
    assert read_action("text") is None and read_action('{"name": "UP"}') is None


def test_conversion_to_tool_calls():
    chat = to_chat(CONV, TURNS, Think())
    assert [m["role"] for m in chat] == ["user", "assistant", "tool", "assistant", "user"]
    call = chat[1]["tool_calls"][0]["function"]
    assert call == {"name": "LEDGER", "arguments": {"weapon": "rope"}} and chat[1]["reasoning_content"] == "r1"
    assert chat[2] == {"role": "tool", "name": "LEDGER", "content": "rope belongs to Plum."}
    assert chat[3]["content"] == 'I am confused. {"action": "UP"}' and "tool_calls" not in chat[3]
    assert chat[4] == {"role": "user", "content": "error: no action."}  # not a tool output


def test_policy_needs_reasoning_of_replayed_turns():
    p = ModelPolicy(lambda reqs: None, None, Think(), None, "k", tools=[])
    with pytest.raises(AssertionError):
        p(CONV)


def test_no_tool_call_is_an_invalid_action():
    """Text with a JSON in it is not a call: the environment gets "" (unparsable)."""
    from belief_dynamics.inference import Completion
    from belief_dynamics.models import ModelSpec

    class R:
        def prompt_ids(self, chat, tools):
            return [0]

    text = '<think>\nhm\n</think>\n\nI would do {"action": "UP"}<|im_end|>'
    p = ModelPolicy(lambda reqs: [Completion(text, [1], "stop")], R(), Think(), ModelSpec("x", "think"), "k", tools=[])
    assert p([{"role": "user", "content": "task"}]) == ""
    assert p.calls[0]["tool_call"] is None and p.turns[0]["text"].startswith("I would do")
