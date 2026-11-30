from belief_dynamics.models import Harmony, Renderer, Think

from fakes import Tok


def test_harmony_tool_call_and_final():
    h = Harmony()
    call = ('<|channel|>analysis<|message|>Go up.<|end|><|start|>assistant<|channel|>commentary '
            'to=functions.LEDGER <|constrain|>json<|message|>{"weapon": "rope"}<|call|>')
    p = h.parse(call)
    assert (p.reasoning, p.call) == ("Go up.", ("LEDGER", {"weapon": "rope"}))
    p = h.parse('<|channel|>analysis<|message|>x<|end|><|start|>assistant<|channel|>final<|message|>'
                '{"action": "UP"}<|return|>')
    assert p.call is None and p.text == '{"action": "UP"}'
    assert h.parse("<|channel|>analysis<|message|>cut off").reasoning == "cut off"


def test_think_tool_call_and_text():
    t = Think()
    p = t.parse('<think>\nHmm.\n</think>\n\n<tool_call>\n{"name": "UP", "arguments": {}}\n</tool_call><|im_end|>')
    assert (p.reasoning, p.call, p.text) == ("Hmm.", ("UP", {}), "")
    p = t.parse('<think>\nHmm.\n</think>\n\n<tool_call>\n{"name": "LEDGER", "arguments": "{\\"weapon\\": \\"rope\\"}"}'
                '\n</tool_call>')
    assert p.call == ("LEDGER", {"weapon": "rope"})  # arguments as a JSON string
    p = t.parse("<think>\nHmm.\n</think>\n\nI will go up.<|im_end|>")
    assert p.call is None and p.text == "I will go up."
    assert t.parse("<think>\nnever ends").call is None


def test_renderer_freezes_date_and_passes_tools():
    class DatedTok(Tok):
        def apply_chat_template(self, messages, **kw):
            return "Current date: 2031-05-05\n" + super().apply_chat_template(messages, **kw)

    r = Renderer(DatedTok(), {})
    text = r.apply_chat_template([{"role": "user", "content": "x"}], tools=[{"name": "UP"}])
    assert text.startswith("Current date: 2026-01-01") and "<tools>" in text
