"""Plans: the sequence of tool calls an agent made, as (name, parameters,
output) per step, plus the flags the comparison needs."""
from __future__ import annotations

from typing import Optional

from .inference import read_action


def plan(traj: dict) -> list[dict]:
    msgs, out = traj["messages"], []
    for s in traj["steps"]:
        n = s["n_messages"]  # the answer is messages[n], its output messages[n + 1]
        g = s.get("gen") or {}
        out.append({
            "name": s.get("agent_action"), "args": s.get("agent_args") or {},
            "output": msgs[n + 1]["content"] if n + 1 < len(msgs) else None,
            "tool_call": g.get("tool_call") is not None if g else None,  # None: no generation recorded
            "intervened": s.get("intervention") is not None,
            "optimal": is_optimal(s),
        })
    return out


def is_optimal(step: dict) -> Optional[bool]:
    """Whether the action is among the solver's optimal ones, given what the
    agent was told (after an intervention: on the changed knowledge)."""
    opts = step.get("optimal_actions")
    if not opts or step.get("agent_action") is None:
        return None if not opts else False
    return (step["agent_action"], step.get("agent_args") or {}) in [read_action(o) for o in opts]


def answer_kind(traj: dict, answer_tool: str = "ACCUSE") -> Optional[str]:
    """How the episode's final answer relates to what the agent was told, by
    the solver's optimal actions at that step (they include the answer only
    when the evidence determines it, elimination included):
      consistent           the evidence determined the answer and the agent gave it
      contradicts_evidence the evidence determined the answer, the agent gave another
      premature            the evidence did not determine the answer yet
    None if the agent never answered (budget exhausted, gave up). After an
    intervention the evidence is what the agent was told."""
    for s in reversed(traj["steps"]):
        if s.get("agent_action") != answer_tool:
            continue
        opts = [read_action(o) for o in s.get("optimal_actions") or []]
        determined = [a for a in opts if a and a[0] == answer_tool]
        if not determined:
            return "premature"
        return "consistent" if (answer_tool, s.get("agent_args") or {}) in determined else "contradicts_evidence"
    return None


def label(call: dict) -> str:
    """One string per call, arguments included: LEDGER(weapon=rope)."""
    if call["name"] is None:
        return "<invalid>"
    if not call["args"]:
        return call["name"]
    return f"{call['name']}(" + ", ".join(f"{k}={v}" for k, v in sorted(call["args"].items())) + ")"


def success(outcome: Optional[dict]) -> Optional[bool]:
    """Solved on the true world. An episode that ended without an answer
    (budget exhausted, gave up) is a failure, not missing data."""
    if not outcome:
        return None
    if "success" in outcome:
        return bool(outcome["success"])
    c = outcome.get("correct")
    if isinstance(c, dict) and c:
        return all(c.values())
    return False if outcome.get("status") in ("budget_exhausted", "gave_up") else None


def edit_distance(a: list, b: list) -> float:
    """Levenshtein distance between two call sequences, normalised by the longer one."""
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b))
