"""What the stages need from an environment.

Conversation protocol: user and assistant messages alternate. The first user
message holds the task; every assistant message is the agent's action as
JSON, {"action": NAME, **arguments}; the user message after it is the
action's output. The policy (inference.ModelPolicy) maps this to the model's
native tool calling.

A trajectory is a dict with at least
    messages: the whole conversation
    steps:    one per action, each with n_messages (the prompt is
              messages[:n_messages]), output_text, agent_action, agent_args,
              and, if the environment has a solver, optimal_actions
              (answers in the same JSON form)
    outcome:  environment-defined, ideally with a boolean "success"
"""
from __future__ import annotations

from typing import Callable, Optional, Protocol


class Environment(Protocol):
    name: str

    def config(self) -> dict:
        """Everything needed to rebuild the environment (saved in the run dir)."""

    def keys(self, n_worlds: int, rollouts: int, seed: int) -> list[dict]:
        """Episodes to roll out; every rollout of a world sees the same world."""

    def episode_id(self, key: dict) -> str: ...

    def tools(self, key: dict) -> list[dict]:
        """Tool schemas (OpenAI function format) given to the model."""

    def run(self, key: dict, policy: Callable[[list], str], *, replay: Optional[list[str]] = None,
            interventions: Optional[dict] = None) -> dict:
        """One episode. replay: answers reused verbatim for the first steps;
        interventions: {step: f}, replacing the output of that step."""

    def branch(self, key: dict, traj: dict, spec: dict) -> Optional[tuple[int, dict]]:
        """Where and how to intervene on `traj`: (step, interventions) or None."""
