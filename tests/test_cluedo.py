"""Adapter checks against the real cluedo-world (skipped if not installed)."""
import json

import pytest

pytest.importorskip("cluedo")

from belief_dynamics.envs import get_env  # noqa: E402


def test_prompt_and_run():
    env = get_env("cluedo")
    key = env.keys(1, 1, seed=0)[0]
    seen = []

    def up(messages):
        seen.append(messages)
        return json.dumps({"action": "UP"})

    env.run(key, up)
    first = seen[0][0]["content"]
    assert "# Map format" in first and first.endswith("Current position: hall.")
    assert "# How to act" in first and "# Output format" not in first


def test_tools_schema():
    env = get_env("cluedo")
    key = env.keys(1, 1, seed=0)[0]
    names = {t["function"]["name"] for t in env.tools(key)}
    assert {"UP", "AUTOPSY", "LEDGER", "ACCUSE"} <= names


def test_counterfactual_branch():
    env = get_env("cluedo")
    key = env.keys(1, 1, seed=0)[0]
    traj = env.run(key, None)  # policy=None: cluedo's oracle
    k, ivs = env.branch(key, traj, {"tool": "AUTOPSY", "kind": "counterfactual",
                                    "world_overrides": {"weapon": "__other__"}})
    prefix = [s["output_text"] for s in traj["steps"][: k + 1]]
    out = env.run(key, None, replay=prefix, interventions=ivs)
    assert out["steps"][k]["intervention"]["kind"] == "counterfactual"
    assert out["outcome"]["correct"]["weapon"] is False


def test_move_feedback_map():
    env = get_env("cluedo", move_feedback="map")
    key = env.keys(1, 1, seed=0)[0]
    seen = []

    def up(messages):
        seen.append(messages)
        return json.dumps({"action": "UP"})

    traj = env.run(key, up)
    assert 'Every move also returns the map, with your cell marked "you are here".' in seen[0][0]["content"]
    assert "- corridor 1 (you are here):" in traj["messages"][2]["content"]
    assert env.config()["move_feedback"] == "map"
