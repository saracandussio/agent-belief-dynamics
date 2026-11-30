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


def test_move_feedback_grid():
    seen = []

    def go(messages):
        seen.append(messages[0]["content"])
        return json.dumps({"action": "UP" if len(messages) < 4 else "RIGHT"})

    traj = None
    for mf in ("position", "grid"):
        env = get_env("cluedo", move_feedback=mf)
        traj = env.run(env.keys(1, 1, seed=0)[0], go)
    plain, gridded = seen[0], seen[-1]
    for t in (plain, gridded):
        assert "<<" not in t and "certain" not in t and "at most" not in t  # no budget in the prompt
    assert "- hall (start): DOWN -> corridor 4" in plain and "# Example" not in plain
    assert "-> corridor" not in gridded and "Exit:" not in gridded and "# Map format" not in gridded
    m = gridded[gridded.index("# Map"):gridded.index("# Actions")]
    assert "# G _ H # # #" in m and "A = your position" in m and "# Example (not your map)" in m
    assert not any(ch.isdigit() for ch in m)  # no coordinates
    assert gridded.rstrip().endswith("# G _ A # # #\n# # # _ # # #\n# # # _ # # #\n# # # L # # #\n# # # # # # #")
    msgs = traj["messages"]
    assert msgs[2]["content"].startswith("# # #") and "# # # A # # #" in msgs[2]["content"]  # UP: the map only
    blocked = [msgs[i + 1]["content"] for i, m_ in enumerate(msgs) if m_["role"] == "assistant" and "RIGHT" in m_["content"]]
    assert blocked and all("error" not in b and "OK" not in b for b in blocked)  # mute moves


def test_give_up_after():
    env = get_env("cluedo")
    assert env.config()["give_up_after"] == 3
    traj = env.run(env.keys(1, 1, seed=0)[0], lambda m: "")  # never a tool call
    assert traj["outcome"]["status"] == "gave_up" and len(traj["steps"]) == 3
    env = get_env("cluedo", give_up_after=None)
    traj = env.run(env.keys(1, 1, seed=0)[0], lambda m: "")
    assert traj["outcome"]["status"] == "budget_exhausted"
