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

    def up(messages):
        seen.append(messages[0]["content"])
        return json.dumps({"action": "UP"})

    traj = None
    for mf in ("position", "grid"):
        env = get_env("cluedo", move_feedback=mf)
        traj = env.run(env.keys(1, 1, seed=0)[0], up)
    plain, gridded = seen[0], seen[-1]
    for t in (plain, gridded):
        assert "<<" not in t and "Accuse only when you are certain" in t
    assert "- hall (start): DOWN -> corridor 4" in plain and "Exit:" in plain and "# Map format" in plain
    # the grid is the map: no exit list, no list format, no exit line
    assert "-> corridor" not in gridded and "Exit:" not in gridded and "# Map format" not in gridded
    m = gridded[gridded.index("# Map"):gridded.index("# Actions")]
    assert "3 # G _ H # # #" in m and "A = your position" in m and "In the grids you receive" in m
    assert "you cannot go outside it or through walls" in gridded
    assert gridded.rstrip().endswith("3 # G _ A # # #\n4 # # # _ # # #\n5 # # # _ # # #\n6 # # # L # # #\n7 # # # # # # #")
    assert traj["messages"][2]["content"].startswith("OK.\n  0 1 2") and "2 # # # A # # #" in traj["messages"][2]["content"]
