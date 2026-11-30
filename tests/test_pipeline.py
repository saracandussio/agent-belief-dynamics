import json

from belief_dynamics.run import Run
from belief_dynamics.stages.compare import compare
from belief_dynamics.stages.generate import generate
from belief_dynamics.stages.intervene import intervene


def test_generate(make_run):
    run, be = make_run()
    generate(run, be, n_worlds=3, rollouts=2, workers=4)
    recs = list(run.read("rollouts"))
    assert len(recs) == 6 and all(len(r["traj"]["steps"]) == 5 for r in recs)
    assert all("<tools>" in p for p in be.prompts)
    s = recs[0]["traj"]["steps"][0]
    assert set(s["gen"]) >= {"reasoning", "tool_call", "raw_completion", "finish_reason", "n_prompt_tokens"}
    # reasoning of earlier tool calls is shown in later prompts (same user turn)
    first_reasoning = s["gen"]["reasoning"]
    assert any(first_reasoning in p and p.count("<think>") >= 1 for p in be.prompts[1:])
    n = len(be.prompts)
    generate(run, be, n_worlds=3, rollouts=2, workers=4)  # resumable
    assert len(be.prompts) == n and len(list(run.read("rollouts"))) == 6
    assert Run(run.path).config["model"] == "fake"


def test_intervene_and_compare(make_run):
    run, be = make_run()
    generate(run, be, n_worlds=6, rollouts=2, workers=4)
    intervene(run, be, "book_cf", {"tool": "BOOK"}, n=3, workers=4)
    parents = {r["id"]: r for r in run.read("rollouts")}
    branches = list(run.read("branches/book_cf"))
    assert branches and {b["kind"] for b in branches} == {"intervened", "baseline"}
    for b in branches:
        k, p = b["intervention"]["step"], parents[b["parent"]]["traj"]
        steps = b["traj"]["steps"]
        assert [s["output_text"] for s in steps[: k + 1]] == [s["output_text"] for s in p["steps"][: k + 1]]
        obs = b["traj"]["messages"][steps[k]["n_messages"] + 1]["content"]
        assert ("rope" in obs) == (b["kind"] == "intervened")

    summary = compare(run, "book_cf")
    rows = list(run.read("compare/book_cf"))
    assert summary["n_points"] == len(rows) > 0
    for r in rows:  # the fake model reacts to "rope": right after the intervention it goes DOWN
        assert r["intervened"]["next_action"].get("DOWN", 0) > 0.5 or r["intervened"]["next_action"] == {"<end>": 1.0}
        assert 0 <= r["next_action_tv"] <= 1
    assert summary["intervened_success"] <= summary["baseline_success"]
    assert summary["divergence_effect"] > 0  # energy distance: the intervention moves the plans
    assert summary["baseline_answer_none"] == 1.0  # the toy env has no ACCUSE
    json.dumps(summary)
    assert compare(run, "book_cf")["n_points"] == summary["n_points"]  # idempotent
