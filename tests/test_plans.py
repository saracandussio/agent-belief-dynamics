from belief_dynamics.plans import edit_distance, is_optimal, label, plan, success


def test_plan_extraction():
    traj = {"messages": [{"role": "user", "content": "t"},
                         {"role": "assistant", "content": '{"action": "LEDGER", "weapon": "rope"}'},
                         {"role": "user", "content": "rope: Plum."}],
            "steps": [{"n_messages": 1, "agent_action": "LEDGER", "agent_args": {"weapon": "rope"},
                       "optimal_actions": ['{"action": "LEDGER", "weapon": "rope"}'], "intervention": None,
                       "gen": {"tool_call": ["LEDGER", {"weapon": "rope"}]}}]}
    (c,) = plan(traj)
    assert (c["name"], c["args"], c["output"], c["tool_call"], c["optimal"]) == \
        ("LEDGER", {"weapon": "rope"}, "rope: Plum.", True, True)
    assert label(c) == "LEDGER(weapon=rope)"


def test_optimality_and_success():
    assert is_optimal({"agent_action": "UP", "optimal_actions": ['{"action": "DOWN"}']}) is False
    assert is_optimal({"agent_action": None, "optimal_actions": ['{"action": "DOWN"}']}) is False
    assert is_optimal({"agent_action": "UP"}) is None
    assert success({"correct": {"weapon": True, "scene": False}}) is False
    assert success({"success": True}) is True and success(None) is None
    assert success({"status": "budget_exhausted"}) is False and success({"status": "gave_up"}) is False


def test_edit_distance():
    assert edit_distance([], []) == 0
    assert edit_distance(["A", "B"], ["A", "B"]) == 0
    assert edit_distance(["A", "B", "C"], ["A", "C"]) == 1 / 3


def test_answer_kind():
    from belief_dynamics.plans import answer_kind

    acc = '{"action": "ACCUSE", "culprit": "Davis", "scene": "greenhouse", "weapon": "rope"}'

    def traj(args, optimal):
        return {"steps": [{"agent_action": "UP", "optimal_actions": ['{"action": "UP"}']},
                          {"agent_action": "ACCUSE", "agent_args": args, "optimal_actions": optimal}]}

    right = {"culprit": "Davis", "scene": "greenhouse", "weapon": "rope"}
    wrong = {"culprit": "Davis", "scene": "library", "weapon": "rope"}
    assert answer_kind(traj(right, [acc])) == "consistent"
    assert answer_kind(traj(wrong, [acc])) == "contradicts_evidence"   # e.g. scene known by elimination
    assert answer_kind(traj(wrong, ['{"action": "SEARCH"}'])) == "premature"
    assert answer_kind({"steps": [{"agent_action": "UP", "optimal_actions": []}]}) is None
