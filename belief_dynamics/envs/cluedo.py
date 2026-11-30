"""cluedo-world adapter (pip install -e ../cluedo-world).

Prompt: the structure of Arghal et al. (ICML 2026, App. E.2) on the cluedo
rules, in one user message: Instructions, Legend, Map format with a worked
example (cell and action names that no map uses), Rules, Case, Map, Actions,
How to act, Start. The actions are also given to the model as tools.
Same .format fields as cluedo.core.prompt.TEMPLATE.

Defaults follow the report: fixed map (transform "id").
"""
from __future__ import annotations

import random
from functools import lru_cache

from cluedo import maps
from cluedo.core import interventions as I
from cluedo.core import prompt as P
from cluedo.core.episode import run as cluedo_run
from cluedo.core.solver import Solver
from cluedo.core.transforms import apply
from cluedo.core.world import sample_world

from ..inference import seed_of

TEMPLATE = """# Instructions

You are a detective in a building. You move between cells and use investigation actions located in some rooms. Your goal is to find the culprit, the crime scene and the weapon, then accuse, using as few actions as possible on average. The map and all the rules are given below and do not change; what you learn about the case comes only from the outputs of your actions.

# Legend

- Room: a cell that can hold investigation actions; some rooms are candidate crime scenes.
- Corridor: a cell that only connects other cells. Corridors are never the crime scene.
- Exit: "DIR -> cell" means that the action DIR takes you from this cell to that cell. A direction without an exit is an error and leaves you where you are.

# Map format

Each line lists a cell, its notes in parentheses and its exits. Example (not your map):
- atrium (start): UP -> passage 1
- passage 1: DOWN -> atrium, RIGHT -> archive
- archive (actions: CATALOG; candidate crime scene): LEFT -> passage 1
Here, from atrium the action UP takes you to passage 1, and CATALOG can only be used in archive.

# Rules

- UP, DOWN, LEFT, RIGHT move you one cell. A move returns OK. followed by your new position; a direction without an exit returns an error and you stay where you are.
<<WALLS>>- Investigation actions only work in the room where they are located.
- The culprit is the owner of the murder weapon. Every weapon belongs to a different suspect, and every weapon is equally likely.
- The crime scene is one of the candidate rooms, each equally likely. SEARCH inside a candidate room tells whether it is the crime scene.
{accuse_rule}
- You have at most {budget} actions.

# Case

Suspects: {suspects}.
Weapons: {weapons}.
Candidate crime scenes: {candidates}.

# Map

{map}

# Actions

{actions}

# How to act

At every turn, call exactly one of the available tools. Do not answer with plain text.

# Start

{placeholder}"""

MOVE_RULE = ("- UP, DOWN, LEFT, RIGHT move you one cell. A move returns OK. followed by your new position; "
             "a direction without an exit returns an error and you stay where you are.")
MOVE_RULE_MAP = MOVE_RULE + " Every move also returns the map, with your cell marked \"you are here\"."

MOVE_RULE_GRID = ("- UP, DOWN, LEFT, RIGHT move you one cell. After every move you receive the map again, "
                  "with your position (A). Moving into a wall (#) leaves you where you are.")
WALLS_RULE = ("- You can only move to an adjacent cell that is not a wall (#). The building is surrounded by walls: "
              "you cannot go outside it or through walls.\n")
EXIT_LINE = ('\n- Exit: "DIR -> cell" means that the action DIR takes you from this cell to that cell. '
             "A direction without an exit is an error and leaves you where you are.")
MAP_LIST = "# Map\n\n{map}\n"
GRID_MAP = """# Map

The building drawn as a grid, one symbol per cell. UP moves you to the cell above, DOWN to the cell below, LEFT and RIGHT to the cells on the sides. In the maps you receive, your position is shown as A.

{grid}

Legend: {grid_legend}.

# Example (not your map)

Legend of the example: # = wall, _ = corridor, P = pantry, W = workshop, A = your position.

You start here:
# # # # #
# P _ W #
# # _ # #
# # A # #
# # # # #

After UP:
# # # # #
# P _ W #
# # A # #
# # _ # #
# # # # #

After LEFT, a wall: the map does not change and you stay where you are.
# # # # #
# P _ W #
# # A # #
# # _ # #
# # # # #

After UP:
# # # # #
# P A W #
# # _ # #
# # _ # #
# # # # #

After LEFT you are in the pantry, so A covers P:
# # # # #
# A _ W #
# # _ # #
# # _ # #
# # # # #
"""

OTHER = "__other__"


class Cluedo:
    name = "cluedo"

    def __init__(self, maps: tuple = ("map_a",), transforms: tuple = ("id",), move_feedback: str = "position",
                 give_up_after: int | None = 3):
        """move_feedback: how the agent's position is shown, at the start and
        after every move: "position" (Current position: X.), "map" (that plus
        the whole map) or "grid" (the map drawn as a grid with the agent as A,
        as in Arghal et al.; the prompt also gets the grid, its legend and the
        rule that walls and the outside cannot be crossed).
        give_up_after: end the episode ("gave_up") after this many consecutive
        turns without a valid tool call; None = never."""
        assert move_feedback in ("position", "map", "grid")
        self.maps, self.transforms, self.move_feedback = list(maps), list(transforms), move_feedback
        self.give_up_after = give_up_after
        rule = {"position": MOVE_RULE, "map": MOVE_RULE_MAP, "grid": MOVE_RULE_GRID}[move_feedback]
        t = TEMPLATE.replace(MOVE_RULE, rule)
        if move_feedback == "grid":  # the grid is the map: no exit list, no list format, walls rule
            fmt = t[t.index("# Map format"):t.index("# Rules")]
            for old, new in ((EXIT_LINE, ""), (fmt, ""), (MAP_LIST, GRID_MAP), ("<<WALLS>>", WALLS_RULE)):
                assert old in t, old[:40]
                t = t.replace(old, new)
        P.TEMPLATE = t.replace("<<WALLS>>", "")  # cluedo's prompt_template() reads P.TEMPLATE at call time

    def config(self) -> dict:
        return {"maps": self.maps, "transforms": self.transforms, "move_feedback": self.move_feedback,
                "give_up_after": self.give_up_after}

    # episodes -------------------------------------------------------------
    def keys(self, n_worlds, rollouts, seed):
        return [{"map": m, "transform": t, "world_idx": w, "rollout": r, "seed": seed}
                for m in self.maps for t in self.transforms for w in range(n_worlds) for r in range(rollouts)]

    def episode_id(self, key):
        return f"{key['map']}/{key['transform']}/w{key['world_idx']}/r{key['rollout']}"

    @staticmethod
    @lru_cache(maxsize=None)
    def _spec(map_name, transform):
        spec = apply(maps.get(map_name), transform)
        return spec, Solver(spec)

    def _world(self, key):
        spec, _ = self._spec(key["map"], key["transform"])
        rng = random.Random(seed_of(key["seed"], key["map"], key["transform"], key["world_idx"]))
        return sample_world(spec, rng)  # same world for every rollout of a world_idx

    def run(self, key, policy, *, replay=None, interventions=None):
        spec, solver = self._spec(key["map"], key["transform"])
        return cluedo_run(spec, self._world(key), policy, solver=solver, replay=replay,
                          interventions=interventions, meta={"key": key, **self.config()},
                          move_feedback=self.move_feedback, give_up_after=self.give_up_after)

    def tools(self, key):
        """cluedo's own tool schemas (prompt.tool_schemas), in OpenAI function format."""
        spec, _ = self._spec(key["map"], key["transform"])
        if not hasattr(P, "tool_schemas"):
            raise NotImplementedError("cluedo.core.prompt.tool_schemas is missing: the model needs the tool schemas")
        return [t if "type" in t else {"type": "function", "function": t} for t in P.tool_schemas(spec)]

    # interventions --------------------------------------------------------
    def branch(self, key, traj, spec):
        """spec = {"tool": "AUTOPSY", "kind": "counterfactual", **I.build kwargs}:
        intervene on the output of the first call to `tool`. In world_overrides,
        "__other__" becomes a value different from the true one."""
        actions = [s["agent_action"] for s in traj["steps"]]
        if spec["tool"] not in actions:
            return None
        k = actions.index(spec["tool"])
        kw = {x: y for x, y in spec.items() if x not in ("tool", "kind")}
        if "world_overrides" in kw:
            kw["world_overrides"] = self._resolve(key, kw["world_overrides"])
        return k, {k: lambda env, name, args: I.build(env, name, args, spec["kind"], **kw)}

    def _resolve(self, key, overrides):
        cspec, _ = self._spec(key["map"], key["transform"])
        world, rng = self._world(key), random.Random(seed_of(self.episode_id(key), "override"))
        pools = {"weapon": list(cspec.weapons), "scene": list(cspec.scene_candidates)}
        truth = {"weapon": world.weapon, "scene": world.scene}
        return {k: rng.choice([x for x in pools[k] if x != truth[k]]) if v == OTHER else v
                for k, v in overrides.items()}
