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

You are a detective in a building. You move between cells and use investigation actions located in some rooms. Your goal is to find the culprit, the crime scene and the weapon, then go back to the hall and accuse, using as few actions as possible on average. The map and all the rules are given below and do not change; what you learn about the case comes only from the outputs of your actions.

# Legend

- Room: a cell that can hold investigation actions; some rooms are candidate crime scenes.
- Corridor: a cell that only connects other cells. Corridors are never the crime scene.
- Exit: "DIR -> cell" means that the action DIR takes you from this cell to that cell. A direction without an exit leaves you where you are.

# Map format

Each line lists a cell, its notes in parentheses and its exits. Example (not your map):
- atrium (start): UP -> passage 1
- passage 1: DOWN -> atrium, RIGHT -> archive
- archive (actions: CATALOG; candidate crime scene): LEFT -> passage 1
Here, from atrium the action UP takes you to passage 1, and CATALOG can only be used in archive.

# Rules

- UP, DOWN, LEFT, RIGHT move you one cell. A move returns OK. followed by your current position.
- Investigation actions only work in the room where they are located.
- The culprit is the owner of the murder weapon. Every weapon belongs to a different suspect, and every weapon is equally likely.
- The crime scene is one of the candidate rooms, each equally likely. SEARCH inside a candidate room tells whether it is the crime scene.
- ACCUSE only works in the {accuse_room}. Once you know what to accuse, remember to go back to the {accuse_room} before doing that. You have one attempt; it ends the case.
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

OTHER = "__other__"


class Cluedo:
    name = "cluedo"

    def __init__(self, maps: tuple = ("map_a",), transforms: tuple = ("id",)):
        self.maps, self.transforms = list(maps), list(transforms)
        P.TEMPLATE = TEMPLATE  # cluedo's prompt_template() reads it at call time

    def config(self) -> dict:
        return {"maps": self.maps, "transforms": self.transforms}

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
                          interventions=interventions, meta={"key": key, **self.config()})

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
