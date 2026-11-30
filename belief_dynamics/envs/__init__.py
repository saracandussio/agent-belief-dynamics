"""Environment registry. An environment is imported only when used, so its
package (e.g. cluedo-world) is needed only for runs on it."""
from __future__ import annotations

import importlib

REGISTRY = {"cluedo": "belief_dynamics.envs.cluedo:Cluedo"}


def get_env(name: str, **config):
    module, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(module), cls)(**config)
