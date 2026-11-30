import pytest

from belief_dynamics import envs, models
from belief_dynamics.models import ModelSpec, Renderer, Think
from belief_dynamics.run import Run

from fakes import Backend, Tok


@pytest.fixture
def make_run(tmp_path, monkeypatch):
    monkeypatch.setitem(envs.REGISTRY, "toy", "fakes:ToyEnv")
    monkeypatch.setitem(models.MODELS, "fake", ModelSpec("fake", "think", {}, {"temperature": 0.7}, 64))

    def make(name="run"):
        run = Run.create(str(tmp_path / name), "toy", {}, "fake", {}, 0)
        tok = Tok()
        run.__dict__["tokenizer"] = (tok, Renderer(tok, {}), Think(tok))
        return run, Backend(tok)

    return make
