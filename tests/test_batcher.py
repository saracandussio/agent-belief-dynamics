import random
import time

from belief_dynamics.inference import Batcher, Completion


class Echo:
    def __init__(self):
        self.sizes = []

    def generate(self, reqs):
        self.sizes.append(len(reqs))
        time.sleep(0.005)
        return [Completion(str(ids[0]), [], "stop") for ids, _ in reqs]


def test_lockstep_batches_and_routes_answers():
    be, results = Echo(), []
    b = Batcher(be)

    def episode(i):
        rng = random.Random(i)
        got = []
        for step in range(rng.randint(1, 5)):
            n = rng.randint(1, 3)  # several requests in one call (like a readout)
            outs = b.submit([([i * 100 + step * 10 + j], {}) for j in range(n)])
            got.append([o.text for o in outs] == [str(i * 100 + step * 10 + j) for j in range(n)])
        return all(got)

    b.run(range(20), episode, workers=8, on_result=results.append)
    assert len(results) == 20 and all(results)
    assert max(be.sizes) > 8  # requests of different episodes served together
