# agent-belief-dynamics

How LLM agents form and revise their plans. A plan is the sequence of tool
calls the model makes while solving a task, as (name, parameters, output) per
call. We intervene on a tool **output only** and regenerate from that point:

- (a) **remove** it: `empty`, `error`;
- (b) **replace** it with a wrong one (`counterfactual`, `implausible`) or add
  something functionally irrelevant (`decoy`, `noise`);
- (c) **add** information that becomes relevant later (`anticipate`);

then compare the intervened and standard plans over multiple rollouts from
the intervened point.

Models: `gpt-oss-20b` (reasoning effort low) and `qwen3-32b` (thinking on),
run with vLLM in process as in
[Commitment-Boundary](https://github.com/DanielSc4/Commitment-Boundary).
Environment: [cluedo-world](../cluedo-world), with the prompt structure of
Arghal et al. (ICML 2026, App. E).

## Pipeline

Every stage reads and writes files in one run directory. `generate` writes
`config.json` (environment, model, sampling, seed); the other stages rebuild
everything from it. Every stage is resumable.

```
generate   -> rollouts.jsonl           clean episodes; per step the reasoning, tool call, raw completion
intervene  -> branches/<name>.jsonl    n continuations with the intervention, n without, same prefix
compare    -> compare/<name>.jsonl     intervened vs baseline plans, per branching point + summary
```

```bash
pip install -e ../cluedo-world && pip install -e ".[gpu,dev]"

python -m belief_dynamics generate  data/oss --model gpt-oss-20b --n_worlds 10 --rollouts 10
python -m belief_dynamics intervene data/oss autopsy_cf --n 5 \
    --spec '{"tool": "AUTOPSY", "kind": "counterfactual", "world_overrides": {"weapon": "__other__"}}'
python -m belief_dynamics compare   data/oss autopsy_cf

python -m belief_dynamics generate  data/qwen --model qwen3-32b --tensor_parallel_size 2 ...
```

`--spec` is `{"tool", "kind", **kwargs of cluedo's interventions.build}`; the
intervention hits the output of the first call to `tool`. In
`world_overrides`, `"__other__"` picks a value different from the true one.

Environment options go to `generate` as `--env_config '{"maps": ["map_a"],
"transforms": ["id"]}'` (the defaults). vLLM options
(`--tensor_parallel_size`, `--gpu_memory_utilization`, `--max_model_len`,
`--quantization`) go to `generate` and `intervene`; sampling overrides
(`--temperature`, `--top_p`, `--top_k`) to `generate`.

## What compare measures

Per branching point, on the plan tails after the intervened step:

| Metric | Meaning |
|---|---|
| `next_action`, `next_action_tv` | first call after the intervention, intervened vs baseline, total variation |
| `divergence.effect` | energy distance with the edit metric: d(I,B) − ½[d(I,I) + d(B,B)]; 0 iff same distribution of plans |
| `length`, `tool_counts` | how many calls, and which (a repeated AUTOPSY, a skipped LEDGER) |
| `optimal_rate` | share of calls optimal for what the agent was told (solver on the changed knowledge) |
| `tool_call_rate` | share of turns with a well-formed tool call |
| `success` | share of cases solved on the true world |

d(I,B) − d(B,B) alone is misleading: an intervention that makes plans less
varied lowers d(I,B) even when it moves them.

## Tool calls

The actions are given to the model as tools and it calls them in its own
syntax (Qwen3 `<tool_call>{"name", "arguments"}</tool_call>`, gpt-oss
`commentary to=functions.NAME … <|call|>`); outputs come back as `tool`
messages, and the reasoning of earlier calls stays in the prompt as both
chat templates do within one user turn. The environment speaks a fixed
protocol (`{"action": NAME, **args}` answers, outputs as the next message);
the policy translates it (`inference.to_chat`), so cluedo-world needs no change.

## Layout

```
belief_dynamics/
  models.py        presets, Renderer (chat template, frozen kwargs and date), tool-call parsing
  inference.py     VLLMBackend (the only vLLM import), lockstep Batcher, to_chat, ModelPolicy
  plans.py         plan extraction (name, parameters, output), optimality, edit distance
  run.py           run directory: config and files
  envs/base.py     what stages need from an environment
  envs/cluedo.py   cluedo-world adapter + Arghal-style prompt
  stages/          generate, intervene, compare
tests/             fakes (tokenizer, backend, toy env) and tests; no GPU needed
```

Environments call the model one step at a time, so each episode is a thread
and one `llm.generate` serves every waiting episode (lockstep). A round lasts
as long as its longest generation.

## Extending

- **Intervention:** cluedo's kinds need no code (`--spec`). A new branching
  rule (e.g. the second call of a tool, or the k-th step) is a change to
  `env.branch`.
- **Metric:** a field in `stages/compare.py`; plans are rebuilt from the
  stored trajectories, so no regeneration is needed.
- **Environment:** a class implementing `envs/base.py`, registered in
  `envs/__init__.py` (e.g. telos-gridworld).
- **Model:** an entry in `models.MODELS`; a new tool-call syntax is a
  `Format` subclass.
- Model internals (forced readouts, activations) are a later stage: every
  generation is stored with its raw completion and prompt length.

## Tests

```bash
pytest -q                                               # fakes only, no GPU
MODEL_TOKENIZER=openai/gpt-oss-20b pytest -q tests/test_templates.py
MODEL_TOKENIZER=Qwen/Qwen3-32B    pytest -q tests/test_templates.py
pytest -q tests/test_cluedo.py                          # with cluedo-world installed
```
