# harnessgrad

The model is frozen. Everything around it (prompts, tool schemas, tool implementations,
middleware, skills, sub-agents, memory policies, routing) is the trainable object.
harnessgrad measures which of those components caused a failure, instead of asking an
LLM to guess.

See SPEC.md for the full design. This tree is M1: the attribution engine and the
ground-truth fault injection that validates it. There is no search loop yet.

## Install

```
uv sync
```

Core install carries no torch. Real sentence embeddings are an opt-in extra:

```
uv sync --extra embed
```

## Run

The M1 result, against the built-in mock environment, offline, in a couple of seconds:

```
uv run harnessgrad report attribution
```

That injects single-component faults into a known-good harness, runs the suite,
attributes each failure three ways, and prints a confusion matrix per method plus the
comparison table. On the mock, over 65 failure clusters from 55 faults that changed an
outcome: mass alone gets the component right 0% of the time, the offline stand-in
diagnoser 27.9%, and the counterfactual probe 100% at 8.5 rollout equivalents per
cluster, with no false exonerations. Those numbers are asserted in `tests/report`.

The rest of the M1 commands:

```
uv run harnessgrad init ./harness          # scaffold, then check the adapter tells the truth
uv run harnessgrad faultgen --seeds 4      # run an injection campaign
uv run harnessgrad attribute BUNDLE.json   # rank suspects for recorded failures
uv run harnessgrad gate --audit            # prove the test split is unreadable
```

Tests:

```
uv run pytest
```

## How it works

A harness is a git tree of typed components. A rollout emits spans carrying a byte-range
map from the rendered prompt back to the component that wrote each byte, so a component
that contributed nothing to a span provably could not have caused it.

Blame is then assigned in three steps of increasing cost. Provenance mass ranks the
components that were in the room, for free. One diagnoser call per failure cluster
reorders that list, and it is an importance sampler over probes rather than a verdict.
Then the top few suspects are measured: restore one component, re-run, count how often
the outcome flips, and report a Wilson interval. Only a component whose interval clears
zero produces a gradient, and the components the probe cleared are recorded too, because
those are the labeled negatives.

`harnessgrad.env.mock` is a deterministic environment whose causality is written down in
a table, so the injected fault's true effect can be computed without running anything and
compared against what the engine recovered. That comparison is the M1 deliverable.
