# harnessgrad

The model is frozen. Everything around it (prompts, tool schemas, tool implementations,
middleware, skills, sub-agents, memory policies, routing) is the thing you train.
harnessgrad measures which of those components caused a failure instead of asking an LLM
to guess.

This tree is M1 and nothing else. M1 is the attribution engine plus the fault injection
that gives it ground truth to be scored against. There is no editor, no acceptance gate,
no regression predictor, and no search loop. SPEC.md has the whole design if you want to
know where it goes next.

## Install

```
uv sync
```

Core install pulls no torch. Real sentence embeddings are an opt-in extra:

```
uv sync --extra embed
```

## Run

The M1 report. Offline, no API key, about three seconds:

```
uv run harnessgrad report attribution
```

It damages one component at a time in a known-good harness, runs the suite, attributes
each resulting failure three ways, and prints a confusion matrix per method plus a
comparison table. On the built-in mock, over 65 failure clusters from 55 faults that
changed an outcome: provenance mass alone names the right component 0% of the time, the
offline stand-in diagnoser 27.9%, and the counterfactual probe 100% at 8.5 rollout
equivalents per cluster. Read the next section before you believe the last of those.

The other commands:

```
uv run harnessgrad init ./harness          # scaffold, then check the adapter tells the truth
uv run harnessgrad faultgen --seeds 4      # run an injection campaign
uv run harnessgrad attribute BUNDLE.json   # rank suspects for recorded failures
uv run harnessgrad gate --audit            # check the test split is unreadable
```

Tests:

```
uv run pytest
```

## How it works

A harness is a git tree of typed components, one file each. A rollout emits spans, and
every span carries a byte-range map from the rendered prompt back to the component that
wrote each byte. A component that contributed nothing to a span could not have caused
what that span did. That direction is exact and free.

Blame is then assigned in three passes of increasing cost. Provenance mass ranks the
components that were in the room. One diagnoser call per cluster reorders that list, and
it is treated as an importance sampler over which probes to buy, not as a verdict. Then
the top few suspects get measured: change one component, re-run, count how often the
outcome flips, and report a Wilson interval. Only a component whose interval clears zero
produces a gradient. Components the probe cleared are recorded too, because those are the
labeled negatives, and they are how you find out the engine is lying.

`harnessgrad.env.mock` is a deterministic environment whose causality is written down in
a table, so the true effect of an injected fault can be computed without running anything
and compared against what the engine recovered. That comparison is the M1 deliverable.

More detail in [docs/attribution.md](docs/attribution.md). The on-disk harness contract is
[docs/harness-layout.md](docs/harness-layout.md). Pointing this at your own domain is
[docs/adapters.md](docs/adapters.md).

## What the numbers do not show

Everything above ran against the mock. Nothing here has run against a real agent. The
tau2-bench adapter is written against a documented interface and has never been executed
against the package.

The causal arm's 100% is a tautology, not a measurement. The probe restores a suspect
component to its original text, and the fault was made by damaging exactly one component,
so restoring an innocent component is a byte-identical no-op and restoring the guilty one
rebuilds the known-good harness. The probe and the injection are exact inverses, so the
probe cannot be wrong here. Getting a real number means probing by damage against the
intact harness, or using `perturb`, which is wired end to end and which the report never
buys. The step-level column has the same defect: ground truth and the causal arm end up
calling the same function on the same inputs, so step accuracy equals component accuracy
by construction. Ignore the Who&When comparison printed under that table.

Coverage is narrow. Of 11 mutators, 2 ever produced a fault that changed an outcome, and
both work by deleting the one line the mock actually reads. 155 of 210 built faults
changed nothing at all. So the matrix covers 7 of 13 components and one damage mode,
which is ablation, and the subtle mutations that a real attributor would struggle with
contributed nothing.

The intervals are thin. The mock declares itself deterministic, so seeds collapse to one,
and most clusters have a single task. More than half the causal verdicts rest on one
trial, where a Wilson lower bound clears zero after a single flip. The clean exoneration
record comes from the 10 clusters that had four supporting tasks, and under a probe that
cannot be wrong it is not evidence of much.

The structural prior scores 0% top-1 here. That is not noise: the mutators shrink the
component they damage and mass ranks by size, so damaging a component pushes it down the
list. Only the rule-out direction is demonstrated.

Some docstrings still claim more than the code does. `attest` and `audit_attributions` in
`env/capabilities.py` have no call sites in the pipeline. The engine builds `Gradient`
directly rather than through the consensus helper, so the minimum-support rule is enforced
by the pydantic validator alone. `verify_rollout` is never called. And the adapter honesty
check catches an adapter that reports every component on every span, but not one that
reports plausible byte ranges attributed to the wrong components.
