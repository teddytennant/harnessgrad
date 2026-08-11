# harnessgrad

The model is frozen. Everything around it (prompts, tool schemas, tool implementations,
middleware, skills, sub-agents, memory policies, routing) is the thing you train.
harnessgrad measures which of those components caused a failure instead of asking an LLM
to guess.

This tree is M1 and nothing else. M1 is the attribution engine plus the fault injection
that gives it ground truth to score against. Nothing here decides whether an edit is good:
there is no editor, no two-sided acceptance gate, no regression predictor, and no search
loop. The `harnessgrad gate --audit` command below is not that gate despite the name. It
checks the filesystem, not a candidate. SPEC.md has the whole design if you want to know
where it goes next.

## Install

```
uv sync
```

Core install pulls no torch. Real sentence embeddings are an opt-in extra:

```
uv sync --extra embed
```

## Run

The M1 report. Offline, no API key, well under a minute. On the machine these numbers were
measured on it reported 14 to 16 seconds of campaign, and `time` put the whole command at 18
to 25 seconds depending on whether the imports were warm:

```
uv run harnessgrad report attribution
```

It damages one component at a time in a known-good harness, runs the suite, attributes
each resulting failure three ways, and scores every arm against the component it knows was
damaged. Every number in this section comes from that command, printed directly or read out
of its `--json`. It prints its own wall clock too.

The last run: 480 faults planned across 11 mutators, 380 built, 205 of those live in the
sense that at least one task failed under them, over 15 components and all 10 component
kinds. Those 205 faults produced 241 clustered failures and 394 cluster-task pairs.

241 is not 241 distinct failure modes. It counts one clustered failure per fault, and behind
it are 23 distinct clusters and 24 distinct (cluster, damaged component) situations, each
re-presented once per fault that landed on it. Every arm answers a recurring situation the
same way it answered it the first time: zero situations come out mixed for the structural
and causal arms, two for the reflective one. The campaign made 24 decisions and counted them
394 times.

Top-1 accuracy on naming the damaged component, both denominators:

| arm | per situation, n=24 | per pair, n=394 | step, per pair, n=354 | cost |
|---|---|---|---|---|
| provenance mass alone | 16.7% | 38.8% | 31.9% | free |
| offline stand-in diagnoser | 25.0% | 47.5% | 41.5% | one call per cluster |
| counterfactual probe | 66.7% | 84.5% | 82.8% | 9.2 rollout equivalents per cluster |

Both columns are real and they answer different questions. Per situation counts each
distinct decision once, and scores it a hit only if the arm was right every time that
situation came round. Per pair counts the failures a reader would actually be handed,
weighted by how often each one happened. On this run per pair is the higher of the two,
because the mutators that fired most often land on situations the arm gets right:
`invert_config_bool` and `truncate_description` alone produced 100 of the 205 live faults
and 195 of the 394 pairs. Quote both or quote neither. The report prints the pair line
directly under the situation line for that reason.

The probe did not decide all of the third row. In 34 of the 241 clusters two candidates
flipped at the identical top rate, so the free prior chose between them, and in 2 more
nothing flipped at all. Those 36 pairs are wrong 36 times. Over the blames the probe
separated on its own the causal arm is 76.2% of 21 situations and 93.0% of the 358 pairs
those recur over, and the 84.5% averages that with the tie-breaks. 93.0% is the largest
number here and it is per pair, so it gets the same treatment as every other score in this
file: both units or neither. The report prints the split in its headline and again in the
"What settled each blame" table.

The causal arm's 61 pair-level misses are not spread around. They are 8 of the 24
situations, on four components, in two failure modes. It scores seven of the ten component
kinds perfectly. You can read both modes off the causal confusion matrix that the report
prints last; its caption spells out the kind abbreviations its rows use.

The 34 ties are all `skill:refund_policy` and `subagent:refund_desk`, wrong in both
directions, 21 pairs one way and 13 the other, which is two of the eight missed situations.
Ablating either kills the same span, so the two flip rates come out identical, and the
damaged one is the one that lost bytes, so a byte-mass prior lands on its intact sibling
every time. Every one of those clusters holds a single task.

The other 27 misses are every `tool_impl` fault in the run, 0 of 27, and they are the other
six missed situations. A tool implementation writes no prompt bytes.
In 10 of those clusters that makes the free rule-out call it
impossible, so it is never a candidate. In the other 17 the fused prior ranks it eighth:
provenance mass alone would have put it fifth, and the diagnoser call pushes it down.
Probes are bought in waves of four down that ordering and stop at the first wave that
reproduces the failure, which in all 17 is the first wave. Zero trials were bought on a
tool_impl component anywhere in the run. That is not the probe getting an answer wrong, it
is the probe never being asked the question.

The engine does try to buy its way out of a tie before falling through to the prior: tied
campaigns are reopened and charged for every seed round the early stop skipped. It changes
nothing here, and it cannot, because the mock is deterministic and every tied cluster holds
one task. Same 2222 rollout equivalents, same 84.5%. The tie is not a sampling problem, it
is two components this measurement cannot tell apart.

The step column is over the 354 pairs whose failing check is tied to a span at all. The
probe cleared 81 components across 27 clusters and never cleared the guilty one, counted
over the 214 clusters where it bought trials on the guilty one at all. The free rule-out
("this component contributed no bytes, so it cannot have caused this span") excluded the
damaged component in 10 of 241 clusters, and all 10 are the tool_impl ones above. The spec
calls that direction exact. This run says it is not.

The other commands:

```
uv run harnessgrad init ./harness                             # scaffold, then check the adapter tells the truth
uv run harnessgrad faultgen --seeds 4 --episodes ./episodes   # run an injection campaign
uv run harnessgrad attribute ./episodes/<one>.json            # rank suspects for one recorded fault
uv run harnessgrad gate --audit                               # check the test split is unreadable
```

`gate --audit` is the odd one out. It reads mode bits, ownership and mount options rather
than running anything, so on a fresh clone with no ledger yet it prints
`FAIL private_root_exists`, says `isolated: no`, and exits 1. That is the correct answer to
the question it asks, not a broken command: nothing has created a private root to protect.
It turns green once a private ledger root exists on its own mount.

`faultgen` writes nothing without `--episodes`; with it you get one bundle per live fault,
named after the mutator and the component, and `attribute` reads one of those. The 4 seeds
above produce 76 bundles on the mock harness. `attribute` runs the structural and reflective
arms only: a counterfactual probe needs a live environment to re-run against, so the causal
column lives in `report attribution`.

Tests:

```
uv run pytest
```

## How it works

A harness is a git tree of typed components, one file each. A rollout emits spans, and
every span carries a byte-range map from the rendered prompt back to the component that
wrote each byte. A component that contributed nothing to a span could not have caused what
that span did. That direction is free, and it is exact as long as the renderer is telling
the truth, which is why `harnessgrad init` reads the bytes each segment claims and checks
they really are that component's text, and reads the prompt for component text that no
segment claimed at all. Both directions, because an adapter that leaves a component off
every mask says nothing false and hides it from everything downstream.

Blame is then assigned in three passes of increasing cost. Provenance mass ranks the
components that were in the room. One diagnoser call per cluster reorders that list, and it
is treated as an importance sampler over which probes to buy, not as a verdict. Then the
top few suspects get measured: damage one of them on a harness where the task still passes,
re-run, and see whether that alone reproduces the failure. Count how often it does and
report a Wilson interval. A gradient needs the lower bound of that interval above 0.2 over
at least three trials, on a cluster with at least three distinct tasks. One flip out of one
trial clears zero on its own, so clearing zero is not enough to be worth anything.
Components the probe cleared are recorded too, because those are the labeled negatives, and
they are how you find out the engine is lying.

`harnessgrad.env.mock` is a deterministic environment whose causality is written down in a
table, so the true effect of an injected fault can be computed without running anything and
compared against what the engine recovered. That comparison is the M1 deliverable.

More detail in [docs/attribution.md](docs/attribution.md). The on-disk harness contract is
[docs/harness-layout.md](docs/harness-layout.md). Pointing this at your own domain is
[docs/adapters.md](docs/adapters.md).

## What the numbers do not show

Everything above ran against the mock. Nothing here has run against a real agent. The
tau2-bench adapter is written against a documented interface and has never been executed
against the package.

The diagnoser in the reflective arm is a keyword stand-in, not a language model. Read 47.5%
as a floor for that arm, not as a measurement of any model.

The causal arm needs a tree the failing task passes on, and something has to supply it.
Ablating a candidate cannot flip a task that already fails, so `DamageProbe` intervenes on
`reference_harness`, which restores every component to its base ref. The report gets that
for free, because the campaign built the damage and still has the tree from before it. A
real training loop has to hand over the last accepted candidate instead, and it has to be
one the failing task actually passed. Without a passing baseline the intervention is not
bought at all, it is counted as ineligible, and the arm has nothing measured to rank with.

Two component kinds are a clean zero for this arm as configured. It scores 0 of 27 on
`tool_impl` and 0 of 21 on `subagent`, which is 48 of its 61 misses. The two zeros have
different causes, both described above: tool_impl is never a candidate, subagent is a
candidate the measurement cannot separate from its sibling. Neither number says anything
about those kinds in general. Both are the sort of blind spot a single headline percentage
hides.

The suite is small and the trials are few. The mock declares itself deterministic, so seeds
collapse to one. Every blame in the causal arm has at least one counterfactual behind it,
but only 1.6 trials on average, which is under the floor a causal verdict needs. The
ranking is measured. The verdict usually is not. Most clusters have a single task, and 37
of 241 clear the three-task consensus gate. A trial count is not the same as a decision,
which is why 36 blames with trials behind them are reported outside the causal number.

Coverage is uneven. All 11 mutators landed at least one live fault, but 175 of the 380
built faults changed the text and no task noticed, and 100 more were declined by a mutator
that read the text and found nothing to change. Two mutators, `invert_config_bool` and
`truncate_description`, produced 100 of the 205 live faults and 195 of the 394 pairs.
`misorder_instructions` produced 5 out of 80 planned, so reordering is barely exercised at
all. That skew is what the per-pair column is weighted by, and it is why the per-situation
column is next to it.

The step column carries nothing of its own on this suite. All three arms localize with the
same function, and on this environment the first unsatisfied span is always the span the
damage first broke, so step accuracy is component accuracy restricted to the labeled pairs.
