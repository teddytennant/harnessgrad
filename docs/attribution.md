# How attribution works

A failure happened. Which component caused it? The field's answer is to hand a trace to an
LLM and ask. Who&When measured that at 53.5% at agent level and 14.2% at step level. So
here the answer is measured instead, in four passes that get more expensive as they go.

## 1. Cluster the failures

One failure is an anecdote. The signature is
`(failing_check, terminal_span_kind, mask_signature)`, so two failures group only if the
same check broke at the same kind of step with the same components in the room. Text
clustering over the verifier's free text splits those groups further, and each cluster is
tagged with a code from a fixed upper ontology so records aggregate across domains.

A cluster with fewer than three distinct supporting tasks may not produce a gradient. That
is the defence against fixing a benchmark by hardcoding the answer to one task, and it is
carried in the `Gradient` type rather than left to a caller to remember.

## 2. Structural prior, free

Take the spans on the causal path to the failing check. Each span carries a byte-range map
from the rendered prompt to the component that authored each byte, so you can weight
candidates by the bytes they contributed.

The guarantee runs one way only. Zero bytes in every span on the path means the component
was not in the room and cannot explain what those spans did. The converse is not true.
Bytes are eligibility, not guilt, and the biggest block of text is usually the system
prompt. Mass is a prior over what to buy, not an answer.

There is a second gap: a component deleted outright contributes no bytes either. That is
what `StructuralAttributor.absent` is for.

## 3. Reflective ranking, one call per cluster

The diagnoser sees sibling-conditioned trace slices. When a tool schema is under
suspicion, it also sees the system rules and middleware that co-produced the failing call,
because the chain rule pins the other predecessors at their current values.

Its output contract is a ranked hypothesis list with confidences, explicitly not a verdict.
It is an importance sampler over which probes to purchase.

The two passes share a score scale with the probe, split into bands that do not overlap.
`EngineWeights.unmeasured_ceiling` is 0.5 by default: a guess is mapped into `[0, 0.5]` and
a flip rate into `[0.5, 1]`. So no guess outranks a measurement however confident it
sounded, and a measured flip rate of zero still outranks the best guess, because the probe
looked and nothing else did. The bands touch at 0.5, where a prior of exactly 1.0 meets a
flip rate of exactly 0.0, and the sort puts measured before unmeasured ahead of the score,
so that one point goes to the measurement.

The report ships with `KeywordDiagnoser`, which is not a model and does not pretend to be
one. It matches words in the failing check against words in component ids and breaks ties
by mass, which is roughly the floor of what an LLM does on this task. Pass `--model` to run
the same report through litellm.

## 4. Counterfactual probe, expensive and decisive

Change one component, run the task again, see if the outcome flips. Four intervention
kinds: `ablate`, `restore`, `substitute`, `perturb`. None of them parse code, which is most
of why this is domain-general.

Two things keep the bill down. Ineligible pairs are never bought: ablating a component on
a task that already fails measures nothing, and restoring one on a task that already passes
measures nothing either. And probes run cheapest-divergence-first, so a budget that runs
out has still answered several questions. `perturb` is the cheapest of all, since injecting
a corrective observation at the suspected failure span diverges last. It is also literally
Who&When's decisive-error definition, computed rather than judged.

Flip rates get a Wilson interval, and the campaign stops when the interval separates from
zero. One property of that interval is worth stating plainly: its lower bound is above zero
for any single success. So "the interval clears zero" means at least one flip happened. It
is not a claim about effect size, and on a deterministic environment with one task in the
cluster it is one observation.

## What comes out

A component whose interval clears zero, on a cluster with enough support, produces a
`Gradient` carrying credit, the interval, the supporting task set, the sibling-conditioned
evidence, and the exonerated list.

The exonerations matter as much as the attributions. They are components the probe cleared,
which makes them labeled negatives, and a false exoneration means the engine cleared the
component that actually did it. That is the number that would kill the design, so it is
reported next to the accuracy rather than in a footnote.

Every `Attribution` also records which method actually produced it, so a structural guess
made against a recording proxy cannot later be read as a causal measurement.

## What M1 actually measured

```
uv run harnessgrad report attribution
```

That damages one component at a time in a known-good mock harness, where the effect of each
fault can be derived from a table without running anything, and scores the three arms
against it. Every number in this section comes from that command, printed directly or
derived from its `--json`. The run behind them: 205 live faults over 15 components,
producing 241 clustered failures and 394 cluster-task pairs.

Those 394 pairs are not 394 independent decisions. The 241 clustered failures carry 23
distinct cluster ids and 24 distinct (cluster, damaged component) situations, and the
campaign re-presents each situation once per fault that produced it. To count them
yourself:

```
uv run harnessgrad report attribution --json m1.json
uv run python -c "
import collections, json
rows = [r for r in json.load(open('m1.json'))['results'] if r['arm'] == 'causal']
g = collections.defaultdict(list)
for r in rows:
    g[(r['cluster_id'], r['truth_component'])].append(r['blamed'] == r['truth_component'])
print('clusters ', len({r['cluster_id'] for r in rows}))
print('situations', len(g))
print('right     ', sum(1 for v in g.values() if all(v)))
print('mixed     ', sum(1 for v in g.values() if any(v) and not all(v)))
"
```

Component level, top-1, both denominators:

| arm | per situation, n=24 | per pair, n=394 |
|---|---|---|
| structural | 16.7% | 38.8% |
| reflective | 25.0% | 47.5% |
| causal | 66.7% | 84.5% |

A situation counts as a hit only if the arm named the damaged component every time that
situation came round. Zero situations come out mixed for structural and causal, two for
reflective, so on this run the repeats really are the same decision counted again. The
per-pair column is higher because the two mutators that fired most often,
`invert_config_bool` and `truncate_description`, produced 195 of the 394 pairs and land on
situations the arms get right. Neither column is the honest one on its own.

The causal arm ablates a candidate on the reference harness and asks whether that alone
reproduces the failing step. That question can come out wrong, and does. An earlier round
asked a different one: it measured by restoring the blamed component. Restoring rebuilds the
intact harness byte for byte, because the campaign built the damage by replacing that same
text, so a flip there recomputes the injection instead of predicting it. A probe whose
intervention is the exact inverse of the injection is scoring the fault campaign, not the
harness. That is the thing to check first if you add a strategy. `DamageProbe.oracle` is
`False` and `RestoreProbe.oracle` is `True`, and on an oracle run the report replaces the
`probe strategy` caveat with `probe is an oracle` and calls the arm's numbers a ceiling.

84.5% is two numbers averaged, and the report splits them in "What settled each blame":

| settled by | clusters | situations | per situation | pairs | per pair |
|---|---|---|---|---|---|
| probe decided | 205 | 21 | 76.2% | 358 | 93.0% |
| prior broke a tie among equal flippers | 34 | 2 | 0.0% | 34 | 0.0% |
| nothing flipped | 2 | 1 | 0.0% | 2 | 0.0% |

Only the first row is causal. A blame on the other two rows has a trial count behind it and
was still settled by the free prior, which is a guess with a trial count attached.

Both denominators again, and here they are 17 points apart. 93.0% is the largest number this
report produces and it is per pair, so it is the one most likely to be quoted on its own. The
21 situations the probe decided are the same 24 minus the three the tie-break and the no-flip
rows took, and the five it got wrong are the two `tool_impl` components. Quote both or quote
neither, in this row above all.

### Where the 61 misses are

61 pairs, and 8 of the 24 situations. Seven of the ten component kinds are perfect. The
misses are four components, in two modes. Both are readable off the causal confusion matrix
the report prints last, whose cells count clustered failures rather than pairs and whose
caption spells out the kind abbreviations in its rows. Both are worth understanding before
trusting the headline anywhere else.

**A tie the measurement cannot break.** All 34 tie-break pairs are `skill:refund_policy` and
`subagent:refund_desk`, wrong in both directions, and they are two of the eight missed
situations. Ablating either kills the same span, so
the flip rates come out equal, which is one measurement and not a ranking. The prior then
picks the one with more provenance bytes, and the damaged component is the one that just
lost bytes, so it picks the intact sibling all 34 times.

The engine tries to buy out of this before falling through to the prior. A tied campaign is
reopened with `exhaustive=True`, which suppresses the early stop and charges every seed
round it skipped. On this run that buys nothing, and it cannot: the mock declares itself
deterministic, so seeds collapse to one, and every tied cluster holds a single task. Same
2222 rollout equivalents, same 84.5%. Sampling is not what is wrong here.

**A candidate the probe never reaches.** The other 27 misses are every `tool_impl` fault,
0 of 27, and the other six missed situations. Tool implementations write no prompt bytes. In 10 clusters the zero-bytes rule-out
therefore declares the damaged component impossible, and those 10 are exactly the rule-out
violations the report counts. In the other 17 it is a candidate ranked eighth, probes go out
in waves of `top_k` down the prior, and the first wave reproduces the failure every time, so
probing stops above it. Zero trials were bought on any tool_impl component in the whole run.

That second mode is the one to take seriously outside the mock. A component whose effect is
not in the prompt is invisible to the free prior, and the probe only looks where the prior
points.

To reproduce the per-kind split:

```
uv run harnessgrad report attribution --json m1.json
uv run python -c "
import collections, json
n, hit = collections.Counter(), collections.Counter()
for r in json.load(open('m1.json'))['results']:
    if r['arm'] != 'causal':
        continue
    kind = r['truth_component'].split(':')[0]
    n[kind] += len(r['task_ids'])
    hit[kind] += len(r['task_ids']) * (r['blamed'] == r['truth_component'])
for k in sorted(n):
    print(f'{k:18} {hit[k]}/{n[k]}')
"
```

The honest reading is that the causal arm is doing real work, the mock is a small
deterministic suite that asks 24 distinct questions and asks some of them dozens of times,
and the arm has two blind spots that one averaged percentage hides. The full list of caveats
is in the README.
