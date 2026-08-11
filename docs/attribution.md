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
It is an importance sampler over which probes to purchase. Scores from this pass and the
structural pass land in `[0, 0.5]` and every measured flip rate lands in `[0.5, 1]`, so no
guess outranks a measurement however confident it sounded, and a flip rate of zero still
outranks the best guess. The probe looked. Nothing else did.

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

`uv run harnessgrad report attribution` damages one component at a time in a known-good
mock harness, where the effect of each fault can be derived from a table without running
anything, and scores the three arms against that.

The result is 38.8% / 47.5% / 84.5% at component level over 394 cluster-task pairs.

The causal arm ablates a candidate on the reference harness and asks whether that alone
reproduces the failing step, which is a question that can come out wrong, and does. An
earlier round measured it by restoring the blamed component instead: that rebuilds the
intact harness byte for byte, so the 100% it scored was arithmetic and not a result.

84.5% is still two numbers averaged. 93.0% of the 358 pairs where one candidate flipped at
a rate no other candidate matched, and 0 of the 36 where the probe could not separate the
candidates and the free prior chose. `report attribution` prints those on separate rows,
because a blame the probe did not decide is a guess with a trial count attached.

The honest reading is that the causal arm is doing real work and the mock is a small
deterministic suite with mostly single-task clusters. The full list of caveats is in the
README.
