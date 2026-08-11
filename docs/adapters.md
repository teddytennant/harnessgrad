# Writing a domain adapter

The environment is the only domain-specific surface in the framework. Three methods.

```python
class Environment(Protocol):
    async def rollout(self, harness: Harness, task: Task, *, seed: int,
                      replay: ReplayPlan | None = None) -> Trace: ...
    async def verify(self, task: Task, trace: Trace) -> Verdict: ...
    def capabilities(self) -> EnvCapabilities: ...
```

The CLI reaches your domain through one import path. Every command takes
`--adapter module:attribute`, where the attribute is an `AdapterBundle` or a callable
returning one:

```python
from harnessgrad.cli.adapters import AdapterBundle

def bundle() -> AdapterBundle:
    suite = load_my_tasks()
    return AdapterBundle(env=MyEnvironment(suite), harness=open_harness(path), suite=suite)
```

`harnessgrad init ./harness` writes a starter tree and a stub of that file.

## Capabilities are a declaration you get held to

```python
EnvCapabilities(
    name="airline",
    supports_replay=False,
    supports_span_injection=False,
    deterministic=False,
    emits_provenance=True,
    max_parallel=1,
)
```

`emits_provenance` is the one that decides what you get. Without it the structural prior
is empty and attribution is capped at reflective, which is the thing this project exists
to stop relying on. `supports_replay` lets the prober reuse recorded responses up to the
divergence point. `supports_span_injection` is what makes `perturb` available.

Do not claim a flag you do not implement. `AttestedEnvironment` wraps any adapter and
refuses a replay plan the adapter never claimed to support, and it refuses a trace with no
provenance from an adapter that claimed provenance.

## Provenance is the part that is easy to fake

Provenance is a byte-range map from the rendered prompt to the component that authored
each byte. Offsets are into the UTF-8 encoding, not character indices, and the segments
have to tile the prompt.

Use the shipped renderer. It records offsets as bytes are appended and refuses to return a
prompt whose segments do not tile it, so you inherit the guarantee instead of reproducing
it:

```python
from harnessgrad.trace.render import render_components, span_from_prompt

prompt = render_components(harness, ["system_rules:core", "tool_description:lookup"])
span = span_from_prompt(prompt, span_id="t1:s0:model", t=0, kind="model_call",
                        response=..., include_unattributed=False)
```

Bytes nobody authored (separators, chat scaffolding) are charged to `unattributed:render`.
Pass `include_unattributed=False` when building a span, or that pseudo-component becomes a
suspect the attribution engine can select and then fail to intervene on.

The exact rendered text goes in `span.request["prompt"]`. Replay needs the bytes that
produced the response, not a reconstruction of them.

## Check it before you trust it

```
uv run harnessgrad init ./harness --adapter mymod:bundle
```

That runs 20 named checks against each of three tasks and prints every one with its state.
`degraded` means you did not claim provenance, which is honest. `dishonest` fails the
command. Run it without `--adapter` to see all 60 pass against the shipped mock. An adapter
that does not declare `supports_replay` gets 16 per task instead.

The first failure it was built for is the adapter that lists every component in scope on
every span. That one never contradicts anything and quietly turns every gradient downstream
into whole-harness credit, so several checks ask whether the mask narrows and whether it
moves when the fault lands. The rest of the file exists because a mask can narrow, move, and
still be wrong.

It reads the bytes, in both directions. `segments_carry_their_component_text` and
`segments_re_render_after_the_fault` open every segment's byte range in
`span.request["prompt"]` and compare it against `harness.read(cid)`, so a mask whose ranges
are exact and whose labels are off by one is caught rather than assumed right. It is not
comparing component sets or byte counts. Counting bytes passes that adapter, and passes a
snapshot mask that never re-renders, because both get the right totals for the wrong reason.

`mask_names_everything_it_rendered` reads the other way: it scans the prompt for component
text that no segment accounts for. That is the check for an adapter whose segments are all
exact and which simply leaves one component off every mask. Nothing else in the file catches
it, because it never says anything false. Byte counting cannot, and neither can
`fault_removes_its_own_bytes`: the fault picks its target by baseline mass, the hidden
component has none, so the fault always lands somewhere else and the whole fault half of the
report comes back clean.

### Where it runs matters as much as what it reads

A mask does not have to be wrong everywhere. It only has to be right wherever the check
looks, and until recently the check looked in exactly one place: the first task in your
suite, at seed 0, on a plain rollout, with one component ablated. Four conditions, all of
them fixed, all of them easy to detect from inside an adapter. Reading the bytes harder does
nothing about that, so three of the four now vary.

**Several tasks, chosen for coverage.** `--tasks` defaults to 3. They are not the first
three. Each candidate is rolled out once and described by the span kinds that carried a
mask, the components some mask named, the verifier checks it was graded on, its split and
whether it passed; the sample then grows greedily by whichever task adds the most unseen
ground. On the mock suite that picks airline-002, airline-006 and airline-005, and rejects
airline-001, which is what the old check ran. The scan is capped at four times the sample
and spaced through the suite, and the scan of a task that gets picked is reused as its
baseline, so a large suite does not cost a rollout per task.

**Its own seed per task.** The sampled tasks run at different seeds. One task's baseline and
its fault probes still share a seed, because a counterfactual across two seeds measures the
seed.

**A run with a replay plan attached.** If you declare `supports_replay`, every sampled task
is run a second time with a plan of recorded responses, and the four `replay_*` checks read
the mask on that run. This is not a corner case. Replay is where the counterfactual probe
buys most of its trials: every span before the divergence point comes back from the
recording, so most probe rollouts go down that path and almost none go down the plain one.
An adapter whose provenance is exact on a plain rollout and rotated under replay is honest
on the runs nobody reads and lying on the runs the gradient is built from.
`replay_reused_recorded_responses` is advisory and reports how much of the plan you actually
used; nothing outside your adapter can force you to use any of it.

**A substitution, not only an ablation.** `segments_re_render_after_a_substitution` replaces
one component's text with a block of vocabulary that appears nowhere in the harness and
reads the mask again. Ablation is the one edit that asks a mask for nothing, because the
bytes it would have to relabel are gone; substitution is what the prober leans on for
rule-out and what every `faultgen` mutator writes. An adapter honest about ablation and
rotated about substitution passed everything else in this file.

### Know its limits

Every hole below is one somebody has actually written an adapter for. The ones that still
pass are kept as fixtures in `tests/env/test_conformance.py` that assert they pass.

**The prompt is yours too.** Both halves of every byte comparison come from you: the
segments and the `request["prompt"]` they index. An adapter that reports a prompt rebuilt
from its own mask is consistent with itself and passes all 20. That is the other reason to
put the exact rendered text in `span.request["prompt"]` rather than a reconstruction.
Closing it needs the prompt to arrive from somewhere the adapter does not control, which the
`Environment` protocol does not currently offer. Fixture:
`ReconstructedPromptEnvironment`, and it passes.

**The sample is predictable.** Sampling by coverage moved where the check looks. It did not
make where it looks unknown. The sampler is deterministic and it runs on your own rollouts,
so an adapter can compute its own sample and be honest on exactly those three tasks at
exactly those three seeds while rotating every label on the other five. Fixture:
`SampleAwareLiar`, and it passes. Passing a different `--tasks` or a different base seed
moves the sample, which is a mitigation a person can apply and a default cannot: an init
whose result changes run to run is not one anybody can put in CI. `SeedSelectiveLiar` is the
narrow version of the same thing, honest at one seed, and that one fails.

**The check runs once, at the start, and it is cheap.** Sampling varies *which* run the
check looks at. It does not vary *when*. The check is the first thing that runs and it
spends 18 rollouts at `--tasks 3` and 41 across the whole eight-task mock suite, while the
campaign after it spends thousands. So an adapter whose mask is exact while it is cold and
rotated once it is warm gets a clean report and then lies for the entire run. Fixture:
`WarmupHonestLiar`, and it passes at every task count, because raising `--tasks` buys tens of
rollouts and the grace only has to be larger than that. Moving the base seed does not help
either, since a call count does not depend on the seed. This is not a contrived shape: a
renderer that builds an exact mask cold and switches to a cached or templated fast path once
warm is this adapter, written by someone with no intent to deceive. Closing it needs the
check to run again partway through a campaign, which nothing here does today. If you have a
warm path, exercise it before you run `init`.

**A kind the sample never reaches is a kind nobody checked.** `SpanKindSelectiveLiar` is
exact on model calls and rotated on tool calls. It fails on the mock suite because the
sample reaches tool spans. On a suite where it does not, it comes back honest, and that is
not hypothetical: airline-004 and airline-007 are both prose-only, and a suite whose tasks
are all prose gives this adapter a clean report. The same goes for any span kind, component
or code path your sample happens to miss. Raise `--tasks` if your suite is heterogeneous.

**Verbatim containment.** The omission check tests verbatim containment, so a renderer that
reflows, templates, or summarizes the text it was handed can still drop a component and
pass. That is the same resolution limit `segments_carry_their_component_text` has in the
other direction, which is why that one condemns a summarizing renderer rather than trying to
grade it: it cannot tell a renderer that summarizes a component from one that mislabels it,
so it fails both.

**Mass has a ceiling and no floor.** `bytes_are_charged_once` is an upper bound on mass and
nothing else. Nothing in the file puts a lower bound on it. What actually stops a mask that
names every component and charges each one a single byte is
`segments_carry_their_component_text`, which reads those bytes and reports that 0% of the
component is in them. Mass accounting never sees it.

**One component per substitution.** The substitution probe replaces the component the fault
already picked, which is the heaviest one whose ablation moved the verdict. An adapter that
re-renders honestly for that component and not for others is not something the probe would
separate.

```
uv run pytest tests/env/test_conformance.py -q
```

## The cheap path is not the valuable path

`harnessgrad.env.proxy` records an existing agent through a LiteLLM callback with no code
change to the agent. It sees requests and responses, so it can rebuild the shape of a run.
It cannot see which component authored which bytes, because that only exists inside your
renderer. Traces recorded this way carry no provenance and the honesty check reports
`degraded`. Use it to get started, not to get a gradient.
