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

That injects a known single-component fault, runs 14 named checks, and prints each one with
its state. `degraded` means you did not claim provenance, which is honest. `dishonest` fails
the command. Run it without `--adapter` to see the same 14 pass against the shipped mock.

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

### Know its limits

Both halves of every byte comparison come from you: the segments and the
`request["prompt"]` they index. An adapter that reports a prompt rebuilt from its own mask
is consistent with itself and passes all 14. That is the other reason to put the exact
rendered text in `span.request["prompt"]` rather than a reconstruction. Closing it needs the
prompt to arrive from somewhere the adapter does not control, which the `Environment`
protocol does not currently offer.

The omission check tests verbatim containment, so a renderer that reflows, templates, or
summarizes the text it was handed can still drop a component and pass. That is the same
resolution limit `segments_carry_their_component_text` has in the other direction, which is
why that one condemns a summarizing renderer rather than trying to grade it: it cannot tell
a renderer that summarizes a component from one that mislabels it, so it fails both.

`bytes_are_charged_once` is an upper bound on mass and nothing else. Nothing in the file
puts a lower bound on it. What actually stops a mask that names every component and charges
each one a single byte is `segments_carry_their_component_text`, which reads those bytes and
reports that 0% of the component is in them. Mass accounting never sees it.

`tests/env/test_conformance.py` keeps one adapter per failure mode above as a permanent
fixture, including the reconstructed-prompt one that passes every check. The floor is
written down rather than assumed away.

```
uv run pytest tests/env/test_conformance.py -q
```

## The cheap path is not the valuable path

`harnessgrad.env.proxy` records an existing agent through a LiteLLM callback with no code
change to the agent. It sees requests and responses, so it can rebuild the shape of a run.
It cannot see which component authored which bytes, because that only exists inside your
renderer. Traces recorded this way carry no provenance and the honesty check reports
`degraded`. Use it to get started, not to get a gradient.
