# HarnessGrad

A framework for training agent harnesses. The model is frozen. Everything around it (prompts, tool schemas, tool implementations, middleware, skills, sub-agents, memory policies, routing) is the trainable object.

Status: spec, pending approval. Nothing is built.

---

## 1. The bet

Every harness optimizer in the field guesses at blame by having an LLM read a trace. The measurements say that guess is close to worthless:

- **Who&When** benchmark: LLM attribution reaches 53.5% at agent level and **14.2% at step level**. The All-at-Once setting scores *below random*.
- **AHE** reports its evolve agent predicting its own fixes at 51.4% recall and its own **regressions at 11.1%**, against a 5.4% random baseline.

So the field's optimizers are running on a gradient estimator that is barely better than noise, and the one number that matters for safety (what did I just break?) is the worst one.

HarnessGrad's bet: **credit assignment should be measured, not inferred.** The correct gradient for a harness is a counterfactual. Replay a recorded failure with exactly one named component ablated, restored, substituted, or corrected mid-trajectory, and observe whether the outcome flips. That turns an opinion into a finite-difference derivative in component space with a confidence interval.

Nobody does this because it is expensive. So the actual engineering content of the framework is two things:

1. **Making probes cheap.** Divergence-anchored replay, an exact and free structural prior from context provenance, and an LLM demoted from oracle to importance sampler over which probes to buy.
2. **Making probes compound.** Every probe, every injected fault, and every accepted or rejected trial writes a causally-labeled record into a persistent ledger. That ledger trains a calibrated regression predictor, which then fills in the at-risk list that agents demonstrably cannot fill in themselves, and scopes evaluation so the loop stops paying for full suite sweeps.

The search loop is deliberately **not** the contribution. It is delegated to `gepa`. The contribution is a gradient estimator that gets measurably better with use, and that can be evaluated on its own terms against Who&When and injected faults, independently of whether the optimization it feeds ever wins.

---

## 2. What the field has established

Eight parallel research agents surveyed the prompt/context layer, textual-gradient methods, harness-code evolution, workflow search, eval infrastructure, trace observability, failure modes, and the Python stack. The load-bearing findings:

**Reflective evolution works and is cheap.** GEPA beats MIPROv2 by up to 11.1 points and beats GRPO with 35x fewer rollouts (678 rollouts vs 24,000 on IFBench). The mechanism that matters is not the search, it is that natural-language feedback carries far more signal per rollout than a scalar reward.

**Deterministic merges beat LLM rewrites.** ACE's central result is that an LLM proposes a typed delta and *plain Python applies it*. Full-context LLM rewrites cause "context collapse." The shipped ACE repo left UPDATE/MERGE/DELETE as TODOs; only ADD is implemented.

**The prompt is the worst place to optimize.** AHE's ablation: tools +5.6pp, memory +3.3pp, middleware +2.2pp, and system prompt alone **-2.3pp**. Prompt-layer optimizers are working the least productive surface.

**Attribution is the bottleneck, not proposal quality.** Who&When and the AHE regression-recall number both point at the same hole. Every system in the survey proposes edits competently and assigns blame badly.

**Textual backprop degrades with depth.** Effective update rate collapses from 36% to 5% as chains deepen. Semantic backprop's correction (condition on sibling predecessors, not just the downstream error) is the fix, and it is cheap to adopt.

**Aggregate scores hide regressions.** AHE's evolved harness was worse on hard tasks while better on average. HARBOR found two integration bugs that were completely invisible at pass-rate level, caught only by per-component fire counters.

**Stateful components get systematically deleted.** HARBOR: memory, caches, and experience libraries are under-credited because they are empty early, so a naive gate reliably removes exactly the components with the best asymptotic payoff.

**The honest negative result.** One 2026 study measured harness evolution delivering **+0.6 points held-out**, and losing to matched-budget test-time scaling: 67.4 vs 72.3 for parallel sampling, 75.8 vs 84.3 for sequential refinement. This is the single most important number in the survey and Section 8 addresses it directly.

### Where all three independent designs converged

Three architectures were generated under deliberately different priors (interface-first, gradient-first, data-first). These abstractions appeared in all three without coordination, which is the strongest signal available that they are right:

- Harness as a typed, git-backed tree of individually addressable components. Candidate id is a commit sha; rollback is a checkout.
- Near-identical component taxonomy, all three extending AHE's seven with `router`, and two of three adding `meta` so the optimizer's own prompts are trainable.
- A span-level component mask as a free, exact attribution prior. All three explicitly framed it as the harness analogue of verl's `response_mask`: only blame what was actually in the room.
- Counterfactual perturbation as the real gradient, with the LLM as importance sampler rather than judge. All three cited the 14.2% number as the reason.
- Typed delta ops proposed by an LLM, applied by deterministic Python.
- The trust region is a schema constraint, not a prompt request. All three independently answered Trace's open "we do not know how to define step size" question this way.
- Two-sided regression gate: accept iff train delta >= 0 AND held-out delta >= 0 AND max > 0, plus a per-slice non-regression floor.
- Verdict is a vector of named checks plus free text, never a bare float. The free text is the gradient carrier; the scalar only gates acceptance.
- The measurement apparatus lives outside the mutable parameter space. All three cited DGM's monitor-tampering as the concrete failure being designed against.
- Matched-budget test-time-scaling baselines as default-on report columns, not optional.
- Wrap `gepa` for search. Never reimplement Pareto selection or ancestor-disjoint merge.

---

## 3. Why this is a new project and not a PR

Two pieces **should** be PRs, and will be shipped as PRs:

1. **An intervention hook on `gepa`'s adapter protocol.** A way for an adapter to request "re-evaluate this batch with component X ablated" as a first-class operation with its own budget line. Small, well-scoped, benefits everyone.
2. **Replay-cache support on `verifiers` v1's Runtime.** It already records every intercepted model call. Adding a `ReplayPlan` parameter so a rollout can reuse recorded responses up to a divergence point is a PR that benefits every user of that library.
3. **Optional `owner_components` on Harbor's ATIF trace schema.** Costs the schema almost nothing and would let *any* optimizer do mask-based attribution. Send it regardless of whether HarnessGrad ships.

What cannot be a PR:

**GEPA has no execution graph.** Its candidate is a flat `dict[str, str]` it deliberately never interprets, and its reflective dataset is `{Inputs, Generated Outputs, Feedback}`. There is nowhere to put a span-level mask, a divergence point, or a counterfactual flip. Adding component kinds, contracts, causal probes, and a cross-run ledger would mean replacing GEPA's core abstraction, and it would be wrong to do. Its genericity is why it is good.

**DSPy is a compiler for programs it defines.** The entire weight vector is `Signature.instructions` plus `demos`. Tool implementations, middleware, memory eviction policies, and sub-agent topology are not representable as parameters at all. MIPROv2's Optuna stage selects among instruction candidates generated once up front, so it structurally cannot author a targeted fix for a failure discovered at trial 40.

**Meta-Harness's credit assignment is a single scalar on a whole candidate**, which is precisely the layer being replaced. Everything here sits *under* its proposer. Forking means inheriting two domain-specific reference implementations in exchange for a 40-line Pareto function that is faster to rewrite than to inherit.

**AHE's Agent Debugger is not open source** by stated company policy, so the component that matters most is not forkable. Its change-manifest schema is excellent and is ported directly, with attribution.

The one-line version: `gepa` is the right search layer, `verifiers` is the right rollout layer, AHE has the right edit contract, and none of them has a gradient. HarnessGrad is the gradient, plus the ledger that makes it improve.

---

## 4. Core objects

Ten component kinds, one enum:

```python
class ComponentKind(StrEnum):
    SYSTEM_RULES = "system_rules"
    TOOL_DESCRIPTION = "tool_description"
    TOOL_SCHEMA = "tool_schema"
    TOOL_IMPL = "tool_impl"
    MIDDLEWARE = "middleware"
    SKILL = "skill"
    SUBAGENT = "subagent"
    MEMORY_POLICY = "memory_policy"
    ROUTER = "router"
    META = "meta"          # the optimizer's own prompts, trainable at M7
```

**Harness** is a git worktree. Every trainable thing is a named, typed, individually addressable file carrying a contract. Immutable components (instrumentation, verifier, ledger) live outside this tree by construction.

```python
@dataclass(frozen=True)
class Contract:
    signature: str | None
    json_schema: dict | None
    invariants: list[str]
    max_tokens: int
    mutable: bool = True
    writable_paths: list[str] = field(default_factory=list)

@dataclass(frozen=True)
class ComponentRef:
    id: str                  # "tool_description:lookup_reservation"
    kind: ComponentKind
    path: Path
    contract: Contract

class Harness:
    def components(self) -> dict[str, ComponentRef]: ...
    def read(self, cid: str) -> str: ...
    def apply(self, patch: ComponentPatch) -> "Harness": ...   # returns new git ref
    def git_ref(self) -> str: ...
    def checksum_immutables(self) -> dict[str, str]: ...
```

**Trace** is a list of spans in OTel shape. The load-bearing field is context provenance. A bare set of "components in scope" degrades to near-useless on `model_call` spans, where every prose component is nominally in the room, and those are exactly the failures that dominate (instruction ignored, wrong tool selected, premature finalization). So the mask is a byte-range map instead:

```python
@dataclass(frozen=True)
class ContextSegment:
    start: int          # byte offset into the rendered prompt
    end: int
    component_id: str

@dataclass
class Span:
    span_id: str
    parent_id: str | None
    t: int
    kind: Literal["model_call", "tool_call", "middleware", "judge", "env", "memory"]
    provenance: list[ContextSegment]     # every byte traced to its component
    request: dict | None                 # exact rendered request, required for replay
    response: dict | None
    prefix_hash: str                     # replay cache key
    metrics: dict[str, float]

    def mass(self) -> dict[str, int]:
        """Bytes contributed per component. The prior weight over probe purchases."""
```

Provenance mass is what makes the prior informative. "This component occupied 340 bytes immediately preceding the malformed tool call" is a usable ranking signal; "these 12 components were present" is not.

**Verdict** is named checks plus free text, never a scalar:

```python
@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    severity: Literal["invariant", "task", "soft"]

@dataclass
class Verdict:
    reward: float
    objectives: dict[str, float]    # accuracy, tokens, latency_s, tool_calls, safety_violations
    checks: list[Check]
    feedback: str
    signature: str                  # HMAC, signed inside the verifier container
```

The HMAC is signed with a per-run key held only by the orchestrator. Any episode whose signature fails verification is quarantined. This is roughly thirty lines and it closes the fabricated-reward attack that no surveyed system defends against.

**Environment** is the only domain-specific surface. Three methods separate every domain from the entire framework:

```python
class Environment(Protocol):
    async def rollout(self, harness: Harness, task: Task, *, seed: int,
                      replay: ReplayPlan | None = None) -> Trace: ...
    async def verify(self, task: Task, trace: Trace) -> Verdict: ...
    def capabilities(self) -> EnvCapabilities: ...
```

`EnvCapabilities.supports_replay` is a declared capability with a reporting obligation attached: every `Attribution` records which method actually ran (structural, reflective, or causal), so a run on a non-replayable environment can never be mistaken for a causally-attributed one.

**Intervention** is the gradient primitive. Four kinds, all defined over component text and span injection. None of them parse code, which is a large part of why the framework is domain-general:

```python
@dataclass(frozen=True)
class Intervention:
    component_id: str
    kind: Literal["ablate", "restore", "substitute", "perturb"]
    payload: str | None = None    # replacement text, or corrective observation
    at_span: str | None = None    # for perturb
```

`perturb` is the highest-value probe. Injecting a corrective observation at the suspected failure span and replaying forward is literally Who&When's decisive-error definition, computed instead of judged. It is also late-divergence by construction, so it is the cheapest.

---

## 5. The gradient

Seven steps from a benchmark outcome to a justified edit.

**1. Structural prior (free).** Take spans on the causal path to the failing check. Weight candidate components by provenance mass. On a real harness this ranks ~40 components down to a working set of 3-10 at zero cost, and it is *exact* in one direction: a component contributing zero bytes provably could not have caused this span.

**2. Cluster (cheap).** Group failures by signature `(failing_check, terminal_span_kind, mask_signature)` plus HDBSCAN over embeddings of the verifier's free text. Assign each cluster a code from a fixed ~24-entry upper ontology (`tool.schema_ambiguous`, `context.needed_fact_evicted`, `plan.premature_finalization`, `claim.unsupported`, `delegation.context_loss`, ...) with per-domain discovered leaf clusters underneath. The two-level taxonomy is what lets flip records aggregate across domains, which is the whole premise of a compounding ledger. **Discard clusters with support < 3 distinct tasks.**

**3. Reflective ranking (one LLM call per cluster, not per task).** The diagnoser sees sibling-conditioned trace slices: when blaming a tool schema, it also sees the system rules and middleware that co-produced the failing call, because the true chain rule pins other predecessors at their current values. Output contract is a *ranked hypothesis list with confidences*, explicitly not a verdict.

**4. Counterfactual probe (expensive, decisive).** Run the top-k interventions, multiple seeds, Wilson CI on the flip rate, sequential stopping when the CI separates from zero. Cost is contained by divergence-anchored replay: reuse recorded responses up to the point the perturbed run diverges.

**5. Emit gradient.** Components whose CI excludes zero produce a `Gradient` carrying credit, CI, support set, sibling-conditioned evidence, and the **exonerated list** (components the diagnoser blamed and the probe cleared). The exonerations matter as much as the attributions: they are labeled negative data that calibrates the ranker, and they are the metric by which the whole engine is evaluated.

**6. Typed edit under a trust region.** A cheaper editor model receives the gradient, the component's current text, and its contract, and emits a typed `DeltaOp` list. Plain Python applies it. Bounds: one component, max ops, max token delta, contract must still validate; on failure, retry once with the validation error as feedback, then abandon. The directive contract forbids constant-only changes (Meta-Harness's measured most-common proposer failure) and forbids naming any individual task.

**7. Machine-predicted impact, then falsification.** The patch ships an AHE-style manifest, but `expected_fixes` and `at_risk_regressions` come from the calibrated `RegressionPredictor`, **not** from the agent that wrote the edit. That is the direct fix for the 11.1% number: stop asking the author to foresee what it breaks, and ask a model trained on thousands of measured `(component perturbation, task) -> flip` labels.

### Why this is a gradient and not a heuristic

It is a finite-difference derivative in component space. Perturb one coordinate, measure the change in the objective, attribute with a confidence interval. Textual backprop's vanishing-update failure does not apply, because nothing propagates through a chain of LLM critiques. The provenance map localizes exactly and the probe measures directly.

### The cold start

`FaultInjector` manufactures causally-correct labels with zero LLM involvement: corrupt one component of a known-good harness, re-run, record the flip. Typed mutators per component kind (`TruncateDescription`, `DropRequiredSchemaField`, `LoosenTypeConstraint`, `DeleteRule`, `InvertConfigBool`, `ShrinkMemoryK`, `DegradeToolOutput`, `MisorderInstructions`, `StripErrorMessage`). None parse code. This is the only credible bootstrap for a supervised attribution model, and it is why M1 can validate the thesis before any search code exists.

**Known distribution shift, stated up front:** the predictor is cold-started on *damage* and applied to *repair*. A model well-calibrated on "what breaks when I truncate a description" may be useless on "what breaks when I add an enum." Mitigation is to report injection-trained and trial-trained calibration separately, and to **ship the predictor disabled by default** until its calibration report shows negative regret versus no screening. Every prediction is logged whether or not it gates.

---

## 6. The training loop

Setup: split the suite four ways, fit the predictor from a fault-injection sweep, record the seed harness baseline with N seeds and per-task CIs.

**Stage 0, before anything: suite sensitivity check.** Evaluate a known-good harness and a deliberately degraded one (system rules stripped, tool descriptions blanked). If the suite cannot separate them beyond noise, abort with "this suite does not discriminate harness quality." Two evaluations, and it catches the benchmark-insensitivity problem before a month is spent.

Per iteration:

1. **Rollout** a train minibatch under the current candidate. Persist traces and verdicts.
2. **Cluster** failures. If no cluster clears min support, sample a larger batch rather than proposing anything. The loop is allowed to spend budget on measurement instead of edits.
3. **Rank** hypotheses, one diagnoser call per cluster.
4. **Probe** top-k, cheapest-divergence-first, within the iteration's probe budget.
5. **Gradient** only for components whose CI excludes zero. Rank clusters by credit x support.
6. **Edit** one component via typed ops, deterministic apply, contract validation.
7. **Predict** expected fixes and at-risk regressions into the manifest, written *before* evaluation.
8. **Tiered evaluation.** Stage 0: contract validation plus a 3-task smoke run, seconds. Stage 1: predicted fixes, at-risk set, and a **fixed random anchor set**. The anchor set is non-negotiable, because it is what stops the predictor being gamed into predicting nothing at risk, and it supplies unbiased records for retraining. Stage 2: full held-in, N seeds. Stage 3: dev, only for candidates clearing stage 2. Test is never run inside the loop.
9. **Accept** only if all hold: two-sided gate; chance constraint (lower credible bound must not regress the incumbent by more than delta); zero regressions on the invariant suite, no Pareto tradeoff permitted; memorization and paraphrase guards pass; McNemar on paired per-task outcomes. Rejected candidates are still archived, because a rejection is training data.
10. **Verify and backfill.** Score the manifest against measured deltas into keep/partial/revert. Emit flip records. Retrain the predictor every K iterations and log its calibration as a first-class curve alongside task accuracy.

**Statistics.** Common random numbers on identical (instance, seed) lists, paired cluster bootstrap, and mSPRT sequential testing. CRN pairing is the largest available power win on small suites and it is nearly free.

**Stopping.** Noise-aware convergence (top-3 archive mean against propagated standard error, five consecutive rounds inside the interval), plus two conditions specific to this design: stop if the generalization gap exceeds threshold for three consecutive accepted edits (memorization onset), and stop if the predictor's AUC on fresh anchor flips degrades below its cold-start value (the loop has drifted off its own model of the system).

**Budget is three separate currencies:** rollout spend, probe spend, and proposer spend. Probes are this design's distinctive cost and must be visible on their own line.

---

## 7. Not getting fooled

**Four-way split, physically enforced.** Train (the only pool the diagnoser and editor ever see), probe-anchor (frozen, regression detection only), dev (the accept gate), test (private). Test lives in a separate content-addressed root at mode 0700 under a different uid, and `harnessgrad gate --audit` proves non-leakage from mount configuration rather than from code review.

**Consensus gate.** No edit may be proposed against a cluster with support < 3 distinct tasks. Support size is carried in the `Gradient` type itself, which makes "hardcode the answer to task 47" structurally unrepresentable rather than discouraged by a prompt. This is the direct structural defense against the measured failure mode where fixes take the form of task-specific facts embedded in the prompt.

**Memorization detector.** TF-IDF specificity of the diff's n-grams against the train corpus versus a background corpus, rejecting any n-gram that is train-specific and appears in <= 2 tasks. Plus paraphrase invariance: re-run a sample of the cluster's tasks with paraphrased instructions, and reject if the gain drops by more than half. Both operate on text, so both are domain-general.

**Frozen monotonic regression set.** Every instance any accepted edit has ever fixed is pinned forever and re-run on every accept. This composes with the anchor pool: the anchor set is an unbiased sample, the regression set is accumulated memory of what already works.

**Cross-model gate.** Re-evaluate every accepted edit on a second cheaper frozen model over a ~40-instance subset. Accept but tag `model_specific=True` and exclude from the exportable ledger. This turns the field's biggest unanswered question (does a trained harness survive a model upgrade?) into a routine column instead of a separate study.

**Reward hacking.** The verifier, instrumentation, ledger, and invariant suite live in a separate worktree; the rollout runtime mounts the harness rw and everything else ro, and immutable components are checksummed before and after each rollout. Invariant suite *contents* are never rendered into any proposer prompt, only pass/fail counts. An adversarial pool of shortcut-detecting tasks runs in every stage-1 eval. For LLM-graded domains, the rubric is held outside the harness tree and 5% of judgments are periodically re-judged by a stronger model to measure drift.

**Silent components.** Every component emits a fire counter. A component firing zero times across a sweep is flagged, because HARBOR found two integration bugs that pass-rate never showed.

**Cold-start correction.** Observed reward for stateful components is modeled as a warmth-weighted mixture and inverted before the accept gate, so the loop does not delete memory policies for being empty early.

**Adapter honesty check.** `harnessgrad init` injects a known single-component fault and asserts the adapter's provenance actually narrows. An adapter that reports everything in scope for every span fails loudly instead of silently degrading every downstream gradient to whole-harness credit.

**Matched-budget baselines, default-on.** `harnessgrad report` refuses to emit a result without parallel-sampling and sequential-refinement arms at equal token spend. The report shape is mandatory: dev score, test score, generalization gap in bold, TTS control arm adjacent, transfer delta, proposer fix/regression precision and recall, per-slice deltas including regressions, and cost split by currency. A missing field renders the report *incomplete* rather than silently omitted.

---

## 8. Honest risks

**Replay fidelity is load-bearing and may not hold.** Agent trajectories are chaotic. Change one tool description and the run may diverge at step 2, so the cache buys nothing *and* the counterfactual is measuring a different trajectory. If probe cost stays near 1.0 rollouts, the causal layer is 10-50x more expensive than the reflective layer it replaces, and at HARBOR's measured ~2h and ~1.5M tokens per 89-task sweep the loop is unaffordable.

This is why M2 is a *measurement* milestone with a stated kill criterion. Expected shape from first principles: memory, compaction, and middleware interventions diverge late (cheap, high fidelity); system-prompt and tool-schema interventions diverge at step 1 (no savings, full re-run required). Mitigation is a two-tier prober. If it fails outright, the design degrades to fault-injection-trained regression prediction, which needs no replay at all and still attacks the 11.1% problem. That is a real but much smaller product, and we would know by week 3.

**Harness training may simply not beat test-time scaling.** The +0.6 held-out result is real and it is the background risk under all of this. The response is to make it measurable rather than hideable, and to bet that the reason prior systems lost is precisely the credit-assignment failure being targeted here. If M4 shows no held-out gain even with working attribution, the correct output is a negative result plus the attribution benchmark, which is still a genuine contribution and is publishable on its own.

**Adoption.** The rollout substrate is a pre-1.0 rewrite that moves fast, so pin an exact version and vendor the runtime protocol behind `harnessgrad.env`. The zero-code on-ramp is a LiteLLM recording proxy: point any existing agent at a base_url and get traces with no code change. This is honest only if paired with an explicit warning that *full attribution requires the provenance-emitting renderer*. The cheap path and the valuable path are not the same path, and the docs must say so.

---

## 9. Stack

Python 3.12+, `uv`, `ruff`, `pytest`.

| Layer | Choice | Why |
|---|---|---|
| Contracts | pydantic v2 | Spans, verdicts, delta ops, and manifests are LLM-authored. They must fail loudly, not half-apply. |
| Rollout | `verifiers` v1 | Its Taskset/Harness/Runtime split is exactly the needed decomposition, it ships a Harbor adapter (~100 benchmarks free), and its model-interception layer already records the request/response pairs replay needs. Pin exactly; vendor the protocol. |
| Second backend | `inspect_ai` (M6) | Its agent bridge instruments any SDK-based agent, and its epoch reducers and clustered stderr are the right statistics layer for reliability-under-repetition. |
| Search | `gepa` 0.1.4 | One adapter buys Pareto selection, ancestor-aware merge, budget accounting, checkpoint/resume. Do not rebuild. |
| Archive | `openevolve` ProgramDatabase | Island MAP-Elites with documented bug fixes we would otherwise rediscover. Avoid its dead third cascade threshold and its silently-ignored dict feature bins. |
| Ledger | duckdb + pyarrow | Columnar Parquet for spans, SQL for flip queries, two database files for the public/private split. No server. |
| Tracing | opentelemetry-sdk | Emit OTel spans so existing deployments can be ingested rather than re-collected. |
| Predictor | lightgbm + sklearn | A few thousand tabular records with mixed features, needing calibrated probabilities and readable feature importances. A neural model is unjustifiable at this scale and would obscure why a task was flagged. |
| Clustering | hdbscan + numpy in core; sentence-transformers behind an `[embed]` extra | Same 0.90 cosine threshold both ACE implementations use. `sentence-transformers` drags in torch and CUDA (~700MB), so it does not belong in a core install. The embedder is injectable, tests use a deterministic fake, and a real deployment opts in. |
| Statistics | scipy + statsmodels | Wilson intervals, McNemar, paired bootstrap. Acceptance is a statistical decision and must be implemented as one. |
| Optimizer LLM calls | litellm | The expensive-diagnoser / cheap-editor split becomes a config change, and no provider is hardcoded. |
| Versioning | git via subprocess | A candidate id is a commit sha. No bespoke versioning layer. |

No torch in core.

### Packages

```
harnessgrad/
  harness/    components, contracts, git worktrees, patch application
  trace/      span schema, OTel export, provenance instrumentation, slicing
  ledger/     duckdb + parquet store, private partition, immutability guard
  env/        Environment protocol, ReplayPlan, verifiers backend, task adapters
  attribute/  structural, reflective ranker, counterfactual prober, Wilson CIs
  cluster/    failure signatures, HDBSCAN, upper ontology, consensus gating
  gradient/   Gradient type, evidence assembly, directive contract
  edit/       typed delta ops, deterministic applier, contract validator
  predict/    RegressionPredictor, calibration report
  predict/faultgen/   typed mutators, corrupted-harness sweeps
  select/     GEPAAdapter, Pareto archive, acceptance criteria, warmth correction
  guard/      memorization, invariants, adversarial pool, judge drift, silent components
  manifest/   change manifest, verification, rollback
  report/     matched-budget baselines, paired stats, attribution benchmark
  cli/        faultgen | attribute | probe | calibrate | train | eval | report | init | gate
```

---

## 10. Docs

The README and docs get written to sound human. Not AI slop. No em dashes. Not a whole lot: as simple and short as possible but not simpler.

Concretely, the README covers what it is, how to install it, how to run it, and a short section on how it works. That is all. No badge row, no feature bullets, no emoji headers, no Contributing or Acknowledgements boilerplate.

Docstrings and comments are held to the same bar: explain the non-obvious, skip restating the signature.

This instruction gets passed verbatim into any agent that writes prose during implementation, because agents default to verbose technical writing unless told otherwise.

---

## 11. Milestones

**M1 (2-3 weeks). Attribution against ground truth, no search loop at all.** Take a working non-coding agent (tau2-bench airline), inject 200 single-component faults, run the suite, and show the engine recovers the injected component. Deliverable is one confusion matrix and one table: structural-only vs reflective-only vs full causal probe, at component and step level, directly comparable to Who&When's 53.5% / 14.2%. This tests the entire thesis against synthetic ground truth before a line of search code exists.

**M2. Divergence-anchored replay, as a measurement.** Deliver the empirical divergence-point distribution per intervention kind per domain *first*, then the cache. Target: probe cost <= 0.3x a fresh rollout for late-divergence kinds. **Kill criterion: if that target misses, the cost story is dead and we say so in week 3, not month 6.**

**M3. RegressionPredictor.** Train on M1 and M2 records. Report AUC, Brier, reliability curve, recall@k on held-out injected faults, and injection-trained versus trial-trained calibration separately. Target: beat 11.1% regression recall by a large margin and quantify the evaluation savings. Ships disabled by default until it shows negative regret.

**M4. Closed loop.** Gradient through typed edit through tiered eval through two-sided acceptance through the GEPA-driven archive. First end-to-end runs on tau2-bench airline **and** Terminal-Bench 2.0, reported side by side with matched-budget baselines in the same table.

**M5. Guards.** Memorization detector, invariant suite, adversarial pool, judge-drift monitor, silent-component detector, physically enforced private partition. Deliverable is a generalization-gap table for every M4 run. Publishing the gap honestly is the point.

**M6. Breadth and transfer.** inspect_ai backend, a research-agent suite, a data-agent suite. Run a trained harness against a second frozen model and add drift detection for an expired harness.

**M7. Release the asset, upstream the plumbing.** Publish the causal flip dataset and the attribution benchmark as a public artifact, which is labeled data nobody currently has. Send the three PRs. Make `meta` components trainable by the same loop.

Domain ordering is deliberate: **support, research, and data agents come before coding agents**, so the abstractions never calcify around shells, repos, and diffs.

---

## 12. Open questions

1. ~~**Name.**~~ Settled: **harnessgrad**. Gradients for harnesses, in the lineage of TextGrad in the same research area, following the standard domain-plus-mechanism compound. `grad` is the claim rather than decoration, since computing a real finite-difference derivative in component space is the differentiator. Bare `harness` is unavailable and collides with a large CI/CD company; `ablate` was taken on PyPI by an unrelated experiment-reporting package. The intervention *kind* is still called `ablate`, which is correct usage.
2. ~~**Scope of the first pass.**~~ Settled: **M1 only.** Everything after it is contingent on what M1 and M2 measure.
3. **License.** MIT, given every dependency is MIT or Apache-2.0.
4. ~~**Public or private?**~~ Settled: **public from the start.**

### Still open

- **M1 needs a real agent, a real suite, and real API spend.** The framework can be built and tested end to end against a deterministic mock environment, which is what the first implementation pass does. Running the actual 200-fault campaign against tau2-bench airline is a separate step that costs money and needs credentials. The code will be ready for it; the run is a decision.
