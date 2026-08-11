# Architecture

`harnessgrad/types.py` is the contract. Every package imports it and it imports nothing
back, so the shape of a span, a verdict, an intervention, and a flip record is decided in
exactly one place. Around it: `harness` owns the git worktree and the component table,
`trace` owns span emission, provenance instrumentation, and slicing, `env` owns the
Environment protocol, replay plans, and the deterministic mock that every other package
tests against, `cluster` turns verdicts into failure signatures and assigns each cluster a
code from the fixed upper ontology, `attribute` ranks components first by provenance mass,
then by a diagnoser call, then by counterfactual probe with a confidence interval,
`ledger` writes probes and flips to duckdb and parquet, `predict` and `predict/faultgen`
manufacture ground truth by damaging one component at a time and later train the
regression predictor on it, `report` scores the attribution engine against that ground
truth and is the M1 deliverable, and `cli` wires the whole thing together. Dependencies
run one way: everything imports types, `attribute` and `predict` import `env`, `report`
imports both, and nothing imports `cli`. This tree is M1, so it stops at attribution
against injected faults. There is no editor, no acceptance gate, and no search loop here.

Two things are deliberately shared rather than reimplemented, because they drifted while
the packages were built in parallel. `trace.slicing.slice_to_span` is the only slicer;
`attribute.structural` calls it and only narrows the mass to the causal path. And
`trace.render.render_components` is the only renderer; the mock environment uses it, so
the byte offsets every gradient rests on are produced by the code that ships rather than
by a lookalike.

Compiled dependencies (numpy, scipy, statsmodels, duckdb, pyarrow, hdbscan) are imported
through `harnessgrad._native`, which preloads the C++ runtime from nix-ld and retries.
That is a no-op on any host where the first import already worked.
