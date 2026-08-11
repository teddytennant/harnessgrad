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
regression predictor on it, and `cli` wires the whole thing together. Dependencies run one
way: everything imports types, `attribute` and `predict` import `env`, and nothing imports
`cli`. This tree is M1, so it stops at attribution against injected faults. There is no
editor, no acceptance gate, and no search loop here.
