# Harness directory layout

A harness is a directory inside a git repo. This file documents the shape of
that directory. It is a public contract: anything that reads or writes a harness
relies on it, so change it deliberately.

```
airline/
  harness.json                              manifest, at the harness root
  components/
    system_rules/core.md
    system_rules/escalation.md
    router/intent.md
    tool_description/lookup_reservation.md
    tool_schema/lookup_reservation.md
    tool_impl/lookup_reservation.py
    middleware/redact_pii.md
  immutable/
    verifier.py
    invariants.md
```

The harness root does not have to be the repo root. If it is a subdirectory,
every path below is still relative to the harness root and the git plumbing
prefixes it for you.

## Components

One file, one component. Kind comes from the directory name and must be a
`ComponentKind` value. Name is the file stem, so the extension is free: use
whatever an editor will highlight correctly. The id is `kind:name`.

```
components/<kind>/<name>.<ext>   ->   "<kind>:<name>"
```

Rules that are enforced, not suggested:

- A directory under a component root whose name is not a kind is an error. A
  typo should fail loudly rather than quietly dropping a component.
- Two files with the same stem under one kind is an error, since they would
  claim the same id.
- Nesting deeper than `<kind>/<name>` is an error.
- Loose files directly under a component root are ignored, so a README is fine.
- Dotfiles are ignored.

Multiple component roots are allowed; `component_roots` in the manifest defaults
to `["components"]`.

## Manifest

`harness.toml` or `harness.json` at the harness root. TOML wins if both exist.
Everything but `name` has a default.

```json
{
  "version": 1,
  "name": "airline",
  "component_roots": ["components"],
  "immutable_paths": ["immutable"],
  "defaults": { "max_tokens": 512 },
  "components": {
    "system_rules:core": {
      "invariants": ["provides:"],
      "max_tokens": 256
    },
    "middleware:redact_pii": { "mutable": false },
    "tool_schema:lookup_reservation": {
      "json_schema": { "type": "object", "required": ["name", "parameters"] }
    }
  }
}
```

A manifest entry adds a contract to a component the path convention already
found. It can also declare a component that lives off the convention, by giving
an explicit `path`; the kind still comes from the id, and a `kind` field that
contradicts the id is an error. Declaring a path that disagrees with where the
file actually is, or that does not exist, is an error.

Contract fields, all optional, layering over `defaults`:

| field | meaning |
|---|---|
| `signature` | the callable signature a `tool_impl` has to keep |
| `json_schema` | shallow shape check: parseable, right top-level type, required keys present |
| `invariants` | literal strings that must still appear in the text |
| `max_tokens` | budget, estimated as bytes over four |
| `mutable` | false means no patch may touch it |
| `writable_paths` | glob scope a patch may write, defaulting to the component's own file |

`invariants` are plain substrings on purpose. They are checked by Python, they
work on prose and on code, and nothing has to parse the component to enforce them.

## Immutable paths

`immutable_paths` lists globs the harness does not own: the verifier,
instrumentation, the ledger, the invariant suite. A pattern naming a directory
covers everything under it, so `immutable` and `immutable/**` mean the same
thing.

Two things follow. A component whose file falls under an immutable path is an
error at discovery time, so the parameter space cannot overlap the measurement
apparatus by accident. And `checksum_immutables()` hashes exactly these files,
which is what `verify_rollout` compares before and after a rollout to fail a
trial that edited its own grader.

## Versioning

A candidate id is a commit sha and rollback is a checkout. `apply` and
`with_intervention` build a new commit with git plumbing against a throwaway
index, so no working tree is touched and no harness is ever mutated in place.
New commits get a ref under `refs/harnessgrad/candidates/` so gc leaves them
alone. `materialize(dest)` checks a harness out into its own worktree when an
environment needs real files.
