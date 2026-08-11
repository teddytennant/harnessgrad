# harnessgrad

The model is frozen. Everything around it (prompts, tool schemas, tool implementations,
middleware, skills, sub-agents, memory policies, routing) is the trainable object.
harnessgrad measures which of those components caused a failure, instead of asking an
LLM to guess.

See SPEC.md for the full design. This tree is M1: the attribution engine and the
ground-truth fault injection that validates it. There is no search loop yet.

## Install

```
uv sync
```

Core install carries no torch. Real sentence embeddings are an opt-in extra:

```
uv sync --extra embed
```

## Run

```
uv run pytest
```
