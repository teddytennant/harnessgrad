"""Traces, provenance instrumentation, slicing, replay keys, and OTel transport.

The renderer is the part everything else leans on. If the byte ranges it emits
are wrong then the structural prior is wrong, the slice hands the diagnoser the
wrong context, and every probe bought downstream is aimed at the wrong component.
"""

from harnessgrad.trace.mass import (
    MassRank,
    never_in_scope,
    rank_by_mass,
    rank_trace_by_mass,
)
from harnessgrad.trace.otel import (
    ATTR,
    OtelIngestError,
    export_spans,
    from_otel,
    to_readable_spans,
)
from harnessgrad.trace.prefix import (
    CHAINED_KINDS,
    PrefixChain,
    chained_spans,
    divergence_point,
    extend_prefix,
    replay_plan_from_trace,
    seed_prefix,
    verify_prefix_chain,
)
from harnessgrad.trace.render import (
    UNATTRIBUTED_ID,
    PromptBuilder,
    ProvenanceError,
    RenderedPrompt,
    default_header,
    render_components,
    span_from_prompt,
)
from harnessgrad.trace.slicing import (
    SpanLocator,
    default_locator,
    slice_to,
    slice_to_span,
    slice_to_verdict,
    unattributed_bytes,
)

__all__ = [
    "ATTR",
    "CHAINED_KINDS",
    "UNATTRIBUTED_ID",
    "MassRank",
    "OtelIngestError",
    "PrefixChain",
    "PromptBuilder",
    "ProvenanceError",
    "RenderedPrompt",
    "SpanLocator",
    "chained_spans",
    "default_header",
    "default_locator",
    "divergence_point",
    "export_spans",
    "extend_prefix",
    "from_otel",
    "never_in_scope",
    "rank_by_mass",
    "rank_trace_by_mass",
    "render_components",
    "replay_plan_from_trace",
    "seed_prefix",
    "slice_to",
    "slice_to_span",
    "slice_to_verdict",
    "span_from_prompt",
    "to_readable_spans",
    "unattributed_bytes",
    "verify_prefix_chain",
]
