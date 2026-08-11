"""Failure signatures, text clustering, the upper ontology, and the consensus gate.

Typical use: `observe_all` a batch of failed episodes, `cluster_failures` them,
`consensus_gate` the result, and hand the admitted clusters to attribution. Only
a gated cluster can reach `emit_gradient`.
"""

from harnessgrad.cluster.consensus import (
    ConsensusReport,
    RejectedCluster,
    SupportAccounting,
    SupportedCluster,
    accounting,
    consensus_gate,
    emit_gradient,
)
from harnessgrad.cluster.embed import (
    DEFAULT_DIM,
    Embedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    cosine,
    tokenize,
)
from harnessgrad.cluster.ontology import (
    DEFAULT_RULES,
    DEFAULT_TAXONOMY,
    Classification,
    OntologyRule,
    Taxonomy,
)
from harnessgrad.cluster.partition import (
    ACE_COSINE_THRESHOLD,
    HDBSCANClusterer,
    TextClusterer,
    ThresholdClusterer,
    cluster_failures,
    leaf_label,
)
from harnessgrad.cluster.signature import (
    FailureObservation,
    TerminalSpanResolver,
    default_terminal_span,
    identity_check_name,
    observe,
    observe_all,
    primary_failing_check,
    signature_of,
    strip_step_prefix,
)

__all__ = [
    "ACE_COSINE_THRESHOLD",
    "DEFAULT_DIM",
    "DEFAULT_RULES",
    "DEFAULT_TAXONOMY",
    "Classification",
    "ConsensusReport",
    "Embedder",
    "FailureObservation",
    "HDBSCANClusterer",
    "HashingEmbedder",
    "OntologyRule",
    "RejectedCluster",
    "SentenceTransformerEmbedder",
    "SupportAccounting",
    "SupportedCluster",
    "Taxonomy",
    "TerminalSpanResolver",
    "TextClusterer",
    "ThresholdClusterer",
    "accounting",
    "cluster_failures",
    "consensus_gate",
    "cosine",
    "default_terminal_span",
    "emit_gradient",
    "identity_check_name",
    "leaf_label",
    "observe",
    "observe_all",
    "primary_failing_check",
    "signature_of",
    "strip_step_prefix",
    "tokenize",
]
