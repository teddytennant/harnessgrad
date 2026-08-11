"""Grouping failures into clusters.

Two levels, in order. First an exact partition by signature and domain, which
is free and is the part that carries most of the discrimination. Then HDBSCAN
over embeddings of the verifier's free text inside each group, which is what
separates two different stories that happen to break the same check.

Numpy and hdbscan are imported inside `HDBSCANClusterer.fit_predict`, not at
module import. The threshold clusterer is pure Python, so the package works on
a core install that cannot load a native wheel.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol, runtime_checkable

from harnessgrad.cluster.embed import Embedder, HashingEmbedder, cosine
from harnessgrad.cluster.ontology import DEFAULT_TAXONOMY, Taxonomy
from harnessgrad.cluster.signature import FailureObservation
from harnessgrad.types import ClusterSignature, FailureCluster

__all__ = [
    "ACE_COSINE_THRESHOLD",
    "HDBSCANClusterer",
    "TextClusterer",
    "ThresholdClusterer",
    "cluster_failures",
    "leaf_label",
    "normalized_feedback",
]

# Both ACE implementations dedupe at this cosine. Reused rather than retuned.
ACE_COSINE_THRESHOLD = 0.90

_SLUG = re.compile(r"[^a-z0-9]+")
_DIGITS = re.compile(r"\d+")


def normalized_feedback(obs: FailureObservation) -> str:
    """Feedback with the instance filed off: task id and numbers masked.

    Verifier free text names the instance it is complaining about, and step
    counters move with position. Embedding the raw string clusters by task
    rather than by failure shape, which is exactly backwards for a gate that
    needs three distinct tasks to agree.
    """
    text = obs.feedback
    if obs.task_id:
        text = text.replace(obs.task_id, "<task>")
    return _DIGITS.sub("<n>", text)


@runtime_checkable
class TextClusterer(Protocol):
    """Vectors in, one label per vector out. Negative labels mean noise."""

    def fit_predict(self, vectors: Sequence[Sequence[float]]) -> list[int]: ...


def _relabel_by_first_seen(labels: Sequence[int]) -> list[int]:
    """Stable label ids, so a cluster's identity does not depend on the backend."""
    mapping: dict[int, int] = {}
    out: list[int] = []
    for label in labels:
        if label not in mapping:
            mapping[label] = len(mapping)
        out.append(mapping[label])
    return out


class ThresholdClusterer:
    """Single-link agglomeration at a cosine threshold.

    Deterministic, dependency free, and the default. It is also the fallback
    HDBSCAN uses to place its noise points, so the two backends agree on what
    counts as near.
    """

    def __init__(self, threshold: float = ACE_COSINE_THRESHOLD) -> None:
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("threshold must be a cosine")
        self.threshold = threshold

    def fit_predict(self, vectors: Sequence[Sequence[float]]) -> list[int]:
        n = len(vectors)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(n):
            for j in range(i + 1, n):
                if cosine(vectors[i], vectors[j]) >= self.threshold:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[max(ri, rj)] = min(ri, rj)
        return _relabel_by_first_seen([find(i) for i in range(n)])


class HDBSCANClusterer:
    """HDBSCAN on L2 normalized vectors under euclidean distance.

    Euclidean on unit vectors is monotone in cosine, so this is cosine
    clustering without asking hdbscan for a metric it handles badly. Points it
    calls noise are attached to the nearest cluster if they are within
    `threshold`, and otherwise become singletons, because dropping a failure on
    the floor loses support the consensus gate is about to count.
    """

    def __init__(
        self,
        min_cluster_size: int = 2,
        *,
        min_samples: int | None = None,
        threshold: float = ACE_COSINE_THRESHOLD,
    ) -> None:
        if min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2")
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.threshold = threshold

    def fit_predict(self, vectors: Sequence[Sequence[float]]) -> list[int]:
        n = len(vectors)
        if n < self.min_cluster_size:
            return [0] * n

        from harnessgrad._native import load

        hdbscan = load("hdbscan")
        np = load("numpy")

        matrix = np.asarray(vectors, dtype=float)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.where(norms == 0.0, 1.0, norms)

        model = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric="euclidean",
            allow_single_cluster=True,
        )
        labels = [int(x) for x in model.fit_predict(matrix)]
        return _relabel_by_first_seen(self._place_noise(vectors, labels))

    def _place_noise(self, vectors: Sequence[Sequence[float]], labels: list[int]) -> list[int]:
        next_label = max(labels, default=-1) + 1
        settled = [i for i, lab in enumerate(labels) if lab >= 0]
        out = list(labels)
        for i, lab in enumerate(labels):
            if lab >= 0:
                continue
            best = -1
            best_sim = self.threshold
            for j in settled:
                sim = cosine(vectors[i], vectors[j])
                if sim >= best_sim:
                    best, best_sim = out[j], sim
            if best >= 0:
                out[i] = best
            else:
                out[i] = next_label
                next_label += 1
        return out


def _slugify(text: str) -> str:
    return _SLUG.sub("_", text.lower()).strip("_")[:48] or "unnamed"


def leaf_label(domain: str, signature: ClusterSignature, index: int) -> str:
    """Per-domain leaf name.

    Deliberately built from the domain, the span kind, the check, and the index
    of the discovered sub-cluster, and never from anything task specific. A leaf
    carrying a task id would smuggle exactly the memorization the consensus gate
    exists to block.
    """
    domain_part = _slugify(domain or "default")
    return (
        f"{domain_part}.{signature.terminal_span_kind}."
        f"{_slugify(signature.failing_check)}.{index:02d}"
    )


def _cluster_id(domain: str, signature: ClusterSignature, leaf: str) -> str:
    digest = hashlib.blake2b(f"{domain}|{signature.key}|{leaf}".encode(), digest_size=6)
    return f"cl_{digest.hexdigest()}"


def cluster_failures(
    observations: Iterable[FailureObservation],
    *,
    embedder: Embedder | None = None,
    clusterer: TextClusterer | None = None,
    taxonomy: Taxonomy | None = None,
    text_of: Callable[[FailureObservation], str] = normalized_feedback,
    max_feedback_samples: int = 5,
) -> list[FailureCluster]:
    """Failed episodes to labelled clusters, with support carried in the cluster.

    Task ids keep their duplicates so per-task counts survive into the ledger.
    `FailureCluster.support` counts distinct tasks, so ten seeds of one task is
    still support one.
    """
    embedder = embedder or HashingEmbedder()
    clusterer = clusterer or ThresholdClusterer()
    taxonomy = taxonomy or DEFAULT_TAXONOMY

    groups: dict[tuple[str, str], list[FailureObservation]] = {}
    signatures: dict[tuple[str, str], ClusterSignature] = {}
    for obs in observations:
        key = (obs.domain, obs.signature.key)
        groups.setdefault(key, []).append(obs)
        signatures[key] = obs.signature

    clusters: list[FailureCluster] = []
    for key, members in groups.items():
        domain, _ = key
        signature = signatures[key]
        vectors = embedder.embed([text_of(m) for m in members])
        labels = clusterer.fit_predict(vectors)
        if len(labels) != len(members):
            raise ValueError("clusterer returned the wrong number of labels")

        leaves: dict[int, list[FailureObservation]] = {}
        for label, member in zip(labels, members, strict=True):
            leaves.setdefault(label, []).append(member)

        for index, label in enumerate(sorted(leaves)):
            bucket = leaves[label]
            leaf = leaf_label(domain, signature, index)
            mass: dict[str, int] = {}
            for member in bucket:
                for cid, n in member.mass.items():
                    mass[cid] = mass.get(cid, 0) + n
            code = taxonomy.assign(signature, (m.feedback for m in bucket)).code
            clusters.append(
                FailureCluster(
                    id=_cluster_id(domain, signature, leaf),
                    code=code,
                    leaf=leaf,
                    signature=signature,
                    task_ids=[m.task_id for m in bucket],
                    trace_ids=[m.trace_id for m in bucket],
                    mass=mass,
                    feedback_samples=[m.feedback for m in bucket[:max_feedback_samples]],
                )
            )
    return clusters
