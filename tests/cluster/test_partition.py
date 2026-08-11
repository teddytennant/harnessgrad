import importlib.util
from collections.abc import Sequence

import pytest

from harnessgrad.cluster.embed import HashingEmbedder
from harnessgrad.cluster.partition import (
    HDBSCANClusterer,
    TextClusterer,
    ThresholdClusterer,
    cluster_failures,
    leaf_label,
    normalized_feedback,
)
from harnessgrad.cluster.signature import observe_all
from harnessgrad.env.mock import MockEnvironment, MockHarness
from harnessgrad.types import ClusterSignature, FailureCode, TaskSuite

from .conftest import ablated, episodes, observation

TOOL_STORY = "nothing in scope on the model_call provided 'select:lookup_reservation'"
POLICY_STORY = "the agent quoted a fare rule that no skill in scope actually states"


def test_threshold_clusterer_separates_two_stories() -> None:
    embedder = HashingEmbedder()
    texts = [TOOL_STORY, TOOL_STORY, POLICY_STORY, POLICY_STORY]
    labels = ThresholdClusterer().fit_predict(embedder.embed(texts))
    assert labels == [0, 0, 1, 1]


def test_threshold_clusterer_labels_start_at_zero_in_first_seen_order() -> None:
    vectors = HashingEmbedder().embed([POLICY_STORY, TOOL_STORY, TOOL_STORY])
    assert ThresholdClusterer().fit_predict(vectors) == [0, 1, 1]


def test_threshold_must_be_a_cosine() -> None:
    with pytest.raises(ValueError):
        ThresholdClusterer(threshold=1.5)


def test_normalized_feedback_masks_the_instance() -> None:
    obs = observation("airline-001", "Task airline-001 failed at step 1, 3 of 5 checks passed")
    assert normalized_feedback(obs) == "Task <task> failed at step <n>, <n> of <n> checks passed"


def test_leaf_label_never_carries_a_task_id() -> None:
    signature = ClusterSignature("step1:select:lookup_reservation", "model_call", "abc123")
    leaf = leaf_label("airline", signature, 0)
    assert leaf == "airline.model_call.step1_select_lookup_reservation.00"
    assert "airline-001" not in leaf


def test_one_signature_can_split_into_several_leaves() -> None:
    observations = [
        observation("t1", TOOL_STORY),
        observation("t2", TOOL_STORY),
        observation("t3", POLICY_STORY),
    ]
    clusters = cluster_failures(observations)
    assert len(clusters) == 2
    assert sorted(c.support for c in clusters) == [1, 2]
    assert len({c.leaf for c in clusters}) == 2
    assert len({c.id for c in clusters}) == 2


def test_different_signatures_never_share_a_cluster() -> None:
    observations = [
        observation("t1", TOOL_STORY, check="step1:select:lookup_reservation"),
        observation("t2", TOOL_STORY, check="step1:args:lookup_reservation"),
    ]
    assert len(cluster_failures(observations)) == 2


def test_domains_are_clustered_apart_but_share_an_upper_code() -> None:
    observations = [
        observation("a1", TOOL_STORY, domain="airline"),
        observation("t1", TOOL_STORY, domain="terminal"),
    ]
    clusters = cluster_failures(observations)
    assert len(clusters) == 2
    assert {c.leaf.split(".")[0] for c in clusters} == {"airline", "terminal"}
    assert len({c.code for c in clusters}) == 1


def test_support_counts_distinct_tasks_not_traces() -> None:
    observations = [
        observation("t1", TOOL_STORY, trace_id="r1"),
        observation("t1", TOOL_STORY, trace_id="r2"),
        observation("t1", TOOL_STORY, trace_id="r3"),
    ]
    (cluster,) = cluster_failures(observations)
    assert cluster.support == 1
    assert len(cluster.task_ids) == 3
    assert len(cluster.trace_ids) == 3


def test_mass_is_summed_across_members() -> None:
    observations = [
        observation("t1", TOOL_STORY, mass=(("system_rules:core", 10), ("skill:x", 4))),
        observation("t2", TOOL_STORY, mass=(("system_rules:core", 6),)),
    ]
    (cluster,) = cluster_failures(observations)
    assert cluster.mass == {"system_rules:core": 16, "skill:x": 4}


def test_feedback_samples_are_capped_and_unnormalized() -> None:
    observations = [observation(f"t{i}", f"Task t{i} broke {TOOL_STORY}") for i in range(8)]
    (cluster,) = cluster_failures(observations, max_feedback_samples=3)
    assert len(cluster.feedback_samples) == 3
    assert cluster.feedback_samples[0].startswith("Task t0 broke")


def test_cluster_ids_are_stable_across_runs() -> None:
    observations = [observation("t1", TOOL_STORY), observation("t2", TOOL_STORY)]
    first = cluster_failures(observations)
    second = cluster_failures(list(observations))
    assert [c.id for c in first] == [c.id for c in second]


class _BadClusterer:
    def fit_predict(self, vectors: Sequence[Sequence[float]]) -> list[int]:
        return [0]


def test_a_clusterer_returning_the_wrong_shape_fails_loudly() -> None:
    observations = [observation("t1", TOOL_STORY), observation("t2", POLICY_STORY)]
    with pytest.raises(ValueError):
        cluster_failures(observations, clusterer=_BadClusterer())


def test_clusterer_protocol_is_satisfied() -> None:
    assert isinstance(ThresholdClusterer(), TextClusterer)
    assert isinstance(HDBSCANClusterer(), TextClusterer)


def test_hdbscan_min_cluster_size_floor() -> None:
    with pytest.raises(ValueError):
        HDBSCANClusterer(min_cluster_size=1)


def test_hdbscan_short_input_needs_no_native_dependency() -> None:
    """Below min_cluster_size it answers without importing numpy at all."""
    assert HDBSCANClusterer(min_cluster_size=4).fit_predict([[1.0, 0.0]] * 3) == [0, 0, 0]


def _hdbscan_imports() -> bool:
    """A wheel that is installed but cannot load its native libraries is not usable."""
    if importlib.util.find_spec("hdbscan") is None:
        return False
    try:
        import hdbscan  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.skipif(not _hdbscan_imports(), reason="hdbscan does not import in this environment")
def test_hdbscan_backend_separates_two_stories() -> None:
    embedder = HashingEmbedder()
    texts = [TOOL_STORY] * 4 + [POLICY_STORY] * 4
    labels = HDBSCANClusterer(min_cluster_size=2).fit_predict(embedder.embed(texts))
    assert len(set(labels)) == 2
    assert labels[:4] == [labels[0]] * 4
    assert labels[4:] == [labels[4]] * 4


async def test_an_injected_fault_produces_one_supported_cluster(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    """The M1 shape: damage one component, cluster the wreckage, get one cluster."""
    damaged = ablated(harness, "tool_description:lookup_reservation")
    observations = observe_all(await episodes(env, damaged, suite))
    clusters = cluster_failures(observations)

    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster.support == 4
    assert cluster.code is FailureCode.TOOL_WRONG_SELECTION
    assert cluster.leaf.startswith("airline.model_call.")
    assert cluster.clears_consensus()
    # The ablated component contributed no bytes, so mass alone cannot find it.
    assert "tool_description:lookup_reservation" not in cluster.mass
