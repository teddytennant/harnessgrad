"""The M1 command line: init, faultgen, attribute, gate, report attribution.

Nothing here belongs to a later milestone. There is no train, no eval, no
calibrate, because none of those exist yet and a command that prints an apology
is worse than a command that is absent.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from harnessgrad.attribute.engine import AttributionEngine
from harnessgrad.attribute.reflective import LiteLLMClient, ReflectiveRanker
from harnessgrad.attribute.structural import StructuralAttributor
from harnessgrad.cli.adapters import DEFAULT_ADAPTER, AdapterBundle, load_adapter
from harnessgrad.cli.bundle import Episode, EpisodeBundle, read_bundle, write_bundle
from harnessgrad.cli.scaffold import ADAPTER_NAME, scaffold
from harnessgrad.cluster import cluster_failures, consensus_gate, observe_all
from harnessgrad.env.capabilities import capability_summary
from harnessgrad.env.conformance import (
    DEFAULT_TASK_SAMPLE,
    AdapterHonestyError,
    run_adapter_honesty_check,
)
from harnessgrad.ledger import Ledger, audit_partitions, default_private_root, format_audit
from harnessgrad.predict.faultgen import FaultInjector, JsonlSweepStore
from harnessgrad.report import CampaignConfig, KeywordDiagnoser, render, run_campaign
from harnessgrad.types import ComponentKind, FlipRecord, InjectedFault

__all__ = ["app"]

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Measured credit assignment for agent harnesses.",
)
report_app = typer.Typer(no_args_is_help=True, help="Benchmark reports.")
app.add_typer(report_app, name="report")

console = Console()

AdapterOption = Annotated[
    str, typer.Option("--adapter", help="module:attribute producing an AdapterBundle")
]


def _bundle(spec: str) -> AdapterBundle:
    try:
        return load_adapter(spec)
    except (ImportError, TypeError, ValueError) as exc:
        console.print(f"[red]could not load adapter {spec}: {exc}[/red]")
        raise typer.Exit(2) from exc


# --------------------------------------------------------------------------
# init
# --------------------------------------------------------------------------


@app.command()
def init(
    dest: Annotated[Path, typer.Argument(help="where to write the starter harness")] = Path(
        "harness"
    ),
    adapter: AdapterOption = DEFAULT_ADAPTER,
    write: Annotated[bool, typer.Option("--write/--no-write", help="write the scaffold")] = True,
    strict: Annotated[
        bool, typer.Option("--strict", help="fail on a degraded adapter, not only a dishonest one")
    ] = False,
    tasks: Annotated[
        int,
        typer.Option(
            "--tasks",
            min=1,
            help=(
                f"how many suite tasks to check, default {DEFAULT_TASK_SAMPLE}; "
                "they are chosen for coverage, not taken off the front of the suite"
            ),
        ),
    ] = DEFAULT_TASK_SAMPLE,
) -> None:
    """Scaffold a harness and adapter, then check the adapter tells the truth.

    The check injects a known single component fault and asserts the provenance
    the adapter reports actually narrows. An adapter that says every component
    was in scope for every span passes every naive test and silently degrades
    every gradient after it to whole harness credit, so it is caught here.

    It runs on several tasks, each at its own seed, and gives each one a second
    run with a replay plan attached. One task at one seed with no plan is a check
    an adapter can pass by telling the truth in exactly one place.
    """
    if write:
        written = scaffold(dest)
        for path in written:
            console.print(f"wrote {path}")
        if not written:
            console.print(f"{dest} already has a harness, left it alone")
        console.print(f"fill in {dest / ADAPTER_NAME}, then rerun with --adapter pointing at it")
        console.print()

    got = _bundle(adapter)
    console.print(capability_summary(got.env.capabilities()))
    if not got.suite.tasks:
        console.print("[red]adapter suite is empty, nothing to check[/red]")
        raise typer.Exit(2)

    report = run_adapter_honesty_check(got.env, got.harness, got.suite, tasks=tasks)
    console.print(report.summary())
    try:
        report.raise_for_status(allow_degraded=not strict)
    except AdapterHonestyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc


# --------------------------------------------------------------------------
# faultgen
# --------------------------------------------------------------------------


@app.command()
def faultgen(
    adapter: AdapterOption = DEFAULT_ADAPTER,
    seeds: Annotated[int, typer.Option(help="how many damage seeds per mutator")] = 4,
    components: Annotated[
        list[str] | None, typer.Option("--component", help="restrict to these component ids")
    ] = None,
    max_faults: Annotated[int | None, typer.Option(help="stop after this many faults")] = None,
    store: Annotated[
        Path | None, typer.Option(help="jsonl sweep store, reused to resume a campaign")
    ] = None,
    episodes: Annotated[
        Path | None, typer.Option(help="directory to write one episode bundle per live fault")
    ] = None,
    ledger: Annotated[
        Path | None, typer.Option(help="ledger root to record flip records in")
    ] = None,
    run_id: Annotated[str, typer.Option(help="run id written onto every flip record")] = "faultgen",
) -> None:
    """Corrupt one component at a time and record what flipped.

    Zero model calls: the fault is known because we wrote it, so every label here
    is measured rather than judged. A ledger opened by this command includes the
    test split, because a fault campaign is not the training loop and refusing to
    damage a held out task would leave a hole in the ground truth.
    """
    got = _bundle(adapter)
    sweep_store = JsonlSweepStore(store) if store is not None else None
    injector = FaultInjector(got.env, got.suite, store=sweep_store, run_id=run_id)
    declined: list[tuple[str, str]] = []

    async def go() -> tuple[list[InjectedFault], list[FlipRecord]]:
        faults: list[InjectedFault] = []
        records: list[FlipRecord] = []
        outcomes = injector.iter_faults(
            got.harness,
            seeds=tuple(range(seeds)),
            components=components or None,
            max_faults=max_faults,
            skipped=declined,
        )
        async for outcome in outcomes:
            injector.store.commit(outcome.fault, outcome.records)
            faults.append(outcome.fault)
            records.extend(outcome.records)
            if episodes is not None and outcome.fault.expected_flips:
                write_bundle(
                    EpisodeBundle(
                        harness_ref=outcome.harness.git_ref(),
                        suite_name=got.suite.name,
                        injected=outcome.fault,
                        episodes=[
                            Episode(task=t, trace=tr, verdict=v) for t, tr, v in outcome.episodes
                        ],
                    ),
                    episodes / f"{_slug(outcome.fault.fault_id)}.json",
                )
        return faults, records

    faults, records = asyncio.run(go())
    if ledger is not None:
        with Ledger(ledger, run_id=run_id, private_access=True) as book:
            book.record_flips(records)
        console.print(f"recorded {len(records)} flip records in {ledger}")

    live = [f for f in faults if f.expected_flips]
    console.print(f"faults built    {len(faults)} ({len(declined)} declined by their mutator)")
    console.print(f"faults live     {len(live)} changed at least one outcome")
    console.print(f"flip records    {len(records)}")

    table = Table(title="Live faults by component")
    table.add_column("component")
    table.add_column("faults", justify="right")
    table.add_column("tasks broken", justify="right")
    by_component: dict[str, list[InjectedFault]] = {}
    for fault in live:
        by_component.setdefault(fault.component_id, []).append(fault)
    for cid in sorted(by_component):
        broken = {t for f in by_component[cid] for t in f.expected_flips}
        table.add_row(cid, str(len(by_component[cid])), str(len(broken)))
    console.print(table)


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


# --------------------------------------------------------------------------
# attribute
# --------------------------------------------------------------------------


@app.command()
def attribute(
    bundle_path: Annotated[Path, typer.Argument(help="episode bundle written by faultgen")],
    model: Annotated[
        str | None, typer.Option(help="litellm model for the diagnoser, default is offline")
    ] = None,
    reflect: Annotated[bool, typer.Option("--reflect/--no-reflect")] = True,
    top_k: Annotated[int, typer.Option(help="how many suspects to report per cluster")] = 5,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="write the report as json")
    ] = None,
) -> None:
    """Rank suspects for the failures in a recorded bundle.

    Structural and reflective only. A counterfactual probe is not something you
    can do to a recording: it needs a live environment to re-run against, so the
    causal column lives in `harnessgrad report attribution` instead.
    """
    recorded = read_bundle(bundle_path)
    failures = [(e.task, e.trace, e.verdict) for e in recorded.failures()]
    if not failures:
        console.print("no failed episodes in this bundle")
        raise typer.Exit(0)

    clusters = cluster_failures(observe_all(failures))
    gated = {s.cluster.id for s in consensus_gate(clusters).admitted}
    client = LiteLLMClient(model=model) if model else KeywordDiagnoser()
    ranker = ReflectiveRanker(client) if reflect else None
    engine = AttributionEngine(StructuralAttributor(), ranker=ranker, top_k=top_k)

    universe = _universe(recorded)
    payload: list[dict[str, object]] = []
    for cluster in clusters:
        traces = [e.trace for e in recorded.episodes if e.trace.trace_id in cluster.trace_ids]
        verdicts = {
            e.trace.trace_id: e.verdict
            for e in recorded.episodes
            if e.trace.trace_id in cluster.trace_ids
        }
        result = asyncio.run(
            engine.attribute(cluster, traces, verdicts=verdicts, universe=universe)
        )
        payload.append(json.loads(result.model_dump_json()))
        _print_cluster(recorded.injected, cluster.id, cluster.code.value, result, gated)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        console.print(f"wrote {json_out}")


def _universe(recorded: EpisodeBundle) -> dict[str, ComponentKind]:
    """Component kinds recovered from the ids the traces mention.

    A recording carries no harness, so this is every component that appeared in
    some span. It is enough for ranking and it is not enough to spot a component
    that was deleted, which is one more thing a recording cannot tell you.
    """
    out: dict[str, ComponentKind] = {}
    for episode in recorded.episodes:
        for span in episode.trace.spans:
            for cid in span.components():
                kind, _, _ = cid.partition(":")
                try:
                    out[cid] = ComponentKind(kind)
                except ValueError:
                    continue
    return out


def _print_cluster(
    injected: InjectedFault | None,
    cluster_id: str,
    code: str,
    result: object,
    gated: set[str],
) -> None:
    attributions = getattr(result, "attributions", [])
    mark = "gated" if cluster_id in gated else "below consensus support"
    table = Table(title=f"{cluster_id}  {code}  ({mark})")
    table.add_column("rank", justify="right")
    table.add_column("component")
    table.add_column("score", justify="right")
    table.add_column("method")
    table.add_column("why")
    for attribution in attributions:
        hit = injected is not None and attribution.component_id == injected.component_id
        style = "green" if hit else ""
        table.add_row(
            str(attribution.rank),
            f"[{style}]{attribution.component_id}[/{style}]" if style else attribution.component_id,
            f"{attribution.score:.3f}",
            attribution.evidence.method.value,
            attribution.evidence.rationale[:60],
        )
    console.print(table)
    if injected is not None and attributions:
        top = attributions[0].component_id
        verdict = "hit" if top == injected.component_id else "miss"
        console.print(f"injected {injected.component_id}, top suspect {top}: {verdict}")


# --------------------------------------------------------------------------
# gate
# --------------------------------------------------------------------------


@app.command()
def gate(
    audit: Annotated[bool, typer.Option("--audit", help="prove the private split is unreadable")],
    public: Annotated[Path, typer.Option(help="public ledger root")] = Path("ledger"),
    private: Annotated[Path | None, typer.Option(help="private ledger root")] = None,
    mounts: Annotated[Path, typer.Option(help="mount table to read")] = Path("/proc/mounts"),
) -> None:
    """Check the test split really is out of reach. Exit 1 if it is not.

    The claim being checked is about the filesystem, not about the code: mode
    bits, ownership, and which mount each root lives on. Advisory checks are
    reported and do not gate.
    """
    if not audit:
        console.print("[red]gate has one mode in M1, pass --audit[/red]")
        raise typer.Exit(2)
    private_root = private or default_private_root(public)
    report = audit_partitions(public, private_root, mounts_path=mounts)
    console.print(format_audit(report))
    raise typer.Exit(0 if report.isolated else 1)


# --------------------------------------------------------------------------
# report attribution
# --------------------------------------------------------------------------


@report_app.command("attribution")
def report_attribution(
    seeds: Annotated[int, typer.Option(help="how many damage seeds per mutator")] = 10,
    top_k: Annotated[int, typer.Option(help="suspects probed per cluster")] = 4,
    max_faults: Annotated[int | None, typer.Option(help="stop after this many faults")] = None,
    model: Annotated[
        str | None, typer.Option(help="litellm model for the diagnoser, default is offline")
    ] = None,
    adapter: AdapterOption = DEFAULT_ADAPTER,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="write the result as json")
    ] = None,
) -> None:
    """The M1 deliverable: attribution scored against injected ground truth.

    Injects single component faults, runs the suite, attributes the failures
    three ways, and prints a confusion matrix per arm plus the comparison table.
    Structural is free, reflective costs one diagnoser call per cluster, causal
    buys rollouts, and the table prices all three.
    """
    got = _bundle(adapter)
    client = LiteLLMClient(model=model) if model else KeywordDiagnoser()
    config = CampaignConfig(damage_seeds=tuple(range(seeds)), top_k=top_k, max_faults=max_faults)
    result = asyncio.run(
        run_campaign(
            config,
            env=got.env,
            harness=got.harness,
            suite=got.suite,
            diagnoser=client,
            diagnoser_name=model or "",
        )
    )
    render(result, console)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(result.model_dump_json(indent=1), encoding="utf-8")
        console.print(f"wrote {json_out}")
