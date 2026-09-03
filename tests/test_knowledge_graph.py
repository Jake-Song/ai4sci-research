from __future__ import annotations

import csv
from pathlib import Path

import pytest

from knowledge_graph import (
    GraphError,
    abort_run,
    add_evidence,
    add_paper,
    empty_graph,
    export_hypotheses,
    export_results,
    finish_run,
    freeze_run,
    graph_history,
    initialize,
    load_graph,
    main,
    next_hypothesis,
    normalize_arxiv_id,
    propose_hypothesis,
    record_baseline,
    record_confirmation,
    record_crash,
    record_first,
    run_status,
    save_graph,
    skip_hypothesis,
    start_experiment,
    start_run,
    validate_graph,
)


BASELINE_COMMIT = "a" * 40
CANDIDATE_COMMIT = "b" * 40


def build_prepared_graph(*, attempts: int = 1, candidates: int | None = None):
    graph = empty_graph()
    start_run(
        graph,
        tag="sep03",
        attempts=attempts,
        baseline_commit=BASELINE_COMMIT,
    )
    paper = add_paper(
        graph,
        arxiv_id="https://arxiv.org/abs/1706.03762v7",
        title="Attention Is All You Need",
        summary_path="knowledge/summary_attention.md",
    )["paper_id"]
    finding = add_evidence(
        graph,
        paper_id=paper,
        slug="e01",
        kind="finding",
        claim="Scaled dot-product attention is effective.",
        source_location="Section 3.2",
        applicability="Directly applicable to decoder attention.",
    )["evidence_id"]
    limitation = add_evidence(
        graph,
        paper_id=paper,
        slug="l01",
        kind="limitation",
        claim="The reported experiments use word-piece tokenization.",
        source_location="Section 5",
        applicability="Byte-level results require measurement.",
    )["evidence_id"]
    count = candidates if candidates is not None else attempts + 2
    hypothesis_ids = []
    for index in range(count):
        result = propose_hypothesis(
            graph,
            run_tag="sep03",
            method=f"method-{index}",
            hypothesis=f"Test method {index}.",
            fit=3 if index == 1 else 2,
            evidence_score=3,
            simplicity=3 - min(index, 2),
            supports=[finding],
            limitations=[limitation],
            supersedes=None,
        )
        hypothesis_ids.append(result["hypothesis_id"])
    return graph, paper, finding, limitation, hypothesis_ids


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("arXiv:1706.03762v7", "1706.03762v7"),
        ("https://arxiv.org/pdf/1706.03762v7.pdf", "1706.03762v7"),
        ("https://arxiv.org/abs/hep-th/9901001", "hep-th/9901001"),
    ],
)
def test_normalize_arxiv_id(value: str, expected: str) -> None:
    assert normalize_arxiv_id(value) == expected


def test_normalize_arxiv_id_rejects_other_hosts() -> None:
    with pytest.raises(GraphError, match="not an arXiv URL"):
        normalize_arxiv_id("https://example.com/abs/1706.03762")


@pytest.mark.parametrize("slug", ["foo..bar", "foo.", "foo.lock", "bad/name"])
def test_method_slug_must_be_a_valid_branch_name(slug: str) -> None:
    graph, _, finding, limitation, _ = build_prepared_graph()
    with pytest.raises(GraphError, match="branch slug"):
        propose_hypothesis(
            graph,
            run_tag="sep03",
            method=slug,
            hypothesis="Invalid branch name.",
            fit=3,
            evidence_score=3,
            simplicity=3,
            supports=[finding],
            limitations=[limitation],
            supersedes=None,
        )


def test_initialize_and_save_are_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "graph.json"
    assert initialize(path)["status"] == "created"
    assert initialize(path)["status"] == "exists"

    graph, *_ = build_prepared_graph()
    freeze_run(graph, tag="sep03")
    save_graph(path, graph)
    first = path.read_text(encoding="utf-8")
    save_graph(path, load_graph(path))

    assert path.read_text(encoding="utf-8") == first
    assert not list(tmp_path.glob("*.tmp"))


def test_cli_round_trip_persists_mutations(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "graph.json"
    assert main(["--graph", str(path), "init"]) == 0
    assert main(
        [
            "--graph",
            str(path),
            "start-run",
            "--tag",
            "cli-run",
            "--attempts",
            "1",
            "--baseline-commit",
            BASELINE_COMMIT,
        ]
    ) == 0
    assert main(
        [
            "--graph",
            str(path),
            "add-paper",
            "--arxiv-id",
            "1706.03762v7",
            "--title",
            "Attention Is All You Need",
        ]
    ) == 0
    paper_id = "paper:arxiv:1706.03762v7"
    evidence_id = "evidence:1706.03762v7:e01"
    assert main(
        [
            "--graph",
            str(path),
            "add-evidence",
            "--paper",
            paper_id,
            "--slug",
            "e01",
            "--kind",
            "finding",
            "--claim",
            "Attention is effective.",
            "--source-location",
            "Section 3",
            "--applicability",
            "Applicable to the decoder.",
        ]
    ) == 0
    for index in range(3):
        assert main(
            [
                "--graph",
                str(path),
                "propose",
                "--run",
                "cli-run",
                "--method",
                f"cli-method-{index}",
                "--hypothesis",
                f"Test CLI method {index}.",
                "--fit",
                "3",
                "--evidence-score",
                "3",
                "--simplicity",
                "3",
                "--supports",
                evidence_id,
            ]
        ) == 0
    assert main(["--graph", str(path), "freeze-run", "--tag", "cli-run"]) == 0
    export = tmp_path / "hypotheses.tsv"
    assert main(
        [
            "--graph",
            str(path),
            "export-hypotheses",
            "--run",
            "cli-run",
            "--output",
            str(export),
        ]
    ) == 0
    assert paper_id in {node["id"] for node in load_graph(path)["nodes"]}
    assert len(export.read_text(encoding="utf-8").splitlines()) == 4
    assert '"status": "created"' in capsys.readouterr().out


def test_validation_rejects_dangling_and_evidence_free_hypotheses() -> None:
    graph = empty_graph()
    graph["nodes"].append(
        {
            "id": "hypothesis:no-evidence",
            "type": "hypothesis",
            "properties": {"method": "no-evidence", "hypothesis": "No support."},
        }
    )
    with pytest.raises(GraphError, match="no supporting evidence"):
        validate_graph(graph)

    graph = empty_graph()
    graph["edges"].append(
        {
            "source": "missing",
            "predicate": "SUPPORTED_BY",
            "target": "also-missing",
            "properties": {},
        }
    )
    with pytest.raises(GraphError, match="dangling edge"):
        validate_graph(graph)

    graph, *_ = build_prepared_graph()
    freeze_run(graph, tag="sep03")
    selection = next(
        edge for edge in graph["edges"] if edge["predicate"] == "SELECTED_FOR"
    )
    selection["properties"]["status"] = "kept"
    with pytest.raises(GraphError, match="exactly one experiment"):
        validate_graph(graph)


def test_freeze_requires_backups_and_selects_deterministically() -> None:
    graph, *_ = build_prepared_graph(attempts=2, candidates=3)
    with pytest.raises(GraphError, match="at least 4 hypotheses"):
        freeze_run(graph, tag="sep03")

    graph, *_ = build_prepared_graph(attempts=1)
    frozen = freeze_run(graph, tag="sep03")
    assert frozen["selected"] == [
        "hypothesis:method-1",
        "hypothesis:method-0",
        "hypothesis:method-2",
    ]
    with pytest.raises(GraphError, match="run must be active"):
        next_hypothesis(graph, tag="sep03")


def test_next_exposes_evidence_after_baseline_and_skip_advances() -> None:
    graph, *_ = build_prepared_graph()
    freeze_run(graph, tag="sep03")
    record_baseline(
        graph,
        tag="sep03",
        commit=BASELINE_COMMIT,
        val_bpb_1=3.0,
        val_bpb_2=3.0,
        device="cuda",
        peak_memory_mb=100.0,
    )

    first = next_hypothesis(graph, tag="sep03")
    assert first["hypothesis_id"] == "hypothesis:method-1"
    assert first["supporting_evidence"][0]["arxiv_id"] == "1706.03762v7"
    assert first["limitations"][0]["source_location"] == "Section 5"

    skip_hypothesis(
        graph,
        tag="sep03",
        hypothesis_id="hypothesis:method-1",
        reason="Redundant with the incumbent.",
    )
    assert next_hypothesis(graph, tag="sep03")["hypothesis_id"] == "hypothesis:method-0"


def test_next_reports_an_open_experiment() -> None:
    graph, *_ = build_prepared_graph()
    freeze_run(graph, tag="sep03")
    record_baseline(
        graph,
        tag="sep03",
        commit=BASELINE_COMMIT,
        val_bpb_1=3.0,
        val_bpb_2=3.0,
        device="cpu",
        peak_memory_mb=50.0,
    )
    hypothesis_id = next_hypothesis(graph, tag="sep03")["hypothesis_id"]
    experiment_id = start_experiment(
        graph,
        tag="sep03",
        hypothesis_id=hypothesis_id,
        base_commit=BASELINE_COMMIT,
        candidate_commit=CANDIDATE_COMMIT,
    )["experiment_id"]

    resumed = next_hypothesis(graph, tag="sep03")
    assert resumed["status"] == "experiment_in_progress"
    assert resumed["experiment_id"] == experiment_id
    assert resumed["hypothesis_id"] == hypothesis_id
    assert resumed["candidate_commit"] == CANDIDATE_COMMIT
    assert resumed["next_action"] == "record-first"


def test_first_score_discards_without_claiming_a_two_run_mean(tmp_path: Path) -> None:
    graph, *_ = build_prepared_graph()
    freeze_run(graph, tag="sep03")
    record_baseline(
        graph,
        tag="sep03",
        commit=BASELINE_COMMIT,
        val_bpb_1=3.0,
        val_bpb_2=3.0,
        device="cpu",
        peak_memory_mb=50.0,
    )
    hypothesis_id = next_hypothesis(graph, tag="sep03")["hypothesis_id"]
    experiment = start_experiment(
        graph,
        tag="sep03",
        hypothesis_id=hypothesis_id,
        base_commit=BASELINE_COMMIT,
        candidate_commit=CANDIDATE_COMMIT,
    )["experiment_id"]

    assert record_first(
        graph,
        experiment_id=experiment,
        val_bpb=2.999,
        device="cpu",
        peak_memory_mb=55.0,
    )["status"] == "discarded"
    assert finish_run(graph, tag="sep03")["status"] == "complete"

    results = tmp_path / "results.tsv"
    export_results(graph, tag="sep03", output=results)
    rows = list(csv.DictReader(results.open(encoding="utf-8"), delimiter="\t"))
    assert rows[1]["val_bpb_2"] == "NA"
    assert rows[1]["mean_val_bpb"] == "NA"
    assert rows[1]["status"] == "discarded"


def test_confirmation_keeps_candidate_and_blocks_exact_retest() -> None:
    graph, _, finding, limitation, _ = build_prepared_graph()
    freeze_run(graph, tag="sep03")
    record_baseline(
        graph,
        tag="sep03",
        commit=BASELINE_COMMIT,
        val_bpb_1=3.0,
        val_bpb_2=3.0,
        device="cuda",
        peak_memory_mb=100.0,
    )
    hypothesis_id = next_hypothesis(graph, tag="sep03")["hypothesis_id"]
    experiment = start_experiment(
        graph,
        tag="sep03",
        hypothesis_id=hypothesis_id,
        base_commit=BASELINE_COMMIT,
        candidate_commit=CANDIDATE_COMMIT,
    )["experiment_id"]
    assert record_first(
        graph,
        experiment_id=experiment,
        val_bpb=2.990,
        device="cuda",
        peak_memory_mb=90.0,
    )["status"] == "confirmation_required"
    confirmation = record_confirmation(
        graph,
        experiment_id=experiment,
        val_bpb=2.992,
        device="cuda",
        peak_memory_mb=110.0,
    )
    assert confirmation["status"] == "kept"
    assert confirmation["experiment_id"] == experiment
    assert confirmation["mean_val_bpb"] == pytest.approx(2.991)
    run = next(node for node in graph["nodes"] if node["id"] == "run:sep03")
    assert run["properties"]["incumbent_commit"] == CANDIDATE_COMMIT
    assert graph_history(graph)["attempted_hypotheses"][0]["status"] == "kept"
    finish_run(graph, tag="sep03")

    start_run(
        graph,
        tag="sep04",
        attempts=1,
        baseline_commit=CANDIDATE_COMMIT,
    )
    with pytest.raises(GraphError, match="already attempted"):
        propose_hypothesis(
            graph,
            run_tag="sep04",
            method=hypothesis_id.removeprefix("hypothesis:"),
            hypothesis="Test method 1.",
            fit=3,
            evidence_score=3,
            simplicity=2,
            supports=[finding],
            limitations=[limitation],
            supersedes=None,
        )


def test_confirmation_rejects_device_change_and_can_discard() -> None:
    graph, *_ = build_prepared_graph()
    freeze_run(graph, tag="sep03")
    record_baseline(
        graph,
        tag="sep03",
        commit=BASELINE_COMMIT,
        val_bpb_1=3.0,
        val_bpb_2=3.0,
        device="cuda",
        peak_memory_mb=100.0,
    )
    hypothesis_id = next_hypothesis(graph, tag="sep03")["hypothesis_id"]
    experiment_id = start_experiment(
        graph,
        tag="sep03",
        hypothesis_id=hypothesis_id,
        base_commit=BASELINE_COMMIT,
        candidate_commit=CANDIDATE_COMMIT,
    )["experiment_id"]
    record_first(
        graph,
        experiment_id=experiment_id,
        val_bpb=2.990,
        device="cuda",
        peak_memory_mb=90.0,
    )
    resumed = next_hypothesis(graph, tag="sep03")
    assert resumed["next_action"] == "record-confirmation"
    assert resumed["val_bpb_1"] == 2.990
    with pytest.raises(GraphError, match="device"):
        record_confirmation(
            graph,
            experiment_id=experiment_id,
            val_bpb=3.002,
            device="cpu",
            peak_memory_mb=90.0,
        )
    assert record_confirmation(
        graph,
        experiment_id=experiment_id,
        val_bpb=3.002,
        device="cuda",
        peak_memory_mb=90.0,
    )["status"] == "discarded"


def test_abort_run_preserves_history_and_allows_recovery() -> None:
    graph = empty_graph()
    start_run(
        graph,
        tag="mistyped-run",
        attempts=10,
        baseline_commit=BASELINE_COMMIT,
    )
    assert abort_run(
        graph, tag="mistyped-run", reason="Wrong experiment count."
    )["status"] == "aborted"
    assert run_status(graph, tag="mistyped-run")["state"] == "aborted"
    assert start_run(
        graph,
        tag="replacement-run",
        attempts=1,
        baseline_commit=BASELINE_COMMIT,
    )["status"] == "preparing"


def test_crash_and_queue_exhaustion_report_shortfall() -> None:
    graph, *_ = build_prepared_graph(attempts=2, candidates=4)
    freeze_run(graph, tag="sep03")
    record_baseline(
        graph,
        tag="sep03",
        commit=BASELINE_COMMIT,
        val_bpb_1=3.0,
        val_bpb_2=3.0,
        device="cpu",
        peak_memory_mb=50.0,
    )
    first = next_hypothesis(graph, tag="sep03")["hypothesis_id"]
    experiment = start_experiment(
        graph,
        tag="sep03",
        hypothesis_id=first,
        base_commit=BASELINE_COMMIT,
        candidate_commit=CANDIDATE_COMMIT,
    )["experiment_id"]
    assert record_crash(
        graph, experiment_id=experiment, reason="Out of memory."
    )["status"] == "crashed"

    while (next_item := next_hypothesis(graph, tag="sep03"))["status"] == "pending":
        skip_hypothesis(
            graph,
            tag="sep03",
            hypothesis_id=next_item["hypothesis_id"],
            reason="Incompatible with incumbent.",
        )
    assert next_item["status"] == "queue_exhausted"
    assert finish_run(graph, tag="sep03") == {
        "status": "shortfall",
        "run_id": "run:sep03",
        "shortfall": 1,
    }


def test_hypothesis_and_result_exports_are_stable(tmp_path: Path) -> None:
    graph, *_ = build_prepared_graph()
    freeze_run(graph, tag="sep03")
    hypotheses = tmp_path / "hypotheses.tsv"
    result = export_hypotheses(graph, tag="sep03", output=hypotheses)
    assert result["rows"] == 3
    header = hypotheses.read_text(encoding="utf-8").splitlines()[0]
    assert header == (
        "rank\thypothesis_id\tmethod\thypothesis\tevidence_ids\tarxiv_sources"
        "\tfit\tevidence\tsimplicity"
    )
    first = hypotheses.read_text(encoding="utf-8")
    export_hypotheses(graph, tag="sep03", output=hypotheses)
    assert hypotheses.read_text(encoding="utf-8") == first
