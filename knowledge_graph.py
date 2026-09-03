#!/usr/bin/env python3
"""Maintain the local provenance graph that drives autoresearch experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import urlparse


SCHEMA_VERSION = 1
DEFAULT_GRAPH_PATH = Path("knowledge-graph.json")
DEFAULT_HYPOTHESES_PATH = Path("hypotheses.tsv")
DEFAULT_RESULTS_PATH = Path("results.tsv")
DEFAULT_THRESHOLD = 0.005
BACKUP_HYPOTHESES = 2

NODE_TYPES = {"paper", "evidence", "hypothesis", "run", "experiment", "commit"}
EDGE_TYPES: dict[str, tuple[str, str]] = {
    "EXTRACTED_FROM": ("evidence", "paper"),
    "SUPPORTED_BY": ("hypothesis", "evidence"),
    "LIMITED_BY": ("hypothesis", "evidence"),
    "SUPERSEDES": ("hypothesis", "hypothesis"),
    "CANDIDATE_FOR": ("hypothesis", "run"),
    "SELECTED_FOR": ("hypothesis", "run"),
    "CONTAINS": ("run", "experiment"),
    "TESTS": ("experiment", "hypothesis"),
    "STARTED_FROM": ("experiment", "commit"),
    "PRODUCED": ("experiment", "commit"),
}
RUN_STATES = {"preparing", "frozen", "active", "complete", "shortfall", "aborted"}
SELECTION_STATES = {
    "pending",
    "attempted",
    "awaiting_confirmation",
    "skipped",
    "kept",
    "discarded",
    "crashed",
}
EXPERIMENT_STATES = {
    "attempted",
    "awaiting_confirmation",
    "kept",
    "discarded",
    "crashed",
}
TERMINAL_EXPERIMENT_STATES = {"kept", "discarded", "crashed"}

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
COMMIT_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
MODERN_ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$", re.IGNORECASE)
LEGACY_ARXIV_RE = re.compile(
    r"^[a-z][a-z0-9.\-]+/\d{7}(?:v\d+)?$", re.IGNORECASE
)


class GraphError(ValueError):
    """Raised when a graph operation would violate the workflow contract."""


def empty_graph() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "nodes": [], "edges": []}


def normalize_arxiv_id(value: str) -> str:
    """Normalize an arXiv ID or arXiv URL to its canonical identifier."""
    candidate = value.strip()
    if candidate.lower().startswith("arxiv:"):
        candidate = candidate.split(":", 1)[1].strip()
    if "://" in candidate:
        parsed = urlparse(candidate)
        if parsed.netloc.lower() not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
            raise GraphError(f"not an arXiv URL: {value}")
        parts = [part for part in parsed.path.split("/") if part]
        if parts and parts[0].lower() in {"abs", "pdf", "src", "format"}:
            parts = parts[1:]
        candidate = "/".join(parts)
    candidate = candidate.removesuffix(".pdf").strip("/").lower()
    if not (MODERN_ARXIV_RE.fullmatch(candidate) or LEGACY_ARXIV_RE.fullmatch(candidate)):
        raise GraphError(f"invalid arXiv identifier: {value}")
    return candidate


def _require_slug(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise GraphError(f"{label} must be a string")
    normalized = value.strip().lower()
    if (
        not SLUG_RE.fullmatch(normalized)
        or ".." in normalized
        or normalized.endswith(".")
        or normalized.endswith(".lock")
    ):
        raise GraphError(
            f"{label} must be a valid lowercase Git branch slug containing letters, "
            "digits, '.', '_' or '-'"
        )
    return normalized


def _require_commit(value: Any) -> str:
    if not isinstance(value, str):
        raise GraphError("commit must be a string")
    normalized = value.strip().lower()
    if not COMMIT_RE.fullmatch(normalized):
        raise GraphError("commit must be a full 40- or 64-character hexadecimal ID")
    return normalized


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise GraphError(f"{label} must be a string")
    normalized = value.strip()
    if not normalized:
        raise GraphError(f"{label} must not be empty")
    return normalized


def _require_device(value: Any) -> str:
    device = _require_text(value, "device")
    if device not in {"cpu", "cuda"}:
        raise GraphError("device must be cpu or cuda")
    return device


def _require_score(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value not in {1, 2, 3}:
        raise GraphError(f"{label} must be one of 1, 2, or 3")
    return value


def _require_finite(value: Any, label: str, *, nonnegative: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise GraphError(f"{label} must be finite") from exc
    if not math.isfinite(number):
        raise GraphError(f"{label} must be finite")
    if nonnegative and number < 0:
        raise GraphError(f"{label} must be nonnegative")
    return number


def _nodes(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {node["id"]: node for node in graph["nodes"]}


def _node(graph: dict[str, Any], node_id: str, expected_type: str | None = None) -> dict[str, Any]:
    result = _nodes(graph).get(node_id)
    if result is None:
        raise GraphError(f"unknown node: {node_id}")
    if expected_type is not None and result["type"] != expected_type:
        raise GraphError(f"{node_id} is not a {expected_type} node")
    return result


def _add_node(
    graph: dict[str, Any], node_id: str, node_type: str, properties: dict[str, Any]
) -> dict[str, Any]:
    if node_id in _nodes(graph):
        raise GraphError(f"node already exists: {node_id}")
    node = {"id": node_id, "type": node_type, "properties": properties}
    graph["nodes"].append(node)
    return node


def _add_edge(
    graph: dict[str, Any],
    source: str,
    predicate: str,
    target: str,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if any(
        edge["source"] == source
        and edge["predicate"] == predicate
        and edge["target"] == target
        for edge in graph["edges"]
    ):
        raise GraphError(f"edge already exists: {source} {predicate} {target}")
    edge = {
        "source": source,
        "predicate": predicate,
        "target": target,
        "properties": properties or {},
    }
    graph["edges"].append(edge)
    return edge


def _matching_edges(
    graph: dict[str, Any],
    *,
    source: str | None = None,
    predicate: str | None = None,
    target: str | None = None,
) -> list[dict[str, Any]]:
    return [
        edge
        for edge in graph["edges"]
        if (source is None or edge["source"] == source)
        and (predicate is None or edge["predicate"] == predicate)
        and (target is None or edge["target"] == target)
    ]


def _run_id(tag: str) -> str:
    return f"run:{_require_slug(tag, 'run tag')}"


def _selection_edges(graph: dict[str, Any], run_id: str) -> list[dict[str, Any]]:
    return sorted(
        _matching_edges(graph, predicate="SELECTED_FOR", target=run_id),
        key=lambda edge: edge["properties"]["rank"],
    )


def _current_selection(graph: dict[str, Any], run_id: str) -> dict[str, Any] | None:
    run = _node(graph, run_id, "run")
    if run["properties"]["state"] != "active":
        raise GraphError(f"run must be active; got {run['properties']['state']}")
    if run["properties"]["completed_attempts"] >= run["properties"]["requested_attempts"]:
        return None
    for edge in _selection_edges(graph, run_id):
        if edge["properties"]["status"] == "pending":
            return edge
    return None


def _experiment_selection(graph: dict[str, Any], experiment_id: str) -> dict[str, Any]:
    test_edges = _matching_edges(graph, source=experiment_id, predicate="TESTS")
    if len(test_edges) != 1:
        raise GraphError(f"experiment must test exactly one hypothesis: {experiment_id}")
    run_edges = _matching_edges(graph, predicate="CONTAINS", target=experiment_id)
    if len(run_edges) != 1:
        raise GraphError(f"experiment must belong to exactly one run: {experiment_id}")
    selected = _matching_edges(
        graph,
        source=test_edges[0]["target"],
        predicate="SELECTED_FOR",
        target=run_edges[0]["source"],
    )
    if len(selected) != 1:
        raise GraphError(f"experiment hypothesis is not selected for its run: {experiment_id}")
    return selected[0]


def _commit_node(graph: dict[str, Any], commit: str) -> str:
    commit = _require_commit(commit)
    node_id = f"commit:{commit}"
    if node_id not in _nodes(graph):
        _add_node(graph, node_id, "commit", {"sha": commit})
    return node_id


def validate_graph(graph: dict[str, Any]) -> None:
    """Validate graph structure and the cross-node workflow invariants."""
    if not isinstance(graph, dict):
        raise GraphError("graph root must be an object")
    if graph.get("schema_version") != SCHEMA_VERSION:
        raise GraphError(f"unsupported schema_version: {graph.get('schema_version')}")
    if not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
        raise GraphError("graph must contain node and edge lists")

    node_index: dict[str, dict[str, Any]] = {}
    for node in graph["nodes"]:
        if not isinstance(node, dict) or set(node) != {"id", "type", "properties"}:
            raise GraphError("each node must contain id, type, and properties")
        if not isinstance(node["id"], str) or not node["id"]:
            raise GraphError("node IDs must be non-empty strings")
        if node["id"] in node_index:
            raise GraphError(f"duplicate node ID: {node['id']}")
        if node["type"] not in NODE_TYPES:
            raise GraphError(f"unknown node type: {node['type']}")
        if not isinstance(node["properties"], dict):
            raise GraphError(f"properties must be an object: {node['id']}")
        node_index[node["id"]] = node

        properties = node["properties"]
        if node["type"] == "run":
            if properties.get("state") not in RUN_STATES:
                raise GraphError(f"invalid run state: {node['id']}")
            requested = properties.get("requested_attempts")
            completed = properties.get("completed_attempts")
            if not isinstance(requested, int) or requested <= 0:
                raise GraphError(f"invalid requested_attempts: {node['id']}")
            if not isinstance(completed, int) or not 0 <= completed <= requested:
                raise GraphError(f"invalid completed_attempts: {node['id']}")
            if properties.get("backup_hypotheses") != BACKUP_HYPOTHESES:
                raise GraphError(f"invalid backup_hypotheses: {node['id']}")
            if properties.get("threshold") != DEFAULT_THRESHOLD:
                raise GraphError(f"invalid acceptance threshold: {node['id']}")
            tag = _require_slug(properties.get("tag"), "run tag")
            if node["id"] != f"run:{tag}":
                raise GraphError(f"run node ID does not match its tag: {node['id']}")
            if properties.get("state") == "aborted":
                if properties.get("aborted_from") not in {"preparing", "frozen", "active"}:
                    raise GraphError(f"invalid aborted_from state: {node['id']}")
                _require_text(properties.get("abort_reason", ""), "abort reason")
            elif properties.get("aborted_from") is not None or properties.get("abort_reason"):
                raise GraphError(f"non-aborted run has abort metadata: {node['id']}")
        elif node["type"] == "commit":
            if node["id"] != f"commit:{properties.get('sha')}":
                raise GraphError(f"commit node ID does not match its SHA: {node['id']}")
            _require_commit(properties["sha"])
        elif node["type"] == "paper":
            normalized = normalize_arxiv_id(properties.get("arxiv_id", ""))
            if node["id"] != f"paper:arxiv:{normalized}":
                raise GraphError(f"paper node ID does not match its arXiv ID: {node['id']}")
            summary_paths = properties.get("summary_paths")
            if not isinstance(summary_paths, list) or any(
                not isinstance(path, str) or not path for path in summary_paths
            ):
                raise GraphError(f"paper summary_paths must be a string list: {node['id']}")
        elif node["type"] == "evidence":
            if properties.get("kind") not in {"finding", "limitation"}:
                raise GraphError(f"invalid evidence kind: {node['id']}")
        elif node["type"] == "hypothesis":
            method = properties.get("method", "")
            _require_slug(method, "method")
            if node["id"] != f"hypothesis:{method}":
                raise GraphError(f"hypothesis node ID does not match its method: {node['id']}")

    edge_keys: set[tuple[str, str, str]] = set()
    tested_hypotheses: set[str] = set()
    selected_ranks: dict[str, set[int]] = {}
    for edge in graph["edges"]:
        if not isinstance(edge, dict) or set(edge) != {
            "source",
            "predicate",
            "target",
            "properties",
        }:
            raise GraphError("each edge must contain source, predicate, target, and properties")
        source = edge["source"]
        target = edge["target"]
        predicate = edge["predicate"]
        key = (source, predicate, target)
        if key in edge_keys:
            raise GraphError(f"duplicate edge: {source} {predicate} {target}")
        edge_keys.add(key)
        if source not in node_index or target not in node_index:
            raise GraphError(f"dangling edge: {source} {predicate} {target}")
        if predicate not in EDGE_TYPES:
            raise GraphError(f"unknown edge predicate: {predicate}")
        source_type, target_type = EDGE_TYPES[predicate]
        if node_index[source]["type"] != source_type or node_index[target]["type"] != target_type:
            raise GraphError(f"invalid endpoint types for {predicate}: {source}, {target}")
        if not isinstance(edge["properties"], dict):
            raise GraphError(f"edge properties must be an object: {key}")

        if predicate == "CANDIDATE_FOR":
            for score_name in ("fit", "evidence", "simplicity"):
                _require_score(edge["properties"].get(score_name), score_name)
        elif predicate == "SELECTED_FOR":
            rank = edge["properties"].get("rank")
            status = edge["properties"].get("status")
            if not isinstance(rank, int) or rank <= 0:
                raise GraphError(f"invalid selected rank: {source} -> {target}")
            if status not in SELECTION_STATES:
                raise GraphError(f"invalid selection status: {source} -> {target}")
            if rank in selected_ranks.setdefault(target, set()):
                raise GraphError(f"duplicate selected rank {rank} for {target}")
            selected_ranks[target].add(rank)
        elif predicate == "TESTS":
            if target in tested_hypotheses:
                raise GraphError(f"hypothesis was attempted more than once: {target}")
            tested_hypotheses.add(target)

    for node in graph["nodes"]:
        if node["type"] == "evidence":
            extracted = _matching_edges(
                graph, source=node["id"], predicate="EXTRACTED_FROM"
            )
            if len(extracted) != 1:
                raise GraphError(
                    f"evidence must be extracted from exactly one paper: {node['id']}"
                )
        elif node["type"] == "hypothesis":
            support = _matching_edges(graph, source=node["id"], predicate="SUPPORTED_BY")
            if not support:
                raise GraphError(f"hypothesis has no supporting evidence: {node['id']}")
            if any(
                node_index[edge["target"]]["properties"].get("kind") != "finding"
                for edge in support
            ):
                raise GraphError(f"hypothesis support must reference findings: {node['id']}")
            limitations = _matching_edges(
                graph, source=node["id"], predicate="LIMITED_BY"
            )
            if any(
                node_index[edge["target"]]["properties"].get("kind") != "limitation"
                for edge in limitations
            ):
                raise GraphError(f"hypothesis limitations must reference limitations: {node['id']}")
        elif node["type"] == "experiment":
            properties = node["properties"]
            status = properties.get("status")
            if status not in EXPERIMENT_STATES and status != "baseline":
                raise GraphError(f"invalid experiment status: {node['id']}")
            contains = _matching_edges(graph, predicate="CONTAINS", target=node["id"])
            if len(contains) != 1:
                raise GraphError(
                    f"experiment must belong to exactly one run: {node['id']}"
                )
            tests = _matching_edges(graph, source=node["id"], predicate="TESTS")
            started = _matching_edges(
                graph, source=node["id"], predicate="STARTED_FROM"
            )
            produced = _matching_edges(graph, source=node["id"], predicate="PRODUCED")
            if properties.get("role") == "baseline":
                if status != "baseline" or tests or started or len(produced) != 1:
                    raise GraphError(f"invalid baseline provenance: {node['id']}")
                first = _require_finite(
                    properties.get("val_bpb_1"), "val_bpb_1", nonnegative=True
                )
                second = _require_finite(
                    properties.get("val_bpb_2"), "val_bpb_2", nonnegative=True
                )
                mean = _require_finite(
                    properties.get("mean_val_bpb"), "mean_val_bpb", nonnegative=True
                )
                if not math.isclose(mean, (first + second) / 2, rel_tol=0, abs_tol=1e-12):
                    raise GraphError(f"incorrect baseline mean: {node['id']}")
                _require_device(properties.get("device"))
                _require_finite(
                    properties.get("peak_memory_mb"),
                    "peak_memory_mb",
                    nonnegative=True,
                )
            elif properties.get("role") == "candidate":
                if len(tests) != 1 or len(started) != 1 or len(produced) != 1:
                    raise GraphError(f"incomplete candidate provenance: {node['id']}")
                selection = _experiment_selection(graph, node["id"])
                if selection["properties"]["status"] != status:
                    raise GraphError(
                        f"experiment and selection statuses differ: {node['id']}"
                    )
                incumbent = _require_finite(
                    properties.get("incumbent_mean_before"),
                    "incumbent_mean_before",
                    nonnegative=True,
                )
                if properties.get("threshold") != DEFAULT_THRESHOLD:
                    raise GraphError(f"invalid experiment threshold: {node['id']}")
                first_value = properties.get("val_bpb_1")
                second_value = properties.get("val_bpb_2")
                mean_value = properties.get("mean_val_bpb")
                if first_value is not None:
                    first_value = _require_finite(
                        first_value, "val_bpb_1", nonnegative=True
                    )
                    _require_device(properties.get("device"))
                    _require_finite(
                        properties.get("peak_memory_mb"),
                        "peak_memory_mb",
                        nonnegative=True,
                    )
                if second_value is not None:
                    second_value = _require_finite(
                        second_value, "val_bpb_2", nonnegative=True
                    )
                if status == "attempted" and any(
                    value is not None for value in (first_value, second_value, mean_value)
                ):
                    raise GraphError(f"attempted experiment already has metrics: {node['id']}")
                if status == "awaiting_confirmation" and (
                    first_value is None or second_value is not None or mean_value is not None
                ):
                    raise GraphError(f"invalid confirmation state: {node['id']}")
                if status in {"kept", "discarded"}:
                    if first_value is None:
                        raise GraphError(f"completed experiment has no first score: {node['id']}")
                    if second_value is None:
                        if status != "discarded" or mean_value is not None or (
                            first_value <= incumbent - DEFAULT_THRESHOLD
                        ):
                            raise GraphError(f"invalid one-run outcome: {node['id']}")
                    else:
                        mean = _require_finite(
                            mean_value, "mean_val_bpb", nonnegative=True
                        )
                        expected_mean = (first_value + second_value) / 2
                        if not math.isclose(
                            mean, expected_mean, rel_tol=0, abs_tol=1e-12
                        ):
                            raise GraphError(f"incorrect experiment mean: {node['id']}")
                        qualifies = mean <= incumbent - DEFAULT_THRESHOLD
                        if qualifies != (status == "kept"):
                            raise GraphError(f"outcome violates acceptance rule: {node['id']}")
            else:
                raise GraphError(f"invalid experiment role: {node['id']}")

    for selection in _matching_edges(graph, predicate="SELECTED_FOR"):
        candidates = _matching_edges(
            graph,
            source=selection["source"],
            predicate="CANDIDATE_FOR",
            target=selection["target"],
        )
        if len(candidates) != 1:
            raise GraphError(
                "selected hypothesis must have exactly one candidate edge: "
                f"{selection['source']} -> {selection['target']}"
            )
        matching_experiments = [
            edge["source"]
            for edge in _matching_edges(
                graph, predicate="TESTS", target=selection["source"]
            )
            if _matching_edges(
                graph,
                source=selection["target"],
                predicate="CONTAINS",
                target=edge["source"],
            )
        ]
        status = selection["properties"]["status"]
        if status in {"pending", "skipped"} and matching_experiments:
            raise GraphError("unattempted selection has an experiment")
        if status not in {"pending", "skipped"} and len(matching_experiments) != 1:
            raise GraphError("attempted selection must have exactly one experiment")

    for node in graph["nodes"]:
        if node["type"] != "run":
            continue
        run_id = node["id"]
        properties = node["properties"]
        selections = _selection_edges(graph, run_id)
        expected = properties["requested_attempts"] + properties["backup_hypotheses"]
        aborted_while_preparing = (
            properties["state"] == "aborted"
            and properties.get("aborted_from") == "preparing"
        )
        if properties["state"] == "preparing" or aborted_while_preparing:
            if selections:
                raise GraphError(f"preparing run already has a frozen selection: {run_id}")
        elif len(selections) != expected:
            raise GraphError(
                f"frozen run must have {expected} selected hypotheses: {run_id}"
            )
        if selections and [edge["properties"]["rank"] for edge in selections] != list(
            range(1, len(selections) + 1)
        ):
            raise GraphError(f"selected ranks must be contiguous: {run_id}")
        experiments = [
            node_index[edge["target"]]
            for edge in _matching_edges(graph, source=run_id, predicate="CONTAINS")
        ]
        iterations = [experiment["properties"].get("iteration") for experiment in experiments]
        if len(iterations) != len(set(iterations)):
            raise GraphError(f"duplicate experiment iteration: {run_id}")
        baseline_experiments = [
            experiment
            for experiment in experiments
            if experiment["properties"].get("role") == "baseline"
        ]
        candidate_experiments = sorted(
            (
                experiment
                for experiment in experiments
                if experiment["properties"].get("role") == "candidate"
            ),
            key=lambda experiment: experiment["properties"].get("iteration", -1),
        )
        if baseline_experiments:
            baseline = baseline_experiments[0]
            if (
                baseline["id"] != f"experiment:{properties['tag']}:000"
                or baseline["properties"].get("iteration") != 0
            ):
                raise GraphError(f"invalid baseline experiment ID or iteration: {run_id}")
        expected_candidate_iterations = list(range(1, len(candidate_experiments) + 1))
        if [
            experiment["properties"].get("iteration")
            for experiment in candidate_experiments
        ] != expected_candidate_iterations or any(
            experiment["id"]
            != f"experiment:{properties['tag']}:{experiment['properties']['iteration']:03d}"
            for experiment in candidate_experiments
        ):
            raise GraphError(f"invalid candidate experiment ID or iteration: {run_id}")
        completed = sum(
            experiment["properties"].get("status") in TERMINAL_EXPERIMENT_STATES
            for experiment in experiments
        )
        if completed != properties["completed_attempts"]:
            raise GraphError(f"completed attempt count does not match experiments: {run_id}")
        activated = properties["state"] in {"active", "complete", "shortfall"} or (
            properties["state"] == "aborted"
            and properties.get("aborted_from") == "active"
        )
        if activated:
            baselines = [
                experiment
                for experiment in experiments
                if experiment["properties"].get("role") == "baseline"
            ]
            if len(baselines) != 1 or properties.get("incumbent_commit") is None:
                raise GraphError(f"activated run must have a baseline and incumbent: {run_id}")
            baseline = baselines[0]
            if baseline["properties"]["device"] != properties.get("device"):
                raise GraphError(f"run and baseline devices differ: {run_id}")
            kept = sorted(
                (
                    experiment
                    for experiment in experiments
                    if experiment["properties"].get("status") == "kept"
                ),
                key=lambda experiment: experiment["properties"]["iteration"],
            )
            incumbent_experiment = kept[-1] if kept else baseline
            produced = _matching_edges(
                graph, source=incumbent_experiment["id"], predicate="PRODUCED"
            )[0]
            incumbent_commit = node_index[produced["target"]]["properties"]["sha"]
            incumbent_mean = incumbent_experiment["properties"]["mean_val_bpb"]
            if (
                properties["incumbent_commit"] != incumbent_commit
                or properties["incumbent_mean_bpb"] != incumbent_mean
            ):
                raise GraphError(f"run incumbent does not match experiment lineage: {run_id}")
        if properties["state"] == "complete" and completed != properties["requested_attempts"]:
            raise GraphError(f"complete run has an attempt shortfall: {run_id}")
        if properties["state"] == "shortfall" and (
            completed >= properties["requested_attempts"]
            or any(edge["properties"]["status"] == "pending" for edge in selections)
        ):
            raise GraphError(f"invalid shortfall state: {run_id}")

    unfinished_runs = [
        node["id"]
        for node in graph["nodes"]
        if node["type"] == "run"
        and node["properties"]["state"] in {"preparing", "frozen", "active"}
    ]
    if len(unfinished_runs) > 1:
        raise GraphError("only one run may be nonterminal")


def load_graph(path: Path, *, allow_missing: bool = False) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        if allow_missing:
            return empty_graph()
        raise GraphError(f"graph does not exist: {path}; run `init` first")
    try:
        graph = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GraphError(f"could not read graph {path}: {exc}") from exc
    validate_graph(graph)
    return graph


def _atomic_write(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def save_graph(path: Path, graph: dict[str, Any]) -> None:
    validate_graph(graph)
    canonical = {
        "schema_version": graph["schema_version"],
        "nodes": sorted(graph["nodes"], key=lambda node: node["id"]),
        "edges": sorted(
            graph["edges"],
            key=lambda edge: (edge["source"], edge["predicate"], edge["target"]),
        ),
    }
    _atomic_write(Path(path), json.dumps(canonical, indent=2, sort_keys=True) + "\n")


def initialize(path: Path) -> dict[str, Any]:
    if Path(path).exists():
        graph = load_graph(path)
        return {"status": "exists", "path": str(path), "nodes": len(graph["nodes"])}
    save_graph(path, empty_graph())
    return {"status": "created", "path": str(path), "nodes": 0}


def start_run(
    graph: dict[str, Any], *, tag: str, attempts: int, baseline_commit: str
) -> dict[str, Any]:
    if attempts <= 0:
        raise GraphError("attempts must be positive")
    unfinished = [
        node["id"]
        for node in graph["nodes"]
        if node["type"] == "run"
        and node["properties"].get("state") in {"preparing", "frozen", "active"}
    ]
    if unfinished:
        raise GraphError(f"finish the existing run before starting another: {unfinished[0]}")
    tag = _require_slug(tag, "run tag")
    run_id = _run_id(tag)
    baseline_commit = _require_commit(baseline_commit)
    _add_node(
        graph,
        run_id,
        "run",
        {
            "tag": tag,
            "requested_attempts": attempts,
            "backup_hypotheses": BACKUP_HYPOTHESES,
            "threshold": DEFAULT_THRESHOLD,
            "baseline_commit": baseline_commit,
            "state": "preparing",
            "completed_attempts": 0,
            "device": None,
            "incumbent_commit": None,
            "incumbent_mean_bpb": None,
            "aborted_from": None,
            "abort_reason": "",
        },
    )
    return {"status": "preparing", "run_id": run_id, "required_hypotheses": attempts + 2}


def add_paper(
    graph: dict[str, Any], *, arxiv_id: str, title: str, summary_path: str | None
) -> dict[str, Any]:
    normalized = normalize_arxiv_id(arxiv_id)
    node_id = f"paper:arxiv:{normalized}"
    properties = {
        "arxiv_id": normalized,
        "arxiv_url": f"https://arxiv.org/abs/{normalized}",
        "title": _require_text(title, "title"),
        "summary_paths": [summary_path.strip()] if summary_path else [],
    }
    existing = _nodes(graph).get(node_id)
    if existing is not None:
        identity = {
            key: existing["properties"].get(key)
            for key in ("arxiv_id", "arxiv_url", "title")
        }
        if existing["type"] != "paper" or identity != {
            key: properties[key] for key in ("arxiv_id", "arxiv_url", "title")
        }:
            raise GraphError(f"paper already exists with different properties: {node_id}")
        if summary_path and summary_path.strip() not in existing["properties"]["summary_paths"]:
            existing["properties"]["summary_paths"].append(summary_path.strip())
            existing["properties"]["summary_paths"].sort()
            return {"status": "updated", "paper_id": node_id}
        return {"status": "exists", "paper_id": node_id}
    _add_node(graph, node_id, "paper", properties)
    return {"status": "created", "paper_id": node_id}


def add_evidence(
    graph: dict[str, Any], *, paper_id: str, slug: str, kind: str, claim: str,
    source_location: str, applicability: str
) -> dict[str, Any]:
    paper = _node(graph, paper_id, "paper")
    evidence_slug = _require_slug(slug, "evidence slug")
    if kind not in {"finding", "limitation"}:
        raise GraphError("evidence kind must be finding or limitation")
    node_id = f"evidence:{paper['properties']['arxiv_id']}:{evidence_slug}"
    properties = {
        "slug": evidence_slug,
        "kind": kind,
        "claim": _require_text(claim, "claim"),
        "source_location": _require_text(source_location, "source location"),
        "applicability": _require_text(applicability, "applicability"),
    }
    existing = _nodes(graph).get(node_id)
    if existing is not None:
        extracted = _matching_edges(
            graph, source=node_id, predicate="EXTRACTED_FROM", target=paper_id
        )
        if existing["type"] != "evidence" or existing["properties"] != properties or not extracted:
            raise GraphError(f"evidence already exists with different provenance: {node_id}")
        return {"status": "exists", "evidence_id": node_id}
    _add_node(graph, node_id, "evidence", properties)
    _add_edge(graph, node_id, "EXTRACTED_FROM", paper_id)
    return {"status": "created", "evidence_id": node_id}


def _hypothesis_was_attempted(graph: dict[str, Any], hypothesis_id: str) -> bool:
    return bool(_matching_edges(graph, predicate="TESTS", target=hypothesis_id))


def propose_hypothesis(
    graph: dict[str, Any], *, run_tag: str, method: str, hypothesis: str,
    fit: int, evidence_score: int, simplicity: int, supports: Sequence[str],
    limitations: Sequence[str], supersedes: str | None
) -> dict[str, Any]:
    run_id = _run_id(run_tag)
    run = _node(graph, run_id, "run")
    if run["properties"]["state"] != "preparing":
        raise GraphError("hypotheses can only be proposed while a run is preparing")
    method = _require_slug(method, "method")
    hypothesis_id = f"hypothesis:{method}"
    hypothesis_text = _require_text(hypothesis, "hypothesis")
    if not supports:
        raise GraphError("a hypothesis requires at least one supporting evidence ID")
    for evidence_id in supports:
        evidence_node = _node(graph, evidence_id, "evidence")
        if evidence_node["properties"].get("kind") != "finding":
            raise GraphError(f"supporting evidence must have kind finding: {evidence_id}")
    for evidence_id in limitations:
        evidence_node = _node(graph, evidence_id, "evidence")
        if evidence_node["properties"].get("kind") != "limitation":
            raise GraphError(f"limiting evidence must have kind limitation: {evidence_id}")
    _require_score(fit, "fit")
    _require_score(evidence_score, "evidence")
    _require_score(simplicity, "simplicity")

    existing = _nodes(graph).get(hypothesis_id)
    if existing is None:
        _add_node(
            graph,
            hypothesis_id,
            "hypothesis",
            {"method": method, "hypothesis": hypothesis_text},
        )
        for evidence_id in sorted(set(supports)):
            _add_edge(graph, hypothesis_id, "SUPPORTED_BY", evidence_id)
        for evidence_id in sorted(set(limitations)):
            _add_edge(graph, hypothesis_id, "LIMITED_BY", evidence_id)
        if supersedes == hypothesis_id:
            raise GraphError("a hypothesis cannot supersede itself")
        if supersedes is not None:
            _node(graph, supersedes, "hypothesis")
            _add_edge(graph, hypothesis_id, "SUPERSEDES", supersedes)
    else:
        if existing["type"] != "hypothesis" or existing["properties"] != {
            "method": method,
            "hypothesis": hypothesis_text,
        }:
            raise GraphError(f"method slug already identifies another hypothesis: {method}")
        existing_supports = {
            edge["target"]
            for edge in _matching_edges(
                graph, source=hypothesis_id, predicate="SUPPORTED_BY"
            )
        }
        existing_limits = {
            edge["target"]
            for edge in _matching_edges(
                graph, source=hypothesis_id, predicate="LIMITED_BY"
            )
        }
        if existing_supports != set(supports) or existing_limits != set(limitations):
            raise GraphError(
                "reusing a hypothesis requires identical evidence; create a versioned "
                "method and SUPERSEDES edge for a material revision"
            )
        if supersedes is not None:
            expected = _matching_edges(
                graph, source=hypothesis_id, predicate="SUPERSEDES", target=supersedes
            )
            if not expected:
                raise GraphError("reused hypothesis does not have the requested SUPERSEDES edge")

    if _hypothesis_was_attempted(graph, hypothesis_id):
        raise GraphError(
            f"hypothesis was already attempted: {hypothesis_id}; create a versioned successor"
        )
    _add_edge(
        graph,
        hypothesis_id,
        "CANDIDATE_FOR",
        run_id,
        {"fit": fit, "evidence": evidence_score, "simplicity": simplicity},
    )
    return {"status": "nominated", "hypothesis_id": hypothesis_id, "run_id": run_id}


def freeze_run(graph: dict[str, Any], *, tag: str) -> dict[str, Any]:
    run_id = _run_id(tag)
    run = _node(graph, run_id, "run")
    properties = run["properties"]
    if properties["state"] != "preparing":
        raise GraphError("only a preparing run can be frozen")
    candidates = [
        edge
        for edge in _matching_edges(graph, predicate="CANDIDATE_FOR", target=run_id)
        if not _hypothesis_was_attempted(graph, edge["source"])
    ]
    required = properties["requested_attempts"] + properties["backup_hypotheses"]
    if len(candidates) < required:
        raise GraphError(f"run needs at least {required} hypotheses; found {len(candidates)}")

    def key(edge: dict[str, Any]) -> tuple[int, int, int, str]:
        scores = edge["properties"]
        method = _node(graph, edge["source"], "hypothesis")["properties"]["method"]
        return (-scores["fit"], -scores["evidence"], -scores["simplicity"], method)

    chosen = sorted(candidates, key=key)[:required]
    for rank, candidate in enumerate(chosen, start=1):
        _add_edge(
            graph,
            candidate["source"],
            "SELECTED_FOR",
            run_id,
            {"rank": rank, "status": "pending", "notes": ""},
        )
    properties["state"] = "frozen"
    return {
        "status": "frozen",
        "run_id": run_id,
        "selected": [edge["source"] for edge in _selection_edges(graph, run_id)],
    }


def _hypothesis_details(graph: dict[str, Any], hypothesis_id: str) -> dict[str, Any]:
    hypothesis = _node(graph, hypothesis_id, "hypothesis")

    def evidence_details(predicate: str) -> list[dict[str, Any]]:
        details: list[dict[str, Any]] = []
        for edge in sorted(
            _matching_edges(graph, source=hypothesis_id, predicate=predicate),
            key=lambda item: item["target"],
        ):
            evidence = _node(graph, edge["target"], "evidence")
            paper_edges = _matching_edges(
                graph, source=evidence["id"], predicate="EXTRACTED_FROM"
            )
            paper = _node(graph, paper_edges[0]["target"], "paper")
            details.append(
                {
                    "evidence_id": evidence["id"],
                    **evidence["properties"],
                    "paper_id": paper["id"],
                    "arxiv_id": paper["properties"]["arxiv_id"],
                    "arxiv_url": paper["properties"]["arxiv_url"],
                    "title": paper["properties"]["title"],
                    "summary_paths": paper["properties"]["summary_paths"],
                }
            )
        return details

    return {
        "hypothesis_id": hypothesis_id,
        **hypothesis["properties"],
        "supporting_evidence": evidence_details("SUPPORTED_BY"),
        "limitations": evidence_details("LIMITED_BY"),
    }


def record_baseline(
    graph: dict[str, Any], *, tag: str, commit: str, val_bpb_1: float,
    val_bpb_2: float, device: str, peak_memory_mb: float
) -> dict[str, Any]:
    run_id = _run_id(tag)
    run = _node(graph, run_id, "run")
    properties = run["properties"]
    if properties["state"] != "frozen":
        raise GraphError("baseline can only be recorded for a frozen run")
    commit = _require_commit(commit)
    if commit != properties["baseline_commit"]:
        raise GraphError("baseline commit does not match the run's registered baseline")
    first = _require_finite(val_bpb_1, "val_bpb_1", nonnegative=True)
    second = _require_finite(val_bpb_2, "val_bpb_2", nonnegative=True)
    peak = _require_finite(peak_memory_mb, "peak_memory_mb", nonnegative=True)
    device = _require_device(device)
    mean = (first + second) / 2
    experiment_id = f"experiment:{properties['tag']}:000"
    _add_node(
        graph,
        experiment_id,
        "experiment",
        {
            "iteration": 0,
            "role": "baseline",
            "status": "baseline",
            "val_bpb_1": first,
            "val_bpb_2": second,
            "mean_val_bpb": mean,
            "device": device,
            "peak_memory_mb": peak,
            "reason": "",
        },
    )
    commit_id = _commit_node(graph, commit)
    _add_edge(graph, run_id, "CONTAINS", experiment_id)
    _add_edge(graph, experiment_id, "PRODUCED", commit_id)
    properties.update(
        {
            "state": "active",
            "device": device,
            "incumbent_commit": commit,
            "incumbent_mean_bpb": mean,
        }
    )
    return {"status": "active", "run_id": run_id, "baseline_mean_bpb": mean}


def next_hypothesis(graph: dict[str, Any], *, tag: str) -> dict[str, Any]:
    run_id = _run_id(tag)
    run = _node(graph, run_id, "run")
    open_experiments = [
        _node(graph, edge["target"], "experiment")
        for edge in _matching_edges(graph, source=run_id, predicate="CONTAINS")
        if _node(graph, edge["target"], "experiment")["properties"].get("status")
        in {"attempted", "awaiting_confirmation"}
    ]
    if open_experiments:
        experiment = open_experiments[0]
        test_edge = _matching_edges(
            graph, source=experiment["id"], predicate="TESTS"
        )[0]
        started_edge = _matching_edges(
            graph, source=experiment["id"], predicate="STARTED_FROM"
        )[0]
        produced_edge = _matching_edges(
            graph, source=experiment["id"], predicate="PRODUCED"
        )[0]
        details = _hypothesis_details(graph, test_edge["target"])
        details.update(
            {
                "status": "experiment_in_progress",
                "run_id": run_id,
                "experiment_id": experiment["id"],
                "experiment_status": experiment["properties"]["status"],
                "base_commit": _node(
                    graph, started_edge["target"], "commit"
                )["properties"]["sha"],
                "candidate_commit": _node(
                    graph, produced_edge["target"], "commit"
                )["properties"]["sha"],
                "val_bpb_1": experiment["properties"]["val_bpb_1"],
                "device": experiment["properties"]["device"],
                "next_action": (
                    "record-first"
                    if experiment["properties"]["status"] == "attempted"
                    else "record-confirmation"
                ),
            }
        )
        return details
    selection = _current_selection(graph, run_id)
    if selection is None:
        if run["properties"]["completed_attempts"] >= run["properties"]["requested_attempts"]:
            return {"status": "run_complete", "run_id": run_id}
        return {"status": "queue_exhausted", "run_id": run_id}
    details = _hypothesis_details(graph, selection["source"])
    details.update(
        {
            "status": "pending",
            "rank": selection["properties"]["rank"],
            "run_id": run_id,
            "incumbent_commit": run["properties"]["incumbent_commit"],
            "incumbent_mean_bpb": run["properties"]["incumbent_mean_bpb"],
            "threshold": run["properties"]["threshold"],
        }
    )
    return details


def skip_hypothesis(
    graph: dict[str, Any], *, tag: str, hypothesis_id: str, reason: str
) -> dict[str, Any]:
    run_id = _run_id(tag)
    selection = _current_selection(graph, run_id)
    if selection is None or selection["source"] != hypothesis_id:
        raise GraphError("only the current highest-ranked pending hypothesis can be skipped")
    selection["properties"].update(
        {"status": "skipped", "notes": _require_text(reason, "skip reason")}
    )
    return {"status": "skipped", "hypothesis_id": hypothesis_id, "run_id": run_id}


def start_experiment(
    graph: dict[str, Any], *, tag: str, hypothesis_id: str, base_commit: str,
    candidate_commit: str
) -> dict[str, Any]:
    run_id = _run_id(tag)
    run = _node(graph, run_id, "run")
    selection = _current_selection(graph, run_id)
    if selection is None or selection["source"] != hypothesis_id:
        raise GraphError("only the current highest-ranked pending hypothesis can be attempted")
    if _hypothesis_was_attempted(graph, hypothesis_id):
        raise GraphError(f"hypothesis was already attempted: {hypothesis_id}")
    if any(
        node["type"] == "experiment"
        and node["properties"].get("status") in {"attempted", "awaiting_confirmation"}
        and _matching_edges(
            graph, source=run_id, predicate="CONTAINS", target=node["id"]
        )
        for node in graph["nodes"]
    ):
        raise GraphError("another experiment is awaiting a result")
    base_commit = _require_commit(base_commit)
    candidate_commit = _require_commit(candidate_commit)
    if base_commit != run["properties"]["incumbent_commit"]:
        raise GraphError("base commit does not match the current incumbent")
    if candidate_commit == base_commit:
        raise GraphError("candidate commit must differ from the incumbent commit")
    iteration = run["properties"]["completed_attempts"] + 1
    experiment_id = f"experiment:{run['properties']['tag']}:{iteration:03d}"
    _add_node(
        graph,
        experiment_id,
        "experiment",
        {
            "iteration": iteration,
            "role": "candidate",
            "status": "attempted",
            "incumbent_mean_before": run["properties"]["incumbent_mean_bpb"],
            "threshold": run["properties"]["threshold"],
            "val_bpb_1": None,
            "val_bpb_2": None,
            "mean_val_bpb": None,
            "device": None,
            "peak_memory_mb": None,
            "reason": "",
        },
    )
    _add_edge(graph, run_id, "CONTAINS", experiment_id)
    _add_edge(graph, experiment_id, "TESTS", hypothesis_id)
    _add_edge(graph, experiment_id, "STARTED_FROM", _commit_node(graph, base_commit))
    _add_edge(graph, experiment_id, "PRODUCED", _commit_node(graph, candidate_commit))
    selection["properties"].update({"status": "attempted", "notes": ""})
    return {"status": "attempted", "experiment_id": experiment_id, "iteration": iteration}


def _experiment_run(graph: dict[str, Any], experiment_id: str) -> dict[str, Any]:
    run_edges = _matching_edges(graph, predicate="CONTAINS", target=experiment_id)
    if len(run_edges) != 1:
        raise GraphError(f"experiment must belong to exactly one run: {experiment_id}")
    return _node(graph, run_edges[0]["source"], "run")


def _finish_experiment(
    graph: dict[str, Any], experiment: dict[str, Any], outcome: str, reason: str = ""
) -> None:
    if outcome not in TERMINAL_EXPERIMENT_STATES:
        raise GraphError(f"invalid terminal outcome: {outcome}")
    run = _experiment_run(graph, experiment["id"])
    selection = _experiment_selection(graph, experiment["id"])
    experiment["properties"].update({"status": outcome, "reason": reason})
    selection["properties"].update({"status": outcome, "notes": reason})
    run["properties"]["completed_attempts"] += 1


def record_first(
    graph: dict[str, Any], *, experiment_id: str, val_bpb: float,
    device: str, peak_memory_mb: float
) -> dict[str, Any]:
    experiment = _node(graph, experiment_id, "experiment")
    properties = experiment["properties"]
    if properties["role"] != "candidate" or properties["status"] != "attempted":
        raise GraphError("first result requires an attempted candidate experiment")
    run = _experiment_run(graph, experiment_id)
    device = _require_device(device)
    if device != run["properties"]["device"]:
        raise GraphError("experiment device must match the baseline device")
    score = _require_finite(val_bpb, "val_bpb", nonnegative=True)
    peak = _require_finite(peak_memory_mb, "peak_memory_mb", nonnegative=True)
    properties.update({"val_bpb_1": score, "device": device, "peak_memory_mb": peak})
    qualifies = score <= properties["incumbent_mean_before"] - properties["threshold"]
    if not qualifies:
        _finish_experiment(graph, experiment, "discarded", "first run did not meet threshold")
        return {"status": "discarded", "experiment_id": experiment_id, "val_bpb_1": score}
    properties["status"] = "awaiting_confirmation"
    selection = _experiment_selection(graph, experiment_id)
    selection["properties"]["status"] = "awaiting_confirmation"
    return {
        "status": "confirmation_required",
        "experiment_id": experiment_id,
        "val_bpb_1": score,
    }


def record_confirmation(
    graph: dict[str, Any], *, experiment_id: str, val_bpb: float,
    device: str, peak_memory_mb: float
) -> dict[str, Any]:
    experiment = _node(graph, experiment_id, "experiment")
    properties = experiment["properties"]
    if properties["status"] != "awaiting_confirmation":
        raise GraphError("confirmation requires an experiment awaiting confirmation")
    device = _require_device(device)
    run = _experiment_run(graph, experiment_id)
    if device != run["properties"]["device"] or device != properties["device"]:
        raise GraphError("confirmation device must match the baseline and first run")
    second = _require_finite(val_bpb, "val_bpb", nonnegative=True)
    peak = _require_finite(peak_memory_mb, "peak_memory_mb", nonnegative=True)
    mean = (properties["val_bpb_1"] + second) / 2
    properties.update(
        {
            "val_bpb_2": second,
            "mean_val_bpb": mean,
            "peak_memory_mb": max(properties["peak_memory_mb"], peak),
        }
    )
    kept = mean <= properties["incumbent_mean_before"] - properties["threshold"]
    outcome = "kept" if kept else "discarded"
    reason = "confirmed improvement" if kept else "two-run mean did not meet threshold"
    _finish_experiment(graph, experiment, outcome, reason)
    if kept:
        run = _experiment_run(graph, experiment_id)
        produced = _matching_edges(graph, source=experiment_id, predicate="PRODUCED")
        commit = _node(graph, produced[0]["target"], "commit")["properties"]["sha"]
        run["properties"].update(
            {"incumbent_commit": commit, "incumbent_mean_bpb": mean}
        )
    return {"status": outcome, "experiment_id": experiment_id, "mean_val_bpb": mean}


def record_crash(
    graph: dict[str, Any], *, experiment_id: str, reason: str
) -> dict[str, Any]:
    experiment = _node(graph, experiment_id, "experiment")
    if experiment["properties"]["status"] not in {"attempted", "awaiting_confirmation"}:
        raise GraphError("only an unfinished candidate experiment can be marked crashed")
    reason = _require_text(reason, "crash reason")
    _finish_experiment(graph, experiment, "crashed", reason)
    return {"status": "crashed", "experiment_id": experiment_id}


def finish_run(graph: dict[str, Any], *, tag: str) -> dict[str, Any]:
    run_id = _run_id(tag)
    run = _node(graph, run_id, "run")
    properties = run["properties"]
    if properties["state"] != "active":
        raise GraphError("only an active run can be finished")
    open_experiments = [
        node
        for node in graph["nodes"]
        if node["type"] == "experiment"
        and node["properties"].get("status") in {"attempted", "awaiting_confirmation"}
        and _matching_edges(graph, source=run_id, predicate="CONTAINS", target=node["id"])
    ]
    if open_experiments:
        raise GraphError("cannot finish while an experiment is awaiting a result")
    if properties["completed_attempts"] >= properties["requested_attempts"]:
        properties["state"] = "complete"
        return {"status": "complete", "run_id": run_id, "shortfall": 0}
    if _current_selection(graph, run_id) is not None:
        raise GraphError("eligible hypotheses remain; continue the experiment loop")
    properties["state"] = "shortfall"
    shortfall = properties["requested_attempts"] - properties["completed_attempts"]
    return {"status": "shortfall", "run_id": run_id, "shortfall": shortfall}


def abort_run(graph: dict[str, Any], *, tag: str, reason: str) -> dict[str, Any]:
    run_id = _run_id(tag)
    run = _node(graph, run_id, "run")
    properties = run["properties"]
    if properties["state"] not in {"preparing", "frozen", "active"}:
        raise GraphError("only a nonterminal run can be aborted")
    open_experiments = [
        node
        for node in graph["nodes"]
        if node["type"] == "experiment"
        and node["properties"].get("status") in {"attempted", "awaiting_confirmation"}
        and _matching_edges(graph, source=run_id, predicate="CONTAINS", target=node["id"])
    ]
    if open_experiments:
        raise GraphError("record the unfinished experiment before aborting the run")
    previous_state = properties["state"]
    properties.update(
        {
            "state": "aborted",
            "aborted_from": previous_state,
            "abort_reason": _require_text(reason, "abort reason"),
        }
    )
    return {"status": "aborted", "run_id": run_id, "aborted_from": previous_state}


def graph_history(graph: dict[str, Any]) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    for edge in sorted(
        _matching_edges(graph, predicate="TESTS"), key=lambda item: item["source"]
    ):
        experiment = _node(graph, edge["source"], "experiment")
        hypothesis = _node(graph, edge["target"], "hypothesis")
        attempts.append(
            {
                "experiment_id": experiment["id"],
                "hypothesis_id": hypothesis["id"],
                "method": hypothesis["properties"]["method"],
                "status": experiment["properties"]["status"],
                "mean_val_bpb": experiment["properties"].get("mean_val_bpb"),
            }
        )
    return {"status": "ok", "attempted_hypotheses": attempts}


def run_status(graph: dict[str, Any], *, tag: str) -> dict[str, Any]:
    run_id = _run_id(tag)
    run = _nodes(graph).get(run_id)
    if run is None:
        return {"status": "absent", "run_id": run_id}
    if run["type"] != "run":
        raise GraphError(f"{run_id} is not a run node")
    counts = {status: 0 for status in sorted(SELECTION_STATES)}
    for selection in _selection_edges(graph, run_id):
        counts[selection["properties"]["status"]] += 1
    properties = run["properties"]
    return {
        "status": "ok",
        "run_id": run_id,
        "state": properties["state"],
        "requested_attempts": properties["requested_attempts"],
        "completed_attempts": properties["completed_attempts"],
        "candidate_count": len(
            _matching_edges(graph, predicate="CANDIDATE_FOR", target=run_id)
        ),
        "selected_count": len(_selection_edges(graph, run_id)),
        "incumbent_commit": properties["incumbent_commit"],
        "incumbent_mean_bpb": properties["incumbent_mean_bpb"],
        "selection_counts": counts,
    }


def _tsv_text(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    import io

    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


def export_hypotheses(graph: dict[str, Any], *, tag: str, output: Path) -> dict[str, Any]:
    run_id = _run_id(tag)
    run = _node(graph, run_id, "run")
    if not _selection_edges(graph, run_id):
        raise GraphError("hypotheses can only be exported after the run is frozen")
    rows: list[list[Any]] = []
    for selection in _selection_edges(graph, run_id):
        hypothesis_id = selection["source"]
        hypothesis = _node(graph, hypothesis_id, "hypothesis")
        candidate = _matching_edges(
            graph, source=hypothesis_id, predicate="CANDIDATE_FOR", target=run_id
        )[0]
        evidence_ids = sorted(
            edge["target"]
            for edge in _matching_edges(
                graph, source=hypothesis_id, predicate="SUPPORTED_BY"
            )
        )
        arxiv_ids: set[str] = set()
        for evidence_id in evidence_ids:
            extracted = _matching_edges(
                graph, source=evidence_id, predicate="EXTRACTED_FROM"
            )[0]
            paper = _node(graph, extracted["target"], "paper")
            arxiv_ids.add(paper["properties"]["arxiv_id"])
        scores = candidate["properties"]
        rows.append(
            [
                selection["properties"]["rank"],
                hypothesis_id,
                hypothesis["properties"]["method"],
                hypothesis["properties"]["hypothesis"],
                ";".join(evidence_ids),
                ";".join(sorted(arxiv_ids)),
                scores["fit"],
                scores["evidence"],
                scores["simplicity"],
            ]
        )
    header = [
        "rank",
        "hypothesis_id",
        "method",
        "hypothesis",
        "evidence_ids",
        "arxiv_sources",
        "fit",
        "evidence",
        "simplicity",
    ]
    _atomic_write(Path(output), _tsv_text(header, rows))
    return {"status": "exported", "path": str(output), "rows": len(rows)}


def _edge_target(graph: dict[str, Any], source: str, predicate: str) -> str | None:
    edges = _matching_edges(graph, source=source, predicate=predicate)
    return edges[0]["target"] if edges else None


def export_results(graph: dict[str, Any], *, tag: str, output: Path) -> dict[str, Any]:
    run_id = _run_id(tag)
    run = _node(graph, run_id, "run")
    if not _matching_edges(graph, source=run_id, predicate="CONTAINS"):
        raise GraphError("results can only be exported after the baseline is recorded")
    experiments = [
        _node(graph, edge["target"], "experiment")
        for edge in _matching_edges(graph, source=run_id, predicate="CONTAINS")
    ]
    experiments.sort(key=lambda node: node["properties"]["iteration"])
    rows: list[list[Any]] = []
    for experiment in experiments:
        properties = experiment["properties"]
        hypothesis_target = _edge_target(graph, experiment["id"], "TESTS")
        hypothesis = (
            _node(graph, hypothesis_target, "hypothesis") if hypothesis_target else None
        )
        started = _edge_target(graph, experiment["id"], "STARTED_FROM")
        produced = _edge_target(graph, experiment["id"], "PRODUCED")
        base_commit = _node(graph, started, "commit")["properties"]["sha"] if started else "NA"
        candidate_commit = (
            _node(graph, produced, "commit")["properties"]["sha"] if produced else "NA"
        )

        def value(name: str) -> Any:
            result = properties.get(name)
            return "NA" if result is None else result

        rows.append(
            [
                properties["iteration"],
                experiment["id"],
                hypothesis_target or "NA",
                hypothesis["properties"]["method"] if hypothesis else "baseline",
                base_commit,
                candidate_commit,
                value("val_bpb_1"),
                value("val_bpb_2"),
                value("mean_val_bpb"),
                value("device"),
                value("peak_memory_mb"),
                "keep" if properties["status"] == "baseline" else properties["status"],
            ]
        )
    header = [
        "iteration",
        "experiment_id",
        "hypothesis_id",
        "method",
        "base_commit",
        "candidate_commit",
        "val_bpb_1",
        "val_bpb_2",
        "mean_val_bpb",
        "device",
        "peak_memory_mb",
        "status",
    ]
    _atomic_write(Path(output), _tsv_text(header, rows))
    return {"status": "exported", "path": str(output), "rows": len(rows)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH_PATH)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init", help="Create or validate the knowledge graph")

    start_parser = subparsers.add_parser("start-run", help="Begin research preparation")
    start_parser.add_argument("--tag", required=True)
    start_parser.add_argument("--attempts", type=int, default=10)
    start_parser.add_argument("--baseline-commit", required=True)

    paper_parser = subparsers.add_parser("add-paper")
    paper_parser.add_argument("--arxiv-id", required=True)
    paper_parser.add_argument("--title", required=True)
    paper_parser.add_argument("--summary-path")

    evidence_parser = subparsers.add_parser("add-evidence")
    evidence_parser.add_argument("--paper", required=True)
    evidence_parser.add_argument("--slug", required=True)
    evidence_parser.add_argument("--kind", choices=("finding", "limitation"), required=True)
    evidence_parser.add_argument("--claim", required=True)
    evidence_parser.add_argument("--source-location", required=True)
    evidence_parser.add_argument("--applicability", required=True)

    propose_parser = subparsers.add_parser("propose")
    propose_parser.add_argument("--run", required=True)
    propose_parser.add_argument("--method", required=True)
    propose_parser.add_argument("--hypothesis", required=True)
    propose_parser.add_argument("--fit", required=True, type=int)
    propose_parser.add_argument("--evidence-score", required=True, type=int)
    propose_parser.add_argument("--simplicity", required=True, type=int)
    propose_parser.add_argument("--supports", required=True, nargs="+")
    propose_parser.add_argument("--limited-by", nargs="*", default=[])
    propose_parser.add_argument("--supersedes")

    freeze_parser = subparsers.add_parser("freeze-run")
    freeze_parser.add_argument("--tag", required=True)

    baseline_parser = subparsers.add_parser("record-baseline")
    baseline_parser.add_argument("--run", required=True)
    baseline_parser.add_argument("--commit", required=True)
    baseline_parser.add_argument("--val-bpb-1", required=True, type=float)
    baseline_parser.add_argument("--val-bpb-2", required=True, type=float)
    baseline_parser.add_argument("--device", required=True)
    baseline_parser.add_argument("--peak-memory-mb", required=True, type=float)

    next_parser = subparsers.add_parser("next")
    next_parser.add_argument("--run", required=True)

    status_parser = subparsers.add_parser("run-status")
    status_parser.add_argument("--run", required=True)

    skip_parser = subparsers.add_parser("skip")
    skip_parser.add_argument("--run", required=True)
    skip_parser.add_argument("--hypothesis", required=True)
    skip_parser.add_argument("--reason", required=True)

    experiment_parser = subparsers.add_parser("start-experiment")
    experiment_parser.add_argument("--run", required=True)
    experiment_parser.add_argument("--hypothesis", required=True)
    experiment_parser.add_argument("--base-commit", required=True)
    experiment_parser.add_argument("--candidate-commit", required=True)

    first_parser = subparsers.add_parser("record-first")
    first_parser.add_argument("--experiment", required=True)
    first_parser.add_argument("--val-bpb", required=True, type=float)
    first_parser.add_argument("--device", required=True)
    first_parser.add_argument("--peak-memory-mb", required=True, type=float)

    confirmation_parser = subparsers.add_parser("record-confirmation")
    confirmation_parser.add_argument("--experiment", required=True)
    confirmation_parser.add_argument("--val-bpb", required=True, type=float)
    confirmation_parser.add_argument("--device", required=True)
    confirmation_parser.add_argument("--peak-memory-mb", required=True, type=float)

    crash_parser = subparsers.add_parser("record-crash")
    crash_parser.add_argument("--experiment", required=True)
    crash_parser.add_argument("--reason", required=True)

    finish_parser = subparsers.add_parser("finish-run")
    finish_parser.add_argument("--run", required=True)

    abort_parser = subparsers.add_parser("abort-run")
    abort_parser.add_argument("--run", required=True)
    abort_parser.add_argument("--reason", required=True)

    hypotheses_parser = subparsers.add_parser("export-hypotheses")
    hypotheses_parser.add_argument("--run", required=True)
    hypotheses_parser.add_argument("--output", type=Path, default=DEFAULT_HYPOTHESES_PATH)

    results_parser = subparsers.add_parser("export-results")
    results_parser.add_argument("--run", required=True)
    results_parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)

    subparsers.add_parser("history")
    subparsers.add_parser("validate")
    return parser


def _dispatch(args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
    path: Path = args.graph
    if args.command == "init":
        return initialize(path), False
    graph = load_graph(path)
    changed = True
    if args.command == "start-run":
        result = start_run(
            graph, tag=args.tag, attempts=args.attempts, baseline_commit=args.baseline_commit
        )
    elif args.command == "add-paper":
        result = add_paper(
            graph,
            arxiv_id=args.arxiv_id,
            title=args.title,
            summary_path=args.summary_path,
        )
        changed = result["status"] != "exists"
    elif args.command == "add-evidence":
        result = add_evidence(
            graph,
            paper_id=args.paper,
            slug=args.slug,
            kind=args.kind,
            claim=args.claim,
            source_location=args.source_location,
            applicability=args.applicability,
        )
    elif args.command == "propose":
        result = propose_hypothesis(
            graph,
            run_tag=args.run,
            method=args.method,
            hypothesis=args.hypothesis,
            fit=args.fit,
            evidence_score=args.evidence_score,
            simplicity=args.simplicity,
            supports=args.supports,
            limitations=args.limited_by,
            supersedes=args.supersedes,
        )
    elif args.command == "freeze-run":
        result = freeze_run(graph, tag=args.tag)
    elif args.command == "record-baseline":
        result = record_baseline(
            graph,
            tag=args.run,
            commit=args.commit,
            val_bpb_1=args.val_bpb_1,
            val_bpb_2=args.val_bpb_2,
            device=args.device,
            peak_memory_mb=args.peak_memory_mb,
        )
    elif args.command == "next":
        result = next_hypothesis(graph, tag=args.run)
        changed = False
    elif args.command == "run-status":
        result = run_status(graph, tag=args.run)
        changed = False
    elif args.command == "skip":
        result = skip_hypothesis(
            graph, tag=args.run, hypothesis_id=args.hypothesis, reason=args.reason
        )
    elif args.command == "start-experiment":
        result = start_experiment(
            graph,
            tag=args.run,
            hypothesis_id=args.hypothesis,
            base_commit=args.base_commit,
            candidate_commit=args.candidate_commit,
        )
    elif args.command == "record-first":
        result = record_first(
            graph,
            experiment_id=args.experiment,
            val_bpb=args.val_bpb,
            device=args.device,
            peak_memory_mb=args.peak_memory_mb,
        )
    elif args.command == "record-confirmation":
        result = record_confirmation(
            graph,
            experiment_id=args.experiment,
            val_bpb=args.val_bpb,
            device=args.device,
            peak_memory_mb=args.peak_memory_mb,
        )
    elif args.command == "record-crash":
        result = record_crash(
            graph, experiment_id=args.experiment, reason=args.reason
        )
    elif args.command == "finish-run":
        result = finish_run(graph, tag=args.run)
    elif args.command == "abort-run":
        result = abort_run(graph, tag=args.run, reason=args.reason)
    elif args.command == "export-hypotheses":
        result = export_hypotheses(graph, tag=args.run, output=args.output)
        changed = False
    elif args.command == "export-results":
        result = export_results(graph, tag=args.run, output=args.output)
        changed = False
    elif args.command == "history":
        result = graph_history(graph)
        changed = False
    elif args.command == "validate":
        validate_graph(graph)
        result = {
            "status": "valid",
            "path": str(path),
            "nodes": len(graph["nodes"]),
            "edges": len(graph["edges"]),
        }
        changed = False
    else:  # pragma: no cover - argparse prevents this path
        raise GraphError(f"unknown command: {args.command}")
    if changed:
        save_graph(path, graph)
    return result, changed


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result, _ = _dispatch(args)
    except GraphError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
