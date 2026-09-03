# Knowledge-graph research preparation

This protocol prepares the evidence-backed queue that drives one autoresearch
run. It does not train the model or modify `train.py`. The mutable source of
truth is the ignored, cumulative `knowledge-graph.json`; TSV files are generated
views only.

Determine the requested experiment count `N` and a unique Git-safe run tag.
Use `N = 10` when no count was supplied. Initialize and inspect prior history:

```bash
uv run knowledge_graph.py init
uv run knowledge_graph.py validate
uv run knowledge_graph.py history
uv run knowledge_graph.py run-status --run <tag>
```

If `run-status` reports that the tag is absent, create it with `start-run`. If
it is `preparing`, use its candidate count and resume evidence registration and
nomination without duplicating existing nodes. If it is already `frozen` or
`active`, preparation is finished. A terminal tag cannot be reused. If a
preparing or frozen run cannot continue, call `abort-run` with a reason before
starting a replacement tag.

## Literature review

1. Read the incumbent `train.py` completely and identify its architecture,
   optimizer, initialization, regularization, and fixed-budget constraints.
2. Use graph history to exclude unchanged methods that were already attempted.
3. Search arXiv for work relevant to feasible improvements of this byte-level
   decoder-only Transformer. Select 3–5 papers supporting more than one
   plausible method; do not rely on abstracts alone.
4. For each paper, follow the repository's `read-arxiv-paper` skill: download
   its TeX source, find the entrypoint, and recursively read the relevant
   included files. Write one `knowledge/summary_<paper-tag>.md` with title,
   versioned arXiv ID and URL, evidence, limitations, and applicability.
5. Register each paper with `add-paper`. Register specific findings and
   limitations with `add-evidence`, including a stable slug, source location,
   and applicability. Evidence claims—not whole papers—support hypotheses.

The graph CLI normalizes arXiv IDs and rejects duplicate IDs with conflicting
properties, empty claims, invalid evidence kinds, and dangling references.
Only the coordinating agent may mutate the graph. Parallel paper readers must
return structured findings for the coordinator to register sequentially.

## Hypothesis preregistration

1. Derive at least `N + 2` distinct hypotheses. Each must be confined to
   `train.py`, state one testable change, and cite at least one registered
   supporting evidence node. Exclude changes to dependencies, corpus,
   evaluator, validation data, or time budget.
2. Score each hypothesis from 1–3 for `fit`, `evidence`, and `simplicity`, using
   the definitions below, then register it with `propose` for this run:
   - `fit`: 3 is directly applicable; 2 needs modest adaptation; 1 is indirect.
   - `evidence`: 3 has direct empirical support; 2 has related empirical or
     strong analytical support; 1 is preliminary.
   - `simplicity`: 3 is a small isolated change; 2 is moderate; 1 is extensive
     but remains confined to `train.py`.
3. Use a globally unique Git-safe method slug. An existing unattempted
   hypothesis may be nominated again only with identical text and evidence.
   A material revision must use a new versioned slug and `--supersedes` the old
   hypothesis ID.
4. Freeze the run. The CLI sorts candidates by descending numeric tuple
   `(fit, evidence, simplicity)`, then ascending method slug, and selects exactly
   `N + 2`. It refuses to freeze an undersized or invalid queue.
5. Export and validate the frozen snapshot:

```bash
uv run knowledge_graph.py freeze-run --tag <tag>
uv run knowledge_graph.py export-hypotheses --run <tag>
uv run knowledge_graph.py validate
```

The generated `hypotheses.tsv` contains rank, graph ID, method, hypothesis,
evidence IDs, arXiv sources, and scores. Do not edit it. After freezing, the
run's membership, ranks, scores, evidence, and hypothesis definitions cannot
change; experiment execution may change only selection and run states.
