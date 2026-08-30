# Literature review and hypothesis preregistration

This is a standalone research-preparation protocol. It produces a frozen,
literature-grounded set of candidate experiments, but it does not run training,
modify `train.py`, or control the experiment loop in `program.md`.

First determine the requested number of hypotheses, `K`; use `K = 10` when the
human supplied no count.

## Literature review

1. Read the incumbent `train.py` completely and identify its architecture,
   optimizer, initialization, regularization, and fixed-budget constraints.
2. Search arXiv for work relevant to feasible improvements of this byte-level
   decoder-only Transformer. Select 3–5 papers that collectively support more
   than one plausible method; do not rely on abstracts alone.
3. For each selected paper, follow the repository's `read-arxiv-paper` skill:
   normalize the paper URL to `https://arxiv.org/src/<arxiv-id>`, download and
   unpack the TeX source, find its entrypoint, and recursively read the relevant
   included TeX files. Do not substitute a PDF-only or abstract-only review.
4. Write one source-grounded note per paper at
   `knowledge/summary_<tag>.md`. Each note must include the paper title, arXiv
   URL and ID, the specific evidence supporting a possible method, reported
   limitations, and applicability (or non-applicability) to the incumbent
   byte-level Transformer under this repository's fixed harness.

## Hypothesis preregistration

1. Derive a candidate pool containing at least `K + 2` distinct, feasible
   hypotheses. Exclude any idea that needs a change outside `train.py`, a new
   dependency, a different evaluator or validation set, a different corpus, or
   a different time budget. Each hypothesis must state one testable change and
   cite at least one reviewed arXiv source.
2. Score every candidate from 1–3 on each criterion:
   - `fit`: 3 is directly applicable to the incumbent and constraints; 2 needs
     modest adaptation; 1 has only an indirect connection.
   - `evidence`: 3 has direct empirical support in the cited source; 2 has
     related empirical or strong analytical support; 1 is preliminary.
   - `simplicity`: 3 is a small isolated change; 2 is moderate; 1 is extensive
     but still confined to `train.py`.
3. Sort descending by the numeric tuple `(fit, evidence, simplicity)`, then
   ascending by the unique Git-safe `method` slug as a stable tie-breaker.
4. Retain exactly the first `K` rows and assign ranks `1` through `K` plus
   stable IDs such as `H001`.

Create `hypotheses.tsv` with this exact tab-separated header:

```text
rank\thypothesis_id\tmethod\thypothesis\tarxiv_sources\tfit\tevidence\tsimplicity
```

Use semicolon-separated arXiv IDs or URLs in `arxiv_sources`. Verify the row
count, score range, source citations, unique ranks, IDs, method slugs, and sort
order. The completed file is a frozen proposal snapshot: do not add experiment
status fields or mutate it during later experiment runs.

`knowledge/` and `hypotheses.tsv` are ignored local preparation artifacts. The
experiment protocol does not require, read, or update either artifact.
