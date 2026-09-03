# Device-Adaptive LLM Autoresearch

A small, reproducible experiment in recursive LLM research. A coding agent
changes one bounded training file, trains a byte-level Transformer for a fixed
time budget, measures validation bits per byte, and keeps only confirmed
improvements.

This project studies the **research loop**, not recursive weight self-training:
Codex proposes changes to the model architecture, optimizer, or training
strategy in `train.py`; the fixed harness in `prepare.py` decides whether those
changes improved the model.

## Experiment contract

- Corpus: [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare),
  pinned by SHA-256.
- Tokens: raw UTF-8 bytes, giving a fixed vocabulary of 256.
- Split: first 90% for training and final 10% for validation.
- Model: an 8-layer, 512-wide decoder-only Transformer using FP16 mixed
  precision on CUDA, with a full-precision CPU fallback.
- Budget: 5 minutes of optimizer time per run.
- Primary metric: validation bits per byte (`val_bpb`), lower is better.
- Confirmation: a candidate must improve mean BPB by at least 0.005 across two
  runs before it replaces the incumbent.

The validation set, batching, evaluator, and time budget live in `prepare.py`.
Autonomous experiments may modify only `train.py`.

## Setup

The project uses Python 3.12 and CUDA-enabled PyTorch through `uv`. Runtime
selection is automatic: CUDA is preferred when PyTorch can access the GPU,
otherwise the same code falls back to CPU.

```bash
UV_CACHE_DIR=/tmp/ai4sci-llm-uv-cache uv sync
UV_CACHE_DIR=/tmp/ai4sci-llm-uv-cache uv run prepare.py
```

The preparation command downloads 1,115,394 bytes to
`data/tinyshakespeare.txt`, verifies checksum
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`,
and reports the deterministic split sizes.

## Run one experiment

```bash
UV_CACHE_DIR=/tmp/ai4sci-llm-uv-cache uv run train.py
```

For a quick smoke run:

```bash
UV_CACHE_DIR=/tmp/ai4sci-llm-uv-cache \
  uv run train.py --max-steps 1 --time-budget 5
```

Every run writes `losses.svg`, plotting per-step training loss and validation
loss at 10-second checkpoints on the same bits-per-byte scale. Checkpoint
evaluation time is excluded from the fixed optimizer budget. Use `--plot-path`
or `--evaluation-interval` to change the output path or checkpoint frequency.

The run also prints stable fields for recent training BPB, validation BPB,
timing, peak resident memory, selected device, GPU/CPU peak memory, tokens
processed, optimizer steps,
parameter count, and the graph path. Because training is wall-clock bounded,
results are meaningful only on the same machine and device under similar load.
Recent training BPB is the mean of the final 50 optimizer-step losses.

Use `--device cpu` to force the fallback or `--device cuda` to require CUDA. A
CUDA override fails clearly when the installed driver or sandbox does not expose
the GPU.

## Build the research knowledge graph

Literature review, hypothesis preregistration, and experiment outcomes are
connected through a local provenance graph. Ask Codex to read
`research-preparation.md`, choose an experiment count and run tag, and prepare
the evidence-backed queue, for example:

```text
Read research-preparation.md and prepare 10 experiments with tag sep03.
```

The preparation protocol fully reads the TeX sources of 3–5 relevant arXiv
papers, saves source-grounded notes under `knowledge/`, and records paper,
evidence, and hypothesis nodes in `knowledge-graph.json`. It ranks and freezes
two more hypotheses than the requested experiment count, giving the run a small
backup queue. `hypotheses.tsv` is a generated, human-readable snapshot.

The graph is cumulative across runs. Exact hypotheses that were already
attempted are ineligible; a material revision uses a new method slug linked to
its predecessor. The graph is ignored by Git and contains the canonical mutable
state, while the TSV files are generated exports.

The graph CLI uses only the Python standard library:

```bash
uv run knowledge_graph.py init
uv run knowledge_graph.py validate
uv run knowledge_graph.py history
```

## Start recursive research

First commit the working baseline. Then ask Codex to read `program.md` and start
an experiment run with a tag and iteration count, for example:

```text
Read program.md and run 10 autoresearch experiments with tag aug29.
```

For each iteration, the protocol asks the graph for the highest-ranked pending
hypothesis and its supporting evidence, creates a method-named branch, and
modifies only `train.py`. The graph validates experiment state, applies the
two-run acceptance rule, advances the incumbent, and generates `results.tsv`.
Semantically incompatible hypotheses are skipped with a reason; the run reports
a shortfall rather than inventing methods if its frozen queue is exhausted.

`knowledge-graph.json`, `results.tsv`, `knowledge/`, and `hypotheses.tsv` are
ignored local records, so they survive ordinary branch switching without
entering candidate commits. The workflows do not embed API keys, call a hosted
LLM, add an arXiv client or graph service, or launch an unattended process.

## Housekeeping

Use `make help` to list cleanup commands. Pipeline results and preparation
artifacts have separate guarded targets:

```bash
make FORCE=1 clean-results
make FORCE=1 clean-preparation
make FORCE=1 clean-graph
```

`make FORCE=1 clean-records` removes both sets, while
`make FORCE=1 clean-experiments` also removes disposable run output. Neither
command removes the cumulative graph; only `clean-graph` does that.
`clean-preparation` may remove Markdown note files, but their extracted claims,
source locations, arXiv links, and prior note paths remain in the graph.

## Tests

```bash
UV_CACHE_DIR=/tmp/ai4sci-llm-uv-cache uv run pytest -q
```

The tests cover knowledge-graph validation and workflow transitions, checksum
enforcement, deterministic data separation and batching, evaluator behavior,
causal masking, argument validation, and a tiny CPU training smoke run.

## Limits

Tiny Shakespeare is useful for validating the loop but is not evidence of
broad language ability. A lower BPB here does not establish improvement on
other datasets, tasks, hardware, random seeds, or larger models.
