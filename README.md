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

## Start recursive research

First commit the working baseline. Then ask Codex to read `program.md` and start
an experiment run with a tag and iteration count, for example:

```text
Read program.md and run 10 autoresearch experiments with tag aug29.
```

The protocol creates one branch per iteration from the current incumbent,
records untracked train/validation losses in `results.tsv`, and retains only
the best experiment branch after the run. It does not embed API keys, call a
hosted LLM, or launch an unattended controller.

## Tests

```bash
UV_CACHE_DIR=/tmp/ai4sci-llm-uv-cache uv run pytest -q
```

The tests cover checksum enforcement, deterministic data separation and
batching, evaluator behavior, causal masking, argument validation, and a tiny
CPU training smoke run.

## Limits

Tiny Shakespeare is useful for validating the loop but is not evidence of
broad language ability. A lower BPB here does not establish improvement on
other datasets, tasks, hardware, random seeds, or larger models.
