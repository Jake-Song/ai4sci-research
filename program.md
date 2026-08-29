# Device-adaptive autoresearch protocol

Your job is to improve a small byte-level language model through measured code
experiments. The primary metric is validation bits per byte (`val_bpb`); lower
is better.

## Safety boundary

- Work only on dedicated `<method-slug>` branches created from a clean,
  committed baseline. Use a short, Git-safe name such as `dropout-030` that
  identifies the experiment method. Stop setup if the repository has no commit
  or has unrelated changes.
- Create every iteration branch from the current incumbent commit.
- During experiments, modify only `train.py`. Do not modify `prepare.py`, the
  corpus, tests, dependency files, or this protocol.
- Do not add dependencies, change the validation examples, shorten evaluation,
  or use validation data for training.
- Use `--device auto` so PyTorch selects CUDA when available and otherwise uses
  CPU. Keep the selected device constant across a run. Do not start background
  services or call hosted model APIs.
- Preserve the untracked `results.tsv` file when switching branches or
  reverting code. Also preserve the ignored `hypotheses.tsv` and `knowledge/`
  literature notes. Training output is disposable: write it outside the
  repository and do not keep per-run logs or loss graphs.
- Do not invent, randomly select, add, or reorder methods during the experiment
  loop. Every attempted method must come from the frozen, literature-grounded
  queue described below.

## Literature review and hypothesis preregistration

Complete this stage once per autoresearch run, before preparing data or running
the baseline. First determine the requested number of attempted experiments,
`N`; use `N = 10` when the human supplied no limit.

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
5. Derive a candidate pool containing at least `N + 2` distinct, feasible
   hypotheses. Exclude any idea that needs a change outside `train.py`, a new
   dependency, a different evaluator or validation set, a different corpus, or
   a different time budget. A hypothesis must state one testable change and
   cite at least one of the reviewed arXiv sources.
6. Score every remaining hypothesis from 1–3 on each criterion:
   - `fit`: 3 is directly applicable to the incumbent and constraints; 2 needs
     modest adaptation; 1 has only an indirect connection.
   - `evidence`: 3 has direct empirical support in the cited source; 2 has
     related empirical or strong analytical support; 1 is preliminary.
   - `simplicity`: 3 is a small isolated change; 2 is moderate; 1 is extensive
     but still confined to `train.py`.
7. Sort descending by the numeric tuple `(fit, evidence, simplicity)`, then
   ascending by the unique Git-safe `method` slug as a stable tie-breaker.
   Retain exactly the first `N + 2` rows, so the final two are backups, and
   assign ranks `1` through `N + 2` plus stable IDs such as `H001`.

Create `hypotheses.tsv` with this exact tab-separated header:

```text
rank\thypothesis_id\tmethod\thypothesis\tarxiv_sources\tfit\tevidence\tsimplicity\tstatus\tnotes
```

Use semicolon-separated arXiv IDs or URLs in `arxiv_sources`, `pending` as every
initial status, and an empty `notes` value. Before baseline training, verify the
row count, score range, source citations, unique ranks, IDs, and method slugs,
and the specified sort order. Then freeze the queue: ranks, IDs, methods,
hypotheses, sources, and scores must never change during the run. Only `status`
and `notes` may be updated. The allowed queue transitions are
`pending -> skipped` or `pending -> attempted -> kept|discarded|crashed`.

## Setup and baseline

1. Read `README.md`, `prepare.py`, `train.py`, and this file completely.
2. Identify the baseline and existing branches so unrelated branches remain
   protected throughout the run.
3. Confirm that the literature review is complete and `hypotheses.tsv` is
   frozen. Do not continue if there are fewer than `N + 2` eligible rows.
4. Run `uv run prepare.py` and `uv run pytest -q`.
5. Create `results.tsv` with this tab-separated header:

   ```text
   iteration\thypothesis_id\tmethod\tarxiv_sources\tcommit\tval_bpb_1\tval_bpb_2\tmean_val_bpb\tdevice\tpeak_memory_mb\tstatus
   ```

6. Run the unchanged baseline twice. Record both values and their mean as a
   `keep` row, using `NA` for its `hypothesis_id` and `arxiv_sources`. The
   current commit and mean become the incumbent.

Use the exact experiment command below. Redirect output so training progress
does not flood the agent context.

```bash
uv run train.py > /tmp/train-run.log 2>&1
```

Extract the stable result fields immediately after each run, before the next
run overwrites the log:

```bash
grep "^val_bpb:\|^device:\|^peak_device_memory_mb:\|^num_steps:" /tmp/train-run.log
```

## Experiment loop

Run exactly `N` attempted experiments. Skipped queue entries do not count as
experiments.

For each iteration:

1. Starting at the top of `hypotheses.tsv`, take the highest-ranked `pending`
   row. Recheck only whether that preregistered hypothesis remains applicable
   to the current incumbent; do not search literature or propose a replacement.
   If an earlier kept change made it redundant or incompatible, set its queue
   status to `skipped`, record the concrete reason in `notes`, and inspect the
   next-ranked pending row. A skip produces no `results.tsv` row and does not
   increment the iteration number.
2. If no pending executable row remains before `N` experiments have been
   attempted, stop the run and report the number of completed experiments and
   the shortfall. Never invent, add, or reorder a method to fill the gap.
3. For the selected row, set its queue status to `attempted`, then create a
   uniquely named `<method>` branch from the incumbent commit and
   switch to it. Verify the name does not already exist. The branch name must
   exactly match the preregistered method slug, not merely its iteration number.
4. Implement only the selected hypothesis in `train.py`, run `uv run pytest -q`,
   and commit the candidate with a message describing the hypothesis.
5. Run the candidate once and read its metrics. If it crashes, inspect the
   final 50 log lines. Fix and rerun only obvious implementation mistakes;
   otherwise log `crash`, set the queue status to `crashed`, summarize the
   failure in `notes`, and discard it.
6. If the first `val_bpb` is at least `0.005` below the incumbent mean, run the
   same commit a second time. Otherwise log `discard`.
7. Keep the candidate only when the mean of its two runs is at least `0.005`
   below the incumbent mean. Update the incumbent branch, commit, and score;
   otherwise keep the incumbent unchanged.
8. Append exactly one row to `results.tsv` for every attempted method, including
   discarded and crashed candidates. Copy `hypothesis_id`, `method`, and
   `arxiv_sources` verbatim from its frozen queue row. Record every observed
   validation BPB; use `NA` only for a run that was not performed or did not
   produce a metric. Record the larger peak device-memory value when two runs
   occurred.
9. For a completed candidate, set the queue status to `kept` or `discarded` to
   match the result; leave a failed candidate as `crashed`. Record a concise
   outcome in `notes`. Thus every attempted result maps to exactly one
   preregistered hypothesis and every non-pending queue row explains its state.

## Final cleanup

After all iterations:

1. Verify that `results.tsv` contains the baseline and exactly one row for every
   attempted method, with all available validation losses recorded. Every
   non-baseline row must match one frozen `hypothesis_id`, `method`, and
   `arxiv_sources` tuple in `hypotheses.tsv`; skipped rows must not appear.
2. Select the branch with the lowest confirmed `mean_val_bpb`. A one-run score
   is not eligible to replace a confirmed two-run result. Equal confirmed
   scores favor the simpler implementation.
3. Switch to the winning branch and delete every other experiment branch
   created during this run. Never delete the baseline branch (`main`) or
   unrelated branches.
4. Report the counts of kept, discarded, crashed, skipped, and still-pending
   hypotheses. If fewer than `N` experiments were attempted, report the
   shortfall explicitly.

Memory and throughput are diagnostics, not selection criteria. Do not claim
general language-model progress: the result applies only to this corpus,
evaluator, machine, selected device, and 300-second budget.
