# Knowledge-graph-driven autoresearch protocol

Your job is to improve a small byte-level language model through measured code
experiments. The primary metric is validation bits per byte (`val_bpb`); lower
is better. The local knowledge graph supplies the frozen hypothesis queue and
is the canonical experiment record.

## Safety boundary

- Work only on dedicated `<method-slug>` branches created from a clean,
  committed baseline. Stop setup if the repository has no commit or has
  unrelated changes.
- Create every experiment branch from the current incumbent commit. During an
  experiment, modify and commit only `train.py`.
- Do not add dependencies, change validation examples, shorten evaluation, use
  validation data for training, or alter the corpus or fixed time budget.
- Use `--device auto` and keep the selected device constant throughout a run.
- Do not start services or call hosted model APIs. The graph CLI is local and
  dependency-free.
- Preserve `knowledge-graph.json`, `results.tsv`, `hypotheses.tsv`, and
  `knowledge/` across branch switches. Write training output outside the
  repository and do not keep per-run logs or graphs.
- Select methods only through `knowledge_graph.py next`. Never invent, reorder,
  or directly edit graph or TSV state during the experiment loop.

## Setup and baseline

1. Read `README.md`, `prepare.py`, `train.py`, this file, and
   `research-preparation.md` completely.
2. Identify the baseline and existing branches so unrelated branches remain
   protected. Determine the requested count `N` and unique run tag; default to
   10 experiments when no count was supplied.
3. Call `run-status --run <tag>`. For an absent or `preparing` run, complete
   `research-preparation.md` for the same tag, baseline commit, and `N`. For a
   `frozen` run, continue with data preparation and baseline measurement. For an
   `active` run, do not rerun the baseline; resume the experiment loop. A
   `complete`, `shortfall`, or `aborted` tag is historical and cannot be reused.
   Validate and export the current frozen queue before continuing:

   ```bash
   uv run knowledge_graph.py validate
   uv run knowledge_graph.py export-hypotheses --run <tag>
   uv run prepare.py
   uv run pytest -q
   ```

4. For a `frozen` run only, run the unchanged baseline twice with the exact
   command below and extract its stable metrics after each run:

   ```bash
   uv run train.py > /tmp/train-run.log 2>&1
   grep "^val_bpb:\|^device:\|^peak_device_memory_mb:\|^num_steps:" /tmp/train-run.log
   ```

5. For a `frozen` run only, record both scores, the larger peak-memory value,
   selected device, and exact baseline commit with `record-baseline`. The CLI
   stores the mean and activates the run. A device mismatch in later
   experiments is rejected.

## Experiment loop

Continue until the graph reports `run_complete` or `queue_exhausted`. If `next`
reports `experiment_in_progress` after an interruption, use its hypothesis,
branch commits, first score, and `next_action` to resume that experiment before
requesting another hypothesis.

1. Call `next --run <tag>`. Review its hypothesis, evidence claims, source
   locations, applicability, and limitations against the current incumbent.
2. If an earlier kept change made the hypothesis redundant or incompatible,
   call `skip` with its exact graph ID and a concrete reason. A skip does not
   count toward `N`; query `next` again.
3. Create a new branch whose name exactly matches the method slug, based on the
   incumbent commit returned by graph state. Verify that the name does not
   already exist locally or remotely before creating it. Implement only that
   hypothesis in `train.py`, run `uv run pytest -q`, and commit it.
4. Call `start-experiment` with the run tag, hypothesis ID, incumbent commit,
   and candidate commit. The CLI rejects out-of-order hypotheses, stale bases,
   duplicate tests, or another unfinished experiment.
5. Run the exact training command once. If it crashes, inspect the final 50 log
   lines. Fix and rerun only obvious implementation mistakes; otherwise call
   `record-crash` with a concise reason.
6. Call `record-first` with the validation BPB, device, and peak memory. The CLI
   immediately records `discarded` unless the score is at least `0.005` below
   the incumbent mean.
7. When `record-first` returns `confirmation_required`, run the same candidate
   commit again and call `record-confirmation`. The CLI records the second
   score and device, keeps the larger memory value, computes the mean, and selects `kept`
   only if the mean is at least `0.005` below the incumbent. A kept result
   atomically advances the incumbent commit and score.
8. Export `results.tsv` after every terminal outcome. Do not edit the export.

Every started experiment counts toward `N`, including discarded and crashed
candidates. Every attempted hypothesis is globally ineligible for an exact
retest in later runs; a new material variant requires a versioned method slug
and a `SUPERSEDES` graph edge.

## Final cleanup

1. Call `finish-run`. It records `complete` after `N` attempted experiments, or
   `shortfall` if no pending hypothesis remains. Do not invent a replacement.
2. Run `export-results` and `validate`. Verify the export contains a baseline
   plus exactly one row per attempted method and all available metrics.
3. Select the branch matching the graph's final incumbent. A one-run score is
   never eligible. Equal confirmed scores favor the existing incumbent.
4. Switch to the winning branch and delete only the disposable experiment
   branches created during this run. Never delete `main` or unrelated branches.
5. Call `run-status` and report its kept, discarded, crashed, skipped, and
   pending counts, plus any shortfall. State that results apply only to this
   corpus, evaluator, machine, device, and 300-second budget.
