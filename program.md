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
  reverting code. Training output is disposable: write it outside the
  repository and do not keep per-run logs or loss graphs.
- Keep this experiment pipeline independent from research preparation. Do not
  search literature, preregister a queue, or require, read, or update
  `hypotheses.tsv` or `knowledge/` as part of this protocol.

## Setup and baseline

1. Read `README.md`, `prepare.py`, `train.py`, and this file completely.
2. Identify the baseline and existing branches so unrelated branches remain
   protected throughout the run.
3. Run `uv run prepare.py` and `uv run pytest -q`.
4. Create `results.tsv` with this tab-separated header:

   ```text
   iteration\tmethod\tcommit\tval_bpb_1\tval_bpb_2\tmean_val_bpb\tdevice\tpeak_memory_mb\tstatus
   ```

5. Run the unchanged baseline twice. Record both values and their mean as a
   `keep` row. The current commit and mean become the incumbent.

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

Run the number of iterations requested by the human; default to 10 when no
limit was supplied.

For each iteration:

1. Inspect the incumbent `train.py` and choose one clear, relevant hypothesis.
   Select deliberately rather than randomly, avoid repeating an attempted
   method, prefer simple and interpretable changes, and change one idea at a
   time.
2. Create a uniquely named `<method-slug>` branch from the incumbent commit and
   switch to it. Verify the name does not already exist. The branch name must
   identify the method, not merely its iteration number.
3. Implement only the selected hypothesis in `train.py`, run `uv run pytest -q`,
   and commit the candidate with a message describing the hypothesis.
4. Run the candidate once and read its metrics. If it crashes, inspect the
   final 50 log lines. Fix and rerun only obvious implementation mistakes;
   otherwise log `crash` and discard it.
5. If the first `val_bpb` is at least `0.005` below the incumbent mean, run the
   same commit a second time. Otherwise log `discard`.
6. Keep the candidate only when the mean of its two runs is at least `0.005`
   below the incumbent mean. Update the incumbent branch, commit, and score;
   otherwise keep the incumbent unchanged.
7. Append exactly one row to `results.tsv` for every attempted method, including
   discarded and crashed candidates. Describe the method concretely in the
   `method` column. Record every observed validation BPB; use `NA` only for a
   run that was not performed or did not produce a metric. Record the larger
   peak device-memory value when two runs occurred.

## Final cleanup

After all iterations:

1. Verify that `results.tsv` contains the baseline and exactly one row for every
   attempted method, with all available validation losses recorded.
2. Select the branch with the lowest confirmed `mean_val_bpb`. A one-run score
   is not eligible to replace a confirmed two-run result. Equal confirmed
   scores favor the simpler implementation.
3. Switch to the winning branch and delete every other experiment branch
   created during this run. Never delete the baseline branch (`main`) or
   unrelated branches.

Memory and throughput are diagnostics, not selection criteria. Do not claim
general language-model progress: the result applies only to this corpus,
evaluator, machine, selected device, and 300-second budget.
