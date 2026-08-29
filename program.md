# Device-adaptive autoresearch protocol

Your job is to improve a small byte-level language model through measured code
experiments. The primary metric is validation bits per byte (`val_bpb`); lower
is better.

## Safety boundary

- Work only on a dedicated `autoresearch/<tag>` branch created from a clean,
  committed baseline. Stop setup if the repository has no commit or has
  unrelated changes.
- During experiments, modify only `train.py`. Do not modify `prepare.py`, the
  corpus, tests, dependency files, or this protocol.
- Do not add dependencies, change the validation examples, shorten evaluation,
  or use validation data for training.
- Use `--device auto` so PyTorch selects CUDA when available and otherwise uses
  CPU. Keep the selected device constant across a run. Do not start background
  services or call hosted model APIs.
- Preserve untracked `results.tsv` and `run*.log` files when reverting code.

## Setup and baseline

1. Read `README.md`, `prepare.py`, `train.py`, and this file completely.
2. Agree on a short run tag. Verify `autoresearch/<tag>` does not exist, then
   create it with `git switch -c autoresearch/<tag>`.
3. Run `uv run prepare.py` and `uv run pytest -q`.
4. Create `results.tsv` with this tab-separated header:

   ```text
   commit\tval_bpb_1\tval_bpb_2\tmean_bpb\tdevice\tpeak_memory_mb\tstatus\tdescription
   ```

5. Run the unchanged baseline twice, saving output as `run-1.log` and
   `run-2.log`. Record both values and their mean as a `keep` row. The current
   commit and mean become the incumbent.

Use the exact experiment command below. Redirect output so training progress
does not flood the agent context.

```bash
uv run train.py > run-1.log 2>&1
```

Extract the stable result fields with:

```bash
grep "^val_bpb:\|^device:\|^peak_device_memory_mb:\|^num_steps:" run-1.log
```

## Experiment loop

Run the number of iterations requested by the human; default to 10 when no
limit was supplied.

For each iteration:

1. Inspect the incumbent `train.py` and choose one clear hypothesis. Prefer
   simple, interpretable changes and change one idea at a time.
2. Edit only `train.py`, run `uv run pytest -q`, and commit the candidate with a
   message describing the hypothesis.
3. Run the candidate once as `run-1.log`. If it crashes, inspect the final 50
   log lines. Fix and rerun only obvious implementation mistakes; otherwise log
   `crash` and discard it.
4. If the first `val_bpb` is at least `0.005` below the incumbent mean, run the
   same commit a second time as `run-2.log`. Otherwise log `discard` and revert.
5. Keep the candidate only when the mean of its two runs is at least `0.005`
   below the incumbent mean. Update the incumbent commit and score. Otherwise
   log `discard` and run `git reset --hard <incumbent-commit>`.
6. Append exactly one row to `results.tsv`. Use `NA` for a missing second result
   or crashed metric. Record the larger peak device-memory value when two runs
   occurred.

Equal scores favor the simpler implementation. Memory and throughput are
diagnostics, not selection criteria. Do not claim general language-model
progress: the result applies only to this corpus, evaluator, machine, selected
device, and 60-second budget.
