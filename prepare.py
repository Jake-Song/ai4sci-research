#!/usr/bin/env python3
"""Prepare Tiny Shakespeare and provide the fixed research evaluation harness."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as F

CORPUS_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)
CORPUS_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
DEFAULT_DATA_PATH = Path("data/tinyshakespeare.txt")
TRAIN_FRACTION = 0.90
VOCAB_SIZE = 256
CONTEXT_LENGTH = 128
EVAL_BATCH_SIZE = 16
EVAL_BATCHES = 32
TIME_BUDGET_SECONDS = 300.0
RESEARCH_SEED = 42


def file_sha256(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_corpus(
    path: Path = DEFAULT_DATA_PATH,
    *,
    url: str = CORPUS_URL,
    expected_sha256: str = CORPUS_SHA256,
) -> Path:
    """Download the pinned corpus if necessary and verify its checksum."""
    path = Path(path)
    if path.exists():
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(
                f"Corpus checksum mismatch for {path}: expected "
                f"{expected_sha256}, got {actual}"
            )
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
            with temporary_path.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
        actual = file_sha256(temporary_path)
        if actual != expected_sha256:
            raise ValueError(
                f"Downloaded corpus checksum mismatch: expected "
                f"{expected_sha256}, got {actual}"
            )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_splits(path: Path = DEFAULT_DATA_PATH) -> tuple[torch.Tensor, torch.Tensor]:
    """Load the raw bytes and return deterministic contiguous train/validation splits."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Corpus not found at {path}. Run `uv run prepare.py` first."
        )
    raw = path.read_bytes()
    split_index = int(len(raw) * TRAIN_FRACTION)
    if split_index <= CONTEXT_LENGTH or len(raw) - split_index <= CONTEXT_LENGTH:
        raise ValueError(
            f"Corpus must contain more than {2 * CONTEXT_LENGTH} bytes; got {len(raw)}"
        )
    tokens = torch.tensor(list(raw), dtype=torch.long)
    return tokens[:split_index], tokens[split_index:]


def sample_batch(
    tokens: torch.Tensor,
    *,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample next-byte training examples using the supplied random generator."""
    if tokens.ndim != 1:
        raise ValueError("tokens must be a one-dimensional tensor")
    if len(tokens) <= block_size:
        raise ValueError(
            f"Need more than block_size={block_size} tokens; got {len(tokens)}"
        )
    starts = torch.randint(
        0,
        len(tokens) - block_size,
        (batch_size,),
        generator=generator,
    )
    inputs = torch.stack([tokens[start : start + block_size] for start in starts])
    targets = torch.stack(
        [tokens[start + 1 : start + block_size + 1] for start in starts]
    )
    return inputs, targets


def iter_evaluation_batches(
    validation_tokens: torch.Tensor,
    *,
    batch_size: int = EVAL_BATCH_SIZE,
    block_size: int = CONTEXT_LENGTH,
    batches: int = EVAL_BATCHES,
    seed: int = RESEARCH_SEED,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield the fixed validation examples used for every experiment."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(batches):
        yield sample_batch(
            validation_tokens,
            batch_size=batch_size,
            block_size=block_size,
            generator=generator,
        )


@torch.no_grad()
def evaluate_bpb(
    model: torch.nn.Module,
    validation_tokens: torch.Tensor,
    *,
    batch_size: int = EVAL_BATCH_SIZE,
    block_size: int = CONTEXT_LENGTH,
    batches: int = EVAL_BATCHES,
    seed: int = RESEARCH_SEED,
) -> float:
    """Evaluate next-byte cross entropy as validation bits per byte."""
    if batches <= 0:
        raise ValueError("batches must be positive")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_targets = 0
    for inputs, targets in iter_evaluation_batches(
        validation_tokens,
        batch_size=batch_size,
        block_size=block_size,
        batches=batches,
        seed=seed,
    ):
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        total_loss += float(
            F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )
        )
        total_targets += targets.numel()
    model.train(was_training)
    return total_loss / (total_targets * math.log(2.0))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Corpus destination (default: {DEFAULT_DATA_PATH}).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    path = ensure_corpus(args.data_path)
    train_tokens, validation_tokens = load_splits(path)
    print(f"corpus_path:       {path}")
    print(f"sha256:           {file_sha256(path)}")
    print(f"train_bytes:      {len(train_tokens)}")
    print(f"validation_bytes: {len(validation_tokens)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
