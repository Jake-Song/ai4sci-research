from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from prepare import (
    CONTEXT_LENGTH,
    ensure_corpus,
    evaluate_bpb,
    load_splits,
    sample_batch,
)


def test_ensure_corpus_downloads_verifies_and_reuses_cache(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 4
    source = tmp_path / "source.txt"
    destination = tmp_path / "data" / "corpus.txt"
    source.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    assert (
        ensure_corpus(destination, url=source.as_uri(), expected_sha256=digest)
        == destination
    )
    source.unlink()
    assert (
        ensure_corpus(destination, url=source.as_uri(), expected_sha256=digest)
        == destination
    )
    assert destination.read_bytes() == payload


def test_ensure_corpus_rejects_bad_checksum(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    destination = tmp_path / "corpus.txt"
    source.write_bytes(b"not the expected corpus")

    with pytest.raises(ValueError, match="checksum mismatch"):
        ensure_corpus(
            destination,
            url=source.as_uri(),
            expected_sha256="0" * 64,
        )

    assert not destination.exists()


def test_split_and_batches_are_deterministic(tmp_path: Path) -> None:
    raw = bytes(range(256)) * 20
    path = tmp_path / "corpus.txt"
    path.write_bytes(raw)

    train, validation = load_splits(path)
    split_index = int(len(raw) * 0.90)
    assert bytes(train.tolist()) == raw[:split_index]
    assert bytes(validation.tolist()) == raw[split_index:]

    first_generator = torch.Generator().manual_seed(42)
    second_generator = torch.Generator().manual_seed(42)
    first = sample_batch(
        train,
        batch_size=4,
        block_size=CONTEXT_LENGTH,
        generator=first_generator,
    )
    second = sample_batch(
        train,
        batch_size=4,
        block_size=CONTEXT_LENGTH,
        generator=second_generator,
    )
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
    assert torch.equal(first[0][:, 1:], first[1][:, :-1])


class UniformByteModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*token_ids.shape, 256, device=token_ids.device) + self.anchor


def test_uniform_model_scores_eight_bits_per_byte() -> None:
    model = UniformByteModel()
    model.train()
    validation = torch.arange(1024, dtype=torch.long) % 256

    score = evaluate_bpb(
        model,
        validation,
        batch_size=2,
        block_size=16,
        batches=2,
    )

    assert score == pytest.approx(8.0)
    assert model.training
