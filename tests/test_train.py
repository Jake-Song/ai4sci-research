from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from train import ByteTransformer, ModelConfig, resolve_device, run_training


def tiny_config() -> ModelConfig:
    return ModelConfig(block_size=128, layers=1, heads=1, width=16)


def test_model_shape_and_causal_mask() -> None:
    torch.manual_seed(7)
    model = ByteTransformer(tiny_config()).eval()
    original = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    changed_future = original.clone()
    changed_future[0, 5:] = torch.tensor([100, 101, 102])

    original_logits = model(original)
    changed_logits = model(changed_future)

    assert original_logits.shape == (1, 8, 256)
    assert torch.equal(original_logits[:, :5], changed_logits[:, :5])


def test_auto_device_prefers_cuda_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"


def test_cuda_override_fails_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="not available"):
        resolve_device("cuda")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"time_budget": 0.0}, "time_budget"),
        ({"max_steps": 0}, "max_steps"),
        ({"batch_size": 0}, "batch_size"),
        ({"threads": 0}, "threads"),
        ({"evaluation_interval": 0.0}, "evaluation_interval"),
    ],
)
def test_training_rejects_invalid_arguments(
    tmp_path: Path, kwargs: dict[str, int | float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        run_training(data_path=tmp_path / "missing.txt", **kwargs)


def test_tiny_cpu_training_smoke_run(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(bytes(range(256)) * 20)
    plot_path = tmp_path / "losses.svg"

    summary = run_training(
        data_path=corpus,
        time_budget=1.0,
        max_steps=1,
        seed=42,
        batch_size=2,
        threads=1,
        device="cpu",
        config=tiny_config(),
        evaluation_batches=1,
        evaluation_batch_size=2,
        plot_path=plot_path,
    )

    assert set(summary) == {
        "train_bpb",
        "val_bpb",
        "training_seconds",
        "total_seconds",
        "device",
        "device_name",
        "peak_device_memory_mb",
        "peak_rss_mb",
        "total_tokens",
        "num_steps",
        "num_params",
        "loss_plot",
    }
    assert math.isfinite(summary["train_bpb"])
    assert math.isfinite(summary["val_bpb"])
    assert summary["num_steps"] == 1
    assert summary["device"] == "cpu"
    assert summary["device_name"] == "CPU"
    assert summary["total_tokens"] == 256
    assert summary["num_params"] > 0
    assert summary["loss_plot"] == str(plot_path)
    graph = plot_path.read_text(encoding="utf-8")
    assert "Training BPB" in graph
    assert "Validation BPB" in graph
