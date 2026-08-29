#!/usr/bin/env python3
"""Train and evaluate the editable device-adaptive byte-language-model baseline."""

from __future__ import annotations

import argparse
import math
import os
import random
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from loss_plot import write_loss_graph
from prepare import (
    CONTEXT_LENGTH,
    DEFAULT_DATA_PATH,
    EVAL_BATCH_SIZE,
    EVAL_BATCHES,
    RESEARCH_SEED,
    TIME_BUDGET_SECONDS,
    VOCAB_SIZE,
    evaluate_bpb,
    load_splits,
    sample_batch,
)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    block_size: int = CONTEXT_LENGTH
    layers: int = 8
    heads: int = 8
    width: int = 512
    dropout: float = 0.2


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.width % config.heads != 0:
            raise ValueError("width must be divisible by heads")
        self.heads = config.heads
        self.head_size = config.width // config.heads
        self.dropout = config.dropout
        self.query_key_value = nn.Linear(config.width, 3 * config.width)
        self.output = nn.Linear(config.width, config.width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = inputs.shape
        query, key, value = self.query_key_value(inputs).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch, sequence, self.heads, self.head_size).transpose(
                1, 2
            )

        attended = F.scaled_dot_product_attention(
            split_heads(query),
            split_heads(key),
            split_heads(value),
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, sequence, width)
        return self.output(attended)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.width)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = nn.LayerNorm(config.width)
        self.mlp = nn.Sequential(
            nn.Linear(config.width, 4 * config.width),
            nn.GELU(),
            nn.Linear(4 * config.width, config.width),
            nn.Dropout(config.dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs + self.attention(self.attention_norm(inputs))
        return inputs + self.mlp(self.mlp_norm(inputs))


class ByteTransformer(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.block_size, config.width)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.layers)
        )
        self.final_norm = nn.LayerNorm(config.width)
        self.language_head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.language_head.weight = self.token_embedding.weight
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, sequence = token_ids.shape
        if sequence > self.config.block_size:
            raise ValueError(
                f"Sequence length {sequence} exceeds block size "
                f"{self.config.block_size}"
            )
        positions = torch.arange(sequence, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        for block in self.blocks:
            hidden = block(hidden)
        return self.language_head(self.final_norm(hidden))


def _peak_rss_mb() -> float:
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return peak / (1024 * 1024)
    return peak / 1024


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve an explicit or automatically detected execution device."""
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available to PyTorch")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return "CPU"


def _peak_device_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    return _peak_rss_mb()


def _validate_run_arguments(
    time_budget: float,
    max_steps: int | None,
    batch_size: int,
    threads: int,
    evaluation_interval: float,
) -> None:
    if time_budget <= 0:
        raise ValueError("time_budget must be positive")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive when supplied")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if threads <= 0:
        raise ValueError("threads must be positive")
    if evaluation_interval <= 0:
        raise ValueError("evaluation_interval must be positive")


def run_training(
    *,
    data_path: Path = DEFAULT_DATA_PATH,
    time_budget: float = TIME_BUDGET_SECONDS,
    max_steps: int | None = None,
    seed: int = RESEARCH_SEED,
    batch_size: int = 32,
    threads: int = min(8, os.cpu_count() or 1),
    device: str = "auto",
    config: ModelConfig | None = None,
    evaluation_batches: int = EVAL_BATCHES,
    evaluation_batch_size: int = EVAL_BATCH_SIZE,
    evaluation_interval: float = 10.0,
    plot_path: Path | None = None,
) -> dict[str, int | float | str]:
    """Train within the fixed budget and return the stable experiment summary."""
    _validate_run_arguments(
        time_budget, max_steps, batch_size, threads, evaluation_interval
    )
    config = config or ModelConfig()
    execution_device = resolve_device(device)
    if config.block_size != CONTEXT_LENGTH:
        raise ValueError(
            f"Model block size must match the fixed context length {CONTEXT_LENGTH}"
        )

    total_start = time.perf_counter()
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if execution_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(execution_device)

    train_tokens, validation_tokens = load_splits(data_path)
    model = ByteTransformer(config).to(execution_device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1
    )
    scaler = torch.amp.GradScaler(
        execution_device.type,
        enabled=execution_device.type == "cuda",
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    training_history: list[tuple[float, float]] = []
    validation_history: list[tuple[float, float]] = []
    if plot_path is not None:
        initial_validation_bpb = evaluate_bpb(
            model,
            validation_tokens,
            batch_size=evaluation_batch_size,
            block_size=CONTEXT_LENGTH,
            batches=evaluation_batches,
            seed=seed,
        )
        validation_history.append((0.0, initial_validation_bpb))

    steps = 0
    total_tokens = 0
    evaluation_seconds = 0.0
    next_evaluation = evaluation_interval
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
    training_start = time.perf_counter()
    training_seconds = 0.0
    while training_seconds < time_budget:
        if max_steps is not None and steps >= max_steps:
            break
        progress = min(training_seconds / time_budget, 1.0)
        learning_rate = 3e-4 * (
            0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        inputs, targets = sample_batch(
            train_tokens,
            batch_size=batch_size,
            block_size=config.block_size,
            generator=generator,
        )
        inputs = inputs.to(execution_device)
        targets = targets.to(execution_device)
        with torch.autocast(
            device_type=execution_device.type,
            dtype=torch.float16,
            enabled=execution_device.type == "cuda",
        ):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if execution_device.type == "cuda":
            torch.cuda.synchronize(execution_device)
        steps += 1
        total_tokens += targets.numel()
        training_seconds = (
            time.perf_counter() - training_start - evaluation_seconds
        )
        training_history.append(
            (training_seconds, float(loss.detach()) / math.log(2))
        )

        if plot_path is not None and training_seconds >= next_evaluation:
            evaluation_start = time.perf_counter()
            checkpoint_bpb = evaluate_bpb(
                model,
                validation_tokens,
                batch_size=evaluation_batch_size,
                block_size=CONTEXT_LENGTH,
                batches=evaluation_batches,
                seed=seed,
            )
            evaluation_seconds += time.perf_counter() - evaluation_start
            validation_history.append((training_seconds, checkpoint_bpb))
            while next_evaluation <= training_seconds:
                next_evaluation += evaluation_interval

    training_seconds = time.perf_counter() - training_start - evaluation_seconds
    if steps == 0:
        raise RuntimeError("Training completed without an optimizer step")

    validation_bpb = evaluate_bpb(
        model,
        validation_tokens,
        batch_size=evaluation_batch_size,
        block_size=CONTEXT_LENGTH,
        batches=evaluation_batches,
        seed=seed,
    )
    loss_plot = "disabled"
    if plot_path is not None:
        validation_history.append((training_seconds, validation_bpb))
        loss_plot = str(
            write_loss_graph(training_history, validation_history, plot_path)
        )
    recent_training_losses = training_history[-min(50, len(training_history)) :]
    train_bpb = sum(point[1] for point in recent_training_losses) / len(
        recent_training_losses
    )

    return {
        "train_bpb": train_bpb,
        "val_bpb": validation_bpb,
        "training_seconds": training_seconds,
        "total_seconds": time.perf_counter() - total_start,
        "device": execution_device.type,
        "device_name": _device_name(execution_device),
        "peak_device_memory_mb": _peak_device_memory_mb(execution_device),
        "peak_rss_mb": _peak_rss_mb(),
        "total_tokens": total_tokens,
        "num_steps": steps,
        "num_params": sum(parameter.numel() for parameter in model.parameters()),
        "loss_plot": loss_plot,
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("---")
    print(f"train_bpb:        {summary['train_bpb']:.6f}")
    print(f"val_bpb:          {summary['val_bpb']:.6f}")
    print(f"training_seconds: {summary['training_seconds']:.3f}")
    print(f"total_seconds:    {summary['total_seconds']:.3f}")
    print(f"device:           {summary['device']}")
    print(f"device_name:      {summary['device_name']}")
    print(f"peak_device_memory_mb: {summary['peak_device_memory_mb']:.1f}")
    print(f"peak_rss_mb:      {summary['peak_rss_mb']:.1f}")
    print(f"total_tokens:     {summary['total_tokens']}")
    print(f"num_steps:        {summary['num_steps']}")
    print(f"num_params:       {summary['num_params']}")
    print(f"loss_plot:        {summary['loss_plot']}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--time-budget", type=float, default=TIME_BUDGET_SECONDS)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int, default=RESEARCH_SEED)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device (default: auto-detect CUDA, otherwise CPU).",
    )
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("losses.svg"),
        help="SVG loss-curve destination (default: losses.svg).",
    )
    parser.add_argument(
        "--evaluation-interval",
        type=float,
        default=10.0,
        help="Optimizer seconds between validation points (default: 10).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        summary = run_training(
            data_path=args.data_path,
            time_budget=args.time_budget,
            max_steps=args.max_steps,
            seed=args.seed,
            batch_size=args.batch_size,
            threads=args.threads,
            device=args.device,
            evaluation_interval=args.evaluation_interval,
            plot_path=args.plot_path,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
