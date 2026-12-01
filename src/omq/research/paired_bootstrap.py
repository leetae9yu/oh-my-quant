"""Dependence-aware uncertainty for nonempty paired forecast-loss vectors."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class BootstrapSpec:
    block_months: int = 12
    repetitions: int = 2_000
    seed: int = 20_261_002


def circular_block_mean_ci(
    paired_loss_difference: npt.NDArray[np.float64],
    spec: BootstrapSpec,
) -> tuple[float, float]:
    """Resample a nonempty one-dimensional loss vector in circular blocks."""
    losses = paired_loss_difference
    rng = np.random.default_rng(spec.seed)
    blocks = int(np.ceil(len(losses) / spec.block_months))
    starts = rng.integers(0, len(losses), size=(spec.repetitions, blocks))
    sampled = (starts[:, :, None] + np.arange(spec.block_months)) % len(losses)
    means = losses[sampled.reshape(spec.repetitions, -1)[:, :len(losses)]].mean(axis=1)
    interval = np.quantile(means, [0.025, 0.975])
    return float(interval[0]), float(interval[1])
