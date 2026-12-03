#!/usr/bin/env python3
"""Core CARTS-ASR transport fitting and inference utilities.

CARTS learns correction modes from paired accented/canonical encoder states.
The modes are not assigned accent or phone labels: K-means discovers modes in
the canonical residual geometry, and a lightweight router predicts a soft
mixture from the unmodified accented representation. An OOD/entropy gate and
an explicit identity fallback make the intervention conservative.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression


EPS = 1.0e-8


def _unit(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), EPS)


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(_unit(a) * _unit(b), axis=-1)


def canonical_speaker_center(
    standard: np.ndarray, standard_speakers: Iterable[str]
) -> np.ndarray:
    """Remove canonical-speaker offsets while preserving the grand mean."""
    speakers = np.asarray(list(standard_speakers))
    grand = standard.mean(axis=0, dtype=np.float64)
    adjusted = np.empty_like(standard)
    for speaker in sorted(set(speakers.tolist())):
        mask = speakers == speaker
        speaker_mean = standard[mask].mean(axis=0, dtype=np.float64)
        adjusted[mask] = standard[mask] - speaker_mean + grand
    return adjusted


def fit_transport(
    accent_states: np.ndarray,
    standard_states: np.ndarray,
    accent_speakers: Iterable[str],
    standard_speakers: Iterable[str],
    *,
    n_experts: int = 4,
    router_rank: int = 32,
    residual_rank: int = 16,
    random_state: int = 1234,
) -> tuple[dict[str, np.ndarray], dict[str, float | int | dict]]:
    """Fit one layer's residual modes and soft router."""
    x = np.asarray(accent_states, dtype=np.float32)
    standard = canonical_speaker_center(
        np.asarray(standard_states, dtype=np.float32), standard_speakers
    )
    if x.shape != standard.shape or x.ndim != 2:
        raise ValueError(f"Expected matching [N,D] arrays, got {x.shape}, {standard.shape}")
    if len(x) < max(100, n_experts * 20):
        raise ValueError(f"Insufficient transport examples: {len(x)}")

    residual = standard - x
    global_raw = residual.mean(axis=0, dtype=np.float64).astype(np.float32)
    global_direction = _unit(global_raw[None])[0].astype(np.float32)

    x_rank = min(router_rank, len(x) - 1, x.shape[1])
    x_pca = PCA(n_components=x_rank, svd_solver="randomized", random_state=random_state)
    x_score = x_pca.fit_transform(x).astype(np.float32)
    x_scale = np.sqrt(np.maximum(x_pca.explained_variance_, EPS)).astype(np.float32)
    x_white = x_score / x_scale

    r_rank = min(residual_rank, len(residual) - 1, residual.shape[1])
    r_pca = PCA(n_components=r_rank, svd_solver="randomized", random_state=random_state)
    r_score = r_pca.fit_transform(residual).astype(np.float32)
    labels = KMeans(
        n_clusters=n_experts, n_init=20, random_state=random_state
    ).fit_predict(r_score)

    support = np.bincount(labels, minlength=n_experts)
    if support.min() < 10:
        raise ValueError(f"Degenerate residual modes with support {support.tolist()}")
    expert_raw = np.stack([residual[labels == k].mean(0) for k in range(n_experts)])
    expert_directions = _unit(expert_raw).astype(np.float32)

    router = LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=2000,
        random_state=random_state, solver="lbfgs",
    )
    router.fit(x_white, labels)
    probabilities = router.predict_proba(x_white)
    mixture = probabilities @ expert_directions
    true_direction = _unit(residual)
    global_prediction = np.broadcast_to(global_direction, true_direction.shape)
    mixture_cosine = _cosine(mixture, true_direction)
    global_cosine = _cosine(global_prediction, true_direction)

    ood_distance = np.linalg.norm(x_white, axis=1)
    ood_q95 = float(np.quantile(ood_distance, 0.95))
    entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, EPS)), axis=1)
    normalized_entropy = entropy / np.log(n_experts)

    speaker_scores = {}
    speaker_array = np.asarray(list(accent_speakers))
    for held_speaker in sorted(set(speaker_array.tolist())):
        train = speaker_array != held_speaker
        valid = ~train
        if len(set(labels[train].tolist())) < 2:
            continue
        cv_router = LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=2000,
            random_state=random_state, solver="lbfgs",
        )
        cv_router.fit(x_white[train], labels[train])
        speaker_scores[held_speaker] = float(cv_router.score(x_white[valid], labels[valid]))

    arrays = {
        "x_mean": x_pca.mean_.astype(np.float32),
        "x_components": x_pca.components_.astype(np.float32),
        "x_scale": x_scale,
        "router_coefficient": router.coef_.astype(np.float32),
        "router_intercept": router.intercept_.astype(np.float32),
        "expert_directions": expert_directions,
        "expert_raw": expert_raw.astype(np.float32),
        "global_direction": global_direction,
        "ood_q95": np.asarray(ood_q95, dtype=np.float32),
    }
    diagnostics: dict[str, float | int | dict] = {
        "examples": int(len(x)),
        "hidden_size": int(x.shape[1]),
        "n_experts": int(n_experts),
        "router_rank": int(x_rank),
        "residual_rank": int(r_rank),
        "mode_support": {str(k): int(v) for k, v in enumerate(support)},
        "router_training_accuracy": float(router.score(x_white, labels)),
        "leave_one_training_speaker_out_accuracy": speaker_scores,
        "mean_mixture_target_cosine": float(mixture_cosine.mean()),
        "mean_global_target_cosine": float(global_cosine.mean()),
        "mixture_cosine_gain": float(mixture_cosine.mean() - global_cosine.mean()),
        "mean_normalized_router_entropy": float(normalized_entropy.mean()),
        "ood_q95": ood_q95,
        "global_raw_norm": float(np.linalg.norm(global_raw)),
        "canonical_speaker_centering": True,
    }
    return arrays, diagnostics


@dataclass
class TorchTransport:
    x_mean: torch.Tensor
    x_components: torch.Tensor
    x_scale: torch.Tensor
    router_coefficient: torch.Tensor
    router_intercept: torch.Tensor
    expert_directions: torch.Tensor
    global_direction: torch.Tensor
    ood_q95: torch.Tensor

    @classmethod
    def load(cls, path: Path, device: torch.device | str) -> "TorchTransport":
        data = np.load(path)
        names = (
            "x_mean", "x_components", "x_scale", "router_coefficient",
            "router_intercept", "expert_directions", "global_direction", "ood_q95",
        )
        return cls(**{
            name: torch.from_numpy(np.asarray(data[name])).float().to(device)
            for name in names
        })

    def route(self, pooled_hidden: torch.Tensor, temperature: float = 1.0):
        original_dtype = pooled_hidden.dtype
        hidden = pooled_hidden.float()
        score = torch.matmul(hidden - self.x_mean, self.x_components.T) / self.x_scale
        logits = torch.matmul(score, self.router_coefficient.T) + self.router_intercept
        probabilities = torch.softmax(logits / temperature, dim=-1)
        mixture = torch.matmul(probabilities, self.expert_directions)
        mixture = torch.nn.functional.normalize(mixture, dim=-1)

        n_experts = probabilities.shape[-1]
        entropy = -(probabilities * probabilities.clamp_min(EPS).log()).sum(-1)
        confidence = (1.0 - entropy / np.log(n_experts)).clamp(0.0, 1.0)
        distance = torch.linalg.vector_norm(score, dim=-1)
        width = (0.15 * self.ood_q95).clamp_min(0.25)
        in_distribution = torch.sigmoid((self.ood_q95 - distance) / width)
        gate = (confidence * in_distribution).clamp(0.0, 1.0)
        return mixture.to(original_dtype), gate.to(original_dtype), probabilities.to(original_dtype), distance


def save_transport(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)
