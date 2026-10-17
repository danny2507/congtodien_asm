"""Exact product-of-experts fusion of independent wheel probabilities and a ledger prior.

Probabilities and expected absolute error are exact *under the factorized image
model and finite-window prior*. They are not guarantees about real-world risk.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from meterread.history.prior import DeltaPrior


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, iters: int = 80) -> float:
    """Fit a scalar on held-out validation logits only; caller controls the split."""
    logits = logits.detach().float().cpu().reshape(-1, logits.shape[-1])
    labels = labels.detach().long().cpu().reshape(-1)
    if not len(labels) or not torch.isfinite(logits).all():
        raise ValueError("Temperature fitting requires finite, nonempty validation logits")
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.2, max_iter=iters, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.clamp(-4, 4).exp(), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.clamp(-4, 4).exp().item())


@dataclass
class Fused:
    int_value: int
    p_map: float
    expected_abs_err: float
    digit_marginals: np.ndarray
    in_window_mass: float
    image_only_value: int
    image_only_p: float


def _validate_probs(probs):
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 10 or not len(probs):
        raise ValueError("Expected probabilities with shape (n_digits, 10)")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs.sum(1) <= 0).any():
        raise ValueError("Wheel probabilities must be finite, nonnegative and have positive mass")
    return probs / probs.sum(1, keepdims=True)


def _digits_of(values: np.ndarray, n: int) -> np.ndarray:
    return (values[:, None] // (10 ** np.arange(n - 1, -1, -1))[None, :]) % 10


def image_only(int_probs: np.ndarray) -> tuple[int, float]:
    probs = _validate_probs(int_probs)
    digits = probs.argmax(1)
    return int("".join(map(str, digits))), float(np.prod(probs.max(1)))


def image_expected_abs_error(probs: np.ndarray, value: int) -> float:
    """Exact E|X-value| using a digit-prefix sum, without enumerating 10**n."""
    probs = _validate_probs(probs)
    n = len(probs)
    powers = 10.0 ** np.arange(n - 1, -1, -1)
    means = probs @ np.arange(10)
    suffix_means = np.cumsum((means * powers)[::-1])[::-1]
    total_mean = float(suffix_means[0])
    if value <= 0:
        return total_mean - value
    if value >= 10 ** n - 1:
        return value - total_mean
    digits = _digits_of(np.array([value]), n)[0]
    prefix_prob, prefix_value, p_less, m_less = 1.0, 0.0, 0.0, 0.0
    for i, digit in enumerate(digits):
        suffix = suffix_means[i + 1] if i + 1 < n else 0.0
        for d in range(digit):
            mass = prefix_prob * probs[i, d]
            p_less += mass
            m_less += mass * (prefix_value + d * powers[i] + suffix)
        prefix_prob *= probs[i, digit]
        prefix_value += digit * powers[i]
    return float(max(0.0, total_mean - value + 2 * (value * p_less - m_less)))


def fuse(int_probs: np.ndarray, prior: DeltaPrior | None, eps: float = 0.02) -> Fused:
    probs = _validate_probs(int_probs)
    n = len(probs)
    img_val, img_p = image_only(probs)
    if prior is None:
        return Fused(img_val, img_p, image_expected_abs_error(probs, img_val),
                     probs.copy(), 0.0, img_val, img_p)
    if not 0 <= eps <= 1:
        raise ValueError("eps must lie in [0, 1]")
    pmf = np.asarray(prior.pmf, dtype=float)
    if pmf.ndim != 1 or not np.isfinite(pmf).all() or (pmf < 0).any() or pmf.sum() <= 0:
        raise ValueError("Prior pmf must be finite, nonnegative, and have positive mass")
    pmf = pmf / pmf.sum()
    cand = int(prior.base) + np.arange(len(pmf))
    keep = (cand >= 0) & (cand < 10 ** n)
    cand, pmf = cand[keep], pmf[keep]
    dig = _digits_of(cand, n)
    p_img = np.prod(probs[np.arange(n)[None, :], dig], axis=1)
    # Full posterior = uniform-prior component over all readings plus window correction.
    uniform_weight = eps * 10.0 ** (-n)
    extra = (1 - eps) * p_img * pmf
    Z = float(uniform_weight + extra.sum())
    if Z <= 0:
        raise ValueError("Image evidence and history prior have disjoint support; use eps > 0")
    scores = uniform_weight * p_img + extra
    img_score = uniform_weight * img_p
    matches = np.flatnonzero(cand == img_val)
    if len(matches):
        img_score += float(extra[matches[0]])
    if len(cand) and float(scores.max()) > img_score:
        j = int(scores.argmax())
        c_map, map_weight = int(cand[j]), float(scores[j])
    else:
        c_map, map_weight = img_val, img_score
    risk = (uniform_weight * image_expected_abs_error(probs, c_map)
            + float(np.dot(extra, np.abs(cand - c_map)))) / Z
    marg = uniform_weight * probs
    for i in range(n):
        marg[i] += np.bincount(dig[:, i], weights=extra, minlength=10)
    marg /= Z
    window_mass = float(scores.sum() / Z)
    return Fused(c_map, map_weight / Z, risk, marg, window_mass, img_val, img_p)


@dataclass
class DecisionConfig:
    price_vnd_per_kwh: float = 3500.0
    accept_p_err: float = 0.05
    accept_money_vnd: float = 5000.0
    flat_image_p: float = 0.2


def decide(p_err: float, exp_err_kwh: float, image_p: float, has_history: bool,
           cfg: DecisionConfig | None = None) -> str:
    """Model-based selective decision; thresholds require deployment validation."""
    cfg = cfg or DecisionConfig()
    money = exp_err_kwh * cfg.price_vnd_per_kwh
    if (np.isfinite(p_err) and np.isfinite(money) and
            np.isfinite(image_p) and image_p >= cfg.flat_image_p and
            0 <= p_err <= cfg.accept_p_err and money <= cfg.accept_money_vnd):
        return "accept"
    return "estimate" if has_history else "recapture"
