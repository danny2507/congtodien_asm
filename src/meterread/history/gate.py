"""Observable history/OCR evidence and small learned gates.

Truth, scenario and injected-error tags are intentionally absent from features.
Two soft fusion semantics are supported: prior mixture and posterior mixture.
The latter directly limits how much probability mass history can replace.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from meterread.history.prior import ConsumptionPrior
from meterread.history.sim import ObservedHistory

FEATURE_NAMES = (
    'has_history', 'observed_fraction', 'log_history_length', 'log_elapsed_months',
    'log_median_delta', 'log_delta_mad', 'negative_delta_fraction',
    'log_last_jump_ratio', 'last_jump_negative', 'ledger_consistent',
    'has_current_water', 'log_current_water', 'log_water_ratio',
    'prior_entropy_fraction', 'prior_max', 'prior_vacancy',
    'image_confidence', 'image_entropy_fraction', 'min_wheel_confidence',
    'mean_wheel_margin', 'burst_vote_agreement', 'burst_probability_variance',
    'image_map_in_window', 'image_window_mass', 'log_best_window_ratio',
    'log_evidence_bayes_factor', 'log_prior_at_image_map',
    'strong_prior_edits', 'strong_prior_image_likelihood_ratio',
)


@dataclass
class Evidence:
    features: np.ndarray
    probs: np.ndarray
    values: np.ndarray
    pmf: np.ndarray
    likelihood: np.ndarray
    image_value: int
    image_confidence: float
    z: float
    consistent: bool
    months: int
    observed: int

    @property
    def has_history(self): return bool(len(self.values))


def _digits(values, n):
    return (np.asarray(values)[:, None] // 10 ** np.arange(n-1, -1, -1)) % 10


def make_evidence(probs, history: ObservedHistory | None, frame_probs=None, *, precomputed_prior=None):
    from meterread.history.validation import ledger_consistent
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or not len(probs) or probs.shape[1] != 10 or not np.isfinite(probs).all() or (probs < 0).any() or (probs.sum(1) <= 0).any():
        raise ValueError('Expected finite nonnegative wheel probabilities')
    probs = probs / probs.sum(1, keepdims=True)
    n = len(probs); image_value = int(''.join(map(str, probs.argmax(1))))
    confidence = float(probs.max(1).prod()); hist = history or ObservedHistory([])
    prior = ConsumptionPrior()(hist) if precomputed_prior is None else precomputed_prior
    values = np.empty(0, np.int32); pmf = np.empty(0); likelihood = np.empty(0)
    if prior is not None:
        all_values = prior.base + np.arange(len(prior.pmf))
        keep = (all_values >= 0) & (all_values < 10 ** n)
        values = all_values[keep].astype('int32'); pmf = prior.pmf[keep]
        likelihood = probs[np.arange(n), _digits(values, n)].prod(1)
    z = float(np.dot(pmf, likelihood))
    r = hist.readings; observed = sum(x is not None for x in r)
    deltas = np.array([b-a for a, b in zip(r, r[1:]) if a is not None and b is not None])
    positive = deltas[deltas >= 0]
    median = float(np.median(positive)) if len(positive) else 120.
    mad = float(np.median(np.abs(positive-median))) if len(positive) else 120.
    last_delta = r[-1]-r[-2] if len(r) > 1 and r[-1] is not None and r[-2] is not None else median
    earlier = np.array([b-a for a, b in zip(r[:-2], r[1:-1]) if a is not None and b is not None and b >= a])
    earlier_median = float(np.median(earlier)) if len(earlier) else median
    consistent = ledger_consistent(hist)
    old_water = [w for w in (hist.water or []) if w is not None and w >= 0]
    water_median = float(np.median(old_water)) if old_water else 3.
    current_water = float(hist.current_water) if hist.current_water is not None else water_median
    top = np.sort(probs, axis=1)
    fprobs = np.asarray(frame_probs) if frame_probs is not None else probs[None]
    if fprobs.ndim != 3 or not len(fprobs) or fprobs.shape[1:] != probs.shape or not np.isfinite(fprobs).all():
        raise ValueError('frame_probs must be finite frame x wheel x ten probabilities')
    votes = np.stack([(fprobs.argmax(-1) == d).sum(0) for d in range(10)]).max(0) / len(fprobs)
    in_window = np.flatnonzero(values == image_value)
    pmf_at_image = float(pmf[in_window[0]]) if len(in_window) else 0.
    prior_entropy = float(-(pmf * np.log(np.maximum(pmf, 1e-300))).sum()) if len(pmf) else 0.
    strong_value, _ = fusion_map_raw(probs, values, pmf, likelihood, confidence, image_value, .98, 'prior')
    strong_digits = _digits([strong_value], n)[0]
    strong_likelihood = float(probs[np.arange(n), strong_digits].prod())
    edits = sum(a != b for a, b in zip(str(image_value).zfill(n), str(strong_value).zfill(n))) / n
    months = hist.last[1] if hist.last else 0
    features = np.array([
        float(len(values) > 0), observed/max(len(r), 1), np.log1p(len(r)), np.log1p(months),
        np.log1p(median), np.log1p(mad), float(np.mean(deltas < 0)) if len(deltas) else 0.,
        np.log1p(abs(last_delta)/max(earlier_median, 15.)), float(last_delta < 0), float(consistent),
        float(hist.current_water is not None), np.log1p(max(current_water, 0.)),
        np.log(max(current_water, .01)/max(water_median, .01)),
        prior_entropy/np.log(10**n), float(pmf.max()) if len(pmf) else 0., prior.p_vacant if prior else 0.,
        confidence, float(-(probs*np.log(np.maximum(probs, 1e-300))).sum(1).mean()/np.log(10)),
        float(probs.max(1).min()), float((top[:, -1]-top[:, -2]).mean()),
        float(votes.mean()), float(fprobs.var(0).mean()), float(len(in_window) > 0), float(likelihood.sum()),
        np.log(max(float(likelihood.max())/max(confidence, 1e-300), 1e-30)) if len(likelihood) else -69.,
        np.log(max(z*10**n, 1e-30)), np.log(max(pmf_at_image*10**n, 1e-30)),
        edits, strong_likelihood/max(confidence, 1e-300),
    ], dtype=np.float32)
    if not np.isfinite(features).all(): raise ValueError('Nonfinite gate feature')
    return Evidence(features, probs, values, pmf, likelihood, image_value, confidence, z, consistent, months, observed)


def fusion_map_raw(probs, values, pmf, likelihood, image_confidence, image_value, g, mode, eps=.02):
    if not 0 <= g <= 1: raise ValueError('Gate must lie in [0,1]')
    if mode not in ('prior', 'posterior'): raise ValueError(mode)
    if not len(values) or g == 0: return image_value, image_confidence
    uniform = 10. ** (-len(probs)); z = float(np.dot(pmf, likelihood))
    if mode == 'prior':
        a = (1-g)*uniform; b = g; normalizer = a + b*z
    else:
        strong_z = eps*uniform + (1-eps)*z
        a = (1-g) + g*eps*uniform/strong_z
        b = g*(1-eps)/strong_z
        normalizer = 1.
    if normalizer <= 0: return image_value, image_confidence
    scores = likelihood*(a+b*pmf)
    image_score = a*image_confidence
    match = np.flatnonzero(values == image_value)
    if len(match): image_score = float(scores[match[0]])
    best = int(np.argmax(scores))
    if scores[best] > image_score: return int(values[best]), float(scores[best]/normalizer)
    return image_value, float(image_score/normalizer)


def fusion_map(e: Evidence, g, mode='posterior'):
    return fusion_map_raw(e.probs, e.values, e.pmf, e.likelihood, e.image_confidence, e.image_value, float(g), mode)


def effective_history_weight(e: Evidence, g, eps=.02):
    """Weight of the strictly history-conditioned expert after outlier fallback.

    P_final = (1-weight) P_image + weight P(image | history window).
    Raw learned g weights the already robust history expert, so it is not itself
    a relevance probability when that expert has backed off to image-only.
    """
    if not e.has_history: return 0.
    u = 10. ** (-len(e.probs))
    return float(g*(1-eps)*e.z/(eps*u+(1-eps)*e.z))


def truth_probabilities(e, truth, eps=.02):
    digits = _digits([truth], len(e.probs))[0]
    image_p = float(e.probs[np.arange(len(e.probs)), digits].prod())
    match = np.flatnonzero(e.values == truth)
    prior_truth = float(e.pmf[match[0]]) if len(match) else 0.
    if not e.has_history: return image_p, image_p
    u = 10. ** (-len(e.probs))
    fused_p = image_p*(eps*u+(1-eps)*prior_truth)/(eps*u+(1-eps)*e.z)
    return image_p, float(fused_p)


def rule_soft(e, threshold=.01, smoothness=1., age_scale=6., strength=1.):
    if not e.has_history: return 0.
    ratio_log = float(e.features[FEATURE_NAMES.index('log_best_window_ratio')])
    sigmoid = lambda x: 1/(1+np.exp(-np.clip(x, -40., 40.)))
    overlap = sigmoid((ratio_log-np.log(threshold))/smoothness)
    jump = float(e.features[FEATURE_NAMES.index('log_last_jump_ratio')])
    ledger = sigmoid((np.log(6.)-jump)/smoothness)
    if e.features[FEATURE_NAMES.index('last_jump_negative')]: ledger *= .02
    amount = min(1., e.observed/6.)
    recency = np.exp(-max(0, e.months-1)/age_scale)
    return float(np.clip(strength*overlap*ledger*amount*recency, 0., 1.))


class LearnedGate(torch.nn.Module):
    def __init__(self, n_features=len(FEATURE_NAMES), hidden=0):
        super().__init__()
        self.hidden = hidden
        self.net = (torch.nn.Sequential(torch.nn.Linear(n_features, hidden), torch.nn.SiLU(),
                    torch.nn.Linear(hidden, hidden//2), torch.nn.SiLU(), torch.nn.Linear(hidden//2, 1))
                    if hidden else torch.nn.Linear(n_features, 1))

    def forward(self, features): return self.net(features).squeeze(-1).sigmoid()


def load_gate(path):
    ck = torch.load(Path(path), map_location='cpu', weights_only=True)
    if ck['feature_names'] != list(FEATURE_NAMES): raise ValueError('Gate feature schema mismatch')
    model = LearnedGate(hidden=ck['hidden']); model.load_state_dict(ck['state_dict']); model.eval()
    return model, ck


@torch.inference_mode()
def predict_gate(evidences, model, ck):
    features = np.stack([e.features for e in evidences])
    normalized = np.clip((features-np.asarray(ck['mean']))/np.asarray(ck['std']), -8., 8.)
    gates = model(torch.tensor(normalized, dtype=torch.float32)).numpy()
    return np.where([e.has_history for e in evidences], gates, 0.)
