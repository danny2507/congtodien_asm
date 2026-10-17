"""Candidate-aware gate features and exact MAP-valid gate intervals.

Interval targets depend on truth during fitting only. Inference features use
observed OCR distributions, ledger priors and their competing MAP readings.
"""
from __future__ import annotations
import numpy as np
from meterread.history.gate import FEATURE_NAMES, Evidence, fusion_map

EXTRA_NAMES = (
    'strong_confidence', 'strong_image_map_prob', 'image_strong_map_prob',
    'log_image_competitor_odds', 'log_strong_competitor_odds', 'map_crossing',
    'log_prior_competitor_odds', 'strong_second_margin', 'history_component_weight',
    'log_candidate_distance', 'candidate_relative_to_delta', 'candidate_relative_to_months',
    'prior_cdf_image', 'prior_cdf_strong', 'image_prior_zscore', 'strong_prior_zscore',
    'changed_mean_confidence', 'changed_min_confidence', 'changed_alternative_prob',
    'changed_log_odds', 'prior_image_marginal_agreement', 'marginal_total_variation',
    'strong_entropy', 'strong_min_confidence', 'strong_mean_margin',
)
V2_FEATURE_NAMES = list(FEATURE_NAMES)+list(EXTRA_NAMES)+[
    f'wheel_{i}_{name}' for i in range(5) for name in
    ('image_top', 'image_margin', 'strong_top', 'strong_mass_on_image_digit',
     'image_mass_on_strong_digit', 'changed', 'image_entropy')]


def candidates(e: Evidence, eps=.02):
    """All window candidates plus image MAP; each expert's probability."""
    if not e.has_history:
        return np.array([e.image_value]), np.array([e.image_confidence]), np.array([e.image_confidence]), np.array([0.])
    values = e.values.copy(); pi = e.likelihood.copy(); prior = e.pmf.copy()
    if not np.any(values == e.image_value):
        values = np.append(values, e.image_value); pi = np.append(pi, e.image_confidence); prior = np.append(prior, 0.)
    u = 10.**(-len(e.probs)); z = eps*u+(1-eps)*e.z
    pf = pi*(eps*u+(1-eps)*prior)/z
    return values, pi, pf, prior


def valid_interval(e: Evidence, truth):
    """Exact interval of g for which truth is MAP of the posterior mixture."""
    values, pi, pf, _ = candidates(e)
    hit = np.flatnonzero(values == truth)
    if not len(hit): return 0., 0., False
    j = int(hit[0]); a = pi[j]-pi; slope = (pf[j]-pi[j])-(pf-pi)
    if np.any((np.abs(slope) < 1e-30) & (a < -1e-20)): return 0., 0., False
    lower = float(np.max(-a[slope > 1e-30]/slope[slope > 1e-30], initial=0.))
    upper = float(np.min(-a[slope < -1e-30]/slope[slope < -1e-30], initial=1.))
    lower = max(lower, 0.); upper = min(upper, 1.)
    return lower, upper, bool(lower <= upper and lower <= 1. and upper >= 0.)


def candidate_features(e: Evidence, *, allow_six=False):
    n = len(e.probs)
    if n != 5 and not (allow_six and n == 6): raise ValueError('V2 gate expects five integer wheels; six requires an explicit transfer adapter')
    values, pi, pf, prior = candidates(e)
    ii = int(np.flatnonzero(values == e.image_value)[0]); si = int(pf.argmax())
    strong = int(values[si]); image_digits = e.probs.argmax(1)
    strong_digits = (strong//10**np.arange(n-1, -1, -1)) % 10
    changed = image_digits != strong_digits
    denominator = (pf[si]-pi[si])-(pf[ii]-pi[ii])
    cross = float(np.clip((pi[ii]-pi[si])/denominator, 0., 1.)) if denominator > 1e-30 and si != ii else 1.
    u = 10.**(-n); w = .98*e.z/(.02*u+.98*e.z) if e.has_history else 0.
    marginal = (1-w)*e.probs.copy()
    if e.has_history and e.z > 0:
        digits = (e.values[:, None]//10**np.arange(n-1, -1, -1)) % 10
        weights = e.pmf*e.likelihood/e.z
        for k in range(n): marginal[k] += w*np.bincount(digits[:, k], weights=weights, minlength=10)
    marginal = np.maximum(marginal, 1e-300); marginal /= marginal.sum(1, keepdims=True)
    sort = np.sort(marginal, axis=1)
    top = np.sort(pf)[-2:]
    prior_mean = float(np.dot(e.values, e.pmf)/max(e.pmf.sum(), 1e-300)) if e.has_history else e.image_value
    prior_std = float(np.sqrt(np.dot((e.values-prior_mean)**2, e.pmf)/max(e.pmf.sum(), 1e-300))) if e.has_history else 1.
    median_delta = np.expm1(e.features[4]); distance = abs(strong-e.image_value)
    mean = lambda a: float(np.mean(a[changed])) if changed.any() else 0.
    features = [float(pf[si]), float(pf[ii]), float(pi[si]),
                float(np.log(max(pi[si], 1e-300)/max(pi[ii], 1e-300))),
                float(np.log(max(pf[si], 1e-300)/max(pf[ii], 1e-300))), cross,
                float(np.log(max(prior[si], 1e-300)/max(prior[ii], 1e-300))),
                float(top[-1]-top[-2]) if len(top)>1 else 0., w,
                np.log1p(distance), np.log1p(distance/max(median_delta, 1.)), np.log1p(distance/max(e.months, 1)),
                float(e.pmf[e.values <= e.image_value].sum()), float(e.pmf[e.values <= strong].sum()),
                float(np.clip((e.image_value-prior_mean)/max(prior_std, 1.), -100., 100.)),
                float(np.clip((strong-prior_mean)/max(prior_std, 1.), -100., 100.)),
                mean(e.probs.max(1)), float(e.probs.max(1)[changed].min()) if changed.any() else 0.,
                mean(e.probs[np.arange(n), strong_digits]),
                mean(np.log(np.maximum(e.probs[np.arange(n), strong_digits], 1e-300)/np.maximum(e.probs.max(1), 1e-300))),
                float(marginal[np.arange(n), image_digits].mean()), float(np.abs(marginal-e.probs).sum()/n/2),
                float(-(marginal*np.log(marginal)).sum(1).mean()), float(marginal.max(1).min()), float((sort[:, -1]-sort[:, -2]).mean())]
    # Optional six-wheel transfer: retain all-wheel global/candidate evidence,
    # map the five least-significant integer positions to the frozen local slots.
    # Fusion still scores all six digits, including carries into the leading wheel.
    for k in range(n-5,n):
        image_sort = np.sort(e.probs[k])
        features.extend([image_sort[-1], image_sort[-1]-image_sort[-2], marginal[k].max(),
                         marginal[k, image_digits[k]], e.probs[k, strong_digits[k]], float(changed[k]),
                         -(e.probs[k]*np.log(np.maximum(e.probs[k], 1e-300))).sum()])
    result = np.r_[e.features, np.array(features, dtype=np.float32)].astype('float32')
    if len(result) != len(V2_FEATURE_NAMES) or not np.isfinite(result).all(): raise ValueError('Invalid V2 feature schema')
    return result


def gate_transform(probs, temperature=1., bias=0.):
    probs = np.clip(np.asarray(probs), 1e-7, 1-1e-7)
    logit = np.log(probs/(1-probs))
    return 1/(1+np.exp(-np.clip(logit/temperature+bias, -40., 40.)))
