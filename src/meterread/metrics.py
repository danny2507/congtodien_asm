"""Metrics for integer-wheel readings and selective, model-based decisions."""
from __future__ import annotations
import numpy as np


def expected_calibration_error(confidence, correct, bins=10):
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    if not len(confidence):
        return None
    edges = np.linspace(0, 1, bins + 1)
    result = 0.0
    for i in range(bins):
        mask = (confidence >= edges[i]) & (confidence <= edges[i + 1] if i == bins - 1 else confidence < edges[i + 1])
        if mask.any():
            result += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())
    return float(result)


def summarize(rows):
    if not rows:
        return {"n": 0}
    valid = [r for r in rows if r['prediction'] is not None]
    accepted = [r for r in rows if r['decision'] == 'accept']
    wrong_confident = [r for r in rows if not r['exact'] and r['confidence'] >= .95]
    harms = [r for r in rows if r.get('baseline_exact') is True and not r['exact']]
    numeric_errors = [r['abs_error_reading_units'] for r in valid]
    curve = risk_coverage(rows)
    return {
        'n': len(rows), 'read_success_rate': len(valid) / len(rows),
        'exact_accuracy': float(np.mean([r['exact'] for r in rows])),
        'digit_accuracy': float(np.mean([r['digit_accuracy'] for r in rows])),
        'mae_reading_units_valid_reads': float(np.mean(numeric_errors)) if valid else None,
        'ece': expected_calibration_error([r['confidence'] for r in rows], [r['exact'] for r in rows]),
        'coverage': len(accepted) / len(rows),
        'accepted_error_rate': float(np.mean([not r['exact'] for r in accepted])) if accepted else None,
        'hallucination_rate_confident_wrong': len(wrong_confident) / len(rows),
        'harmful_change_rate_vs_B1': len(harms) / len(rows),
        'aurc': float(np.mean([r['risk'] for r in curve])),
        'latency_ms_mean': float(np.mean([r['latency_ms'] for r in rows])),
        'latency_ms_median': float(np.median([r['latency_ms'] for r in rows])),
    }


def risk_coverage(rows):
    """Expected empirical top-k error under random ordering of equal confidences."""
    ordered=sorted(rows,key=lambda r:r['confidence'],reverse=True)
    result=[]
    total_errors=0.
    start=0
    while start<len(ordered):
        end=start+1
        while end<len(ordered) and ordered[end]['confidence']==ordered[start]['confidence']:
            end+=1
        group_rate=float(np.mean([not r['exact'] for r in ordered[start:end]]))
        for k in range(start+1,end+1):
            errors=total_errors+(k-start)*group_rate
            result.append({'coverage':k/len(ordered),'risk':errors/k,
                           'confidence_threshold':ordered[start]['confidence']})
        total_errors+=(end-start)*group_rate
        start=end
    return result
