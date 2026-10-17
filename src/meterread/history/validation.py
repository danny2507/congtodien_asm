"""Ledger consistency using recorded adjacent deltas."""
import numpy as np

def ledger_consistent(history, multiplier=5.):
    """Reject an implausible final jump using only recorded adjacent deltas."""
    r = history.readings
    if len(r) < 3 or r[-1] is None or r[-2] is None: return True
    last = r[-1] - r[-2]
    previous = [b-a for a, b in zip(r[:-2], r[1:-1]) if a is not None and b is not None and b >= a]
    if last < 0: return False
    return not previous or last <= multiplier * max(float(np.median(previous)), 15.) + 100.
