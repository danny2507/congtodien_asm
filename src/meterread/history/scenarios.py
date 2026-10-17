"""Frozen history generation scenario names and split namespaces."""
SCENARIOS = ('clean', 'missing', 'wrong_digit', 'replaced', 'none', 'unrelated_history', 'stale_history', 'usage_shift')
OOD_SCENARIOS = ('shifted_ledger', 'gradual_drift', 'stale_long', 'usage_shift_extreme')
SPLIT_IDS = {'train': 11, 'validation': 23, 'test': 37, 'ood': 53}
