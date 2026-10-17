"""Frozen history gate model loading and prediction."""
import numpy as np
import torch
from meterread.models.gates import NeuralGate
from .gate_v2 import candidate_features, gate_transform, V2_FEATURE_NAMES

def raw_model_prediction(root, name, x, specs, cache):
    if name in cache: return cache[name]
    spec = specs[name]; kind = spec['meta']['kind']
    if kind == 'ensemble':
        raw = np.mean([raw_model_prediction(root, member, x, specs, cache) for member in spec['meta']['members']], axis=0)
    elif kind == 'neural':
        ck = torch.load(root/f'{name}.pt', map_location='cpu', weights_only=True)
        model = NeuralGate(ck['hidden']); model.load_state_dict(ck['state_dict']); model.eval()
        features = np.clip((x-np.asarray(ck['mean']))/np.asarray(ck['std']), -8., 8.)
        with torch.inference_mode(): raw = model(torch.tensor(features, dtype=torch.float32)).numpy()
    else:
        from catboost import CatBoostClassifier, CatBoostRegressor
        model = CatBoostClassifier() if kind == 'classifier' else CatBoostRegressor()
        model.load_model(str(root/f'{name}.cbm'))
        raw = model.predict_proba(x)[:, 1] if kind == 'classifier' else np.clip(model.predict(x), 1e-7, 1-1e-7)
    cache[name] = raw; return raw


def predict_v2(root, selection, name, evidences):
    if selection['feature_names'] != V2_FEATURE_NAMES: raise ValueError('Feature schema mismatch')
    x = np.stack([candidate_features(e) for e in evidences])
    specs = {c['name']: c for c in selection['candidates']}
    raw = raw_model_prediction(root, name, x, specs, {})
    transform = specs[name]['transform']
    g = gate_transform(raw, transform['temperature'], transform['bias'])*transform['ceiling']
    return np.where([e.has_history for e in evidences], g, 0.)
