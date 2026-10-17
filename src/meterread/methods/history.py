"""Reusable image/history fusion, with frozen learned or rule gates."""
from dataclasses import dataclass
import json
from pathlib import Path

from meterread.history.abstention import decision
from meterread.history.gate import effective_history_weight, fusion_map, make_evidence, rule_soft
from meterread.history.gate_v2 import V2_FEATURE_NAMES, candidate_features, gate_transform
from meterread.history.sim import ObservedHistory
from meterread.preprocessing.images import sha256


@dataclass(frozen=True)
class FusionResult:
    prediction: str
    confidence: float
    image_prediction: str
    image_confidence: float
    soft_prediction: str
    gate: float
    effective_history_weight: float
    history_available: bool
    history_abstained: bool
    reading_status: str

    def to_dict(self):
        from dataclasses import asdict
        return asdict(self)


class HistoryFusion:
    """Apply a policy to wheel probabilities; truth/scenario tags are never inputs.

    learned_soft reuses the frozen candidate-aware gate. The 6-wheel feature
    adapter matches the real-photo evaluation. Rejection uses effective weight.
    """

    def __init__(self, policy='image_only', *, gate_run=None, rule=None,
                 rejection_threshold=.01, confidence_threshold=.95):
        if policy not in ('image_only', 'always_history', 'rule_soft', 'learned_soft'):
            raise ValueError(f'Unknown fusion policy: {policy}')
        if rejection_threshold is not None and not 0 <= rejection_threshold <= 1:
            raise ValueError('rejection_threshold must be in [0,1] or None')
        if not 0 <= confidence_threshold <= 1:
            raise ValueError('confidence_threshold must be in [0,1]')
        self.policy, self.rule = policy, dict(rule or {})
        self.rejection_threshold, self.confidence_threshold = rejection_threshold, confidence_threshold
        self.selection, self.models = None, {}
        if gate_run is not None:
            self.root = Path(gate_run)
            self.selection = json.loads((self.root / 'selection.json').read_text(encoding='utf-8'))
            if self.selection['feature_names'] != V2_FEATURE_NAMES:
                raise ValueError('Frozen gate feature schema mismatch')
            self.specs = {c['name']: c for c in self.selection['candidates']}
            if policy == 'rule_soft' and rule is None:
                self.rule = self.selection['rule_retuned']['spec']
        if policy == 'learned_soft':
            if self.selection is None:
                raise ValueError('learned_soft requires gate_run')
            self._load_model(self.selection['selected']['name'])

    def _load_model(self, name):
        if name in self.models:
            return
        kind = self.specs[name]['meta']['kind']
        if kind == 'ensemble':
            for member in self.specs[name]['meta']['members']:
                self._load_model(member)
            self.models[name] = None
            return
        filename = name + ('.pt' if kind == 'neural' else '.cbm')
        if sha256(self.root / filename) != self.selection['model_sha256'][filename]:
            raise ValueError('Frozen gate checkpoint changed')
        if kind == 'neural':
            import torch
            from meterread.models.gates import NeuralGate
            ck = torch.load(self.root / filename, map_location='cpu', weights_only=True)
            model = NeuralGate(ck['hidden'])
            model.load_state_dict(ck['state_dict'])
            self.models[name] = model.eval(), ck
        elif kind in ('classifier', 'regressor'):
            from catboost import CatBoostClassifier, CatBoostRegressor
            model = CatBoostClassifier() if kind == 'classifier' else CatBoostRegressor()
            model.load_model(str(self.root / filename))
            self.models[name] = model
        else:
            raise ValueError(f'Unsupported gate kind: {kind}')

    def _raw(self, name, x):
        import numpy as np
        kind = self.specs[name]['meta']['kind']
        if kind == 'ensemble':
            return np.mean([self._raw(member, x) for member in self.specs[name]['meta']['members']], axis=0)
        model = self.models[name]
        if kind == 'neural':
            import torch
            model, ck = model
            features = np.clip((x - np.asarray(ck['mean'])) / np.asarray(ck['std']), -8., 8.)
            with torch.inference_mode():
                return model(torch.as_tensor(features, dtype=torch.float32)).numpy()
        if kind == 'classifier':
            return model.predict_proba(x, thread_count=1)[:, 1]
        return np.clip(model.predict(x, thread_count=1), 1e-7, 1-1e-7)

    def predict(self, probabilities, history=None, frame_probabilities=None):
        if isinstance(history, dict):
            # Accept the ObservedHistory schema, never simulator annotation fields.
            history = ObservedHistory(**history)
        if history is not None and not isinstance(history, ObservedHistory):
            raise TypeError('history must be ObservedHistory, its dictionary, or None')
        e = make_evidence(probabilities, history, frame_probabilities)
        if not e.has_history or self.policy == 'image_only':
            g = 0.
        elif self.policy == 'always_history':
            g = 1.
        elif self.policy == 'rule_soft':
            g = float(rule_soft(e, **self.rule))
        else:
            name = self.selection['selected']['name']
            x = candidate_features(e, allow_six=True)[None]
            transform = self.specs[name]['transform']
            g = float(gate_transform(self._raw(name, x), transform['temperature'],
                                     transform['bias'])[0] * transform['ceiling'])
        value, confidence = fusion_map(e, g)
        weight = effective_history_weight(e, g)
        n = len(e.probs)
        image = {'prediction': str(e.image_value).zfill(n), 'confidence': e.image_confidence}
        soft = {'prediction': str(value).zfill(n), 'confidence': confidence,
                'effective_history_weight': weight}
        chosen = decision(soft, image, threshold=self.rejection_threshold or 0.,
                          confidence_threshold=self.confidence_threshold)
        abstained = bool(e.has_history and self.policy != 'image_only' and chosen['history_abstained'])
        return FusionResult(chosen['prediction'], chosen['confidence'], image['prediction'],
                            e.image_confidence, soft['prediction'], g, weight, e.has_history,
                            abstained, chosen['reading_status'])
