"""Neural candidate-aware history gate architecture."""
import torch
from meterread.history.gate_v2 import V2_FEATURE_NAMES

class NeuralGate(torch.nn.Module):
    def __init__(self, hidden=64):
        super().__init__(); self.net = torch.nn.Sequential(torch.nn.Linear(len(V2_FEATURE_NAMES), hidden),
            torch.nn.SiLU(), torch.nn.Dropout(.1), torch.nn.Linear(hidden, hidden//2), torch.nn.SiLU(), torch.nn.Linear(hidden//2, 1))
    def forward(self, x): return self.net(x).squeeze(-1).sigmoid()
