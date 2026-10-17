"""Compatibility launcher; implementation: meterread.analysis.freeze_gate_confirmation."""
from importlib import import_module
_implementation = import_module('meterread.analysis.freeze_gate_confirmation')
globals().update({k: v for k, v in vars(_implementation).items() if not k.startswith('__')})

if __name__ == '__main__':
    _implementation.main()
