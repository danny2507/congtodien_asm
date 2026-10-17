"""Compatibility launcher; implementation: meterread.analysis.analyze_history_abstention."""
from importlib import import_module
_implementation = import_module('meterread.analysis.analyze_history_abstention')
globals().update({k: v for k, v in vars(_implementation).items() if not k.startswith('__')})

if __name__ == '__main__':
    _implementation.run()
