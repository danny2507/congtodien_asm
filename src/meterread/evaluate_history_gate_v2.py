"""Compatibility entry point; implementation: meterread.evaluation.history_gate_v2."""
import sys
from importlib import import_module

_implementation = import_module("meterread.evaluation.history_gate_v2")
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
