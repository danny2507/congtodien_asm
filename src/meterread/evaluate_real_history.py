"""Compatibility entry point; implementation: meterread.evaluation.real_history."""
import sys
from importlib import import_module

_implementation = import_module("meterread.evaluation.real_history")
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
