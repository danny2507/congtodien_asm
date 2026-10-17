"""Compatibility entry point; implementation: meterread.evaluation.real_attacks."""
import sys
from importlib import import_module

_implementation = import_module("meterread.evaluation.real_attacks")
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
