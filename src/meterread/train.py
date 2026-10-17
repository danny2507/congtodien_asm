"""Compatibility entry point; implementation: meterread.training.pilot."""
import sys
from importlib import import_module

_implementation = import_module("meterread.training.pilot")
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
