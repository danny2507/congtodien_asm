"""DEPRECIATED compatibility launcher; use meterread.evaluation.sr_history.

Temporary shim marked _depreciated for removal in a future commit.
"""
import sys
from importlib import import_module

_implementation = import_module("meterread.evaluation.sr_history")
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
