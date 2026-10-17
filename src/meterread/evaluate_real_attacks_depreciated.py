"""DEPRECIATED compatibility launcher; use meterread.evaluation.real_attacks.

Temporary shim marked _depreciated for removal in a future commit.
"""
import sys
from importlib import import_module

_implementation = import_module("meterread.evaluation.real_attacks")
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
