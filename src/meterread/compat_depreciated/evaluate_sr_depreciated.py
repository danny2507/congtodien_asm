"""DEPRECIATED compatibility launcher; use meterread.evaluation.super_resolution.

Temporary shim marked _depreciated for removal in a future commit.
"""
import sys
from importlib import import_module

_implementation = import_module("meterread.evaluation.super_resolution")
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
