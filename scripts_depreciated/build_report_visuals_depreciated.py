"""DEPRECIATED compatibility launcher; use meterread.reporting.build_report_visuals.

Temporary shim marked _depreciated for removal in a future commit.
"""
from importlib import import_module
_implementation = import_module('meterread.reporting.build_report_visuals')
globals().update({k: v for k, v in vars(_implementation).items() if not k.startswith('__')})

if __name__ == '__main__':
    _implementation.main()
