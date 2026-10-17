"""Compatibility launcher; implementation: meterread.preparation.download_realesrgan."""
from importlib import import_module
_implementation = import_module('meterread.preparation.download_realesrgan')
globals().update({k: v for k, v in vars(_implementation).items() if not k.startswith('__')})

if __name__ == '__main__':
    _implementation.main()
