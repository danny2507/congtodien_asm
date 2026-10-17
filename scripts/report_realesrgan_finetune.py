"""Compatibility launcher; implementation: meterread.reporting.report_realesrgan_finetune."""
from importlib import import_module
_implementation = import_module('meterread.reporting.report_realesrgan_finetune')
globals().update({k: v for k, v in vars(_implementation).items() if not k.startswith('__')})

if __name__ == '__main__':
    _implementation.main()
