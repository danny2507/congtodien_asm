"""Temporary shim checks; remove together with the _depreciated launchers."""
import importlib


def test_depreciated_modules_alias_canonical_implementations():
    for old, canonical in [('train', 'training.pilot'), ('train_sr', 'training.super_resolution'),
                           ('evaluate_sr', 'evaluation.super_resolution'),
                           ('finetune_realesrgan', 'training.realesrgan')]:
        assert importlib.import_module('meterread.compat_depreciated.' + old + '_depreciated') is importlib.import_module('meterread.' + canonical)
