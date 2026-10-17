from pathlib import Path

import pytest

from meterread.workflows import run_workflow, train


def test_workflow_forwards_explicit_arguments_without_sys_argv(monkeypatch):
    from meterread.evaluation import super_resolution
    seen = []
    monkeypatch.setattr(super_resolution, 'main', lambda argv: seen.extend(argv))
    run_workflow('evaluate-sr', ['--run', 'runs/example'])
    assert seen == ['--run', 'runs/example']


def test_training_guard_and_pilot_stage_defaults(tmp_path, monkeypatch):
    from meterread.training import pilot
    seen = {}
    monkeypatch.setattr(pilot, 'train', lambda config, output, **kwargs: seen.update(kwargs))
    train({}, tmp_path / 'new', task='pilot', device='cpu')
    assert seen['stages'] == ['recognizer', 'nongan', 'gan']
    (tmp_path / 'checkpoint.pt').write_bytes(b'existing')
    with pytest.raises(ValueError, match='not empty'):
        train({}, tmp_path, task='pilot')
