"""Unified launcher for importable workflows and meter reading methods."""
import argparse
import json
from pathlib import Path

from .workflows import WORKFLOWS, run_workflow


def main(argv=None):
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in WORKFLOWS:
        return run_workflow(args[0], args[1:])
    parser = argparse.ArgumentParser(description='Meter reading: SR/OCR, history fusion, training and evaluation')
    sub = parser.add_subparsers(dest='command', required=True)
    predict = sub.add_parser('predict', help='Read already cropped digit strips')
    from .methods import METHODS
    predict.add_argument('--method', choices=METHODS, default='ours')
    predict.add_argument('--frames', nargs='+', required=True)
    predict.add_argument('--n-digits', type=int, choices=(5, 6), default=5)
    predict.add_argument('--history')
    predict.add_argument('--policy', choices=('image_only', 'always_history', 'rule_soft', 'learned_soft'))
    predict.add_argument('--device', default='auto')
    predict.add_argument('--run')
    predict.add_argument('--root-dir')
    predict.add_argument('--gate-run', default='runs/history_gate_confirmed')
    predict.add_argument('--calibration')
    predict.add_argument('--temperature', type=float)
    predict.add_argument('--aligned', action='store_true')
    predict.add_argument('--output', type=Path)
    sub.add_parser('workflows', help='List training, data and evaluation commands')
    parsed = parser.parse_args(args)
    if parsed.command == 'workflows':
        for name in WORKFLOWS:
            print(name)
        return
    from .methods import create_method
    method = create_method(parsed.method, root_dir=parsed.root_dir, run=parsed.run,
                           device=parsed.device, policy=parsed.policy, gate_run=parsed.gate_run,
                           calibration=parsed.calibration, temperature=parsed.temperature)
    history = json.loads(Path(parsed.history).read_text(encoding='utf-8')) if parsed.history else None
    result = method.predict(parsed.frames, n_digits=parsed.n_digits, history=history, aligned=parsed.aligned)
    output = json.dumps(result.to_dict(), indent=2)
    if parsed.output:
        parsed.output.parent.mkdir(parents=True, exist_ok=True)
        parsed.output.write_text(output + '\n', encoding='utf-8')
    print(output)
