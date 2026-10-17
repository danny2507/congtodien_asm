"""Example: python examples/read_meter.py crop.png --n-digits 5."""
import argparse
import json
from pathlib import Path

from meterread.methods import METHODS, create_method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', nargs='+')
    parser.add_argument('--n-digits', type=int, choices=(5, 6), default=5)
    parser.add_argument('--method', choices=METHODS, default='ours')
    parser.add_argument('--history')
    parser.add_argument('--aligned', action='store_true')
    args = parser.parse_args()
    method = create_method(args.method, device='auto')
    history = json.loads(Path(args.history).read_text(encoding='utf-8')) if args.history else None
    result = method.predict(args.frames, n_digits=args.n_digits, history=history, aligned=args.aligned)
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == '__main__':
    main()
