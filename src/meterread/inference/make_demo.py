"""Save a seeded synthetic crop, its ledger, and truth for CLI demonstration."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from meterread.degrade.pipeline import degrade
from meterread.history.sim import make_case
from meterread.synth.render import random_strip


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pilot.json')
    parser.add_argument('--output', type=Path, default=Path('runs/pilot/demo'))
    parser.add_argument('--seed', type=int, default=20261014)
    parser.add_argument('--level', type=int, choices=range(6), default=3)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    data = config['data']
    rng = np.random.default_rng(args.seed)
    history, truth, _ = make_case(rng, n_int=data['n_int'])
    strip = random_strip(rng, data['n_int'], data['n_dec'], tuple(data['image_hw']),
                         data['p_roll'], value_tenths=round(truth * 10 ** data['n_dec']))
    frames, plan = degrade(strip.image, args.level, rng, n_frames=3)
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip.image).save(args.output / 'clean.png')
    for i, image in enumerate(frames):
        Image.fromarray(image).save(args.output / f'frame_{i}.png')
    (args.output / 'history.json').write_text(json.dumps(asdict(history), indent=2), encoding='utf8')
    (args.output / 'truth.json').write_text(json.dumps({'seed': args.seed, 'truth_kwh': truth,
        'digits': strip.text, 'degradation': plan.to_dict(), 'synthetic': True}, indent=2), encoding='utf8')
    print(f'Demo: {args.output.resolve()}')


if __name__ == '__main__':
    main()
