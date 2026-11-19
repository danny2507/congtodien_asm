"""Read a meter from full photographs (no manual crop).

Examples:
  python examples/read_full_frame.py "data/raw/quanhui_water/images/00424.jpg" --n-digits 5
  python examples/read_full_frame.py a.jpg b.jpg c.jpg --n-digits 5 --history 380,395,410 --policy rule_soft
  python examples/read_full_frame.py a.jpg --n-digits 5 --save-vis out.png
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from meterread.history.sim import ObservedHistory
from meterread.methods import create_full_frame_reader


def visualize(frames, result, crops, path):
    tiles = []
    for frame, loc, crop in zip(frames, result['frames'], crops):
        image = np.asarray(Image.open(frame).convert('RGB')).copy()
        cv2.polylines(image, [np.asarray(loc['quad'], np.int32)], True, (0, 230, 0), 2)
        width = image.shape[1]
        strip = cv2.resize(crop, (width, max(20, width // 4)), interpolation=cv2.INTER_CUBIC)
        tiles.append(np.vstack([image, strip]))
    height = max(t.shape[0] for t in tiles)
    canvas = np.hstack([np.pad(t, ((0, height - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in tiles])
    bar = np.full((28, canvas.shape[1], 3), 255, np.uint8)
    text = f"{result['prediction']}  conf {result['confidence']:.2f}  {result['reading_status']}"
    cv2.putText(bar, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    Image.fromarray(np.vstack([canvas, bar])).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('frames', nargs='+', help='One or more photos of the same meter at one visit')
    parser.add_argument('--n-digits', type=int, choices=(5, 6), required=True, help='Wheel count of this meter')
    parser.add_argument('--history', help='Past readings, oldest first, comma separated (empty = missing month)')
    parser.add_argument('--policy', default='image_only', choices=('image_only', 'always_history', 'rule_soft',
                                                                    'learned_soft'))
    parser.add_argument('--gate-run', help='Frozen learned gate directory (for --policy learned_soft)')
    parser.add_argument('--save-vis', type=Path)
    args = parser.parse_args()
    history = None
    if args.history:
        history = ObservedHistory([float(v) if v.strip() else None for v in args.history.split(',')])
    reader = create_full_frame_reader(policy=args.policy, gate_run=args.gate_run)
    result, crops = reader.predict(args.frames, n_digits=args.n_digits, history=history)
    print(json.dumps(result, indent=2))
    if args.save_vis:
        visualize(args.frames, result, crops, args.save_vis)


if __name__ == '__main__':
    main()
