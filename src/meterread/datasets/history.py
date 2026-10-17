"""Fresh room seeds for development and sealed final gate evaluation."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from meterread.degrade.pipeline import degrade
from meterread.preprocessing.images import sha256, to_tensor
from meterread.history.sim import make_case, ObservedHistory
from meterread.models.recognizer import load_recognizer
from meterread.models.superres import load_superres
from meterread.synth.render import random_strip
from meterread.history.scenarios import SCENARIOS, OOD_SCENARIOS

KNOWN = SCENARIOS+OOD_SCENARIOS
UNSEEN = ('water_mismatch', 'multi_typo', 'near_wrong_room', 'occupancy_break')
NAMESPACES = {'validation': 101, 'test': 211, 'unseen': 307}


def rng_for_v2(split, index, stream, seed_version=2026101602):
    return np.random.default_rng(np.random.SeedSequence([seed_version, NAMESPACES[split], index, stream]))


def profile(split, index, seed_version=2026101602):
    choices = UNSEEN if split == 'unseen' else KNOWN
    scenario = choices[(index//6) % len(choices)]; rng = rng_for_v2(split, index, 0, seed_version)
    n_hist = int(rng.integers(6, 19))
    basic = scenario if scenario in ('clean', 'missing', 'wrong_digit', 'replaced', 'none') else 'clean'
    hist, truth, room = make_case(rng_for_v2(split, index, 1, seed_version), n_hist=n_hist, scenario=basic)
    if scenario in ('unrelated_history', 'near_wrong_room'):
        other, _, _ = make_case(rng_for_v2(split, index, 5, seed_version), n_hist=n_hist, scenario='clean')
        if scenario == 'near_wrong_room':
            offset = hist.readings[-1]-other.readings[-1]+float(rng.uniform(-250., 250.))
            other.readings = [max(0., x+offset) for x in other.readings]
        hist = ObservedHistory(other.readings, other.water, hist.month_of_year, hist.current_water)
    elif scenario in ('stale_history', 'stale_long'):
        low, high = (3, 7) if scenario == 'stale_history' else (7, 12)
        gap = min(n_hist-1, int(rng.integers(low, high))); hist.readings[-gap:] = [None]*gap
    elif scenario in ('usage_shift', 'usage_shift_extreme'):
        factor = float(rng.uniform(2., 5.) if scenario == 'usage_shift' else rng.uniform(6., 12.))
        if rng.random() < .25: factor = 1/factor
        usage = max(1., float(room.readings[-1]-room.readings[-2]))*factor
        truth = round(min(99999.9, float(room.readings[-2])+usage), 1)
        if hist.current_water is not None: hist.current_water *= factor
    elif scenario == 'shifted_ledger':
        offset = float(rng.choice([-700., -200., -50., 50., 200., 700.]))
        hist.readings = [max(0., x+offset) if x is not None else None for x in hist.readings]
    elif scenario == 'gradual_drift':
        offset = float(rng.choice([-800., -300., 300., 800.]))
        hist.readings = [max(0., x+offset*(i+1)/len(hist.readings)) for i, x in enumerate(hist.readings)]
    elif scenario == 'water_mismatch':
        hist.current_water = float(rng.choice([0., .01, 30., 80.]))
    elif scenario == 'multi_typo':
        for j in rng.choice(n_hist, size=min(n_hist, int(rng.integers(2, 5))), replace=False):
            hist.readings[j] = max(0., hist.readings[j]+float(rng.choice([-5000., -500., 500., 5000.])))
    elif scenario == 'occupancy_break':
        truth = round(float(room.readings[-2])+float(rng.uniform(0., 3.)), 1)
        hist.current_water = None if rng.random()<.5 else float(rng.uniform(3., 15.))
    hist.errors = []
    prefix = 'v2' if seed_version == 2026101602 else f'v2s{seed_version}'
    return {'id': f'{prefix}:{split}:room:{index:06d}', 'room_id': f'{prefix}:{split}:{index:06d}', 'split': split,
            'scenario': scenario, 'level': index%6, 'truth_kwh': int(truth), 'truth_tenths': int(round(truth*10)),
            'history': asdict(hist), 'seed_key': [seed_version, NAMESPACES[split], index]}


@torch.inference_mode()
def generate(split, count, output, device, seed_version=2026101602):
    output.mkdir(parents=True, exist_ok=True)
    if (output/f'{split}.manifest.json').exists(): raise ValueError('Completed split already exists; refusing accidental regeneration')
    selection_digest = None; plan_digest = None
    if split != 'validation':
        selection_path = output.parent/'selection.json'
        selection = json.loads(selection_path.read_text())
        if count != selection['final_protocol'][split]['rooms']: raise ValueError('Final count differs from frozen protocol')
        if seed_version != selection.get('data_seed_version', 2026101602): raise ValueError('Seed differs from frozen protocol')
        selection_digest = sha256(selection_path)
        plan_path = output.parent/'evaluation_plan.json'
        plan = json.loads(plan_path.read_text())
        if plan['selection_sha256'] != selection_digest: raise ValueError('Evaluation plan/selection mismatch')
        plan_digest = sha256(plan_path)
    run = Path('runs/sr_joint_mixed'); rec, _ = load_recognizer(run/'recognizer_nongan.pt', device)
    sr, _ = load_superres(run/'sr_nongan.pt', device)
    digest = hashlib.sha256(); scores = []; start = time.time()
    with (output/f'{split}.jsonl').open('w', encoding='utf-8') as f:
        for i in range(count):
            row = profile(split, i, seed_version)
            strip = random_strip(rng_for_v2(split, i, 2, seed_version), 5, 1, (48, 192), .3, value_tenths=row['truth_tenths'])
            frames, _ = degrade(strip.image, row['level'], rng_for_v2(split, i, 3, seed_version), n_frames=5)
            frames = [cv2.resize(x, (96, 24), interpolation=cv2.INTER_AREA) for x in frames]
            scores.append(rec(sr(to_tensor(frames, device)))[:, :5].cpu().numpy())
            encoded = json.dumps(row, sort_keys=True); f.write(encoded+'\n'); digest.update(encoded.encode())
            for frame in frames: digest.update(frame.tobytes())
            if i < 2:
                demo = output/'examples'/f'{split}_{i:06d}'; demo.mkdir(parents=True, exist_ok=True)
                for j, image in enumerate(frames): cv2.imwrite(str(demo/f'frame_{j}.png'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                (demo/'history.json').write_text(json.dumps(row['history'], indent=2))
            if (i+1)%256 == 0: print(f'{split}: {i+1}/{count}, {time.time()-start:.1f}s', flush=True)
    np.savez_compressed(output/f'{split}.npz', logits=np.stack(scores).astype('float32'))
    manifest = {'count': count, 'split': split, 'selection_sha256_before_generation': selection_digest,
                'evaluation_plan_sha256_before_generation': plan_digest,
                'seed_namespace': NAMESPACES[split], 'seed_version': seed_version,
                'records_and_pixels_sha256': digest.hexdigest(), 'jsonl_sha256': sha256(output/f'{split}.jsonl'),
                'logits_sha256': sha256(output/f'{split}.npz'), 'generator_sha256': sha256(__file__),
                'checkpoints': {name: sha256(run/name) for name in ('recognizer_nongan.pt', 'sr_nongan.pt')}}
    (output/f'{split}.manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'{split}: complete, {time.time()-start:.1f}s', flush=True)


def load_split(output, split):
    manifest = json.loads((output/f'{split}.manifest.json').read_text())
    for suffix, key in [('jsonl','jsonl_sha256'), ('npz','logits_sha256')]:
        if sha256(output/f'{split}.{suffix}') != manifest[key]: raise ValueError('Fresh split integrity mismatch')
    rows = [json.loads(line) for line in (output/f'{split}.jsonl').read_text().splitlines()]
    return rows, np.load(output/f'{split}.npz')['logits']


def main(argv=None):
    p = argparse.ArgumentParser(); p.add_argument('--split', choices=NAMESPACES, required=True)
    p.add_argument('--count', type=int, required=True); p.add_argument('--output', default='runs/history_gate_v2/data')
    p.add_argument('--device', default='cuda'); p.add_argument('--seed-version',type=int,default=2026101602)
    args = p.parse_args(argv); torch.set_num_threads(4)
    root = Path(args.output).parent
    if args.split != 'validation' and not (root/'selection.json').exists(): p.error('Freeze validation selection before generating final test labels')
    generate(args.split, args.count, Path(args.output), args.device,args.seed_version)


if __name__ == '__main__': main()
