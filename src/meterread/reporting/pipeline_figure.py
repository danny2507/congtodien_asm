"""Figure: the full-frame pipeline with real intermediate outputs (Figure 3 of the final report).

Python runs the models and writes the raster stages and all numbers to
artifacts/report/localization/tikz/data.tex; the drawing is pipeline_overview.tex (TikZ),
compiled with pdflatex and rasterized with pdftoppm for the Markdown report.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from meterread.datasets.quanhui_full import RAW, read_image
from meterread.localization.geometry import box_corners, prepare_image
from meterread.localization.weak import SearchConfig, coarse_grid, score_boxes, search
from meterread.methods import create_full_frame_reader
from meterread.models.recognizer import load_recognizer
from meterread.paths import PROJECT_ROOT

TIKZ_DIR = PROJECT_ROOT / 'artifacts/report/localization/tikz'


def heat_overlay(image, heat):
    hm = cv2.resize(heat, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
    hm = np.clip(hm / max(hm.max(), 1e-3), 0, 1)
    colour = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    alpha = 0.6 * hm[..., None]
    return (image * (1 - alpha) + colour * alpha).astype(np.uint8)


def tikz_path(quad, w, h):
    return ' -- '.join(f'({x / w:.4f},{1 - y / h:.4f})' for x, y in quad) + ' -- cycle'


def main_flow(full, name, evaluation, out):
    label = Path(name).stem.split(' ')[0]
    n = len(label)
    image = read_image(RAW / name)
    result, crops = full.predict(image, n_digits=n)
    loc, crop = result['frames'][0], crops[0]
    with torch.no_grad():
        x = torch.from_numpy(image).permute(2, 0, 1).float().div(255)[None].to(full.reader.device)
        heat = torch.sigmoid(full.localizer(x)['heatmap'])[0, 0].cpu().numpy()
    probs = full.reader.predict_probabilities([crop], n_digits=n, aligned=True)[0]
    row = next(r for r in json.loads((PROJECT_ROOT / evaluation).read_text(encoding='utf-8'))['rows']
               if r['name'] == name)

    Image.fromarray(image).save(out / 'input.png')
    Image.fromarray(heat_overlay(image, heat)).save(out / 'heatmap.png')
    Image.fromarray(cv2.resize(crop, (crop.shape[1] * 8, crop.shape[0] * 8), interpolation=cv2.INTER_NEAREST)
                    ).save(out / 'strip.png')
    Image.fromarray(cv2.resize(crop, (192, 48), interpolation=cv2.INTER_CUBIC)).save(out / 'hr.png')

    h, w = image.shape[:2]
    cx, cy, bh, pitch, angle = loc['box']
    bars = ''.join(f'\\wheelbar{{{j}}}{{{int(probs[j].argmax())}}}{{{probs[j].max():.2f}}}' for j in range(n))
    return [
        f'% main flow: {name}',
        f'\\def\\imgW{{{w}}}\\def\\imgH{{{h}}}\\def\\ndig{{{n}}}\\def\\stripend{{{16 * n / 96:.4f}}}',
        f'\\def\\quadpath{{{tikz_path(loc["quad"], w, h)}}}',
        f'\\def\\peak{{{loc["confidence"]:.2f}}}\\def\\stripangle{{{np.degrees(angle):.1f}}}',
        f'\\def\\boxvals{{({cx:.0f}, {cy:.0f}, {bh:.0f}, {pitch:.0f}, {np.degrees(angle):.1f}^\\circ)}}',
        f'\\def\\prediction{{{result["prediction"]}}}\\def\\groundtruth{{{label}}}',
        f'\\def\\predigits{{{",".join(f"{i}/{d}" for i, d in enumerate(result["prediction"]))}}}',
        f'\\def\\conf{{{result["confidence"]:.3f}}}',
        f'\\def\\wheelbars{{{bars}}}',
        f'\\def\\priorpred{{{row["real/prior"]["pred"]}}}\\def\\synthpred{{{row["synthetic/localizer"]["pred"]}}}',
        f'\\def\\priorok{{{int(row["real/prior"]["pred"] == label)}}}'
        f'\\def\\synthok{{{int(row["synthetic/localizer"]["pred"] == label)}}}',
        f'\\def\\oursok{{{int(result["prediction"] == label)}}}',
    ]


def weak_example(pseudo, device):
    """Re-run the round-1 pseudo-box search on one training photograph and keep three candidates."""
    data = json.loads((PROJECT_ROOT / pseudo).read_text(encoding='utf-8'))
    rec = max((r for r in data['records'] if r['split'] == 'train' and len(r['label']) == 5
               and len(set(r['label'])) >= 4 and r['mean_logp'] > -0.05),
              key=lambda r: abs(r['box'][4]))
    recognizer, _ = load_recognizer(PROJECT_ROOT / data['recognizer'], device)
    image = read_image(RAW / rec['name'])
    label, n = rec['label'], len(rec['label'])
    best, best_logp = search(recognizer, image, label, SearchConfig(), device)
    grid = coarse_grid(image.shape[:2], n, SearchConfig(), device)
    scores = (score_boxes(recognizer, prepare_image(image, device), grid, label) / n).cpu().numpy()
    g = grid.cpu().numpy()
    shift = np.abs(g[:, 0] - best[0])
    near = np.where((shift > 0.6 * best[3]) & (shift < 1.4 * best[3]) & (np.abs(g[:, 1] - best[1]) < 0.3 * best[2]))[0]
    far = np.where(np.abs(g[:, 1] - best[1]) > 1.5 * best[2])[0]
    near_i = near[scores[near].argmax()]
    far_i = far[np.argsort(scores[far])[len(far) // 2]]
    Image.fromarray(image).save(TIKZ_DIR / 'weak.png')
    h, w = image.shape[:2]
    cands = [(g[far_i], scores[far_i]), (g[near_i], scores[near_i]), (best, best_logp)]
    lines = [f'% weak supervision: {rec["name"]} (train), recognizer {data["recognizer"]}',
             f'\\def\\weakname{{{rec["name"]}}}\\def\\weaklabel{{{label}}}\\def\\ngrid{{{len(g):,}}}']
    for key, corner, (box, logp) in zip('ABC', (0, 2, 3), cands):  # badge corners: TL, BR, BL
        q = box_corners(box, n)
        lines.append(f'\\def\\cand{key}path{{{tikz_path(q, w, h)}}}'
                     f'\\def\\cand{key}corner{{({q[corner][0] / w:.4f},{1 - q[corner][1] / h:.4f})}}'
                     f'\\def\\cand{key}p{{{np.exp(logp):.2f}}}')
    return lines


def compile_tikz(png, dpi=300):
    subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'pipeline_overview.tex'],
                   cwd=TIKZ_DIR, check=True, stdout=subprocess.DEVNULL)
    pdf = TIKZ_DIR / 'pipeline_overview.pdf'
    subprocess.run(['pdftoppm', '-png', '-r', str(dpi), '-singlefile', str(pdf), str(png.with_suffix(''))],
                   check=True)
    shutil.copy(pdf, png.with_suffix('.pdf'))
    for suffix in ('.aux', '.log', '.pdf'):
        (TIKZ_DIR / f'pipeline_overview{suffix}').unlink(missing_ok=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', default='00247.jpg', help='test photograph (file name under the Quanhui folder)')
    p.add_argument('--evaluation', default='runs/localization_r2/evaluation.json')
    p.add_argument('--pseudo', default='runs/localization/pseudo_boxes.json', help='round-1 pseudo-boxes')
    p.add_argument('--output', type=Path, default=Path('artifacts/report/localization/pipeline_overview.png'))
    args = p.parse_args(argv)
    TIKZ_DIR.mkdir(parents=True, exist_ok=True)
    full = create_full_frame_reader()
    lines = main_flow(full, args.image, args.evaluation, TIKZ_DIR) + weak_example(args.pseudo, full.reader.device)
    (TIKZ_DIR / 'data.tex').write_text('% generated by meterread.reporting.pipeline_figure\n'
                                       + '\n'.join(lines) + '\n', encoding='utf-8')
    compile_tikz(PROJECT_ROOT / args.output)
    print(f'{args.image} -> {PROJECT_ROOT / args.output} (+ .pdf)')


if __name__ == '__main__':
    main()
