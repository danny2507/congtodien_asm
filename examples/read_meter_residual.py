"""Read five integer wheels with frozen SR/OCR and a bounded history head."""
import argparse
import json
from pathlib import Path

from meterread.history.residual_prior import ResidualPriorFusion
from meterread.methods import create_method


def read_meter(frames, history=None, *, run="runs/residual_prior_v1",
               method="joint_nongan", temperature, aligned=False, device="auto"):
    """Accept image paths/RGB crops; temperature belongs to the image branch."""
    reader = create_method(method, temperature=temperature, device=device)
    images = reader._frames(frames, n_digits=5, aligned=aligned)
    probabilities, frame_probabilities = reader.predict_probabilities(
        images, n_digits=5, aligned=True)
    fusion = ResidualPriorFusion(run, device=str(reader.device))
    return fusion.predict(probabilities, history, images, frame_probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", nargs="+", required=True)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--run", default="runs/residual_prior_v1")
    parser.add_argument("--method", default="joint_nongan")
    parser.add_argument("--temperature", required=True, type=float)
    parser.add_argument("--aligned", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    history = json.loads(args.history.read_text(encoding="utf8")) if args.history else None
    print(json.dumps(read_meter(args.frames, history, run=args.run, method=args.method,
                               temperature=args.temperature, aligned=args.aligned,
                               device=args.device), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
