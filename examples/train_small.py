"""Train the tiny SR/OCR/EMA/GAN smoke pipeline via a Python import."""
import argparse

from meterread.workflows import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='runs/refactor_smoke')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    train('configs/refactor_smoke.json', args.output, task='sr', device=args.device)


if __name__ == '__main__':
    main()
