"""Inspect a small SR batch without existing datasets/checkpoints."""
from meterread.datasets import make_dataloaders


def main():
    loaders = make_dataloaders('configs/refactor_smoke.json')
    loaders.set_epoch(0)
    batch = next(iter(loaders.train))
    print({key: tuple(value.shape) for key, value in batch.items() if hasattr(value, 'shape')})
    tracks = make_dataloaders('configs/refactor_smoke.json', tracks=True)
    batch = next(iter(tracks.test))
    print('frames:', tuple(batch['frames'].shape), 'valid frames:', batch['frame_mask'].sum().item())


if __name__ == '__main__':
    main()
