"""Plot one pedestrian's saved prediction and recorded trajectory."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--pedestrian', type=int, default=None)
    parser.add_argument('--output', default='trajectory.png')
    args = parser.parse_args()
    def load(suffix):
        return torch.load(args.run_dir / f'{args.epoch}_{suffix}.pth', map_location='cpu').numpy()
    predicted, actual, mask = load('p_pred'), load('labels'), load('mask_p_pred')
    if predicted.ndim != 3 or actual.shape != predicted.shape or mask.shape != predicted.shape[:-1]:
        raise ValueError(f'Unexpected shapes: prediction {predicted.shape}, labels {actual.shape}, mask {mask.shape}')
    valid = (mask > 0) & np.isfinite(predicted).all(axis=-1) & np.isfinite(actual).all(axis=-1)
    person = args.pedestrian if args.pedestrian is not None else int(valid.sum(axis=0).argmax())
    if person < 0 or person >= valid.shape[1] or not valid[:, person].any():
        raise ValueError(f'No valid data for pedestrian {person}')
    fig, ax = plt.subplots()
    for points, label, style in ((actual, 'Recorded', '-'), (predicted, 'Predicted', '--')):
        path = points[:, person].copy()
        path[~valid[:, person]] = np.nan
        ax.plot(path[:, 0], path[:, 1], style, label=label)
        first = np.flatnonzero(valid[:, person])[0]
        ax.scatter(*path[first], marker='o')
    ax.set(title=f'Epoch {args.epoch}, pedestrian {person}', xlabel='x', ylabel='y', aspect='equal')
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    print(f'Saved {args.output} (pedestrian {person})')


if __name__ == '__main__':
    main()
