"""Visualize raw saved evaluation trajectories as a PNG and/or GIF."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--output', default='crowd', help='output filename prefix')
    parser.add_argument('--mode', choices=['png', 'gif', 'both'], default='both')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, help='exclusive frame index')
    parser.add_argument('--step', type=int, default=1, help='frame stride for GIF')
    parser.add_argument('--fps', type=float, default=5)
    parser.add_argument('--max-people', type=int, default=20, help='0 means all')
    parser.add_argument('--padding', type=float, default=0.15)
    args = parser.parse_args()
    if args.step < 1 or args.fps <= 0 or args.max_people < 0 or args.padding < 0:
        parser.error('step and fps must be positive; max-people and padding must be nonnegative')

    def load(suffix):
        path = args.run_dir / '{}_{}.pth'.format(args.epoch, suffix)
        return torch.load(str(path), map_location='cpu').detach().numpy()

    pred, actual, mask = load('p_pred'), load('labels'), load('mask_p_pred')
    if pred.ndim != 3 or pred.shape[-1] != 2 or actual.shape != pred.shape or mask.shape != pred.shape[:-1]:
        raise ValueError('Unexpected shapes: pred {}, labels {}, mask {}'.format(pred.shape, actual.shape, mask.shape))
    end = pred.shape[0] if args.end is None else args.end
    if not 0 <= args.start < end <= pred.shape[0]:
        parser.error('frame range must satisfy 0 <= start < end <= {}'.format(pred.shape[0]))
    pred, actual, mask = pred[args.start:end], actual[args.start:end], mask[args.start:end]
    valid_actual = (mask > 0) & np.isfinite(actual).all(axis=-1)
    valid_pred = (mask > 0) & np.isfinite(pred).all(axis=-1)
    counts = valid_actual.sum(axis=0)
    people = np.flatnonzero(counts)
    people = people[np.argsort(-counts[people], kind='stable')]
    if args.max_people:
        people = people[:args.max_people]
    if len(people) == 0:
        raise ValueError('No recorded positions in the selected frame range')
    points = actual[:, people][valid_actual[:, people]]
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    span = np.maximum(high - low, 1.0)
    low, high = low - span * args.padding, high + span * args.padding
    colors = plt.get_cmap('tab20')(np.arange(len(people)) % 20)

    def setup(title):
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xlabel='x', ylabel='y', title=title)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=0.2)
        ax.legend(handles=[Line2D([0], [0], color='black', label='Recorded'),
                           Line2D([0], [0], color='black', linestyle='--', label='Predicted')], loc='best')
        fig.tight_layout()
        return fig, ax

    def path_for(data, valid, person):
        path = data[:, person, :].copy()
        path[~valid[:, person]] = np.nan
        return path

    prefix = Path(args.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if args.mode in ('png', 'both'):
        fig, ax = setup('Epoch {}: trajectories'.format(args.epoch))
        for color, person in zip(colors, people):
            for data, valid, style in ((actual, valid_actual, '-'), (pred, valid_pred, '--')):
                path = path_for(data, valid, person)
                ax.plot(path[:, 0], path[:, 1], style, color=color, alpha=0.8, linewidth=1)
        fig.savefig(str(prefix) + '.png', dpi=160)
        plt.close(fig)
        print('Saved {}.png'.format(prefix))
    if args.mode in ('gif', 'both'):
        fig, ax = setup('Epoch {}: frame {}'.format(args.epoch, args.start))
        recorded = ax.scatter([], [], c=[colors[0]], marker='o', s=30)
        predicted = ax.scatter([], [], c=[colors[0]], marker='x', s=35)
        frames = list(range(0, end - args.start, args.step))

        def update(frame):
            for scatter, data, valid in ((recorded, actual, valid_actual), (predicted, pred, valid_pred)):
                present = valid[frame, people]
                scatter.set_offsets(data[frame, people[present]] if present.any() else np.empty((0, 2)))
                scatter.set_color(colors[present])
            ax.set_title('Epoch {}: frame {}'.format(args.epoch, frame + args.start))
            return recorded, predicted

        animation = FuncAnimation(fig, update, frames=frames, interval=1000 / args.fps, blit=False)
        animation.save(str(prefix) + '.gif', writer=PillowWriter(fps=args.fps))
        plt.close(fig)
        print('Saved {}.gif ({} frames, {} fps)'.format(prefix, len(frames), args.fps))
    print('Pedestrian indices: {}'.format(', '.join(map(str, people))))
    print('Axes use recorded positions; predictions outside them are clipped.')
    print('Raw pre-postprocessing predictions are shown; prediction-presence mask was not saved.')


if __name__ == '__main__':
    main()
