"""Convert EWAP annotations to SPDiff's v2.2 format, split by time."""
import argparse
from pathlib import Path

import numpy as np


def convert(scene, output):
    path = Path('data_eth') / ('seq_' + scene) / 'obsmat.txt'
    data = np.loadtxt(str(path))
    if data.ndim != 2 or data.shape[1] != 8 or not np.isfinite(data).all():
        raise ValueError('Expected eight finite columns in {}'.format(path))
    if not np.all(data[:, :2] == np.floor(data[:, :2])):
        raise ValueError('Frame numbers and pedestrian IDs must be integers')
    frames = np.unique(data[:, 0].astype(int))
    differences = np.diff(frames)
    steps, counts = np.unique(differences, return_counts=True)
    step = int(steps[counts.argmax()])
    jumps = np.maximum(1, np.rint(differences / step).astype(int))
    irregular = differences % step != 0
    if irregular.any():
        print('{}: WARNING: {} frame gaps are not multiples of {}; '
              'rounding gaps to the nearest 0.4 s step'.format(scene, irregular.sum(), step))
    grid = np.concatenate(([0], np.cumsum(jumps)))
    total = int(grid[-1]) + 1
    split = int(total * 0.8)
    if split < 10 or total - split < 10:
        raise ValueError('Insufficient frames for the time split')
    indexed = grid[np.searchsorted(frames, data[:, 0].astype(int))]
    ids = data[:, 1].astype(int)
    for name, lo, hi in [('train', 0, split), ('valid', split, total)]:
        trajectories, destinations = [], []
        selected = (indexed >= lo) & (indexed < hi)
        for person in np.unique(ids[selected]):
            all_rows = np.flatnonzero(ids == person)
            order = all_rows[np.argsort(indexed[all_rows])]
            if len(np.unique(indexed[order])) != len(order):
                raise ValueError('Duplicate frame for pedestrian {}'.format(person))
            # Split missing observations into contiguous tracks: the loader
            # differentiates adjacent frames and does not tolerate gaps.
            final = data[order[-1], [2, 4]].tolist()
            in_split = order[(indexed[order] >= lo) & (indexed[order] < hi)]
            for track in np.split(in_split, np.flatnonzero(np.diff(indexed[in_split]) != 1) + 1):
                if len(track) < 3:
                    continue
                trajectory = [(float(data[row, 2]), float(data[row, 4]), int(indexed[row] - lo)) for row in track]
                trajectories.append(trajectory)
                # RawData starts applying a waypoint at its timestamp. Set it
                # to zero so the final destination is available throughout.
                destinations.append([(float(final[0]), float(final[1]), 0)])
        if not trajectories:
            raise ValueError('No usable tracks in {} {}'.format(scene, name))
        meta = {'version': 'v2.2', 'time_unit': 0.4, 'source': 'EWAP ' + scene,
                'split': name, 'source_first_frame': int(frames[0]), 'source_frame_step': step,
                'split_start_index': lo, 'irregular_frame_gaps': int(irregular.sum())}
        package = np.empty(4, dtype=object)
        package[:] = [meta, trajectories, destinations, []]
        target = output / (scene + '_' + name + '.npy')
        np.save(str(target), package)
        print('{}: {} tracks, {} frames -> {}'.format(scene, len(trajectories), hi - lo, target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data_eth/converted'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for scene in ('eth', 'hotel'):
        convert(scene, args.output)


if __name__ == '__main__':
    main()
