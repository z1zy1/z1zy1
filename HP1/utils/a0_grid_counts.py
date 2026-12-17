"""Integer semantic grid counts for the A0 external-map factorial."""
from pathlib import Path

import numpy as np
import torch

BOUNDARY_VERSION = 'a0-floor-half-open-v1'
CLASSES = {'second_cc': 6, 'levir_mci': 3}


def check_paths(dataset, root, split, filename, paths):
    phases = ('sem/A', 'sem/B') if dataset == 'second_cc' else ('label',)
    if len(paths) != len(phases):
        raise ValueError(f'{dataset}/{split}/{filename}: incorrect number of maps')
    resolved = []
    for phase, path in zip(phases, paths):
        if path is None:
            raise FileNotFoundError(f'{dataset}/{split}/{filename}: missing {phase}')
        path = Path(path).resolve()
        allowed = {(Path(root) / split / phase).resolve(),
                   (Path(root) / phase / split).resolve()}
        if path.parent not in allowed or path.name != Path(filename).name:
            raise ValueError(f'{dataset}/{split}/{filename}: unexpected {phase} path {path}')
        resolved.append(path)
    if len(resolved) == 2 and resolved[0].samefile(resolved[1]):
        raise ValueError(f'{dataset}/{split}/{filename}: temporal maps alias each other')


def pair_counts(dataset, before, after, ignore=-1, grid=(14, 14)):
    """Count ordered pairs on the labels actually passed to the model."""
    classes = CLASSES[dataset]
    if not torch.is_tensor(after) or after.ndim != 2 or not all(after.shape):
        raise ValueError('Expected a nonempty rank-2 integer semantic label')
    height, width = after.shape
    rows, cols = grid
    if dataset == 'second_cc':
        if not torch.is_tensor(before) or before.shape != after.shape:
            raise ValueError('Missing or misaligned SECOND temporal labels')
        maps = (before, after)
    else:
        if before is not None:
            raise ValueError('LEVIR-MCI requires a single label map')
        maps = (after,)
    valid = np.ones((height, width), dtype=bool)
    for label in maps:
        label = label.numpy()
        keep = label != ignore
        if label.dtype.kind not in 'iu' or np.any(keep & ((label < 0) | (label >= classes))):
            raise ValueError('Invalid decoded semantic class ID')
        valid &= keep
    pair = after.numpy()
    bins = classes
    if dataset == 'second_cc':
        pair = before.numpy() * classes + pair
        bins *= classes
    # side=right also assigns correctly at repeated boundaries on tiny fixtures.
    y = np.searchsorted(np.arange(1, rows + 1) * height // rows, np.arange(height), side='right')
    x = np.searchsorted(np.arange(1, cols + 1) * width // cols, np.arange(width), side='right')
    cell = y[:, None] * cols + x[None, :]
    counts = np.bincount(cell[valid] * bins + pair[valid], minlength=rows * cols * bins)
    return torch.from_numpy(counts.reshape(rows * cols, bins).astype(np.int32))
