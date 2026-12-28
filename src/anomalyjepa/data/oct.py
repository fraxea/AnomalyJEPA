"""Coarse retinal foreground mask used by the OCT background viewer."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _box_sum(values):
    """Sum a clipped 5 × 11 neighborhood at each model pixel."""
    height, width = values.shape
    table = np.pad(values.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32), ((1, 0), (1, 0)))
    rows = np.arange(height)[:, None]
    cols = np.arange(width)
    top, bottom = np.maximum(0, rows - 2), np.minimum(height, rows + 3)
    left, right = np.maximum(0, cols - 5), np.minimum(width, cols + 6)
    return table[bottom, right] - table[top, right] - table[bottom, left] + table[top, left]


def _retinal_path(signal, valid):
    """Trace a continuous bright path with up to four rows of movement per column."""
    height, width = signal.shape
    rows = np.arange(height)
    offsets = np.array([0, -4, -3, -2, -1, 1, 2, 3, 4])
    candidates = rows[:, None] + offsets
    padded_candidates = candidates + 4
    penalty = 2 * np.abs(offsets)
    strength = np.where(valid, signal, -80).T
    previous = np.full(height + 8, -np.inf, dtype=np.float32)
    previous[4:-4] = 0
    parents = np.empty((width, height), dtype=np.int32)
    for column in range(width):
        scores = previous[padded_candidates] - penalty
        best = scores.argmax(axis=1)
        parents[column] = candidates[rows, best]
        previous[4:-4] = scores[rows, best] + strength[column]
    path = np.empty(width, dtype=np.int32)
    row = int(previous[4:-4].argmax())
    for column in range(width - 1, -1, -1):
        path[column] = row
        row = parents[column, row]
    return path


def retinal_foreground(rgb, *, margin=16):
    """Return a padded retinal band in model coordinates, or the full scan on weak signal."""
    height, width = rgb.shape[:2]
    # Match the viewer's 8-bit luminance. Ignore edge-connected white rotation wedges.
    gray = np.floor(rgb @ np.array([.299, .587, .114]) + .5).astype(np.uint8)
    white = gray >= 245
    top = np.logical_and.accumulate(white, axis=0)
    bottom = np.logical_and.accumulate(white[::-1], axis=0)[::-1]
    valid = ~(top | bottom)
    valid[1:] &= ~top[:-1]
    valid[:-1] &= ~bottom[1:]
    full_scan = np.ones_like(valid)
    if not valid.any():
        return full_scan
    count = _box_sum(valid)
    signal = np.zeros_like(gray, dtype=np.float32)
    np.divide(_box_sum(gray * valid), count, out=signal, where=valid)
    levels = np.bincount(np.floor(signal[valid] + .5).astype(np.uint8), minlength=256).cumsum()
    noise, bright = np.searchsorted(levels, levels[-1] * np.array([.30, .96]))
    contrast = bright - noise
    if contrast < 10:
        return full_scan
    cutoff = noise + max(8, .30 * contrast)

    path = _retinal_path(signal, valid)
    cols = np.arange(width)
    supported = np.flatnonzero(signal[path, cols] > cutoff)
    if len(supported) < .70 * width:
        return full_scan

    rows = np.arange(height)[:, None]
    above, below = int(height * .28 + .5), int(height * .20 + .5)
    strong = (signal > cutoff) & (rows >= path - above) & (rows <= path + below)
    first = np.where(strong, rows, height).min(axis=0)
    last = np.where(strong, rows, -1).max(axis=0)
    # Extend the closest supported column's band relative to the traced path.
    index = np.searchsorted(supported, cols)
    left = supported[np.maximum(0, index - 1)]
    right = supported[np.minimum(len(supported) - 1, index)]
    nearest = np.where(cols - left < right - cols, left, right)
    shift = path - path[nearest]
    upper_edge = first[nearest] + shift
    lower_edge = last[nearest] + shift
    upper = sliding_window_view(np.pad(upper_edge, 3, mode="edge"), 7).min(axis=1) - margin
    lower = sliding_window_view(np.pad(lower_edge, 3, mode="edge"), 7).max(axis=1) + margin
    return valid & (rows >= upper) & (rows <= lower)
