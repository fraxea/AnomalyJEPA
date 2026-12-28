"""evaluation / metrics: extracted from the reference liver experiment."""

import numpy as np


def format_auroc(value):
    return "n/a" if value is None else f"{value:.2%}"


def print_test_metrics(name, metrics):
    test = metrics["test"]
    population = f"{test['slices']:,} images/slices"
    if test["evaluated_pixels"]:
        population += f" · {test['evaluated_pixels']:,} pixels ({test['positive_pixels']:,} positive)"
    if "image_auc_max" in test:
        lines = [f"Test metrics · {name} · {population}"]
        for label, key in (("Max", "max"), ("Mean", "mean"), ("Top 1% mean", "top_1pct_mean"),
                           ("Top 5% mean", "top_5pct_mean")):
            lines.append(f"Image AUROC · {label:<12} {format_auroc(test[f'image_auc_{key}']):>10}")
        lines.append(f"{'Pixel scores':<24} {'Pixel AUROC':>12} {'Pixel PRO':>10}")
        for label, suffix in (("Raw", ""), ("Gaussian (sigma=4.0)", "_gaussian")):
            auc = format_auroc(test["pixel_auc" + suffix])
            pro = format_auroc(test["pixel_pro" + suffix])
            lines.append(f"{label:<24} {auc:>12} {pro:>10}")
        print("\n".join(lines), flush=True)
        return
    lines = [f"Test metrics · {name} · {population}",
             f"{'Score weighting':<28} {'Image AUROC':>12} {'Pixel AUROC':>12} {'Pixel PRO':>10}"]
    row = [format_auroc(test[key]) for key in ("image_auc", "pixel_auc", "pixel_pro")]
    lines.append(f"{'Foreground-weighted':<28} {row[0]:>12} {row[1]:>12} {row[2]:>10}")
    print("\n".join(lines), flush=True)


def binary_auc_exact(targets, scores, chunk_size=1_000_000):
    targets, scores = np.asarray(targets).reshape(-1), np.asarray(scores).reshape(-1)
    if not len(targets) or len(targets) != len(scores):
        raise ValueError("AUROC needs equal nonempty arrays")
    positive = []
    for first in range(0, len(targets), chunk_size):
        y, x = targets[first:first+chunk_size], scores[first:first+chunk_size]
        if not np.isin(y, [0, 1]).all() or not np.isfinite(x).all():
            raise ValueError("Invalid AUROC targets/scores")
        positive.append(x[y == 1])
    positive = np.sort(np.concatenate(positive))
    npos, nneg = len(positive), len(targets) - len(positive)
    if not npos or not nneg:
        return None
    wins = 0.
    for first in range(0, len(targets), chunk_size):
        negative = scores[first:first+chunk_size][targets[first:first+chunk_size] == 0]
        wins += np.sum(npos - (np.searchsorted(positive, negative, "left") +
                              np.searchsorted(positive, negative, "right")) * .5, dtype=np.float64)
    return float(wins / (npos * nneg))


PRO_FPR_LIMIT = 0.30


def pixel_region_weights(targets):
    """Give each 8-connected region the same total weight, independently per frame."""
    from scipy.ndimage import label

    weights = []
    connectivity = np.ones((3, 3), dtype=bool)
    for frame in targets:
        if not frame.any():
            continue
        regions, _ = label(frame, structure=connectivity)
        positive = regions[frame != 0]
        weights.append(1.0 / np.bincount(positive)[positive])
    return np.concatenate(weights) if weights else np.empty(0, dtype=np.float64)


def pixel_auroc_and_pro(targets, scores, weights, chunk_size=1_000_000):
    """Compute pixel AUROC and normalized per-region overlap area up to 30% FPR.

    Use exact score groups and interpolate at the FPR limit. Only positive
    score levels need sorting. Stream negatives into bins between those levels.
    """
    targets, scores = np.asarray(targets).reshape(-1), np.asarray(scores).reshape(-1)
    if not len(targets) or len(targets) != len(scores):
        raise ValueError("Pixel metrics need equal nonempty arrays")
    positives = []
    for start in range(0, len(targets), chunk_size):
        stop = start + chunk_size
        y, x = targets[start:stop], scores[start:stop]
        if not np.isin(y, [0, 1]).all() or not np.isfinite(x).all():
            raise ValueError("Invalid pixel targets/scores")
        positives.append(x[y == 1])
    positives = np.concatenate(positives)
    npos, nneg = len(positives), len(targets) - len(positives)
    if len(weights) != npos:
        raise ValueError("Region weights must cover all positive pixels")
    if not npos or not nneg:
        return None, None

    levels, groups, counts = np.unique(positives, return_inverse=True, return_counts=True)
    overlaps = np.bincount(groups, weights=weights) / weights.sum()
    # The final bin holds negatives above the highest positive score.
    negative_bins = np.zeros(len(levels) + 1, dtype=np.int64)
    ties = np.zeros_like(negative_bins)
    for start in range(0, len(targets), chunk_size):
        stop = start + chunk_size
        negative = scores[start:stop][targets[start:stop] == 0]
        bins = np.searchsorted(levels, negative)
        matches = levels[np.minimum(bins, len(levels) - 1)] == negative
        negative_bins += np.bincount(bins, minlength=len(negative_bins))
        ties += np.bincount(bins[matches], minlength=len(ties))
    above = negative_bins[::-1].cumsum()[::-1][1:]
    equal = ties[:-1]
    auroc = np.dot(counts, nneg - above - 0.5 * equal) / (npos * nneg)

    # Each positive score gives a vertex before and after including its ties.
    # Between those score levels only FPR changes.
    fpr = np.empty(2 * len(levels) + 2, dtype=np.float64)
    pro = np.empty_like(fpr)
    fpr[0], fpr[-1] = 0, 1
    fpr[1:-1:2] = above[::-1] / nneg
    fpr[2:-1:2] = (above + equal)[::-1] / nneg
    pro[0], pro[-1] = 0, 1
    pro[2:-1:2] = overlaps[::-1].cumsum()
    pro[1:-1:2] = pro[:-2:2]
    stop = np.searchsorted(fpr, PRO_FPR_LIMIT, side="right")
    endpoint = np.interp(PRO_FPR_LIMIT, fpr[stop - 1:stop + 1], pro[stop - 1:stop + 1])
    width = np.diff(np.r_[fpr[:stop], PRO_FPR_LIMIT])
    area = np.dot(width, pro[:stop] + np.r_[pro[1:stop], endpoint]) * 0.5
    return float(auroc), float(np.clip(area / PRO_FPR_LIMIT, 0, 1))

