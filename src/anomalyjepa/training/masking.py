"""training / masking: extracted from the reference liver experiment."""

from anomalyjepa.config import geometry
from anomalyjepa.data.windows import token_coordinates
import math
import numpy as np
import torch

def sample_mask(counts, grid, config, seed, mode=None, *, real_token_count=None, trace=None):
    """Foreground-only Vol-JEPA-style masks; never truncate batches or leak targets.

    Foreground drives mask selection and supervision.
    mode=0: large target block union; mode=1: small context block/complement.
    real_token_count excludes trailing padding from the block sizing density.
    An optional trace callback observes each attempted geometry before the acceptance check.
    """
    counts = np.asarray(counts)
    patch_volume = math.prod(geometry(config)[1])
    if (counts.shape != (math.prod(grid),) or not np.isfinite(counts).all()
            or np.any(counts != np.floor(counts)) or np.any(counts < 0) or np.any(counts > patch_volume)):
        raise ValueError("Invalid token foreground counts")
    fg = counts > config["foreground_min_fraction"] * patch_volume
    foreground = np.flatnonzero(fg)
    result = dict(valid=False, seed=int(seed), mode=int(seed % 2 if mode is None else mode),
                  context_indices=[], target_indices=[], foreground_indices=foreground.tolist(),
                  dropped_context_indices=[], blocks=[], warning=None)
    if len(foreground) < config["min_context_tokens"] + config["min_target_tokens"]:
        result["warning"] = "insufficient_foreground"
        return result
    rng = np.random.default_rng(seed)
    density_tokens = math.prod(grid) if real_token_count is None else real_token_count
    foreground_fraction = len(foreground) / density_tokens
    for _ in range(config["mask_trials"]):
        region = np.zeros(grid, dtype=bool)
        blocks = []
        scale = config["target_spatial_scale"] if result["mode"] == 0 else config["context_fraction"]
        for _ in range(config["target_blocks"] if result["mode"] == 0 else 1):
            aspect = rng.uniform(*config["mask_aspect"])
            area = max(1, grid[1] * grid[2] * scale * foreground_fraction)
            h = min(grid[1], max(1, round(math.sqrt(area * aspect))))
            w = min(grid[2], max(1, round(math.sqrt(area / aspect))))
            anchor = token_coordinates(grid, [rng.choice(foreground)])[0]
            top = int(np.clip(anchor[1] - rng.integers(h), 0, grid[1] - h))
            left = int(np.clip(anchor[2] - rng.integers(w), 0, grid[2] - w))
            region[:, top:top+h, left:left+w] = True
            blocks.append(dict(z=0, y=top, x=left, depth=grid[0], height=h, width=w))
        visible = region if result["mode"] == 1 else ~region
        context = fg.reshape(grid) & visible
        fraction = context.sum() / len(foreground)
        slab = None
        if fraction > config["context_fraction"]:
            drop_depth = math.floor((1 - config["context_fraction"] / fraction) * grid[0])
            if drop_depth:
                first = int(rng.integers(grid[0] - drop_depth + 1))
                visible[first:first+drop_depth] = False
                context[first:first+drop_depth] = False
                slab = (first, drop_depth)
        before = context.copy().reshape(-1)
        kept = rng.random(grid) >= config["context_dropout"]
        context &= kept
        context = context.reshape(-1)
        target = fg & ~context
        n = int(context.sum())
        too_few_context = n < config["min_context_tokens"]
        too_few_targets = int(target.sum()) < config["min_target_tokens"]
        context_fraction = n / len(foreground)
        fraction_outside_bounds = not 0.05 <= context_fraction <= 0.5
        if trace is not None:
            trace(blocks=blocks, slab=slab, initial_context_fraction=float(fraction),
                  before_dropout=before, context=context, too_few_context=too_few_context,
                  too_few_targets=too_few_targets, fraction_outside_bounds=fraction_outside_bounds)
        if too_few_context or too_few_targets or fraction_outside_bounds:
            continue
        result.update(valid=True, context_indices=np.flatnonzero(context).tolist(),
                      target_indices=np.flatnonzero(target).tolist(), blocks=blocks,
                      dropped_context_indices=np.flatnonzero(before & ~context).tolist(),
                      context_fraction=context_fraction)
        return result
    result["warning"] = "bounded_foreground_geometry_search_failed"
    return result


def context_distance_weights(context_indices, target_indices, grid, device):
    """1/sqrt(nearest Euclidean target distance), in 3D TOKEN coordinates."""
    a = torch.tensor(token_coordinates(grid, context_indices), device=device, dtype=torch.float32)
    b = torch.tensor(token_coordinates(grid, target_indices), device=device, dtype=torch.float32)
    distances = []
    for chunk in a.split(128):
        minimum = torch.full((len(chunk),), float("inf"), device=device)
        for target in b.split(2048):
            minimum = torch.minimum(minimum, torch.cdist(chunk, target).amin(-1))
        distances.append(minimum.clamp_min(1).rsqrt())
    return torch.cat(distances)

