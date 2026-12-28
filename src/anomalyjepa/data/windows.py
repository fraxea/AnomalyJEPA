"""data / windows: extracted from the reference liver experiment."""

from anomalyjepa.config import MEAN
from anomalyjepa.config import STD
from anomalyjepa.config import geometry, inference_geometry
import math
import numpy as np
import torch


def independent_item(volume, config):
    return config.get("branch", "video") == "image" or ("volume_id" in volume and volume["volume_id"] is None)


def tubelet_layout(slices):
    """Pair adjacent slices and repeat the tail of each odd-length run."""
    indices = [row["slice_index"] for row in slices]
    if any(right <= left for left, right in zip(indices, indices[1:])):
        raise ValueError("Tubelets require strictly increasing source slice indices")
    frames = []
    slice_to_tubelet = [0] * len(indices)
    first = 0
    while first < len(indices):
        second = first + 1
        adjacent = second < len(indices) and indices[second] == indices[first] + 1
        if not adjacent:
            second = first
        slice_to_tubelet[first] = slice_to_tubelet[second] = len(frames) // 2
        frames.extend((first, second))
        first = second + 1
    return dict(frame_to_slice=frames, slice_to_tubelet=slice_to_tubelet)


def frame_count(volume):
    return len(volume.get("frame_to_slice", volume["slices"]))


def select_frames(volume, source, start, stop):
    if "frame_to_slice" in volume:
        return source[volume["frame_to_slice"][start:stop]]
    return source[start:stop]


def window_geometry(volume, config):
    shape, patch, grid, stride = geometry(config)
    if independent_item(volume, config):
        shape, grid, stride = (patch[0], *shape[1:]), (1, *grid[1:]), patch[0]
    return shape, patch, grid, stride


def window_starts(length, depth, token_depth, stride):
    """Right-pad the last aligned window; never shift it off the token lattice."""
    end = max(0, length - depth)
    starts = list(range(0, end + 1, stride))
    last = math.ceil(end / token_depth) * token_depth
    return sorted(set(starts + [last]))


def inference_windows(volume, config):
    """Yield aligned (start, frame count) pairs, shifting the last window to the end."""
    if independent_item(volume, config):
        yield 0, window_geometry(volume, config)[0][0]
        return
    shape, patch, _, stride = inference_geometry(config)
    length = frame_count(volume)
    for start in window_starts(length, shape[0], patch[0], stride):
        yield start, min(shape[0], length - start)


def window_counts(volume, start, config, *, depth=None):
    shape, patch, grid, _ = window_geometry(volume, config)
    depth = shape[0] if depth is None else depth
    token_depth = math.ceil(depth / patch[0])
    counts = np.zeros((token_depth * patch[0], *grid[1:]), dtype=np.int32)
    source = select_frames(volume, volume["slice_patch_counts"], start, start + depth)
    counts[:len(source)] = source
    return counts.reshape(token_depth, patch[0], *grid[1:]).sum(1).reshape(-1)


def window_real_token_count(volume, start, patch, grid):
    frames = max(0, frame_count(volume) - start)
    return min(grid[0], math.ceil(frames / patch[0])) * math.prod(grid[1:])


def window_pixels(volume, start, config, device, *, depth=None):
    shape, _, _, _ = window_geometry(volume, config)
    source = np.load(volume["cache_path"], mmap_mode="r")
    if "cache_slice_offset" in volume:
        offset = volume["cache_slice_offset"]
        source = source[offset:offset + len(volume["slices"])]
    depth = shape[0] if depth is None else depth
    selected = select_frames(volume, source, start, start + depth)
    rgb = np.empty((depth, *shape[1:], 3), dtype=np.uint8)
    rgb[:len(selected)] = selected
    rgb[len(selected):] = 0
    x = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(3, 0, 1, 2) / 255
    return ((x - x.new_tensor(MEAN)[:, None, None, None]) /
            x.new_tensor(STD)[:, None, None, None])[None]


def image_pixels(volumes, config, device):
    """Transfer independent images, repeating the input frame for the video tokenizer."""
    rgb = np.stack([np.load(v["cache_path"])[0] for v in volumes])
    x = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255
    x = ((x - x.new_tensor(MEAN)[None, :, None, None]) /
         x.new_tensor(STD)[None, :, None, None])[:, :, None]
    if config.get("branch", "video") == "video":
        x = x.repeat(1, 1, geometry(config)[1][0], 1, 1)
    return x


def token_coordinates(grid, indices=None):
    z, y, x = np.indices(grid)
    coords = np.stack((z.ravel(), y.ravel(), x.ravel()), -1)
    return coords if indices is None else coords[np.asarray(indices, dtype=np.int64)]

