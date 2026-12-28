"""inference / embeddings: extracted from the reference liver experiment."""

from anomalyjepa.config import geometry
from anomalyjepa.data.batching import batch_indices, compatible_batches, image_batches, masked_forward, padded_indices
from anomalyjepa.data.windows import frame_count, independent_item, inference_windows, select_frames
from anomalyjepa.data.windows import token_coordinates
from anomalyjepa.data.windows import window_counts
from anomalyjepa.data.windows import window_pixels
from anomalyjepa.data.windows import image_pixels
from anomalyjepa.training.precision import autocast
from anomalyjepa.training.precision import precision_for
from pathlib import Path
from torch.nn import functional as F
import math
import numpy as np
import torch


def inference_stages(encoder, config):
    stages = config.get("inference_stages")
    if isinstance(stages, list):
        return stages
    return encoder.stages[-1:] if stages == "last" else encoder.stages


class EmbeddingAccumulator:
    """Disk-backed sums on the common GLOBAL token lattice, one volume at a time."""
    def __init__(self, folder, volume, encoder, stages=None):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.shape = (math.ceil(frame_count(volume) / encoder.patch[0]), *encoder.grid[1:])
        self.stages = encoder.stages if stages is None else stages
        self.width = encoder.width
        self.sums = {s: np.lib.format.open_memmap(folder / f"stage_{s}.npy", mode="w+", dtype="float32",
                                                 shape=(*self.shape, self.width)) for s in self.stages}
        for value in self.sums.values():
            value[:] = 0
        self.counts = np.zeros(self.shape, dtype=np.int32)

    def add(self, features, indices, start_token, grid):
        coords = token_coordinates(grid, indices)
        coords[:, 0] += start_token
        if np.any(coords[:, 0] >= self.shape[0]):
            raise ValueError("Padded/blank token escaped selection")
        where = tuple(coords.T)
        self.counts[where] += 1
        for stage in self.stages:
            values = features[stage].detach().float().cpu().numpy()[0] if torch.is_tensor(features[stage]) else features[stage]
            if values.shape != (len(indices), self.width) or not np.isfinite(values).all():
                raise ValueError("Invalid window embeddings")
            self.sums[stage][where] += values

    def finish(self, foreground):
        foreground = np.asarray(foreground).reshape(self.shape)
        if np.any((self.counts > 0) != foreground):
            raise RuntimeError("Window coverage differs from full-volume foreground")
        for value in self.sums.values():
            # Work one depth plane at a time; never materialize a whole large volume in RAM.
            for z in range(self.shape[0]):
                keep = foreground[z]
                plane = value[z]
                plane[keep] /= self.counts[z][keep, None]
            value.flush()
        return self.sums


def full_volume_counts(volume, config):
    _, patch, grid, _ = geometry(config)
    length = frame_count(volume)
    padded = np.zeros((math.ceil(length / patch[0]) * patch[0], *grid[1:]), dtype=np.int32)
    padded[:length] = select_frames(volume, volume["slice_patch_counts"], 0, length)
    return padded.reshape(-1, patch[0], *grid[1:]).sum(1)


@torch.inference_mode()
def _extract_group(encoder, items, config, device):
    """Batch windows, keeping each sample on its own overlap lattice."""
    _, patch, grid, _ = geometry(config)
    precision = precision_for(config, device)
    stages = inference_stages(encoder, config)
    requested_stages = None if stages == encoder.stages else stages
    accumulators = [EmbeddingAccumulator(folder, volume, encoder, stages) for volume, folder in items]

    def encode(jobs):
        for batch in compatible_batches(jobs, config.get("batch_size", 1), lambda job: (job[3], len(job[4]))):
            depth = batch[0][3]
            window_grid = (math.ceil(depth / patch[0]), *grid[1:])
            pixels = torch.cat([window_pixels(v, start, config, device, depth=depth)
                                for _, v, start, _, _ in batch])
            indices = batch_indices([job[4] for job in batch], device)
            with autocast(device, precision):
                features = masked_forward(encoder, pixels, indices, requested_stages)
            for i, (vi, _, start, _, foreground) in enumerate(batch):
                selected = {s: features[s][i:i+1, :len(foreground)] for s in stages}
                accumulators[vi].add(selected, foreground, start // patch[0], window_grid)

    jobs = []
    for vi, (volume, _) in enumerate(items):
        for start, depth in inference_windows(volume, config):
            counts = window_counts(volume, start, config, depth=depth)
            keep = (counts > config["foreground_min_fraction"] * math.prod(patch)).reshape(-1, *grid[1:])
            foreground = np.flatnonzero(keep)
            if not len(foreground):
                continue
            jobs.append((vi, volume, start, depth, foreground))
            if len(jobs) == config.get("batch_size", 1):
                encode(jobs)
                jobs = []
    if jobs:
        encode(jobs)
    result = []
    for (volume, folder), accumulator in zip(items, accumulators):
        foreground = full_volume_counts(volume, config) > config["foreground_min_fraction"] * math.prod(patch)
        values = accumulator.finish(foreground)
        np.save(Path(folder) / "overlap_counts.npy", accumulator.counts)
        np.save(Path(folder) / "foreground.npy", foreground)
        result.append((values, foreground))
    return result


@torch.inference_mode()
def extract_volume(encoder, volume, config, device, folder):
    if independent_item(volume, config):
        return _extract_images(encoder, [volume], config, device, Path(folder).parent,
                               folders=[Path(folder)])[0]
    return _extract_group(encoder, [(volume, folder)], config, device)[0]


@torch.inference_mode()
def _extract_images(encoder, volumes, config, device, folder, folders=None):
    """Keep independent-image features on the compute device; no disk accumulator."""
    if any(len(v["slices"]) != 1 for v in volumes):
        raise ValueError("Image extraction requires singleton images")
    grid = (1, *encoder.grid[1:])
    stages = inference_stages(encoder, config)
    requested_stages = None if stages == encoder.stages else stages
    valid = [full_volume_counts(v, config) > config["foreground_min_fraction"] * math.prod(encoder.patch)
             for v in volumes]
    jobs = [(i, np.flatnonzero(keep)) for i, keep in enumerate(valid) if keep.any()]
    result = [{} for _ in volumes]
    for first in range(0, len(jobs), config["batch_size"]):
        batch = jobs[first:first+config["batch_size"]]
        pixels = image_pixels([volumes[i] for i, _ in batch], config, device)
        indices, padding = padded_indices([tokens for _, tokens in batch], device)
        with autocast(device, precision_for(config, device)):
            features = masked_forward(encoder, pixels, indices, requested_stages, padding=padding)
        for j, (i, tokens) in enumerate(batch):
            for stage in stages:
                values = features[stage]
                if len(tokens) == math.prod(grid):
                    result[i][stage] = values[j].float().reshape(*grid, encoder.width)
                else:
                    where = indices[:len(tokens)] if indices.ndim == 1 else indices[j, :len(tokens)]
                    result[i][stage] = torch.zeros((*grid, encoder.width), device=device)
                    result[i][stage].view(-1, encoder.width).index_copy_(0, where, values[j, :len(tokens)].float())
    output = []
    for i, (volume, features, keep) in enumerate(zip(volumes, result, valid)):
        if not features:
            features.update({s: torch.zeros((*grid, encoder.width), device=device) for s in stages})
        work = folders[i] if folders is not None else Path(folder) / volume["id"]
        if config["retain_volume_embeddings"]:
            work.mkdir(parents=True, exist_ok=True)
            for stage, value in features.items():
                np.save(work / f"stage_{stage}.npy", value.cpu().numpy())
        output.append((features, keep))
    return output


def extract_volumes(encoder, volumes, config, device, folder):
    """Stream image mini-batches, or batch windows within one video volume."""
    independent = all(independent_item(volume, config) for volume in volumes)
    groups = image_batches(volumes, config) if independent else ([volume] for volume in volumes)
    for group in groups:
        if independent_item(group[0], config):
            values = _extract_images(encoder, group, config, device, folder)
        else:
            items = [(volume, Path(folder) / volume["id"]) for volume in group]
            values = _extract_group(encoder, items, config, device)
        for volume, (features, foreground) in zip(group, values):
            yield volume, features, foreground


def normalized_features(features):
    value = (features.detach().float() if torch.is_tensor(features) else
             torch.as_tensor(np.array(features, dtype=np.float32, copy=True)))
    if not torch.isfinite(value).all() or (value.norm(dim=-1) <= 1e-12).any():
        raise FloatingPointError("Nonfinite or zero foreground embedding")
    return F.normalize(value, dim=-1)


def release_embeddings(features, folder, config):
    for stage, values in features.items():
        if torch.is_tensor(values):
            continue
        values.flush()
        values._mmap.close()
        if not config["retain_volume_embeddings"]:
            (Path(folder) / f"stage_{stage}.npy").unlink()

