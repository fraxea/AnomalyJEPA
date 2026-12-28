"""Batch compatible token lengths without padding or changing sample masks."""
import numpy as np
import torch


def image_batches(volumes, config):
    """Preserve manifest order for independent image batches."""
    size = config.get("batch_size", 1)
    for first in range(0, len(volumes), size):
        yield volumes[first:first + size]


def compatible_batches(items, batch_size, key):
    pending = {}
    for item in items:
        signature = key(item)
        group = pending.setdefault(signature, [])
        group.append(item)
        if len(group) == batch_size:
            yield group
            del pending[signature]
    yield from pending.values()


def batch_indices(rows, device):
    """Keep the shared-index API when possible; otherwise use [batch, tokens]."""
    indices = np.asarray(rows, dtype=np.int64)
    if np.all(indices == indices[0]):
        indices = indices[0]
    return torch.as_tensor(indices, device=device, dtype=torch.long)


def padded_indices(rows, device):
    lengths = [len(row) for row in rows]
    if min(lengths) == max(lengths):
        return batch_indices(rows, device), None
    indices = torch.zeros((len(rows), max(lengths)), dtype=torch.long, device=device)
    padding = torch.ones_like(indices, dtype=torch.bool)
    for i, row in enumerate(rows):
        indices[i, :len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
        padding[i, :len(row)] = False
    return indices, padding


def masked_forward(encoder, pixels, indices, stages=None, padding=None):
    options = {}
    if padding is not None:
        options["padding_mask"] = padding
    if stages is None:
        return encoder(pixels, indices, **options)
    return encoder(pixels, indices, stages, **options)
