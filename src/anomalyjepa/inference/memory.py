"""inference / memory: extracted from the reference liver experiment."""

from anomalyjepa.artifacts import state_digest
from anomalyjepa.artifacts import write_json
from anomalyjepa.config import VERSION
from anomalyjepa.data.batching import image_batches
from anomalyjepa.data.preprocessing import volume_manifest
from anomalyjepa.inference.embeddings import extract_volumes
from anomalyjepa.inference.embeddings import full_volume_counts
from anomalyjepa.inference.embeddings import inference_stages
from anomalyjepa.inference.embeddings import normalized_features
from anomalyjepa.inference.embeddings import release_embeddings
from anomalyjepa.progress import RunProgress
from pathlib import Path
from tqdm.auto import tqdm
import math
import numpy as np
import torch


def image_bank_device(config, device, required_bytes):
    placement = config.get("image_memory_device", "auto")
    if placement == "cpu" or device.type != "cuda":
        if placement == "cuda" and device.type != "cuda":
            raise ValueError("image_memory_device=cuda requires a CUDA device")
        return torch.device("cpu")
    if placement == "cuda":
        return device
    free, _ = torch.cuda.mem_get_info(device)
    # Leave space for query encoding and the adaptive distance matrix.
    return device if required_bytes <= free * .8 else torch.device("cpu")


@torch.inference_mode()
def build_image_memory(encoder, volumes, config, device, folder, counts):
    total = sum(counts)
    stages = inference_stages(encoder, config)
    required = total * encoder.width * len(stages) * 4
    log = RunProgress(f"{folder.parent.name} bank images", len(volumes), device,
                      enabled=config.get("resource_logging", False))
    log.report(0)
    storage = image_bank_device(config, device, required)
    print(f"Image memory: {required / 2**30:.2f} GiB on {storage}; exact retrieval", flush=True)
    banks = {s: torch.empty((total, encoder.width), dtype=torch.float32, device=storage) for s in stages}
    provenance = np.empty((total, 4), dtype=np.int32)
    cursor = 0
    first = 0
    groups = list(image_batches(volumes, config))
    for group in tqdm(groups, desc="Encode normal image batches", disable=not config["progress"]):
        encoded = list(extract_volumes(encoder, group, config, device, folder))
        masks = [torch.as_tensor(valid, device=device) for _, _, valid in encoded]
        size = sum(int(valid.sum()) for _, _, valid in encoded)
        if size:
            for stage in stages:
                patches = [features[stage][mask] for (_, features, _), mask in zip(encoded, masks)]
                values = normalized_features(torch.cat(patches))
                banks[stage][cursor:cursor+size].copy_(values)
        offset = cursor
        for vi, (_, _, valid) in enumerate(encoded, first):
            zz, yy, xx = np.where(valid)
            n = len(zz)
            provenance[offset:offset+n] = np.column_stack((np.full(n, vi), zz, yy, xx))
            offset += n
        cursor += size
        del encoded
        first += len(group)
        log.report(first)
    if cursor != total:
        raise RuntimeError("Healthy bank coverage mismatch")
    return banks, provenance


@torch.inference_mode()
def build_memory(encoder, volumes, config, device, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    counts = [int((full_volume_counts(v, config) > config["foreground_min_fraction"] * math.prod(encoder.patch)).sum())
              for v in volumes]
    total = sum(counts)
    if not total:
        raise ValueError("Healthy bank has no foreground tokens")
    if config.get("branch", "video") == "image":
        banks, provenance = build_image_memory(encoder, volumes, config, device, folder, counts)
        return finish_memory(encoder, volumes, config, folder, total, banks, provenance)
    stages = inference_stages(encoder, config)
    banks = {s: np.lib.format.open_memmap(folder / f"bank_stage_{s}.npy", mode="w+", dtype="float32",
                                         shape=(total, encoder.width)) for s in stages}
    provenance = np.empty((total, 4), dtype=np.int32)
    cursor = 0
    embeddings = extract_volumes(encoder, volumes, config, device, folder)
    for vi, (volume, features, valid) in enumerate(tqdm(embeddings, total=len(volumes),
            desc="Merge normal volume embeddings", disable=not config["progress"])):
        for z in range(len(valid)):
            keep = valid[z]
            n = int(keep.sum())
            for stage in stages:
                plane = features[stage][z]
                if torch.is_tensor(plane):
                    keep_on_device = torch.as_tensor(keep, device=plane.device)
                    plane = plane[keep_on_device]
                else:
                    plane = plane[keep]
                banks[stage][cursor:cursor+n] = normalized_features(plane).cpu().numpy()
            yy, xx = np.where(keep)
            provenance[cursor:cursor+n] = np.column_stack((np.full(n, vi), np.full(n, z), yy, xx))
            cursor += n
        release_embeddings(features, folder / volume["id"], config)
        del features
    if cursor != total:
        raise RuntimeError("Healthy bank coverage mismatch")
    for bank in banks.values():
        bank.flush()
    return finish_memory(encoder, volumes, config, folder, total, banks, provenance)


def finish_memory(encoder, volumes, config, folder, total, banks, provenance):
    np.save(folder / "bank_index.npy", provenance)
    metadata = bank_metadata(encoder, volumes, config)
    metadata.update(vectors_per_stage=total, stages=list(banks))
    return save_memory_metadata(banks, metadata, folder)


def bank_metadata(encoder, volumes, config):
    return dict(version=VERSION, encoder_sha256=state_digest(encoder), config=config,
                backbone=getattr(encoder, "info", {}), width=encoder.width,
                aggregation="arithmetic raw embedding mean, then L2", source_volumes=volume_manifest(volumes),
                index_columns=["volume", "z_token", "y_token", "x_token"],
                index_z_units=("packed tubelet index" if any("frame_to_slice" in volume for volume in volumes)
                               else "token spans starting at first observed source slice"))


def save_memory_metadata(banks, metadata, folder):
    first_bank = next(iter(banks.values()))
    if torch.is_tensor(first_bank):
        metadata["storage_device"] = str(first_bank.device)
    write_json(folder / "memory.json", metadata)
    return banks, metadata


@torch.inference_mode()
def nearest_cosine(queries, memory, device, query_chunk=256, memory_chunk=8192):
    """Exact fp32 1-NN, streaming the bank instead of putting every stage on GPU."""
    scores, neighbors = [], []
    for start in range(0, len(queries), query_chunk):
        query = normalized_features(queries[start:start+query_chunk]).to(device)
        best = torch.full((len(query),), -float("inf"), device=device)
        index = torch.full((len(query),), -1, dtype=torch.long, device=device)
        for first in range(0, len(memory), memory_chunk):
            values_cpu = np.array(memory[first:first + memory_chunk], copy=True)
            bank = torch.from_numpy(values_cpu).to(device=device, dtype=torch.float32)
            values, locations = (query @ bank.T).max(-1)
            replace = values > best
            best = torch.where(replace, values, best)
            index = torch.where(replace, locations + first, index)
        scores.append((1 - best.clamp(-1, 1)).cpu().numpy())
        neighbors.append(index.cpu().numpy())
    return (np.concatenate(scores), np.concatenate(neighbors)) if scores else (np.empty(0, np.float32), np.empty(0, np.int64))


@torch.inference_mode()
def nearest_image_cosine(queries, memory, device):
    """Batch queries against a resident bank, sizing only the distance workspace."""
    query = normalized_features(queries).to(device)
    if not len(query):
        return np.empty(0, np.float32), np.empty(0, np.int64)
    workspace = image_distance_workspace(device)
    resident = memory.device == device
    if resident:
        memory_chunk = len(memory)
        query_chunk = max(1, min(len(query), workspace // (4 * memory_chunk)))
    else:
        query_chunk = len(query)
        memory_chunk = max(1, min(len(memory), workspace // (4 * (query.shape[-1] + query_chunk))))
    scores, neighbors = [], []
    for start in range(0, len(query), query_chunk):
        q = query[start:start+query_chunk]
        best = torch.full((len(q),), -float("inf"), device=device)
        index = torch.full((len(q),), -1, dtype=torch.long, device=device)
        for first in range(0, len(memory), memory_chunk):
            bank = memory[first:first+memory_chunk].to(device)
            values, locations = (q @ bank.T).max(-1)
            replace = values > best
            best = torch.where(replace, values, best)
            index = torch.where(replace, locations + first, index)
        scores.append((1 - best.clamp(-1, 1)).cpu().numpy())
        neighbors.append(index.cpu().numpy())
    return np.concatenate(scores), np.concatenate(neighbors)


def image_distance_workspace(device):
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        return max(4, int(free * .5))
    return 512 * 2**20

