"""evaluation / evaluate: extracted from the reference liver experiment."""

from anomalyjepa.artifacts import write_csv
from anomalyjepa.artifacts import write_json
from anomalyjepa.config import VERSION, geometry
from anomalyjepa.data.batching import image_batches
from anomalyjepa.data.windows import independent_item
from anomalyjepa.evaluation.metrics import PRO_FPR_LIMIT, binary_auc_exact, pixel_auroc_and_pro, pixel_region_weights
from anomalyjepa.evaluation.restoration import load_target
from anomalyjepa.evaluation.restoration import restore_slice_map, slice_patch_scores
from anomalyjepa.inference.embeddings import extract_volumes
from anomalyjepa.inference.embeddings import inference_stages
from anomalyjepa.inference.embeddings import release_embeddings
from anomalyjepa.inference.memory import nearest_cosine, nearest_image_cosine
from anomalyjepa.progress import RunProgress
from anomalyjepa.training.precision import precision_for
from pathlib import Path
from tqdm.auto import tqdm
import numpy as np
import torch


def retrieve(queries, bank, config, device):
    if torch.is_tensor(bank):
        return nearest_image_cosine(queries, bank, device)
    return nearest_cosine(queries, bank, device, config["nn_query_chunk_size"], config["nn_memory_chunk_size"])


def scored_volumes(encoder, banks, volumes, config, device, folder):
    stages = inference_stages(encoder, config)
    if all(independent_item(volume, config) for volume in volumes):
        groups = list(image_batches(volumes, config))
        for group in tqdm(groups, desc="Encode and retrieve image batches", disable=not config["progress"]):
            encoded = list(extract_volumes(encoder, group, config, device, folder))
            distances = [np.zeros((len(stages), *valid.shape), np.float32) for _, _, valid in encoded]
            neighbors = [np.full(value.shape, -1, np.int64) for value in distances]
            masks = [torch.as_tensor(valid, device=device) for _, _, valid in encoded]
            lengths = [int(valid.sum()) for _, _, valid in encoded]
            if sum(lengths):
                for si, stage in enumerate(stages):
                    queries = torch.cat([features[stage][mask] for (_, features, _), mask in zip(encoded, masks)])
                    scores, indices = retrieve(queries, banks[stage], config, device)
                    cursor = 0
                    for i, ((_, _, valid), n) in enumerate(zip(encoded, lengths)):
                        distances[i][si][valid] = scores[cursor:cursor+n]
                        neighbors[i][si][valid] = indices[cursor:cursor+n]
                        cursor += n
            for (volume, _, _), scores, indices in zip(encoded, distances, neighbors):
                yield volume, scores, indices
        return
    embeddings = extract_volumes(encoder, volumes, config, device, folder)
    for volume, features, valid in tqdm(embeddings, total=len(volumes),
                                       desc="Merge query volume embeddings", disable=not config["progress"]):
        distances = np.zeros((len(stages), *valid.shape), np.float32)
        neighbors = np.full(distances.shape, -1, np.int64)
        for si, stage in enumerate(stages):
            for z in range(len(valid)):
                keep = valid[z]
                if keep.any():
                    scores, indices = retrieve(features[stage][z][keep], banks[stage], config, device)
                    distances[si, z][keep], neighbors[si, z][keep] = scores, indices
        release_embeddings(features, Path(folder) / volume["id"], config)
        yield volume, distances, neighbors


@torch.inference_mode()
def evaluate_volumes(encoder, banks, volumes, config, device, folder):
    volumes = [volume for volume in volumes if any(row["split"] == "test" for row in volume["slices"])]
    patch_scores = scored_volumes(encoder, banks, volumes, config, device, folder)
    scored = ((volume, scores, {"nearest_indices": indices})
              for volume, scores, indices in patch_scores)
    return evaluate_patch_scores(scored, volumes, config, device, folder, encoder.patch[0])


@torch.inference_mode()
def evaluate_patch_scores(scored, volumes, config, device, folder, patch_depth):
    """Restore scored patch grids and evaluate test images over the full frame."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows, volume_rows = [], []
    patch_image_scores = []
    paths, target_paths = {}, {}
    test_slices = {v["id"]: [(i, row) for i, row in enumerate(v["slices"]) if row["split"] == "test"]
                   for v in volumes}
    test_slices = {key: items for key, items in test_slices.items() if items}
    if not test_slices:
        raise ValueError("Evaluation requires test images")
    log = RunProgress(f"{folder.parent.name} test items", len(test_slices), device,
                      enabled=config.get("resource_logging", False))
    log.report(0)
    patch = (patch_depth, *geometry(config)[1][1:])
    # Evaluation reads the metric masks after producing the score maps.
    for volume, patch_distances, artifacts in scored:
        items = test_slices.get(volume["id"])
        if not items:
            continue
        work = folder / volume["id"]
        work.mkdir(parents=True, exist_ok=True)
        np.save(work / "patch_distances.npy", patch_distances)
        for name, array in artifacts.items():
            np.save(work / f"{name}.npy", array)
        n = len(items)
        maps = np.lib.format.open_memmap(work / "scores.npy", mode="w+", dtype="float32",
                                         shape=(n, config["eval_size"], config["eval_size"]))
        fused = patch_distances.mean(0)
        independent = independent_item(volume, config)
        for i, (slice_index, row) in enumerate(items):
            patch_scores = slice_patch_scores(fused, volume, slice_index, patch)
            patch_score = float(patch_scores.max())
            patch_image_scores.append(patch_score)
            maps[i] = restore_slice_map(patch_scores, volume["crop_box"], config, volume["source_shape"],
                                        independent=independent)
            rows.append(dict(volume_id=volume["id"], slice_index=row["slice_index"], split=row["split"],
                             image=row["image"], label=row["label"],
                             anomaly_score=patch_score, map_path=str(work / "scores.npy"), map_index=i))
        maps.flush()
        volume_rows.append(dict(volume_id=volume["id"], label=max(row["label"] for _, row in items),
                                anomaly_score=max(patch_image_scores[-n:])))
        paths[volume["id"]] = work / "scores.npy"
        del maps
        log.report(len(volume_rows))
    if paths.keys() != test_slices.keys():
        raise ValueError("Scored volumes do not cover the test split")
    if config["pixel_metrics"]:
        for volume_id, items in test_slices.items():
            path = folder / volume_id / "targets.npy"
            targets = np.lib.format.open_memmap(path, mode="w+", dtype="uint8",
                                                shape=(len(items), config["eval_size"], config["eval_size"]))
            for i, (_, row) in enumerate(items):
                targets[i] = load_target(row, config)
            targets.flush()
            target_paths[volume_id] = path
            del targets
    labels = [row["label"] for row in rows]
    independent = all(independent_item(volume, config) for volume in volumes if volume["id"] in test_slices)
    volume_labels = [row["label"] for row in volume_rows]
    test = dict(slices=len(rows), image_auc=binary_auc_exact(labels, [row["anomaly_score"] for row in rows]),
                pixel_auc=None, pixel_pro=None, positive_pixels=None, evaluated_pixels=0,
                volume_auc=None if independent else binary_auc_exact(
                    volume_labels, [row["anomaly_score"] for row in volume_rows]))
    if config["pixel_metrics"]:
        # Full-frame score and target arrays include every background pixel.
        population = folder / "test"
        population.mkdir()
        shape = (len(rows), config["eval_size"], config["eval_size"])
        scores = np.lib.format.open_memmap(population / "scores.npy", mode="w+", dtype="float32", shape=shape)
        targets = np.lib.format.open_memmap(population / "targets.npy", mode="w+", dtype="uint8", shape=shape)
        _populate_score_maps(rows, scores, paths, targets, target_paths)
        scores.flush()
        targets.flush()
        weights = pixel_region_weights(targets)
        pixel_auc, pixel_pro = pixel_auroc_and_pro(targets, scores, weights)
        test.update(pixel_auc=pixel_auc, pixel_pro=pixel_pro,
                    positive_pixels=len(weights), evaluated_pixels=targets.size)
        del scores, targets
    metrics = {"test": test}
    inference_context = ("independent images; no cross-image context" if independent else
                         "good/Ungood merged by volume within each split")
    if any(len({row["split"] for row in volume["slices"]}) > 1 for volume in volumes):
        inference_context = "validation/test and good/Ungood merged by volume"
    metrics["protocol"] = dict(version=VERSION, aggregation="raw embedding mean BEFORE normalization/retrieval",
                                inference_context=inference_context,
                                metric_membership="test split only", uses_predictor=False,
                                patch_score_weighting="foreground_fraction",
                                depth_resampling=False, score_depth_restoration="constant over each token span",
                                encoder_precision=precision_for(config, device), retrieval_precision="float32")
    if config["pixel_metrics"]:
        metrics["protocol"]["pixel_pro_fpr_limit"] = PRO_FPR_LIMIT
    if config.get("branch", "video") == "video" and any("frame_to_slice" in volume for volume in volumes):
        metrics["protocol"].update(video_rope="dense",
                                   tubelets="repeat each independent image" if independent else
                                   "pair within contiguous runs and repeat odd tails")
    write_csv(folder / "per_slice.csv", rows)
    write_csv(folder / "per_volume.csv", volume_rows)
    write_json(folder / "metrics.json", metrics)
    return metrics


def _populate_score_maps(rows, scores, paths, targets=None, target_paths=None):
    """Copy one source item at a time to keep file descriptors bounded."""
    current_id = None
    source_scores = source_targets = None
    try:
        for i, row in enumerate(rows):
            volume_id = row["volume_id"]
            if volume_id != current_id:
                if source_scores is not None:
                    source_scores._mmap.close()
                source_scores = np.load(paths[volume_id], mmap_mode="r")
                if targets is not None:
                    if source_targets is not None:
                        source_targets._mmap.close()
                    source_targets = np.load(target_paths[volume_id], mmap_mode="r")
                current_id = volume_id
            scores[i] = source_scores[row["map_index"]]
            if targets is not None:
                targets[i] = source_targets[row["map_index"]]
    finally:
        if source_scores is not None:
            source_scores._mmap.close()
        if source_targets is not None:
            source_targets._mmap.close()
