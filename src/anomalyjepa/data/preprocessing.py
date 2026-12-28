"""data / preprocessing: extracted from the reference liver experiment."""

from PIL import Image
from anomalyjepa.artifacts import sha256_file
from anomalyjepa.config import geometry
from anomalyjepa.data.oct import retinal_foreground
from anomalyjepa.data.windows import independent_item, tubelet_layout
from pathlib import Path
from tqdm.auto import tqdm
import hashlib
import io
import numpy as np
import zipfile

def read_rgb(record):
    if "archive" in record:
        with zipfile.ZipFile(record["archive"]) as archive:
            raw = archive.read(record["image"])
    else:
        raw = Path(record["image"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if record.get("sha256", digest) != digest:
        raise RuntimeError("Source image changed: " + record["image"])
    with Image.open(io.BytesIO(raw)) as image:
        rgb = np.array(image.convert("RGB"))
    return rgb, digest


def content_crop_box(support, minimum_side, margin):
    ys, xs = np.where(support)
    if not len(ys):
        raise ValueError("Volume contains no nonzero foreground")
    height, width = support.shape
    side = min(min(height, width), max(minimum_side, int(max(np.ptp(ys), np.ptp(xs))) + 1 + 2 * margin))
    top = min(max((int(ys.min()) + int(ys.max()) + 1 - side) // 2, 0), height - side)
    left = min(max((int(xs.min()) + int(xs.max()) + 1 - side) // 2, 0), width - side)
    return [top, left, top + side, left + side]


def preprocess_image(volume, config):
    """Crop on the native image, then resize once to the encoder's input size."""
    if len(volume["slices"]) != 1:
        raise ValueError("Image preprocessing requires exactly one image per item")
    row = volume["slices"][0]
    rgb, row["sha256"] = read_rgb(row)
    height, width = rgb.shape[:2]
    volume["source_shape"] = [height, width]
    shape, _, _, _ = geometry(config)
    image = Image.fromarray(rgb)
    if config["crop_policy"] == "full":
        box = [0, 0, height, width]
    else:
        box = content_crop_box(np.any(rgb != 0, axis=-1),
                               min(height, width, shape[1]), config["crop_margin"])
    a, b, c, d = box
    crop = image.crop((b, a, d, c))
    target = shape[1:][::-1]
    if crop.size != target:
        crop = crop.resize(target, Image.Resampling.BICUBIC)
    return np.array(crop)[None], box


def preprocess_video(volume, config):
    shape, _, _, _ = geometry(config)
    slices = volume["slices"]
    first, slices[0]["sha256"] = read_rgb(slices[0])
    height, width = first.shape[:2]
    volume["source_shape"] = [height, width]

    def native_slice(row):
        rgb, row["sha256"] = read_rgb(row)
        if rgb.shape != first.shape:
            raise ValueError(f"Video slices must share native dimensions: {row['image']}")
        return rgb

    box = [0, 0, height, width]
    if config["crop_policy"] != "full":
        support = np.any(first != 0, axis=-1)
        for row in slices[1:]:
            support |= np.any(native_slice(row) != 0, axis=-1)
        box = content_crop_box(support, min(height, width, shape[1]), config["crop_margin"])
    a, b, c, d = box
    target = shape[1:][::-1]
    crops = []
    for i, row in enumerate(slices):
        rgb = first if i == 0 else native_slice(row)
        crop = rgb[a:c, b:d]
        if crop.shape[:2] != shape[1:]:
            crop = np.array(Image.fromarray(crop).resize(target, Image.Resampling.BICUBIC))
        crops.append(crop)
    return np.stack(crops), box


def preprocess_volume(volume, config):
    shape, patch, _, _ = geometry(config)
    preprocess = preprocess_image if independent_item(volume, config) else preprocess_video
    crops, box = preprocess(volume, config)
    policy = config["foreground_policy"]
    if policy == "oct_retina":
        occupied = np.stack([retinal_foreground(frame, margin=patch[1]) for frame in crops])
    else:
        occupied = np.ones(crops.shape[:-1], dtype=bool) if policy == "all" else np.any(crops != 0, axis=-1)
    gy, gx = shape[1] // patch[1], shape[2] // patch[2]
    counts = occupied.reshape(len(crops), gy, patch[1], gx, patch[2]).sum((2, 4)).astype(np.int32)
    return crops, counts, box


def cache_volumes(volumes, config, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for volume in tqdm(volumes, desc="Aligned volume crops", disable=not config["progress"]):
        if config.get("branch", "video") == "video":
            slices = volume["slices"]
            has_gaps = slices[-1]["slice_index"] - slices[0]["slice_index"] + 1 != len(slices)
            if config["dataset_adapter"] != "liver" or has_gaps:
                volume.update(tubelet_layout(slices))
        crops, counts, box = preprocess_volume(volume, config)
        path = folder / (volume["id"] + ".npy")
        np.save(path, crops)
        volume.update(cache_path=str(path), crop_box=box, slice_patch_counts=counts,
                      cache_sha256=sha256_file(path))
        del crops


def volume_manifest(volumes):
    return [{k: v for k, v in volume.items() if k != "slice_patch_counts"}
            for volume in volumes]

