"""evaluation / restoration: extracted from the reference liver experiment."""

from PIL import Image
from torch.nn import functional as F
import numpy as np
import torch


def foreground_ratio(counts, patch):
    return counts.astype(np.float32) / (patch[1] * patch[2])


def slice_patch_scores(fused, volume, slice_index, patch):
    """Project tubelet scores onto one source slice before pooling or interpolation."""
    mapping = volume.get("slice_to_tubelet")
    z = mapping[slice_index] if mapping is not None else slice_index // patch[0]
    counts = volume["slice_patch_counts"][slice_index]
    return fused[z] * foreground_ratio(counts, patch)


def restore_slice_map(patch_map, box, config, source_shape, *, independent=None):
    a, b, c, d = box
    x = torch.tensor(patch_map, dtype=torch.float32)[None, None]
    if independent is None:
        independent = config.get("branch", "video") == "image"
    if independent and list(box) == [0, 0, *source_shape]:
        return F.interpolate(x, size=(config["eval_size"],) * 2,
                             mode="bilinear", align_corners=True)[0, 0].numpy()
    # No depth interpolation: each 3D token's score covers its source slice span.
    crop = F.interpolate(x, size=(c-a, d-b), mode="bilinear", align_corners=True)
    canvas = torch.zeros((1, 1, *source_shape))
    # A square crop can extend outside an image. Strip its padding on the native canvas.
    top, left = max(0, a), max(0, b)
    bottom, right = min(source_shape[0], c), min(source_shape[1], d)
    canvas[:, :, top:bottom, left:right] = crop[:, :, top-a:bottom-a, left-b:right-b]
    return F.interpolate(canvas, size=(config["eval_size"],) * 2, mode="bilinear", align_corners=True)[0, 0].numpy()


def load_target(row, config):
    if row["mask"] is None:
        if row["label"]:
            raise ValueError("Abnormal slice missing lesion mask")
        return np.zeros((config["eval_size"],) * 2, dtype=np.uint8)
    with Image.open(row["mask"]) as image:
        native = np.array(image.convert("L")) > 0
        if bool(native.any()) != bool(row["label"]):
            raise ValueError("Lesion mask disagrees with slice label: " + row["image"])
        return (np.array(Image.fromarray(native).resize((config["eval_size"],) * 2, Image.Resampling.NEAREST)) > 0).astype(np.uint8)


def aligned_lesion_mask(row, crop, source_shape, output_size):
    """Project a source annotation into the model crop without smoothing."""
    if row["mask"] is None:
        if row["label"]:
            raise ValueError("Abnormal slice missing lesion mask: " + row["image"])
        return np.zeros(output_size[::-1], dtype=bool)
    top, left, bottom, right = crop
    with Image.open(row["mask"]) as source:
        mask = source.convert("L")
        native_size = tuple(reversed(source_shape))
        if mask.size != native_size:
            mask = mask.resize(native_size, Image.Resampling.NEAREST)
        cropped = mask.crop((left, top, right, bottom))
        return np.asarray(cropped.resize(output_size, Image.Resampling.NEAREST)) > 0
