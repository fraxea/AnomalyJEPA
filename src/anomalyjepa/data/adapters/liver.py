"""data / adapters / liver: extracted from the reference liver experiment."""

from anomalyjepa.config import EXTENSIONS
from anomalyjepa.config import resolve
from anomalyjepa.data.adapters.images import as_independent_images
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import re
import zipfile

def slice_identity(name):
    match = re.match(r"^(?:img)?(\d+)_(\d+)(?:_|\.)", Path(name).name)
    if not match:
        raise ValueError("Expected volume_slice filename: " + str(name))
    return str(int(match[1])), int(match[2])


def image_folder(root, split, group):
    folder = Path(root) / split / group
    return folder / "img" if (folder / "img").is_dir() else folder


def training_records(config):
    """Normal train images only; shared with the offline masking viewer."""
    records = []
    train_root = resolve(config, "train_data_root")
    if train_root.is_file() and train_root.suffix.lower() == ".zip":
        with zipfile.ZipFile(train_root) as archive:
            names = sorted(n for n in archive.namelist() if "train/good/" in n
                           and Path(n).suffix.lower() in EXTENSIONS and "__MACOSX" not in n)
        for name in names:
            records.append(dict(image=name, archive=str(train_root), split="train", label=0, mask=None))
    else:
        folder = image_folder(train_root, "train", "good")
        for path in sorted(folder.glob("*")):
            if path.suffix.lower() in EXTENSIONS:
                records.append(dict(image=str(path), split="train", label=0, mask=None))
    return records


def collect_records(config, *, test_only=False):
    """No lesion mask pixels are read during assembly, preprocessing, or SSL."""
    records = training_records(config)
    data_root = resolve(config, "data_root")
    for split in (("test",) if test_only else ("valid", "test")):
        for group in ("good", "Ungood"):
            actual_group = group
            if group == "Ungood" and not (data_root / split / group).is_dir():
                actual_group = "ungood"
            folder = image_folder(data_root, split, actual_group)
            if not folder.is_dir():
                raise FileNotFoundError(str(folder))
            for path in sorted(folder.glob("*")):
                if path.suffix.lower() not in EXTENSIONS:
                    continue
                group_root = data_root / split / actual_group
                masks = [p for name in ("label", "anomaly_mask")
                         if (p := group_root / name / path.name).is_file()]
                if len(masks) > 1:
                    raise ValueError("Ambiguous masks for " + str(path))
                mask = masks[0] if masks else group_root / "label" / path.name
                if config["pixel_metrics"] and group == "Ungood" and not mask.is_file():
                    raise FileNotFoundError("Missing abnormal mask: " + str(mask))
                records.append(dict(image=str(path), split=split, label=int(group == "Ungood"),
                                    mask=str(mask) if mask.is_file() else None))
    if config.get("branch", "video") == "image":
        train, evaluation = as_independent_images(records)
    else:
        volumes = assemble_volumes(records, allow_gaps=True)
        train = [v for v in volumes if v["namespace"] == "train"]
        evaluation = [v for v in volumes if v["namespace"] == "evaluation"]
    if not train or not evaluation:
        raise ValueError("LiverCT needs normal training images and evaluation images")
    return train, evaluation


def volume_group(split):
    return "train" if split == "train" else "evaluation_" + split


def split_contiguous(rows):
    """Split slices into contiguous runs."""
    return [[row for _, row in run]
            for _, run in groupby(enumerate(rows), key=lambda item: item[1]["slice_index"] - item[0])]


def assemble_volumes(records, *, allow_gaps=False):
    groups = defaultdict(list)
    for record in records:
        volume_id, slice_index = slice_identity(record["image"])
        groups[(volume_group(record["split"]), volume_id)].append(dict(record, slice_index=slice_index))
    volumes = []
    for (group, volume_id), rows in sorted(groups.items(), key=lambda item: (item[0][0], int(item[0][1]))):
        rows.sort(key=lambda r: r["slice_index"])
        indices = [r["slice_index"] for r in rows]
        if len(set(indices)) != len(indices):
            raise ValueError(f"Duplicate slice index in {group}/{volume_id}")
        namespace = "train" if group == "train" else "evaluation"
        runs = [rows] if allow_gaps else split_contiguous(rows)
        if len(runs) > 1 and namespace == "train":
            raise ValueError(f"Missing slices in {group}/{volume_id}; refusing false depth adjacency")
        for run in runs:
            suffix = f".{run[0]['slice_index']}" if len(runs) > 1 else ""
            volumes.append(dict(id=f"{group}_{volume_id}{suffix}", namespace=namespace,
                                volume_id=volume_id, slices=run))
    return volumes

