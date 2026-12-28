"""BMAD release folders as independent images, without inferred scan identities."""
from pathlib import Path
import hashlib

from anomalyjepa.config import EXTENSIONS, resolve


def release_records(root, pixel_metrics, *, splits=('train', 'valid', 'test')):
    """Normalize val/valid, ungood/Ungood and img/label release conventions."""
    root = Path(root)
    records = []
    for split in splits:
        candidates = [root / split]
        if split == 'valid':
            candidates.append(root / 'val')
        folders = [p for p in candidates if p.is_dir()]
        if len(folders) != 1:
            raise FileNotFoundError(f'Expected one {split} directory under {root}, found {folders}')
        split_dir = folders[0]
        classes = [p for p in split_dir.iterdir() if p.is_dir() and p.name.lower() in ('good', 'ungood')]
        if len({p.name.lower() for p in classes}) != len(classes):
            raise ValueError(f'Ambiguous class directories under {split_dir}')
        split_rows = []
        for group in sorted(classes):
            label = int(group.name.lower() == 'ungood')
            folder = group / 'img' if (group / 'img').is_dir() else group
            images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if split == 'train' and label and images:
                raise ValueError('Only normal training images are allowed')
            for image in images:
                masks = [p for name in ('label', 'anomaly_mask')
                         if (p := group / name / image.name).is_file()]
                if len(masks) > 1:
                    raise ValueError(f'Ambiguous masks for {image}')
                if pixel_metrics and label and not masks:
                    raise FileNotFoundError(f'Missing abnormal mask for {image}')
                # Pixel labels are never used by preprocessing, the sampler or training.
                split_rows.append(dict(image=str(image), split=split, label=label,
                                       mask=str(masks[0]) if masks and pixel_metrics else None))
        if not split_rows:
            raise ValueError(f'No images found for {split} under {root}')
        records.extend(split_rows)
    return records


def as_independent_images(records):
    """One storage item per image; no cross-image attention or volume metric."""
    samples = []
    seen = set()
    for row in records:
        key = str(Path(row['image']).resolve())
        if key in seen:
            raise ValueError('Duplicate image: ' + key)
        seen.add(key)
        identifier = 'image_' + hashlib.sha256(key.encode()).hexdigest()
        namespace = 'train' if row['split'] == 'train' else 'evaluation'
        samples.append(dict(id=identifier, namespace=namespace, volume_id=None,
                            slices=[dict(row, slice_index=0)]))
    return ([v for v in samples if v['namespace'] == 'train'],
            [v for v in samples if v['namespace'] == 'evaluation'])


def configured_release_records(config, *, test_only=False):
    splits = ('train', 'test') if test_only else ('train', 'valid', 'test')
    return release_records(resolve(config, 'data_root'), config['pixel_metrics'], splits=splits)


def collect_records(config, *, test_only=False):
    return as_independent_images(configured_release_records(config, test_only=test_only))
