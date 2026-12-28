"""Route release records and manifests into independent images or ordered volumes."""
from collections import defaultdict
import json
from pathlib import Path
import re

from anomalyjepa.config import resolve
from anomalyjepa.data.adapters import liver, images


def collect_records(config, *, test_only=False):
    if config['dataset_adapter'] == 'images':
        if config['branch'] == 'video' and config['dataset_name'] == 'BrainMRI':
            return collect_ordered_release(config, test_only=test_only)
        return images.collect_records(config, test_only=test_only)
    if config['dataset_adapter'] == 'liver':
        return liver.collect_records(config, test_only=test_only)
    return read_manifest(resolve(config, 'manifest_path'), config, test_only=test_only)


def assemble_groups(groups, allow_gaps, *, split_evaluation_gaps=False):
    volumes = []
    for (group, volume_id), slices in sorted(groups.items()):
        slices.sort(key=lambda r: r['slice_index'])
        indices = [r['slice_index'] for r in slices]
        if len(indices) != len(set(indices)):
            raise ValueError('Duplicate or missing slices in ' + group + '/' + volume_id)
        namespace = 'train' if group == 'train' else 'evaluation'
        runs = [slices] if allow_gaps else liver.split_contiguous(slices)
        if len(runs) > 1 and (namespace == 'train' or not split_evaluation_gaps):
            raise ValueError('Duplicate or missing slices in ' + group + '/' + volume_id)
        for run in runs:
            suffix = f".{run[0]['slice_index']}" if len(runs) > 1 else ""
            volumes.append(dict(id=f"{group}_{volume_id}{suffix}", namespace=namespace,
                                volume_id=volume_id, slices=run))
    return ([v for v in volumes if v['namespace'] == 'train'],
            [v for v in volumes if v['namespace'] == 'evaluation'])


def collect_ordered_release(config, *, test_only=False):
    groups = defaultdict(list)
    train_ids, evaluation_ids = set(), set()
    for row in images.configured_release_records(config, test_only=test_only):
        group = liver.volume_group(row['split'])
        match = re.fullmatch(r'(\d+)_(\d+)', Path(row['image']).stem)
        if match is None:
            raise ValueError('Expected <volume>_<slice> filename: ' + row['image'])
        volume_id, slice_index = match.groups()
        (train_ids if group == 'train' else evaluation_ids).add(volume_id)
        groups[group, volume_id].append(dict(row, slice_index=int(slice_index)))
    if train_ids & evaluation_ids:
        raise ValueError('Training/evaluation volume overlap: ' + ', '.join(sorted(train_ids & evaluation_ids)))
    return assemble_groups(groups, allow_gaps=True)


def read_manifest(path, config, *, test_only=False):
    """Paths are relative to the manifest. Labels/mask pixels never define geometry."""
    path = Path(path)
    payload = json.loads(path.read_text())
    image_mode = config.get('branch', 'video') == 'image'
    dataset = config['dataset_name']
    ordered_verified = payload.get('ordered_slices_verified') is True
    independent_manifest = (image_mode or dataset in ('RESC', 'ChestX', 'Pathology')
                            or (dataset == 'OCT2017' and not ordered_verified))
    if not independent_manifest and not ordered_verified:
        raise ValueError('Manifest must confirm ordered_slices_verified=true; do not stack independent images')
    rows = payload.get('records')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Manifest records must be a nonempty list')
    groups = defaultdict(list)
    independent = []
    seen_samples, seen_images, subjects = set(), set(), {}
    for item in rows:
        row = dict(item)
        if test_only and row.get('split') == 'valid':
            continue
        if independent_manifest:
            row.update(volume_id='image_' + str(len(seen_samples)), slice_index=0)
        for key in ('sample_id', 'volume_id', 'image', 'split', 'label', 'slice_index'):
            if key not in row:
                raise ValueError('Missing manifest field: ' + key)
        if not isinstance(row['sample_id'], str) or not row['sample_id'] or row['sample_id'] in seen_samples:
            raise ValueError('sample_id must be a unique nonempty string')
        seen_samples.add(row['sample_id'])
        if not isinstance(row['volume_id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]+', row['volume_id']):
            raise ValueError('volume_id must be a safe nonempty string: letters, numbers, underscore, dash')
        if row['split'] not in ('train', 'valid', 'test'):
            raise ValueError('split must be train, valid or test')
        if type(row['label']) is not int or row['label'] not in (0, 1):
            raise ValueError('label must be integer 0 or 1')
        if type(row['slice_index']) is not int:
            raise ValueError('slice_index must be an integer')
        if row['split'] == 'train' and row['label']:
            raise ValueError('Only normal training images are allowed')
        for key in ('image', 'mask'):
            value = row.get(key)
            if value is None:
                row[key] = None
            else:
                location = Path(value).expanduser()
                location = (path.parent / location).resolve() if not location.is_absolute() else location.resolve()
                if not location.is_file():
                    raise FileNotFoundError(str(location))
                row[key] = str(location)
        if row['image'] is None:
            raise ValueError('image path is required')
        if row['image'] in seen_images:
            raise ValueError('Duplicate image in manifest: ' + row['image'])
        seen_images.add(row['image'])
        if config['pixel_metrics'] and row['label'] and row['mask'] is None:
            raise ValueError('Abnormal mask required when pixel_metrics=true')
        namespace = 'train' if row['split'] == 'train' else 'evaluation'
        identities = [] if independent_manifest else [('volume', row['volume_id'])]
        if not image_mode and row.get('patient_id') is not None:
            identities.append(('patient', str(row['patient_id'])))
        for subject in identities:
            if subject in subjects and subjects[subject] != namespace:
                raise ValueError('Training/evaluation subject overlap: ' + str(subject))
            subjects[subject] = namespace
        if independent_manifest:
            independent.append(row)
        else:
            group = liver.volume_group(row['split'])
            if dataset == 'OCT2017' and group != 'train':
                group = 'evaluation'
            groups[group, row['volume_id']].append(row)
    train, evaluation = assemble_groups(groups, allow_gaps=True,
                                        split_evaluation_gaps=dataset == 'LiverCT')
    if independent:
        image_train, image_evaluation = images.as_independent_images(independent)
        train.extend(image_train)
        evaluation.extend(image_evaluation)
    if not train or not evaluation:
        raise ValueError('Manifest needs normal training volumes and evaluation volumes')
    return train, evaluation
