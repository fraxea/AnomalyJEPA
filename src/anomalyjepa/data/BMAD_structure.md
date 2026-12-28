# BMAD file structure

This document includes the directory organization of each dataset among 6 datasets in [BMAD](https://arxiv.org/abs/2306.11876).

```python
import os
import gdown

root = "/tmp"
bmad_dir = f"{root}/BMAD"
os.makedirs(bmad_dir, exist_ok=True)

DATASET_IDS = {
    'LiverCT': '1sO4UaMvSKsbc8pgdnYCCnAO_iMSLUosh',
    'BrainMRI': '1xuapqiL1s18eMeKMd-Vi1Cqp2wp7Pghp',
    'RESC': '1dPdONLpUcbIDoyDuHVI9t5b0HmpMM4Se',
    'OCT2017': '1qsqVq5YYoKUFFkkUEbafD-BTYWKprfZY',
    'ChestX': '1SX24UkG3pYZfivy5kiBO7KzUPahGdAAC',
    'Pathology': '1pXbfOgESrGhqZHaf2LGriH6TEG17uDDN',
}

for dataset_name, dataset_id in DATASET_IDS.items():
    gdown.download(id=dataset_id, output=f'{bmad_dir}/{dataset_name}.zip')

!du -ha {bmad_dir}
for dataset_name, dataset_id in DATASET_IDS.items():
    zip_path = f'{bmad_dir}/{dataset_name}.zip'
    !unzip -q {zip_path} -d {bmad_dir}
    !rm -rf {zip_path}
!ls {bmad_dir}
```

```txt
9.0G    /tmp/BMAD/ChestX.zip
38M     /tmp/BMAD/LiverCT.zip
8.2G    /tmp/BMAD/OCT2017.zip
383M    /tmp/BMAD/BrainMRI.zip
2.1G    /tmp/BMAD/RESC.zip
850M    /tmp/BMAD/Pathology.zip
21G     /tmp/BMAD
BraTS2021_slice  camelyon16_256  Chest-RSNA  hist_DIY  OCT2017  RESC
```

It is gauranteed that all png files in a dataset have the same size. The masks in good directories are completely black and not necessarily useful. The last three datasets have only image-level label (OCT2017, Chest-RSNA, camelyon16_256) which could be drived by the parent directory.

```python
import os

def explore_dir(bench_name):
    bench_dir = f"{bmad_dir}/{bench_name}"
    print(os.listdir(bench_dir))
    for split in os.listdir(bench_dir):
        split_dir = f"{bench_dir}/{split}"
        print(split_dir)
        for label in os.listdir(split_dir):
            print(" -", label)
            label_dir = f"{split_dir}/{label}"
            files = os.listdir(label_dir)
            if split == 'train':
                print("   ", files[:2], len(files))
            else:
                for file in files:
                    print("  --", file)
                    file_dir = f"{label_dir}/{file}"
                    images = os.listdir(file_dir)
                    print("     ", images[:2], len(images))
for bench_name in os.listdir(bmad_dir):
    print("-----", bench_name, "-----")
    explore_dir(bench_name)
```

```txt
----- hist_DIY -----
['valid', 'test', 'train']
/tmp/BMAD/hist_DIY/valid
 - good
  -- img
      ['5_382.png', '5_323.png'] 93
  -- label
      ['5_382.png', '5_323.png'] 93
 - ungood
  -- img
      ['7_358.png', '7_397.png'] 73
  -- label
      ['7_358.png', '7_397.png'] 73
/tmp/BMAD/hist_DIY/test
 - good
  -- img
      ['3_386.png', '5_476.png'] 833
  -- label
      ['3_386.png', '5_476.png'] 833
 - ungood
  -- img
      ['4_398.png', '4_402.png'] 660
  -- label
      ['4_398.png', '4_402.png'] 660
/tmp/BMAD/hist_DIY/train
 - good
    ['img0009_59_segmentation_flip_DIY_hist.png', 'img0006_94_segmentation_flip_DIY_hist.png'] 1542
----- Chest-RSNA -----
['test', 'train', 'val']
/tmp/BMAD/Chest-RSNA/test
 - Ungood
  -- img
      ['No-Not-Normal_994acc16-3e54-4bc5-91f7-313c98c67a5b.png', 'Lung_Opacity_b4857f8b-e6af-44da-84d3-ba3608ca7cb2.png'] 16413
 - good
  -- img
      ['Normal-4da6faee-c4af-4ea4-84a3-7c5733bfd249.png', 'Normal-3d20406c-6f09-4872-ad8f-a05d777850be.png'] 781
/tmp/BMAD/Chest-RSNA/train
 - good
    ['Normal-60d42b93-cacf-43df-813c-5e1034312e7f.png', 'Normal-5871b176-cee8-4b9b-80e0-a6a4cf36d1b6.png'] 8000
/tmp/BMAD/Chest-RSNA/val
 - Ungood
  -- img
      ['Lung_Opacity_0dcc2f61-2c28-4c66-a50c-9728cdab1ed9.png', 'No-Not-Normal_f53f445e-bd91-4aa3-86e4-b2acd8873b62.png'] 1420
 - good
  -- img
      ['Normal-ffe16061-b19f-4333-8a03-b41aab42b47d.png', 'Normal-ffb9f122-b2f4-4531-8297-416fc0e47cda.png'] 70
----- camelyon16_256 -----
['valid', 'test', 'train']
/tmp/BMAD/camelyon16_256/valid
 - Ungood
  -- img
      ['1085.png', '995.png'] 119
 - good
  -- img
      ['1085.png', '401.png'] 117
/tmp/BMAD/camelyon16_256/test
 - Ungood
  -- img
      ['310.png', '705.png'] 994
 - good
  -- img
      ['310.png', '705.png'] 1003
/tmp/BMAD/camelyon16_256/train
 - good
    ['4105.png', '3669.png'] 5088
----- BraTS2021_slice -----
['valid', 'test', 'train']
/tmp/BMAD/BraTS2021_slice/valid
 - Ungood
  -- img
      ['00803_90.png', '00124_80.png'] 44
  -- label
      ['00803_90.png', '00124_80.png'] 44
 - good
  -- img
      ['00784_60.png', '01181_99.png'] 39
  -- label
      ['00784_60.png', '01181_99.png'] 39
/tmp/BMAD/BraTS2021_slice/test
 - Ungood
  -- img
      ['00567_60.png', '01458_68.png'] 3075
  -- label
      ['00567_60.png', '01458_68.png'] 3075
 - good
  -- img
      ['00249_98.png', '00485_98.png'] 640
  -- label
      ['00249_98.png', '00485_98.png'] 640
/tmp/BMAD/BraTS2021_slice/train
 - good
    ['00348_96.png', '00732_86.png'] 7500
----- OCT2017 -----
['test', 'train', 'val']
/tmp/BMAD/OCT2017/test
 - Ungood
  -- img
      ['DME-4732091-2.png', 'DME-7928636-2.png'] 726
 - good
  -- img
      ['NORMAL-2476896-1.png', 'NORMAL-1998191-1.png'] 242
/tmp/BMAD/OCT2017/train
 - good
    ['NORMAL-7969682-4.png', 'NORMAL-439112-2.png'] 26315
/tmp/BMAD/OCT2017/val
 - Ungood
  -- img
      ['DRUSEN-9884539-2.png', 'DME-9603124-1.png'] 24
 - good
  -- img
      ['NORMAL-5171640-1.png', 'NORMAL-9053621-1.png'] 8
----- RESC -----
['test', 'train', 'val']
/tmp/BMAD/RESC/test
 - good
  -- img
      ['6_120.png', '13_111.png'] 1041
 - ungood
  -- img
      ['12_90.png', '5_114.png'] 764
  -- label
      ['12_90.png', '5_114.png'] 764
/tmp/BMAD/RESC/train
 - good
    ['4105.png', '3669.png'] 4297
/tmp/BMAD/RESC/val
 - good
  -- img
      ['14_17.png', '2_10.png'] 45
 - ungood
  -- img
      ['9_40.png', '5_80.png'] 70
  -- label
      ['9_40.png', '5_80.png'] 70
```

## Filename grouping and slice-order audit

LiverCT training and evaluation are both in `hist_DIY`; `Liver_AD` is no
longer required. No further LiverCT audit is performed here. ChestX and
Pathology are image-based and are also excluded.

Run the following cell after extraction. It uses only the Python standard
library and does not download anything. BrainMRI and RESC evaluation filenames
are tested as `<volume>_<slice>.png`. OCT2017 is tested as
`<diagnosis>-<volume>-<slice>.png`, preserving leading zeros in volume IDs.
These are **candidate interpretations**: repeated IDs and consecutive numbers
support a grouping but cannot establish that numbers encode anatomical scan
identity or position. In particular, an OCT2017 identifier could identify a
subject and its suffix an image enumeration. Confirm that meaning from source
metadata before declaring verified anatomical order.

Images are collected across both classes before grouping. `val` is normalized
to `valid`, masks in `label` directories are excluded, and original indices are
preserved. Contiguous means that every integer between the observed minimum
and maximum occurs; it does not establish that the original acquisition is
complete. A single slice is contiguous by this definition. Duplicate indices
are reported separately. Validation/test overlap is computed from the candidate
ID without adding a split or diagnosis prefix that would hide shared IDs.

```python
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import re
import statistics

BMAD_ROOT = Path('/tmp/BMAD')
AUDIT_ROOT = Path('/kaggle/working')
AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
PATTERNS = {
    'BrainMRI': re.compile(r'(?P<volume>\d+)_(?P<slice>\d+)'),
    'RESC': re.compile(r'(?P<volume>\d+)_(?P<slice>\d+)'),
    'OCT2017': re.compile(r'(?P<diagnosis>.+)-(?P<volume>\d+)-(?P<slice>\d+)'),
}
DIRECTORIES = {'BrainMRI': 'BraTS2021_slice', 'OCT2017': 'OCT2017', 'RESC': 'RESC'}
SPLITS = ('train', 'valid', 'test')


def describe(values):
    values = list(values)
    if not values:
        return {'min': None, 'median': None, 'mean': None, 'max': None}
    return dict(min=min(values), median=statistics.median(values),
                mean=statistics.mean(values), max=max(values))


def image_rows(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        parts = path.relative_to(folder).parts
        if len(parts) < 3 or parts[0] not in ('train', 'valid', 'val', 'test'):
            continue
        # Supported release layouts: split/class/image OR split/class/img/image.
        if len(parts) > 3 and parts[2] != 'img':
            continue
        label = parts[1].lower()
        if label not in ('good', 'ungood'):
            continue
        yield dict(split='valid' if parts[0] == 'val' else parts[0],
                   label=int(label == 'ungood'), image=str(path.relative_to(BMAD_ROOT)),
                   stem=path.stem)


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def audit(dataset):
    rows = list(image_rows(BMAD_ROOT / DIRECTORIES[dataset]))
    if not rows:
        raise ValueError(f'No images discovered for {dataset}')
    groups = defaultdict(list)
    unmatched = defaultdict(list)
    parsed_rows = []
    for row in rows:
        match = PATTERNS[dataset].fullmatch(row['stem'])
        if match is None:
            unmatched[row['split']].append(row)
            continue
        fields = match.groupdict()
        record = dict(row, candidate_volume=fields['volume'],
                      slice_index=int(fields['slice']), diagnosis=fields.get('diagnosis', ''))
        groups[(row['split'], fields['volume'])].append(record)
        parsed_rows.append(record)

    volume_rows = []
    for (split, volume), images in sorted(groups.items()):
        counts = Counter(row['slice_index'] for row in images)
        indices = sorted(counts)
        gaps = [[a + 1, b - 1] for a, b in zip(indices, indices[1:]) if b > a + 1]
        volume_rows.append(dict(
            split=split, candidate_volume=volume, images=len(images),
            unique_slice_indices=len(indices), first_index=indices[0], last_index=indices[-1],
            contiguous=not gaps, missing_index_count=sum(b - a + 1 for a, b in gaps),
            missing_ranges=json.dumps(gaps), contiguous_runs=len(gaps) + 1,
            duplicate_index_count=sum(n - 1 for n in counts.values()),
            duplicate_indices=json.dumps({i: n for i, n in counts.items() if n > 1}),
            normal_images=sum(row['label'] == 0 for row in images),
            abnormal_images=sum(row['label'] == 1 for row in images),
            diagnoses=json.dumps(sorted({row['diagnosis'] for row in images if row['diagnosis']})),
        ))

    summary = {}
    for split in SPLITS:
        volumes = [row for row in volume_rows if row['split'] == split]
        summary[split] = dict(
            total_images=sum(row['split'] == split for row in rows),
            parsed_images=sum(row['images'] for row in volumes),
            unmatched_images=len(unmatched[split]),
            candidate_volumes=len(volumes),
            images_per_volume=describe(row['images'] for row in volumes),
            unique_slice_indices_per_volume=describe(row['unique_slice_indices'] for row in volumes),
            contiguous_volumes=sum(row['contiguous'] for row in volumes),
            volumes_with_gaps=sum(not row['contiguous'] for row in volumes),
            volumes_with_duplicate_indices=sum(row['duplicate_index_count'] > 0 for row in volumes),
            singleton_volumes=sum(row['unique_slice_indices'] == 1 for row in volumes),
            unmatched_examples=[row['image'] for row in unmatched[split][:10]],
        )

    ids = {split: {volume for s, volume in groups if s == split} for split in SPLITS}
    overlaps = {}
    for left, right in [('valid', 'test'), ('train', 'valid'), ('train', 'test')]:
        shared = sorted(ids[left] & ids[right])
        overlaps[f'{left}_{right}'] = dict(count=len(shared), candidate_volume_ids=shared)
    # A volume may have gaps within either split but be contiguous after combining them.
    combined = defaultdict(set)
    split_indices = defaultdict(set)
    for (split, volume), images in groups.items():
        if split in ('valid', 'test'):
            indices = {row['slice_index'] for row in images}
            combined[volume].update(indices)
            split_indices[(split, volume)].update(indices)
    combined_rows = []
    for volume, indices in sorted(combined.items()):
        ordered = sorted(indices)
        missing = ordered[-1] - ordered[0] + 1 - len(ordered)
        combined_rows.append(dict(candidate_volume=volume, unique_slice_indices=len(indices),
                                  contiguous=missing == 0, missing_index_count=missing,
                                  shared_valid_test_slice_indices=len(
                                      split_indices[('valid', volume)] & split_indices[('test', volume)])))

    report = dict(dataset=dataset, interpretation='filename candidate; anatomical meaning unverified',
                  splits=summary, overlaps=overlaps,
                  combined_valid_test=dict(candidate_volumes=len(combined_rows),
                      slices_per_volume=describe(row['unique_slice_indices'] for row in combined_rows),
                      contiguous_volumes=sum(row['contiguous'] for row in combined_rows)))
    if dataset == 'RESC':
        train = [row for row in rows if row['split'] == 'train']
        numeric = [int(row['stem']) for row in train if re.fullmatch(r'\d+', row['stem'])]
        unique = set(numeric)
        report['resc_training_numeric_names'] = dict(
            training_images=len(train), numeric_filenames=len(numeric),
            nonnumeric_examples=[row['image'] for row in train if not row['stem'].isdigit()][:10],
            filename_numbers=describe(numeric), unique_numbers=len(unique),
            duplicate_numeric_values=len(numeric) - len(unique),
            contiguous_numeric_range=(max(unique) - min(unique) + 1 == len(unique)) if unique else None,
            missing_numbers_in_range=(max(unique) - min(unique) + 1 - len(unique)) if unique else None,
            smallest_numbers=sorted(unique)[:20], largest_numbers=sorted(unique)[-20:],
            interpretation='A dense numeric range may be a flat export index; it does not recover volume/order.',
        )

    write_csv(AUDIT_ROOT / f'{dataset}_samples.csv', parsed_rows)
    write_csv(AUDIT_ROOT / f'{dataset}_unmatched.csv', [row for split in SPLITS for row in unmatched[split]])
    write_csv(AUDIT_ROOT / f'{dataset}_volumes.csv', volume_rows)
    write_csv(AUDIT_ROOT / f'{dataset}_combined_valid_test.csv', combined_rows)
    (AUDIT_ROOT / f'{dataset}_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return report


reports = {dataset: audit(dataset) for dataset in DIRECTORIES}
print(f'Full per-volume diagnostics saved to {AUDIT_ROOT}')
```

Interpretation checklist:

- Check `unmatched_images` before using candidate volume counts. RESC training
  numeric-only names are intentionally unmatched by the volume/slice parser.
- Inspect `*_volumes.csv` for gaps and duplicate indices. Duplicates can expose
  an incorrect grouping rule, especially when an OCT2017 identifier contains
  multiple diagnoses or acquisitions. Counts are conditional on that rule.
- Compare per-split continuity with `*_combined_valid_test.csv`: splitting a
  sequence between validation and test can create gaps within each split.
- `overlaps.valid_test` reports shared candidate volume IDs, and the combined
  CSV additionally reports repeated slice indices across those splits.
- The RESC training numeric minimum/maximum and range density can reveal a flat
  numbering scheme. They cannot establish where scans begin or anatomical order
  without another mapping.
