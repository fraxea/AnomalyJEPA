"""Download one BMAD archive, one checkpoint and the official V-JEPA source to /tmp."""
import json
import os
from pathlib import Path
import subprocess
import urllib.request
import zipfile

from anomalyjepa.config import BACKBONE, OCT_DATASETS, PROFILE, default_branch

DATASET_IDS = {
    'LiverCT': '1sO4UaMvSKsbc8pgdnYCCnAO_iMSLUosh',
    'BrainMRI': '1xuapqiL1s18eMeKMd-Vi1Cqp2wp7Pghp',
    'RESC': '1dPdONLpUcbIDoyDuHVI9t5b0HmpMM4Se',
    'OCT2017': '1qsqVq5YYoKUFFkkUEbafD-BTYWKprfZY',
    'ChestX': '1SX24UkG3pYZfivy5kiBO7KzUPahGdAAC',
    'Pathology': '1pXbfOgESrGhqZHaf2LGriH6TEG17uDDN',
}

DATASET_FOLDERS = {
    'LiverCT': 'hist_DIY', 'BrainMRI': 'BraTS2021_slice', 'RESC': 'RESC',
    'OCT2017': 'OCT2017', 'ChestX': 'Chest-RSNA', 'Pathology': 'camelyon16_256',
}


def select_branch(dataset, branch=None):
    if dataset not in DATASET_IDS:
        raise ValueError('Unknown dataset')
    if branch is None or branch == 'auto':
        branch = default_branch(dataset)
    if branch not in ('image', 'video'):
        raise ValueError('branch must be image or video')
    return branch


def dataset_config(dataset, branch, destination, artifact_root, *, data_root=None):
    """Build release-specific paths/settings without external manifests or inputs."""
    name = DATASET_FOLDERS[dataset]
    destination = Path(destination)
    if data_root is None:
        candidates = list(destination.rglob(name))
        if destination.name == name:
            candidates.append(destination)
    else:
        candidates = [Path(data_root).expanduser()]
    matches = [
        path for path in candidates
        if (path / 'train').is_dir() and (path / 'test').is_dir()
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f'Expected one {name} dataset root with train and test in {data_root or destination}; '
            f'found {matches}'
        )
    root = str(matches[0].resolve())
    crop_policy = 'foreground_union' if dataset == 'LiverCT' else 'full'
    config = dict(dataset_name=dataset, branch=branch, input_root='/tmp', backbone=BACKBONE,
                  vjepa_repo='/tmp/vjepa2', vjepa_weights='/tmp/weights/' + PROFILE["filename"],
                  output_root=f'/tmp/runs/{dataset}/{BACKBONE}/{branch}', artifact_root=artifact_root,
                  data_root=root, train_data_root=root, manifest_path=None,
                  dataset_adapter='liver' if dataset == 'LiverCT' else 'images',
                  pixel_metrics=dataset in ('LiverCT', 'BrainMRI', 'RESC'),
                  foreground_policy=('oct_retina' if dataset in OCT_DATASETS else
                                     'nonzero' if dataset in ('LiverCT', 'BrainMRI') else 'all'),
                  crop_policy=crop_policy,
                  window_stride=None)
    return config


def prepare_vjepa_repo(repo):
    repo = Path(repo)
    if not repo.exists():
        subprocess.run(['git', 'clone', 'https://github.com/facebookresearch/vjepa2.git', str(repo)], check=True)
    if not (repo / 'src/models').is_dir() or not (repo / 'app/vjepa_2_1').is_dir():
        raise RuntimeError(f'Invalid or outdated V-JEPA checkout: {repo}')


def extract_dataset(dataset, destination):
    archive = Path('/tmp') / f'BMAD_{dataset}.zip'
    marker = destination / '.extracted'
    if not marker.exists():
        if not archive.exists():
            import gdown
            partial = Path(str(archive) + '.part')
            if not gdown.download(id=DATASET_IDS[dataset], output=str(partial), quiet=False, use_cookies=False):
                raise RuntimeError('Dataset download failed')
            with zipfile.ZipFile(partial) as source:
                if source.testzip() is not None:
                    raise ValueError('Corrupt dataset ZIP')
            partial.replace(archive)
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            for item in source.infolist():
                target = (destination / item.filename).resolve()
                if not target.is_relative_to(destination.resolve()) or (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Unsafe dataset ZIP member')
            source.extractall(destination)
        marker.touch()


def prepare(dataset, branch=None, artifact_root='/kaggle/working/anomalyjepa', *,
            download_weights=True, data_root=None):
    branch = select_branch(dataset, branch)  # Reject invalid selections before downloading.
    for name, value in {'XDG_CACHE_HOME': '/tmp/cache', 'TORCH_HOME': '/tmp/cache/torch',
                        'HF_HOME': '/tmp/cache/huggingface', 'PIP_CACHE_DIR': '/tmp/cache/pip'}.items():
        os.environ[name] = value
    destination = Path('/tmp/datasets') / dataset
    if data_root is None:
        extract_dataset(dataset, destination)
    config = dataset_config(dataset, branch, destination, artifact_root, data_root=data_root)
    from anomalyjepa.config import load_config
    load_config(overrides=config)
    prepare_vjepa_repo(config['vjepa_repo'])
    weights = Path(config['vjepa_weights'])
    if download_weights and not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        partial = Path(str(weights) + '.part')
        urllib.request.urlretrieve('https://dl.fbaipublicfiles.com/vjepa2/' + weights.name, partial)
        partial.replace(weights)
    path = Path('/tmp') / f'anomalyjepa_{dataset}_{BACKBONE}_{branch}.json'
    path.write_text(json.dumps(config, indent=2) + '\n')
    print(f'Asset config: {path}', flush=True)
    return config
