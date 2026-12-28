"""Paste into one Kaggle cell; configure the source, dataset and OVERRIDES below."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

import requests


REPOSITORY = "fraxea/AnomalyJEPA"
COMMIT = "latest"
SECRET_NAME = None  # Set a Kaggle secret name for private source.
SCRIPT = "src/anomalyjepa/runner.py"
SOURCE_ROOT = Path("/tmp/anomalyjepa-github-code")

DATASET = "Pathology"
BRANCH = "auto"  # LiverCT and BrainMRI use video, other datasets use image.
ARTIFACT_ROOT = "/kaggle/working/anomalyjepa"

OVERRIDES = {
    "inference_only": False,
    "image_size": 240,  # Height and width of each model input frame
    "inference_stages": [9, 12],  # ViT-B/16 layers used for the patch banks and anomaly scores.
    "max_train_slices_per_volume": 64,  # Ordered video window depth and per-epoch source-slice cap
    "multi_level_supervision": True,
    "context_supervision": True,
    "ssl_epochs": 50,
}

def check_github_response(response):
    if response.status_code in (401, 403, 404):
        raise RuntimeError(
            f"GitHub returned HTTP {response.status_code}. Check access to {REPOSITORY}, "
            "that any configured secret has Contents read access, and that the commit was pushed."
        )
    response.raise_for_status()


def download_experiment():
    commit = COMMIT
    if commit != "latest" and not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError('COMMIT must be "latest" or a full 40-character Git commit SHA')
    headers = {"Accept": "application/vnd.github+json"}
    if SECRET_NAME is not None:
        from kaggle_secrets import UserSecretsClient
        headers["Authorization"] = "Bearer " + UserSecretsClient().get_secret(SECRET_NAME)
    repo_url = f"https://api.github.com/repos/{REPOSITORY}"
    if commit == "latest":
        with requests.get(f"{repo_url}/commits", params={"per_page": 1},
                          headers=headers, timeout=(15, 120)) as response:
            check_github_response(response)
            commits = response.json()
        commit = commits[0].get("sha", "") if commits else ""
        if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
            raise ValueError(f"GitHub did not return a full default-branch commit SHA for {REPOSITORY}")
    with requests.get(f"{repo_url}/zipball/{commit}", headers=headers, timeout=(15, 120)) as response:
        check_github_response(response)
        archive_bytes = response.content
    del headers, response
    destination = SOURCE_ROOT / commit
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        paths = [PurePosixPath(item.filename) for item in archive.infolist()]
        if (not paths or any(p.is_absolute() or ".." in p.parts for p in paths)
                or len({p.parts[0] for p in paths}) != 1):
            raise ValueError("Unexpected GitHub archive layout")
        archive.extractall(destination)
        script_path = destination / paths[0].parts[0] / SCRIPT
    if not script_path.is_file():
        raise FileNotFoundError(f"{SCRIPT} is absent from the pinned commit")
    return script_path, commit


def launch():
    script_path, commit = download_experiment()
    provenance = {
        "repository": REPOSITORY,
        "commit": commit,
        "script": SCRIPT,
        "script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
        "package_sources": {str(p.relative_to(script_path.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(script_path.parent.rglob("*.py"))},
    }
    print(f"Running {REPOSITORY}@{commit}", flush=True)
    package_src = script_path.parents[1]
    loaded = sys.modules.get("anomalyjepa")
    if loaded is not None and Path(loaded.__file__).resolve().parent != script_path.parent.resolve():
        raise RuntimeError("Restart the kernel before launching another source revision")
    if str(package_src) not in sys.path:
        sys.path.insert(0, str(package_src))
    from anomalyjepa.setup_assets import prepare, select_branch
    branch = select_branch(DATASET, BRANCH)
    asset_config = prepare(DATASET, branch, ARTIFACT_ROOT)
    return run_experiment(asset_config, OVERRIDES, provenance)


def run_experiment(assets, overrides, provenance):
    from anomalyjepa.config import load_config
    from anomalyjepa.exports import export_results
    from anomalyjepa.runner import main

    config = load_config(overrides={**assets, **overrides})
    manifest = json.dumps(provenance, indent=2) + "\n"
    scratch = Path(config["output_root"])
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / f"github_source_{provenance['commit']}.json").write_text(manifest)
    print("Overrides", json.dumps(overrides, indent=2), sep="\n", flush=True)
    run_dir, metrics = main(config)
    (run_dir / "github_source.json").write_text(manifest)
    exported = export_results(run_dir, config)
    if exported is not None:
        print(f"Completed run · {exported}", flush=True)
    return run_dir, metrics


if __name__ == "__main__":
    _ = launch()
