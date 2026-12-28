"""runner: extracted from the reference liver experiment."""

from anomalyjepa.artifacts import sha256_file
from anomalyjepa.artifacts import write_json
from anomalyjepa.exports import export_results
from anomalyjepa.config import VERSION
from anomalyjepa.config import geometry, inference_geometry
from anomalyjepa.config import load_config
from anomalyjepa.data.manifest import collect_records
from anomalyjepa.data.preprocessing import cache_volumes
from anomalyjepa.data.preprocessing import volume_manifest
from anomalyjepa.evaluation.evaluate import evaluate_volumes
from anomalyjepa.evaluation.metrics import print_test_metrics
from anomalyjepa.inference.memory import build_memory
from anomalyjepa.models.encoders import load_encoder
from anomalyjepa.training.trainer import train_vjepa
from datetime import datetime
from datetime import timezone
from pathlib import Path
import numpy as np
import random
import torch

def load_inference_encoder(checkpoint, config):
    checkpoint = Path(checkpoint).resolve(strict=True)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    training = payload.get("config", {})
    if any(training.get(key) != config[key] for key in ("dataset_name", "backbone", "branch")):
        raise ValueError(f"Checkpoint dataset, backbone or branch differs from the inference config: {checkpoint}")
    online = load_encoder(dict(config, random_init=True))
    online.load_state_dict(payload["online"], strict=True)
    online.info.update(initialization="checkpoint_online", checkpoint=str(checkpoint),
                       checkpoint_key="online", checkpoint_sha256=sha256_file(checkpoint),
                       completed_epochs=payload["completed_epochs"])
    online.info.pop("initial_state_sha256", None)
    return online


def main(overrides=None, encoder=None, *, inference_checkpoint=None, provenance=None):
    config = load_config(overrides=overrides)
    if inference_checkpoint is not None and (not config["inference_only"] or encoder is not None):
        raise ValueError("inference_checkpoint requires inference_only with no supplied encoder")
    if config["require_cuda"] and not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    run_dir = Path(config["output_root"]) / datetime.now(timezone.utc).strftime("vjepa_%Y%m%dT%H%M%S_%fZ")
    run_dir.mkdir(parents=True)
    if provenance is not None:
        write_json(run_dir / "github_source.json", provenance)
    write_json(run_dir / "config.json", config)
    shape, patch, grid, stride = geometry(config)
    write_json(run_dir / "protocol.json", dict(version=VERSION, shape=shape, patch=patch, grid=grid, stride=stride,
               inference_window_geometry=inference_geometry(config),
               torch=str(torch.__version__), device=str(device),
               gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               source_sha256=sha256_file(__file__),
               package_sources={str(p.relative_to(Path(__file__).parent)): sha256_file(p)
                                for p in sorted(Path(__file__).parent.rglob("*.py"))}))
    train, evaluation = collect_records(config, test_only=True)
    online = encoder
    cache_volumes(train, config, run_dir / "preprocessed")
    write_json(run_dir / "train_manifest.json", volume_manifest(train))
    if inference_checkpoint is not None:
        online = load_inference_encoder(inference_checkpoint, config)
    elif online is None:
        online = load_encoder(config)
    if online.grid != grid or online.shape != shape or online.patch != patch:
        raise ValueError("Encoder geometry differs from configuration")
    write_json(run_dir / "encoder.json", getattr(online, "info", {}))
    if config["inference_only"]:
        training = None
        name = "frozen" if inference_checkpoint is None else f"online_epoch_{online.info['completed_epochs']:03d}"
    else:
        training = train_vjepa(online, train, config, device, run_dir)
        print(f"Downstream evaluation: online at epoch {config['ssl_epochs']}", flush=True)
        name = f"online_epoch_{config['ssl_epochs']:03d}"
    exported = export_results(run_dir, config)
    if training is not None and exported is not None:
        print(f"Final checkpoint exported to {exported / 'final.pt'}", flush=True)
    cache_volumes(evaluation, config, run_dir / "preprocessed")
    write_json(run_dir / "evaluation_manifest.json", volume_manifest(evaluation))
    online.to(device).eval().requires_grad_(False)
    folder = run_dir / name
    banks, _ = build_memory(online, train, config, device, folder / "memory")
    metrics = evaluate_volumes(online, banks, evaluation, config, device, folder / "evaluation")
    del banks
    results = {name: metrics}
    write_json(run_dir / "metrics.json", results)
    print_test_metrics(name, metrics)
    online.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    write_json(run_dir / "run_summary.json", dict(training=training, variants=list(results), selection="none",
                                                inference_only=config["inference_only"]))
    exported = export_results(run_dir, config)
    if exported is not None:
        print(f"Run artifacts: {exported}", flush=True)
    return run_dir, results

