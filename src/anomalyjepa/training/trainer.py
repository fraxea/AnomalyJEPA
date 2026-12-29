"""training / trainer: extracted from the reference liver experiment."""

from anomalyjepa.artifacts import write_csv
from anomalyjepa.artifacts import write_json
from anomalyjepa.config import SLICES_PER_STEP, VERSION, windows_per_optimizer_step
from anomalyjepa.data.batching import batch_indices, compatible_batches, image_batches, masked_forward, padded_indices
from anomalyjepa.data.windows import frame_count, independent_item, tubelet_layout, window_geometry
from anomalyjepa.data.windows import window_counts
from anomalyjepa.data.windows import window_pixels, window_real_token_count
from anomalyjepa.data.windows import window_starts
from anomalyjepa.data.windows import image_pixels
from anomalyjepa.models.predictor import VolumePredictor
from anomalyjepa.progress import RunProgress
from anomalyjepa.training.ema import update_ema
from anomalyjepa.training.losses import prediction_loss
from anomalyjepa.training.masking import sample_mask
from anomalyjepa.training.precision import autocast
from anomalyjepa.training.precision import precision_for
from pathlib import Path
from torch.nn import functional as F
from tqdm.auto import tqdm
import copy
import json
import math
import numpy as np
import torch

def _training_volumes(volumes, config, epoch):
    limit = config.get("max_train_slices_per_volume")
    if limit is None or config.get("branch", "video") == "image":
        return volumes

    selected = []
    for vi, volume in enumerate(volumes):
        slices = volume["slices"]
        if len(slices) > limit and not independent_item(volume, config):
            # Visit every possible contiguous block in seeded order before repeating.
            starts = np.random.default_rng([config["seed"], vi]).permutation(len(slices) - limit + 1)
            first = int(starts[epoch % len(starts)])
            stop = first + limit
            volume = dict(volume, slices=slices[first:stop], cache_slice_offset=first,
                          slice_patch_counts=volume["slice_patch_counts"][first:stop])
            if "frame_to_slice" in volume:
                volume.update(tubelet_layout(volume["slices"]))
        selected.append(volume)
    return selected


def window_plan(volumes, config, epoch):
    candidates = []
    for vi, volume in enumerate(volumes):
        shape, patch, grid, stride = window_geometry(volume, config)
        candidates.extend((vi, start, patch, grid)
                          for start in window_starts(frame_count(volume), shape[0], patch[0], stride))
    order = np.random.default_rng(config["seed"] + epoch).permutation(len(candidates))
    views, audit = [], []
    for ordinal, index in enumerate(order):
        vi, start, patch, grid = candidates[index]
        seed = (config["seed"] + epoch * 1_000_003 + int(index) * 0x9E3779B9) % 2**32
        volume = volumes[vi]
        real_tokens = window_real_token_count(volume, start, patch, grid)
        view = sample_mask(window_counts(volume, start, config), grid, config, seed, ordinal % 2,
                           real_token_count=real_tokens)
        view.update(volume_index=vi, start=start)
        audit.append(dict(volume_id=volumes[vi]["id"], start=start, seed=view["seed"], mode=view["mode"],
                          valid=view["valid"], context_tokens=len(view["context_indices"]),
                          target_tokens=len(view["target_indices"]), warning=view["warning"]))
        if config.get("max_train_slices_per_volume") is not None:
            source_offset = volumes[vi].get("cache_slice_offset", 0)
            view["source_slice_offset"] = audit[-1]["source_slice_offset"] = source_offset
        if view["valid"]:
            views.append(view)
    return views, audit


def forward_view(online, teacher, predictor, volumes, view, config, device, precision, context_weight):
    volume = volumes[view["volume_index"]]
    pixels = window_pixels(volume, view["start"], config, device)
    visible = torch.tensor(view["context_indices"], device=device, dtype=torch.long)
    target = torch.tensor(view["target_indices"], device=device, dtype=torch.long)
    foreground = torch.tensor(view["foreground_indices"], device=device, dtype=torch.long)
    stages = predictor.stages
    with autocast(device, precision):
        with torch.no_grad():
            reference = masked_forward(teacher, pixels, foreground, stages)
        features = masked_forward(online, pixels, visible, stages)
        targets, contexts = predictor(features, visible, target)
    return _view_loss(targets, contexts, reference, 0, view, online.grid, config, context_weight)


def _view_loss(targets, contexts, reference, i, view, grid, config, context_weight):
    predictions = ({s: t[i:i+1, :len(view["target_indices"])] for s, t in targets.items()},
                   {s: t[i:i+1, :len(view["context_indices"])] for s, t in contexts.items()})
    foreground = view["foreground_indices"]
    teacher = {s: t[i:i+1, :len(foreground)] for s, t in reference.items()}
    return prediction_loss(predictions, teacher, foreground, view, grid, config, context_weight)


def forward_views(online, teacher, predictor, volumes, views, config, device, precision, context_weight):
    """Batched masked forwards with the same per-image loss as sequential training."""
    if len(views) == 1:
        return forward_view(online, teacher, predictor, volumes, views[0], config, device, precision, context_weight)
    windows = [(volumes[v["volume_index"]], v["start"]) for v in views]
    if all(independent_item(volume, config) for volume, _ in windows):
        pixels = image_pixels([volume for volume, _ in windows], config, device)
        visible, vp = padded_indices([v["context_indices"] for v in views], device)
        target, tp = padded_indices([v["target_indices"] for v in views], device)
        foreground, fp = padded_indices([v["foreground_indices"] for v in views], device)
    else:
        pixels = torch.cat([window_pixels(volume, start, config, device) for volume, start in windows])
        visible = batch_indices([v["context_indices"] for v in views], device)
        target = batch_indices([v["target_indices"] for v in views], device)
        foreground = batch_indices([v["foreground_indices"] for v in views], device)
        vp = tp = fp = None
    with autocast(device, precision):
        with torch.no_grad():
            reference = masked_forward(teacher, pixels, foreground, predictor.stages, fp)
        features = masked_forward(online, pixels, visible, predictor.stages, vp)
        targets, contexts = predictor(features, visible, target, context_padding=vp, target_padding=tp)
    losses = [_view_loss(targets, contexts, reference, i, view, online.grid, config, context_weight)
              for i, view in enumerate(views)]
    return tuple(torch.stack(values).mean() for values in zip(*losses))


@torch.no_grad()
def fixed_probe(online, teacher, predictor, volumes, views, config, device, precision):
    online.eval()
    predictor.eval()
    losses, spreads = [], []
    for view in views:
        total, target, context = forward_view(online, teacher, predictor, volumes, view, config,
                                              device, precision, config["context_loss_weight"])
        losses.append((float(total), float(target), float(context)))
        volume = volumes[view["volume_index"]]
        pixels = window_pixels(volume, view["start"], config, device)
        indices = torch.tensor(view["foreground_indices"], device=device)
        with autocast(device, precision):
            features = masked_forward(online, pixels, indices, [online.depth])
            features = features[online.depth].float()[0, :len(view["foreground_indices"])]
        spreads.append(float(F.normalize(features, dim=-1).std(0, unbiased=False).mean()))
    online.train()
    predictor.train()
    return dict(probe_total=float(np.mean([x[0] for x in losses])) if losses else None,
                probe_target=float(np.mean([x[1] for x in losses])) if losses else None,
                probe_context=float(np.mean([x[2] for x in losses])) if losses else None,
                probe_feature_std=float(np.mean(spreads)) if spreads else None)


def save_checkpoint(path, online, ema, predictor, config):
    payload = dict(version=VERSION, completed_epochs=config["ssl_epochs"], config=config)
    for name, model in (("online", online), ("ema", ema), ("predictor", predictor)):
        payload[name] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    temporary = Path(str(path) + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _mask_signature(view):
    return tuple(len(view[key]) for key in ("context_indices", "target_indices", "foreground_indices"))


def train_vjepa(online, volumes, config, device, run_dir):
    online.to(device).train()
    predictor = VolumePredictor(online, config).to(device).train()
    ema = copy.deepcopy(online).eval().requires_grad_(False)
    parameters = [p for p in online.parameters() if p.requires_grad] + list(predictor.parameters())
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in online.parameters() if p.requires_grad], lr=config["encoder_learning_rate"]),
        dict(params=predictor.parameters(), lr=config["predictor_learning_rate"])], weight_decay=config["weight_decay"])
    precision = precision_for(config, device)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "float16")
    probe_volumes = _training_volumes(volumes, config, 0)
    probe_views, _ = window_plan(probe_volumes, config, 0)
    probe_views = probe_views[:config["probe_windows"]]
    write_json(run_dir / "probe_views.json", probe_views)
    write_json(run_dir / "initial_probe.json", fixed_probe(online, ema, predictor, probe_volumes, probe_views,
                                                          config, device, precision))
    history, steps = [], []
    independent = all(independent_item(volume, config) for volume in volumes)
    batch_size = config["batch_size"]
    windows_per_step = windows_per_optimizer_step(config)
    total_updates = 0
    for epoch in range(config["ssl_epochs"]):
        epoch_volumes = _training_volumes(volumes, config, epoch + 1)
        views, audit = window_plan(epoch_volumes, config, epoch + 1)
        write_csv(run_dir / f"mask_audit_epoch_{epoch+1:03d}.csv", audit)
        if not views:
            raise RuntimeError("No feasible foreground views; inspect mask audit and foreground settings")
        sums = np.zeros(3)
        successful, skipped = 0, 0
        starts = range(0, len(views), windows_per_step)
        log = RunProgress(f"SSL epoch {epoch+1}/{config['ssl_epochs']} steps", len(starts), device,
                          enabled=config.get("resource_logging", False))
        log.report(0)
        iterator = tqdm(starts, desc=f"{config.get('branch', 'video').capitalize()} JEPA {epoch+1}/{config['ssl_epochs']}", disable=not config["progress"])
        for step, first in enumerate(iterator, 1):
            batch = views[first:first + windows_per_step]
            elapsed_epochs = epoch + step / len(starts)
            progress = elapsed_epochs / config["ssl_epochs"]
            warmup = min(1.0, elapsed_epochs / config["warmup_epochs"]) if config["warmup_epochs"] else 1.0
            lr_scale = warmup * (config["final_lr_fraction"] + (1 - config["final_lr_fraction"]) *
                                 (1 + math.cos(math.pi * progress)) / 2)
            for group, key in zip(optimizer.param_groups, ("encoder_learning_rate", "predictor_learning_rate")):
                group["lr"] = config[key] * lr_scale
            momentum = config["ema_start"] + (config["ema_end"] - config["ema_start"]) * progress
            context_warmup = config["context_warmup_epochs"]
            context_weight = config["context_loss_weight"] * (
                min(1.0, elapsed_epochs / context_warmup) if context_warmup else 1.0)
            optimizer.zero_grad(set_to_none=True)
            batches = (image_batches(batch, config) if independent
                       else compatible_batches(batch, batch_size, _mask_signature))
            batch_values = np.zeros(3)
            for mini_batch in batches:
                values = forward_views(online, ema, predictor, epoch_volumes, mini_batch,
                                       config, device, precision, context_weight)
                if not all(torch.isfinite(v).item() for v in values):
                    raise FloatingPointError("Nonfinite JEPA loss")
                scaler.scale(values[0] * (len(mini_batch) / len(batch))).backward()
                batch_values += np.asarray([float(value.detach()) for value in values]) * len(mini_batch)
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, config["gradient_clip_norm"])
            if not torch.isfinite(grad_norm) and precision != "float16":
                raise FloatingPointError("Nonfinite encoder/predictor gradients")
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            applied = scaler.get_scale() >= scale_before
            if applied:
                update_ema(ema, online, momentum)
                successful += 1
                total_updates += 1
            else:
                skipped += 1
            sums += batch_values
            row = dict(epoch=epoch+1, step=step, windows=len(batch), applied=applied,
                       total_loss=float(batch_values[0] / len(batch)), target_loss=float(batch_values[1] / len(batch)),
                       context_loss=float(batch_values[2] / len(batch)), context_weight=context_weight,
                       encoder_lr=optimizer.param_groups[0]["lr"], ema_momentum=momentum,
                       gradient_norm=float(grad_norm) if torch.isfinite(grad_norm) else None)
            steps.append(row)
            log.report(step)
        if not successful:
            raise FloatingPointError("Every optimizer step overflowed; encoder was not updated")
        probe = fixed_probe(online, ema, predictor, probe_volumes, probe_views, config, device, precision)
        row = dict(epoch=epoch+1, windows=len(views), infeasible_windows=sum(not item["valid"] for item in audit),
                   successful_steps=successful, overflow_steps=skipped,
                   total_loss=float(sums[0]/len(views)), target_loss=float(sums[1]/len(views)),
                   context_loss=float(sums[2]/len(views)), **probe)
        history.append(row)
        print(json.dumps(row), flush=True)
        write_csv(run_dir / "training_history.csv", history)
        write_csv(run_dir / "training_steps.csv", steps)
        write_json(run_dir / "training_history.json", history)
    final_checkpoint = run_dir / "final.pt"
    save_checkpoint(final_checkpoint, online, ema, predictor, config)
    summary = dict(precision=precision, epochs=config["ssl_epochs"], successful_updates=total_updates,
                   batch_size=batch_size, slices_per_step=SLICES_PER_STEP,
                   training_volumes=len(volumes), holdout_volumes=0, selection="final checkpoint",
                   full_encoder_training=True, supervised_stages=predictor.stages,
                   encoder_trainable_parameters=sum(p.numel() for p in online.parameters() if p.requires_grad),
                   predictor_parameters=sum(p.numel() for p in predictor.parameters()), final_checkpoint=str(final_checkpoint))
    if independent:
        summary.update(training_images=len(volumes), training_volumes=None, branch=config.get("branch", "video"))
    write_json(run_dir / "training_summary.json", summary)
    del optimizer, predictor, ema
    online.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary

