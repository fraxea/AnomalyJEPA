from pathlib import Path
import math

OCT_DATASETS = ("OCT2017", "RESC")


def default_branch(dataset):
    return "video" if dataset in ("LiverCT", "BrainMRI") else "image"

BACKBONE = "vjepa21_vitb16"
PROFILE = dict(shape=(64, 384, 384), patch=(2, 16, 16), depth=12, width=768,
               filename="vjepa2_1_vitb_dist_vitG_384.pt")
SLICES_PER_STEP = 512


CONFIG = {
    "dataset_name": "LiverCT",
    "branch": "video",
    "video_rope": "dense",
    "dataset_adapter": "liver",
    "manifest_path": None,
    "foreground_policy": "nonzero",
    "crop_policy": "foreground_union",
    "pixel_metrics": True,
    "input_root": "/tmp",
    "train_data_root": "/tmp/hist_DIY",  # Directory containing train/good, or training ZIP.
    "data_root": "/tmp/hist_DIY",
    "output_root": "/tmp/liver_vjepa_ssl",
    "artifact_root": None,  # Optional small persistent export; scratch stays in output_root.
    "backbone": BACKBONE,
    "vjepa_repo": "/tmp/vjepa2",  # Official facebookresearch/vjepa2 checkout.
    "vjepa_weights": None,   # Explicit checkpoint path for the selected V-JEPA profile.
    "random_init": False,
    "image_size": None,  # Spatial input size; auto uses 240 for images or the video profile size.
    "crop_margin": 8,
    "window_stride": None,  # Training stride defaults to half the window depth.
    "max_train_slices_per_volume": None,  # Cap distinct source slices in each ordered volume during SSL.
    "inference_window_size": 128,  # Maximum frames per ordered video forward.
    "inference_window_stride": 64,
    "multi_level_supervision": True,
    "context_supervision": True,
    "context_loss_weight": 0.5,
    "context_warmup_epochs": 5,  # Linear 0 -> weight; 0 disables warmup.
    "context_fraction": 0.20,    # CT setting, before context token dropout.
    "context_dropout": 0.20,
    "target_blocks": 1,
    "target_spatial_scale": 0.75,
    "mask_aspect": [0.3, 3.0],
    "mask_trials": 64,
    "min_context_tokens": 4,
    "min_target_tokens": 4,
    "foreground_min_fraction": 0.0,  # Strictly greater than this fraction; 0 = any foreground pixel.
    "inference_only": False,  # Frozen pretrained encoder -> normal memory -> retrieval.
    "ssl_epochs": 50,
    "batch_size": 1,           # Maximum images/windows per encoder forward pass.
    "slices_per_step": SLICES_PER_STEP,  # Fixed slice budget per optimizer update.
    "precision": "auto",       # CUDA bf16 if supported, otherwise scaled fp16; CPU fp32.
    "gradient_checkpointing": True,
    "encoder_learning_rate": 1e-5,
    "predictor_learning_rate": 1e-4,
    "weight_decay": 0.05,
    "warmup_epochs": 2,
    "final_lr_fraction": 0.05,
    "predictor_dim": 192,
    "predictor_depth": 4,
    "predictor_heads": 8,
    "ema_start": 0.99,
    "ema_end": 0.999,
    "gradient_clip_norm": 1.0,
    "probe_windows": 2,  # Fixed TRAIN windows, diagnostics only; no held-out data.
    "retain_volume_embeddings": False,  # Delete temporary merged tensors after banking/retrieval.
    "inference_stages": [9, 12],  # Encoder stages used for the memory bank and anomaly scores.
    "eval_size": 240,
    "nn_query_chunk_size": 256,
    "nn_memory_chunk_size": 8192,  # Number of rows per block for streamed retrieval.
    "image_memory_device": "auto",  # Exhaustive image banks: CUDA when they fit.
    "seed": 111,
    "require_cuda": True,
    "progress": True,
    "resource_logging": False,
}


VERSION = "liver_volume_jepa_foreground_overlap_embeddings_v1"


EXTENSIONS = {".png", ".jpg", ".jpeg"}


def resolve(config, key):
    path = Path(config[key]).expanduser()
    return path if path.is_absolute() else Path(config["input_root"]) / path


def geometry(config):
    shape, patch = PROFILE["shape"], PROFILE["patch"]
    size = config.get("image_size")
    if config.get("branch", "video") == "image":
        size = 240 if size is None else size
        shape, patch = (1, size, size), (1, *patch[1:])
    else:
        depth = shape[0]
        limit = config.get("max_train_slices_per_volume")
        if config.get("dataset_adapter") == "images" and config.get("dataset_name") in ("OCT2017", "ChestX", "Pathology"):
            depth = patch[0]
        elif limit is not None:
            depth = math.ceil(limit / patch[0]) * patch[0]
        shape = (depth, *shape[1:]) if size is None else (depth, size, size)
    grid = tuple(s // p for s, p in zip(shape, patch))
    stride = (max(patch[0], (shape[0] // 2 // patch[0]) * patch[0])
              if config["window_stride"] is None else config["window_stride"])
    return shape, patch, grid, stride


def inference_geometry(config):
    shape, patch, grid, stride = geometry(config)
    if config.get("branch", "video") == "image":
        return shape, patch, grid, stride
    depth = config.get("inference_window_size", CONFIG["inference_window_size"])
    stride = config.get("inference_window_stride", CONFIG["inference_window_stride"])
    return (depth, *shape[1:]), patch, (depth // patch[0], *grid[1:]), stride


def windows_per_optimizer_step(config):
    if config.get("branch", "video") == "image":
        return SLICES_PER_STEP
    slice_cap = config.get("max_train_slices_per_volume") or PROFILE["shape"][0]
    return max(1, SLICES_PER_STEP // slice_cap)


def validate_config(c):
    if c.get("dataset_name", "LiverCT") not in ("LiverCT", "BrainMRI", "RESC", "OCT2017", "ChestX", "Pathology"):
        raise ValueError("Unknown dataset_name")
    if c["backbone"] != BACKBONE:
        raise ValueError(f"Only {BACKBONE} is supported")
    branch = c.get("branch", "video")
    if branch not in ("video", "image"):
        raise ValueError("branch must be video or image")
    if c["video_rope"] != "dense":
        raise ValueError("video_rope must be dense")
    if c["dataset_adapter"] not in ("liver", "manifest", "images"):
        raise ValueError("dataset_adapter must be liver, manifest or images")
    if c["dataset_adapter"] == "liver" and c.get("dataset_name", "LiverCT") != "LiverCT":
        raise ValueError("The liver adapter is only for LiverCT")
    if c["dataset_adapter"] == "manifest" and not c["manifest_path"]:
        raise ValueError("manifest_path is required for the manifest adapter")
    if c["foreground_policy"] not in ("nonzero", "all", "oct_retina"):
        raise ValueError("foreground_policy must be nonzero, all or oct_retina")
    if c["crop_policy"] not in ("foreground_union", "full"):
        raise ValueError("crop_policy must be foreground_union or full")
    if type(c["pixel_metrics"]) is not bool:
        raise ValueError("pixel_metrics must be boolean")
    if not isinstance(c["output_root"], str) or not c["output_root"]:
        raise ValueError("output_root must be a nonempty path")
    if c.get("artifact_root") is not None and (not isinstance(c["artifact_root"], str) or not c["artifact_root"]):
        raise ValueError("artifact_root must be a nonempty path or None")
    for key in ("image_size", "max_train_slices_per_volume"):
        if c.get(key) is not None and (type(c[key]) is not int or c[key] < 1):
            raise ValueError(key + " must be a positive integer or None")
    shape, patch, grid, stride = geometry(c)
    if any(s % p for s, p in zip(shape, patch)) or patch[1:] != (16, 16) or shape[1] != shape[2]:
        raise ValueError("Use square spatial inputs divisible by 16 and depth divisible by token depth")
    if min(grid[1:]) < 2 or type(stride) is not int or not 0 < stride <= shape[0] or stride % patch[0]:
        raise ValueError("Window stride must cover all slices and align with the global token grid")
    if branch == "video":
        depth = c["inference_window_size"]
        step = c["inference_window_stride"]
        if (type(depth) is not int or type(step) is not int or not 0 < step <= depth
                or depth % patch[0] or step % patch[0]):
            raise ValueError("Inference window size and stride must align with token depth, with 0 < stride <= size")
    for key in ("ssl_epochs", "batch_size", "mask_trials", "target_blocks",
                "min_context_tokens", "min_target_tokens", "predictor_dim", "predictor_depth",
                "predictor_heads", "eval_size", "nn_query_chunk_size", "nn_memory_chunk_size"):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(key + " must be a positive integer")
    slices = c.get("slices_per_step", SLICES_PER_STEP)
    if type(slices) is not int or slices != SLICES_PER_STEP:
        raise ValueError(f"slices_per_step must be {SLICES_PER_STEP}")
    if c["image_memory_device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("image_memory_device must be auto, cpu or cuda")
    stages = c.get("inference_stages", CONFIG["inference_stages"])
    if isinstance(stages, list):
        depth = PROFILE["depth"]
        supported = [depth // 4, depth // 2, 3 * depth // 4, depth]
        if (not stages or any(type(stage) is not int or stage not in supported for stage in stages)
                or stages != sorted(set(stages))):
            raise ValueError(f"inference_stages must be a nonempty, increasing subset of {supported}")
    elif stages not in ("all", "last"):
        raise ValueError("inference_stages must be all, last or a list of stage layers")
    for key in ("probe_windows", "context_warmup_epochs", "warmup_epochs", "crop_margin"):
        if type(c[key]) is not int or c[key] < 0:
            raise ValueError(key + " must be a nonnegative integer")
    for key in ("random_init", "inference_only", "multi_level_supervision", "context_supervision", "gradient_checkpointing",
                "retain_volume_embeddings", "require_cuda", "progress",
                "resource_logging"):
        if type(c[key]) is not bool:
            raise ValueError(key + " must be boolean")
    if not 0 < c["context_fraction"] < 0.5 or not 0 <= c["context_dropout"] < 1:
        raise ValueError("Invalid context fraction/dropout")
    if not 0 < c["target_spatial_scale"] < 1 or not 0 <= c["foreground_min_fraction"] < 1:
        raise ValueError("Invalid target scale/foreground fraction")
    if not 0 < c["ema_start"] <= c["ema_end"] <= 1 or not 0 < c["final_lr_fraction"] <= 1:
        raise ValueError("Invalid EMA/LR schedule")
    for key in ("encoder_learning_rate", "predictor_learning_rate", "gradient_clip_norm"):
        if not math.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(key + " must be positive and finite")
    if any(not math.isfinite(c[k]) or c[k] < 0 for k in ("weight_decay", "context_loss_weight")):
        raise ValueError("Loss weight/weight decay must be nonnegative")
    if c["precision"] not in ("auto", "float32", "float16", "bfloat16"):
        raise ValueError("Unknown precision")
    if c["predictor_dim"] % c["predictor_heads"] or c["predictor_dim"] % 6:
        raise ValueError("predictor_dim must divide heads and be divisible by 6 (3D sin/cos)")
    if len(c["mask_aspect"]) != 2 or not 0 < c["mask_aspect"][0] <= c["mask_aspect"][1] or not all(map(math.isfinite, c["mask_aspect"])):
        raise ValueError("Invalid mask aspect range")
    if type(c["seed"]) is not int or not 0 <= c["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")


def load_config(paths=(), overrides=None):
    """Layer flat JSON configuration files from left to right; reject unknown keys."""
    import copy
    import json
    config = copy.deepcopy(CONFIG)
    supplied = {}
    for value in [*(json.loads(Path(p).read_text()) for p in paths), overrides or {}]:
        if not isinstance(value, dict):
            raise ValueError("Configuration must be a JSON object")
        unknown = set(value) - CONFIG.keys() - {"windows_per_step"}
        if unknown:
            raise ValueError("Unknown/removed settings: " + str(sorted(unknown)))
        supplied.update(value)
    # Older saved configurations can still be loaded with the fixed slice budget.
    supplied.pop("windows_per_step", None)
    if supplied.get("dataset_name") in OCT_DATASETS:
        config["foreground_policy"] = "oct_retina"
    config.update(supplied)
    if config["branch"] is None or config["branch"] == "auto":
        config["branch"] = default_branch(config["dataset_name"])
    if supplied.get("batch_size") is None:
        config["batch_size"] = 64 if config["branch"] == "image" else 1
    validate_config(config)
    if config["branch"] == "image":
        if config["image_size"] is None:
            config["image_size"] = 240
        config["gradient_checkpointing"] = False
    return config

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
