"""training / precision: extracted from the reference liver experiment."""

from contextlib import nullcontext
import torch

def precision_for(config, device):
    name = config["precision"]
    if name == "auto":
        name = ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if device.type == "cuda" else "float32"
    if device.type != "cuda" and name != "float32":
        raise ValueError("CPU verification requires float32 precision")
    return name


def autocast(device, precision):
    return (nullcontext() if precision == "float32" else
            torch.autocast(device_type=device.type, dtype=getattr(torch, precision)))

