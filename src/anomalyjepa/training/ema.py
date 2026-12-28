"""training / ema: extracted from the reference liver experiment."""

import torch

@torch.no_grad()
def update_ema(teacher, online, momentum):
    source = dict(online.named_parameters())
    for name, p in teacher.named_parameters():
        p.lerp_(source[name], 1 - momentum)
    for name, value in teacher.named_buffers():
        value.copy_(dict(online.named_buffers())[name])

