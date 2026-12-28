"""training / losses: extracted from the reference liver experiment."""

from anomalyjepa.training.masking import context_distance_weights
from torch.nn import functional as F
import torch

def prediction_loss(predictions, teacher, foreground, view, grid, config, context_weight):
    target_pred, context_pred = predictions
    device = next(iter(target_pred.values())).device
    lookup = {int(token): i for i, token in enumerate(foreground)}
    target = view["target_indices"]
    context = view["context_indices"]
    ti = torch.tensor([lookup[i] for i in target], device=device)
    ci = torch.tensor([lookup[i] for i in context], device=device)
    distance = context_distance_weights(context, target, grid, device) if config["context_supervision"] else None
    targets, contexts = [], []
    for stage in target_pred:
        reference = F.layer_norm(teacher[stage].detach().float(), (teacher[stage].shape[-1],))
        error = torch.abs(target_pred[stage].float() - reference[:, ti]).mean(-1)[0]
        targets.append(error.mean())
        if config["context_supervision"]:
            error = torch.abs(context_pred[stage].float() - reference[:, ci]).mean(-1)[0]
            contexts.append((error * distance).mean())
    target_loss = torch.stack(targets).mean()
    context_loss = torch.stack(contexts).mean() if contexts else target_loss.new_zeros(())
    return target_loss + context_weight * context_loss, target_loss, context_loss

