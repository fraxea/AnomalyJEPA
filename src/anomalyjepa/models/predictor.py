"""models / predictor: extracted from the reference liver experiment."""

from anomalyjepa.data.windows import token_coordinates
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import torch

def positions_3d(grid, width):
    if width % 6:
        raise ValueError("3D sin/cos dimension must be divisible by 6")
    coords = torch.tensor(token_coordinates(grid), dtype=torch.float32)
    freq = 10000 ** (-torch.arange(width // 6, dtype=torch.float32, device=coords.device) / (width // 6))
    angles = coords[..., None] * freq
    return torch.cat((angles.sin(), angles.cos()), -1).flatten(1)


class VolumePredictor(nn.Module):
    """Joint fused-level predictor, with distinct target/context output projections.

    This follows the 2.1 multi-level structure. The smaller adaptation trunk uses
    absolute 3D sin/cos positions and PyTorch SDPA rather than copying its large
    pretrained video predictor. There is no shared/per-layer predictor toggle.
    """
    def __init__(self, encoder, config):
        super().__init__()
        self.stages = encoder.stages if config["multi_level_supervision"] else [encoder.depth]
        self.context_supervision = config["context_supervision"]
        self.checkpoint_blocks = config["gradient_checkpointing"] and config.get("branch", "video") != "image"
        dim = config["predictor_dim"]
        self.fuse = nn.Sequential(nn.Linear(encoder.width * len(self.stages), encoder.width), nn.GELU(),
                                  nn.Linear(encoder.width, dim))
        self.register_buffer("positions", positions_3d(encoder.grid, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            dim, config["predictor_heads"], dim_feedforward=4 * dim, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True) for _ in range(config["predictor_depth"])])
        self.norm = nn.LayerNorm(dim)
        self.target_heads = nn.ModuleDict({str(s): nn.Linear(dim, encoder.width) for s in self.stages})
        self.context_heads = (nn.ModuleDict({str(s): nn.Linear(dim, encoder.width) for s in self.stages})
                              if self.context_supervision else None)

    def forward(self, features, context, target, context_padding=None, target_padding=None):
        fused = self.fuse(torch.cat([F.layer_norm(features[s], (features[s].shape[-1],)) for s in self.stages], -1))
        visible = fused + self.positions[context]
        query = self.mask_token + self.positions[target]
        x = torch.cat((visible, query.expand(len(visible), -1, -1)), 1)
        padding = None
        if context_padding is not None or target_padding is not None:
            cp = (context_padding if context_padding is not None else
                  torch.zeros((len(x), context.shape[-1]), dtype=torch.bool, device=x.device))
            tp = (target_padding if target_padding is not None else
                  torch.zeros((len(x), target.shape[-1]), dtype=torch.bool, device=x.device))
            padding = torch.cat((cp, tp), 1)
        for block in self.blocks:
            if padding is None and self.checkpoint_blocks and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x, src_key_padding_mask=padding)
        x = self.norm(x)
        split = context.shape[-1]
        targets = {s: self.target_heads[str(s)](x[:, split:]) for s in self.stages}
        contexts = ({s: self.context_heads[str(s)](x[:, :split]) for s in self.stages}
                    if self.context_supervision else {})
        return targets, contexts

