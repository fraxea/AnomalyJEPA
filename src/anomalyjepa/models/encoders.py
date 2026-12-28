"""models / encoders: extracted from the reference liver experiment."""

from anomalyjepa.artifacts import sha256_file
from anomalyjepa.artifacts import state_digest
from anomalyjepa.config import BACKBONE, PROFILE
from anomalyjepa.config import geometry
from anomalyjepa.config import resolve
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import importlib
import sys
import torch


def complete_tubelet(images, patch_depth):
    """Repeat the last frame only as needed by a strided video tokenizer."""
    missing = -images.shape[2] % patch_depth
    if missing:
        tail = images[:, :, -1:].expand(-1, -1, missing, -1, -1)
        images = torch.cat((images, tail), dim=2)
    return images


class NativeVideoEncoder(nn.Module):
    def __init__(self, backbone, config):
        super().__init__()
        self.backbone = backbone.float()
        self.shape, self.patch, self.grid, _ = geometry(config)
        self.width, self.depth = backbone.embed_dim, len(backbone.blocks)
        self.stages = [self.depth // 4, self.depth // 2, 3 * self.depth // 4, self.depth]
        self.branch = config.get("branch", "video")
        backbone.use_activation_checkpointing = config["gradient_checkpointing"] and self.branch != "image"
        if self.branch == "image" and backbone.patch_embed_img is None:
            raise ValueError("Image branch requires the V-JEPA 2.1 image tokenizer")
        inactive = (("patch_embed.", "video_mod_embed") if self.branch == "image"
                    else ("patch_embed_img.", "img_mod_embed"))
        for name, p in backbone.named_parameters():
            p.requires_grad_(not name.startswith(inactive))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images, indices, stages=None, padding_mask=None):
        stages = self.stages if stages is None else stages
        if self.branch == "image" and (images.ndim != 5 or images.shape[2] != 1):
            raise ValueError("Image branch expects [B, C, 1, H, W]")
        if self.branch == "video":
            images = complete_tubelet(images, self.patch[0])
        masks = indices[None].expand(len(images), -1) if indices.ndim == 1 else indices
        if masks.ndim != 2 or masks.shape[0] != len(images):
            raise ValueError("Token indices must be shared [N] or per-example [B, N]")
        if padding_mask is not None:
            return self.padded_forward(images, masks, padding_mask, stages)
        self.backbone.out_layers = [s - 1 for s in stages]
        values = self.backbone(images, masks=masks)
        # V-JEPA 2.1 already normalizes intermediate outputs. Applying
        # norm a second time changes learned affine transforms after fine-tuning.
        return dict(zip(stages, values))

    def padded_forward(self, images, indices, padding, stages):
        """Apply dense RoPE with masked attention for padded token batches."""
        b = self.backbone
        image_mode = self.branch == "image"
        x = b.patch_embed_img(images) if image_mode else b.patch_embed(images)
        if b.modality_embedding:
            x = x + (b.img_mod_embed if image_mode else b.video_mod_embed)
        x = x.gather(1, indices[..., None].expand(-1, -1, x.shape[-1]))
        allowed = (~padding)[:, None, None, :]
        outputs = {}
        for stage, block in enumerate(b.blocks, 1):
            if b.use_activation_checkpointing and torch.is_grad_enabled():
                x = checkpoint(self.explicit_rope_block, block, x, indices, allowed, use_reentrant=False)
            else:
                x = self.explicit_rope_block(block, x, indices, allowed)
            if stage in stages:
                outputs[stage] = b.norms_block[b.hierarchical_layers.index(stage - 1)](x)
        return outputs

    def explicit_rope_block(self, block, x, indices, allowed):
        attn = block.attn
        rotate = importlib.import_module(type(attn).__module__).rotate_queries_or_keys
        qkv = attn.qkv(block.norm1(x)).unflatten(-1, (3, attn.num_heads, -1)).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        _, height, width = self.grid
        t, h, w = attn.separate_positions(indices[:, None], height, width)
        if attn.interpolate_rope:
            h = h * (attn.pretrained_grid_size - 1) / (height - 1)
            w = w * (attn.pretrained_grid_size - 1) / (width - 1)
        qs, ks, first = [], [], 0
        for channels, pos in zip((attn.d_dim, attn.h_dim, attn.w_dim), (t, h, w)):
            kwargs = dict(pos=pos, n_registers=attn.n_registers, has_cls_first=attn.has_cls_first)
            qs.append(rotate(q[..., first:first+channels], **kwargs))
            ks.append(rotate(k[..., first:first+channels], **kwargs))
            first += channels
        if first < q.shape[-1]:
            qs.append(q[..., first:])
            ks.append(k[..., first:])
        value = F.scaled_dot_product_attention(torch.cat(qs, -1), torch.cat(ks, -1), v,
                                               attn_mask=allowed, dropout_p=0.)
        value = value.transpose(1, 2).reshape(len(x), x.shape[1], -1)
        x = x + block.drop_path(attn.proj_drop(attn.proj(value)))
        return x + block.drop_path(block.mlp(block.norm2(x)))


def load_encoder(config):
    repo = resolve(config, "vjepa_repo").resolve()
    if not (repo / "src").is_dir():
        raise FileNotFoundError("Attach official facebookresearch/vjepa2 repository: " + str(repo))
    existing = sys.modules.get("src")
    if existing and getattr(existing, "__file__", None) and not Path(existing.__file__).is_relative_to(repo):
        raise RuntimeError("Another 'src' package is loaded. Restart the notebook before using V-JEPA.")
    sys.path.insert(0, str(repo))
    try:
        module = importlib.import_module("app.vjepa_2_1.models.vision_transformer")
        shape, _, _, _ = geometry(config)
        frames = PROFILE["shape"][0] if config.get("branch", "video") == "image" else shape[0]
        kwargs = dict(img_size=shape[1], patch_size=16, num_frames=frames,
                      tubelet_size=2, use_sdpa=True, use_rope=True)
        kwargs.update(img_temporal_dim_size=1, interpolate_rope=True)
        backbone = module.vit_base(**kwargs)
    finally:
        sys.path.pop(0)
    if not config["random_init"] and not config["vjepa_weights"]:
        raise ValueError("Set vjepa_weights to the attached " + PROFILE["filename"])
    weights = resolve(config, "vjepa_weights") if not config["random_init"] else None
    if weights is not None:
        payload = torch.load(weights, map_location="cpu", weights_only=True)
        state = payload["ema_encoder"]
        cleaned = {}
        for key, value in state.items():
            while key.startswith(("module.", "backbone.")):
                key = key.split(".", 1)[1]
            cleaned[key] = value
        backbone.load_state_dict(cleaned, strict=True)
        del payload, state, cleaned
    if len(backbone.blocks) != PROFILE["depth"] or backbone.embed_dim != PROFILE["width"]:
        raise ValueError("Checkpoint architecture does not match profile")
    encoder = NativeVideoEncoder(backbone, config)
    encoder.info = dict(profile=BACKBONE, branch=config.get("branch", "video"), shape=list(encoder.shape), patch=list(encoder.patch),
                        weights_sha256=sha256_file(weights) if weights else None,
                        initialization="random" if weights is None else "pretrained",
                        repository=str(repo), initial_state_sha256=state_digest(encoder))
    return encoder

