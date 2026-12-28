"""Synthetic LiverCT data and an encoder for CPU protocol tests."""

import numpy as np
from PIL import Image
from torch import nn

from anomalyjepa.config import geometry, load_config
from anomalyjepa.models.encoders import complete_tubelet


class TinyEncoder(nn.Module):
    """Real trainable 3D attention fixture for complete CPU experiments."""
    def __init__(self, config):
        super().__init__()
        self.shape, self.patch, self.grid, _ = geometry(config)
        self.width, self.depth, self.stages = 24, 4, [1, 2, 3, 4]
        self.patch_embed = nn.Conv3d(3, 24, self.patch, stride=self.patch)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(24, 4, 48, dropout=0., batch_first=True)
                                    for _ in self.stages])
        self.info = dict(test_fixture=True)

    def forward(self, images, indices, stages=None):
        images = complete_tubelet(images, self.patch[0])
        x = self.patch_embed(images).flatten(2).transpose(1, 2)[:, indices]
        values = {}
        for s, block in enumerate(self.blocks, 1):
            x = block(x)
            if stages is None or s in stages:
                values[s] = x
        return values


def video_fixture(root):
    for volume in (1, 2):
        for z in range(6):
            path = root / "trainroot/train/good" / f"img{volume:04d}_{z+98}_segmentation.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            rgb = np.zeros((32, 32, 3), np.uint8)
            rgb[2:29, 2:29] = 70 + z * 4 + volume
            Image.fromarray(rgb).save(path)
    # One volume is deliberately distributed across split AND class folders.
    for z in range(6):
        split = "valid" if z in (1, 4) else "test"
        label = z % 2
        folder = root / "Liver_AD" / split / ("Ungood" if label else "good")
        (folder / "img").mkdir(parents=True, exist_ok=True)
        (folder / "anomaly_mask").mkdir(exist_ok=True)
        rgb = np.zeros((32, 32, 3), np.uint8)
        rgb[2:29, 2:29] = 72 + z * 4
        target = np.zeros((32, 32), np.uint8)
        if label:
            rgb[10:20, 12:23] = 230
            target[10:20, 12:23] = 255
        name = f"1_{z+98}_segmentation.png"
        Image.fromarray(rgb).save(folder / "img" / name)
        Image.fromarray(target).save(folder / "anomaly_mask" / name)
    for split in ("valid", "test"):
        for group in ("good", "Ungood"):
            (root / "Liver_AD" / split / group / "img").mkdir(parents=True, exist_ok=True)
    return load_config(overrides=dict(
        branch="video", dataset_name="LiverCT", dataset_adapter="liver",
        image_size=32, max_train_slices_per_volume=4, inference_stages="all",
        predictor_dim=24, predictor_depth=1, predictor_heads=4,
        min_context_tokens=1, min_target_tokens=1, require_cuda=False, progress=False,
        ssl_epochs=2, probe_windows=1, eval_size=16,
        nn_query_chunk_size=2, nn_memory_chunk_size=3,
        input_root=str(root), train_data_root="trainroot", data_root="Liver_AD",
        output_root=str(root / "runs"),
    ))

