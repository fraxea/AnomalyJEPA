"""Direct native-image preprocessing and frozen checkpoint experiments."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from anomalyjepa.config import CONFIG, geometry, load_config
from anomalyjepa.data.preprocessing import preprocess_volume, read_rgb
from anomalyjepa.evaluation.restoration import aligned_lesion_mask, restore_slice_map
from anomalyjepa.runner import main
from anomalyjepa.setup_assets import DATASET_FOLDERS, dataset_config

from test_branches_and_assets import release


class TinyImageEncoder(nn.Module):
    def __init__(self, config, *, width=24, depth=4):
        super().__init__()
        self.shape, self.patch, self.grid, _ = geometry(config)
        self.width, self.depth = width, depth
        self.stages = [depth // 4, depth // 2, 3 * depth // 4, depth]
        self.proj = nn.Conv3d(3, self.width, self.patch, stride=self.patch)

    def forward(self, images, indices, stages=None):
        x = self.proj(images).flatten(2).transpose(1, 2)[:, indices]
        return {stage: x + stage for stage in (self.stages if stages is None else stages)}


class ImageProtocolTests(unittest.TestCase):
    def test_video_uses_native_slice_pixels_and_coordinates(self):
        config = load_config(overrides=dict(image_size=240, crop_policy="full", eval_size=48))
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "slice.png"
            rgb = rng.integers(0, 256, (240, 240, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(path)
            item = {"slices": [{"image": str(path)}]}
            frames, _, box = preprocess_volume(item, config)
            np.testing.assert_array_equal(frames[0], rgb)
            self.assertEqual(box, [0, 0, 240, 240])

            rgb = np.zeros((48, 80, 3), dtype=np.uint8)
            rgb[8:24, 40:56] = 100
            Image.fromarray(rgb).save(path)
            item = {"slices": [{"image": str(path)}]}
            frames, _, box = preprocess_volume(item, dict(config, image_size=32, crop_policy="foreground_union"))
            self.assertEqual(item["source_shape"], [48, 80])
            self.assertEqual(box, [0, 32, 32, 64])
            np.testing.assert_array_equal(frames[0], rgb[:32, 32:64])
            restored = restore_slice_map(np.ones((2, 2)), box, config, item["source_shape"])
            self.assertEqual(restored[12, 24], 1)
            self.assertEqual(restored[12, 0], 0)
            self.assertEqual(restored[47, 24], 0)
            aligned = aligned_lesion_mask({"mask": str(path), "label": 1}, box, item["source_shape"], (32, 32))
            np.testing.assert_array_equal(aligned, frames[0, ..., 0] > 0)

    def test_resc_detects_foreground_on_the_full_resized_scan(self):
        config = load_config(overrides=dict(dataset_name='RESC', branch='image',
                                            dataset_adapter='images', crop_policy='full'))
        image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (1024, 512), dtype=np.uint8))
        foreground = np.zeros((240, 240), dtype=bool)
        foreground[64:128] = True
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'scan.png'
            image.save(path)
            item = dict(slices=[dict(image=str(path))])
            with patch('anomalyjepa.data.preprocessing.retinal_foreground', return_value=foreground) as detect:
                crops, counts, box = preprocess_volume(item, config)
            self.assertEqual(detect.call_count, 1)
            self.assertEqual(box, [0, 0, 1024, 512])
            expected = image.convert('RGB').resize((240, 240), Image.Resampling.BICUBIC)
            np.testing.assert_array_equal(detect.call_args.args[0], np.asarray(expected))
            np.testing.assert_array_equal(crops[0], np.asarray(expected))
            expected_counts = np.zeros((1, 15, 15), dtype=np.int32)
            expected_counts[:, 4:8] = 256
            np.testing.assert_array_equal(counts, expected_counts)

    def test_retina_square_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "crop_policy must be foreground_union or full"):
            load_config(overrides={"crop_policy": "retina_square"})

    def test_all_image_datasets_use_240(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for dataset in DATASET_FOLDERS:
                with self.subTest(dataset=dataset):
                    release(root, dataset)
                    config = load_config(overrides=dataset_config(dataset, 'image', root, None))
                    self.assertEqual(geometry(config)[:3], ((1, 240, 240), (1, 16, 16), (1, 15, 15)))
        for overrides in (dict(image_size=241), dict(image_size=True), dict(inference_only='true')):
            with self.assertRaises(ValueError):
                load_config(overrides=dict(branch='image', backbone='vjepa21_vitb16', **overrides))

    def test_native_sizes_resize_directly_and_240_pixels_are_unchanged(self):
        config = dict(CONFIG, branch='image', backbone='vjepa21_vitb16',
                      crop_policy='full', foreground_policy='all')
        with tempfile.TemporaryDirectory() as temp:
            for size in (240, 256, 1024):
                with self.subTest(size=size):
                    gray = np.random.default_rng(size).integers(0, 256, (size, size), dtype=np.uint8)
                    path = Path(temp) / f'{size}.png'
                    Image.fromarray(gray).save(path)
                    item = dict(slices=[dict(image=str(path))])
                    native, _ = read_rgb(item['slices'][0])
                    self.assertEqual(native.shape, (size, size, 3))
                    crops, counts, box = preprocess_volume(item, config)
                    expected = Image.fromarray(gray).convert('RGB')
                    if size != 240:
                        expected = expected.resize((240, 240), Image.Resampling.BICUBIC)
                    np.testing.assert_array_equal(crops[0], np.array(expected))
                    np.testing.assert_array_equal(counts, np.full((1, 15, 15), 256))
                    self.assertEqual(box, [0, 0, size, size])
                    self.assertEqual(item['source_shape'], [size, size])

    def test_native_crop_restores_to_correct_image_coordinates(self):
        config = dict(CONFIG, branch='image', backbone='vjepa21_vitb16', crop_margin=0)
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[120:360, 200:440] = 100
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'liver.png'
            Image.fromarray(rgb).save(path)
            item = dict(slices=[dict(image=str(path))])
            crops, counts, box = preprocess_volume(item, config)
            self.assertEqual(box, [120, 200, 360, 440])
            self.assertEqual(item['source_shape'], [480, 640])
            self.assertTrue((crops == 100).all())
            restored = restore_slice_map(np.ones((15, 15)), box, config, item['source_shape'])
            self.assertEqual(restored.shape, (240, 240))
            self.assertAlmostEqual(float(restored[120, 120]), 1.)
            self.assertEqual(float(restored[10, 10]), 0.)
            full = restore_slice_map(np.ones((15, 15)), [0, 0, 480, 640], config, [480, 640])
            np.testing.assert_array_equal(full, np.ones((240, 240)))

    def test_inference_only_skips_training_preserves_weights_and_exports_reports(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = []
            for index, (split, label) in enumerate((('train', 0), ('valid', 0), ('valid', 1),
                                                     ('test', 0), ('test', 1))):
                path = root / f'image_{index}.png'
                pixels = np.full((40, 48, 3), 80 + label * 120, dtype=np.uint8)
                if split != 'valid':
                    Image.fromarray(pixels).save(path)
                records.append(dict(sample_id=str(index), image=str(path), split=split, label=label))
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(records=records)))
            config = load_config(overrides=dict(
                branch='image', dataset_name='OCT2017', backbone='vjepa21_vitb16',
                dataset_adapter='manifest', manifest_path=str(manifest),
                foreground_policy='all', crop_policy='full', pixel_metrics=False,
                image_size=32, eval_size=16, require_cuda=False, progress=False,
                output_root=str(root / 'scratch'), artifact_root=str(root / 'persistent'),
                inference_only=True))
            encoder = TinyImageEncoder(config)
            before = {k: v.clone() for k, v in encoder.state_dict().items()}
            with patch('anomalyjepa.runner.train_vjepa', side_effect=AssertionError('Training was called')) as train:
                with patch('anomalyjepa.runner.load_encoder', return_value=encoder) as load:
                    with contextlib.redirect_stdout(io.StringIO()):
                        run, metrics = main(config)
            train.assert_not_called()
            load.assert_called_once()
            self.assertEqual(list(metrics), ['frozen'])
            for key, value in encoder.state_dict().items():
                torch.testing.assert_close(value, before[key], rtol=0, atol=0)
            self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))
            self.assertFalse(encoder.training)
            self.assertFalse(list(run.glob('*.pt')))
            self.assertFalse((run / 'training_history.csv').exists())
            self.assertTrue((run / 'frozen/memory/memory.json').is_file())
            self.assertIsNotNone(metrics['frozen']['test']['image_auc'])
            self.assertNotIn('valid', metrics['frozen'])
            self.assertNotIn('combined', metrics['frozen'])
            evaluation = json.loads((run / 'evaluation_manifest.json').read_text())
            self.assertEqual(len(evaluation), 2)
            self.assertTrue(all(v['slices'][0]['split'] == 'test' for v in evaluation))
            summary = json.loads((run / 'run_summary.json').read_text())
            self.assertTrue(summary['inference_only'])
            self.assertIsNone(summary['training'])
            exported = root / 'persistent' / run.name
            self.assertEqual({p.name for p in exported.iterdir()},
                             {'config.json', 'protocol.json', 'encoder.json', 'metrics.json', 'run_summary.json'})


if __name__ == '__main__':
    unittest.main()
