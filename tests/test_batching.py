"""Check real forward batching against per-sample training and retrieval."""
import contextlib
import csv
import copy
import io
import importlib
import json
import os
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from anomalyjepa.artifacts import state_digest
from anomalyjepa.config import CONFIG, geometry, load_config, windows_per_optimizer_step
from anomalyjepa.data.batching import compatible_batches
from anomalyjepa.data.manifest import collect_records
from anomalyjepa.data.preprocessing import cache_volumes
from anomalyjepa.data.windows import inference_windows
from anomalyjepa.evaluation.evaluate import evaluate_volumes
from anomalyjepa.inference.embeddings import extract_volume, release_embeddings
from anomalyjepa.inference.memory import build_memory
from anomalyjepa.models.predictor import VolumePredictor
from anomalyjepa.models.encoders import NativeVideoEncoder
from anomalyjepa.runner import main
from anomalyjepa.training.losses import prediction_loss
from anomalyjepa.training.trainer import forward_view, forward_views, window_plan


class BatchEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.shape, self.patch, self.grid, _ = geometry(config)
        self.width, self.depth, self.stages = 24, 4, [1, 2, 3, 4]
        self.proj = nn.Conv3d(3, self.width, self.patch, stride=self.patch)
        self.block = nn.TransformerEncoderLayer(24, 4, 48, dropout=0., batch_first=True)
        self.batches = []

    def forward(self, images, indices, stages=None, padding_mask=None):
        self.batches.append((len(images), indices.detach().cpu().clone()))
        x = self.proj(images).flatten(2).transpose(1, 2)
        x = (x[:, indices] if indices.ndim == 1 else
             x.gather(1, indices[..., None].expand(-1, -1, x.shape[-1])))
        x = self.block(x, src_key_padding_mask=padding_mask)
        return {s: x + s for s in (self.stages if stages is None else stages)}


def fixture(root):
    records = []
    rng = np.random.default_rng(91)
    for i, (split, label) in enumerate((('train', 0), ('train', 0), ('train', 0),
                                      ('valid', 0), ('valid', 1),
                                      ('test', 0), ('test', 0), ('test', 1))):
        path = root / f'{i}.png'
        pixels = rng.integers(20, 160, (32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        if label:
            pixels[8:24, 8:24] = 240
            mask[8:24, 8:24] = 255
        Image.fromarray(pixels).save(path)
        mask_path = root / f'mask_{i}.png'
        Image.fromarray(mask).save(mask_path)
        records.append(dict(sample_id=str(i), image=str(path), mask=str(mask_path), split=split, label=label))
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(dict(records=records)))
    return load_config(overrides=dict(
        branch='image', dataset_name='BrainMRI', backbone='vjepa21_vitb16',
        dataset_adapter='manifest', manifest_path=str(manifest), foreground_policy='all', crop_policy='full',
        image_size=32, eval_size=16, require_cuda=False, progress=False,
        output_root=str(root / 'runs'), ssl_epochs=1,
        predictor_dim=24, predictor_depth=1, predictor_heads=4,
        min_context_tokens=1, min_target_tokens=1, probe_windows=0, gradient_checkpointing=False,
        nn_query_chunk_size=2, nn_memory_chunk_size=5, inference_stages='all'))


class BatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_batch_size_and_slices_per_step_validation(self):
        self.assertEqual(load_config()['batch_size'], 1)
        self.assertEqual(load_config(overrides=dict(batch_size=4))['batch_size'], 4)
        for value in (0, -1, True, 1.5, '4'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'batch_size'):
                load_config(overrides=dict(batch_size=value))
        for value in (None, 256, 512.0, '512'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'slices_per_step'):
                load_config(overrides=dict(slices_per_step=value))
        self.assertEqual(load_config(overrides=dict(slices_per_step=512))['slices_per_step'], 512)

    def test_video_windows_per_step_uses_slice_cap(self):
        for slice_cap, expected in ((None, 8), (64, 8), (16, 32), (30, 17), (1024, 1)):
            with self.subTest(slice_cap=slice_cap):
                config = load_config(overrides=dict(max_train_slices_per_volume=slice_cap))
                self.assertEqual(windows_per_optimizer_step(config), expected)

    def test_small_context_block_sizing_excludes_trailing_padding(self):
        config = load_config(overrides=dict(backbone='vjepa21_vitb16', image_size=240,
                                            max_train_slices_per_volume=128, context_dropout=0))
        counts = np.full((7, 15, 15), 256, dtype=np.int32)
        volumes = [dict(id=f'train_{i}', slices=[{} for _ in counts], slice_patch_counts=counts)
                   for i in range(2)]
        short_views, _ = window_plan(volumes, dict(config, max_train_slices_per_volume=8), epoch=0)
        padded_views, _ = window_plan(volumes, config, epoch=0)
        short, = [view for view in short_views if view['mode'] == 1]
        padded, = [view for view in padded_views if view['mode'] == 1]
        self.assertEqual(padded['context_indices'], short['context_indices'])
        self.assertEqual(padded['target_indices'], short['target_indices'])

    def test_bmad_plan_alternates_both_mask_modes(self):
        counts = np.full((4, 15, 15), 256, dtype=np.int32)
        volumes = [dict(id=f'train_{i}', slices=[{} for _ in counts], slice_patch_counts=counts)
                   for i in range(4)]
        config = load_config(overrides=dict(image_size=240, max_train_slices_per_volume=8))
        views, audit = window_plan(volumes, config, epoch=0)
        self.assertEqual([view['mode'] for view in views], [0, 1, 0, 1])
        self.assertEqual([row['mode'] for row in audit], [0, 1, 0, 1])

    def test_bmad_plan_partitions_only_foreground(self):
        config = load_config(overrides=dict(backbone='vjepa21_vitb16', image_size=240,
                                            max_train_slices_per_volume=8, context_dropout=.2))
        counts = np.zeros((4, 15, 15), np.int32)
        counts[:, 2:13, 2:13] = 256
        volumes = [dict(id=f'train_{i}', slices=[{} for _ in counts], slice_patch_counts=counts)
                   for i in range(2)]
        views, _ = window_plan(volumes, config, epoch=0)
        self.assertEqual(len(views), 2)
        for view in views:
            self.assertNotIn('encoder_context_indices', view)
            self.assertNotIn('teacher_indices', view)
            self.assertEqual(set(view['context_indices']) | set(view['target_indices']),
                             set(view['foreground_indices']))
            self.assertTrue(all(i < 2 * 15 * 15 for i in view['foreground_indices']))

    def test_context_loss_depends_on_distance_and_target_loss_is_unweighted(self):
        config = dict(CONFIG, context_supervision=True)
        view = dict(context_indices=[1, 8], target_indices=[0, 4])
        foreground = [0, 1, 4, 8]
        teacher = {1: torch.zeros(1, 4, 2)}
        predictions = ({1: torch.tensor([[[1., 1.], [3., 3.]]])},
                       {1: torch.tensor([[[2., 2.], [2., 2.]]])})
        # The second context token is sqrt(2) token units from the nearest target.
        expected_context = 1 + 2 ** (-0.25)
        total, target, context = prediction_loss(predictions, teacher, foreground, view, (1, 3, 3), config, .5)
        torch.testing.assert_close(context, torch.tensor(expected_context))
        torch.testing.assert_close(target, torch.tensor(2.))
        torch.testing.assert_close(total, torch.tensor(2 + .5 * expected_context))

    def test_inference_windows_use_actual_depth_and_align_the_tail(self):
        config = load_config(overrides=dict(backbone='vjepa21_vitb16', max_train_slices_per_volume=32,
                                            inference_window_size=128, inference_window_stride=64))
        for length, expected in ((29, [(0, 29)]), (128, [(0, 128)]), (129, [(0, 128), (2, 127)]),
                                 (250, [(0, 128), (64, 128), (122, 128)])):
            with self.subTest(length=length):
                self.assertEqual(list(inference_windows({'slices': [None] * length}, config)), expected)

    def test_only_final_online_encoder_is_evaluated_without_reloading(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            cfg = fixture(root)
            cfg.update(image_size=96, batch_size=2, ssl_epochs=2,
                       context_supervision=True, artifact_root=str(root / 'export'))
            trained = BatchEncoder(cfg)
            with (patch('anomalyjepa.runner.torch.load', side_effect=AssertionError('Checkpoint reload')),
                  patch('anomalyjepa.training.trainer.torch.save', wraps=torch.save) as save):
                run, result = main(cfg, trained)
            save.assert_called_once()
            self.assertEqual({p.name for p in run.glob('*.pt')}, {'final.pt'})
            self.assertEqual(set(result), {'online_epoch_002'})
            exported = root / 'export' / run.name
            self.assertEqual(set(json.loads((exported / 'metrics.json').read_text())), set(result))
            self.assertTrue((exported / 'final.pt').is_file())
            bank = json.loads((run / 'online_epoch_002' / 'memory' / 'memory.json').read_text())
            self.assertEqual(bank['encoder_sha256'], state_digest(trained))
            saved = torch.load(run / 'final.pt', map_location='cpu', weights_only=True)
            self.assertEqual(saved['completed_epochs'], 2)
            torch.testing.assert_close(trained.state_dict(), saved['online'], rtol=0, atol=0)

    def test_batched_loss_and_gradients_match_independent_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            config = fixture(Path(temp))
            config.update(context_supervision=True)
            volumes, _ = collect_records(config)
            cache_volumes(volumes, config, Path(temp) / 'pixels')
            views = [dict(volume_index=i, start=0, foreground_indices=[0, 1, 2, 3],
                          context_indices=context, target_indices=[j for j in range(4) if j not in context])
                     for i, context in enumerate(([0, 2], [1, 3], [0]))]
            views[0].update(foreground_indices=[0, 2, 3], target_indices=[3])
            views[1].update(foreground_indices=[0, 2, 3], target_indices=[0],
                            context_indices=[2, 3])
            torch.manual_seed(7)
            online = BatchEncoder(config)
            teacher = copy.deepcopy(online).eval().requires_grad_(False)
            predictor = VolumePredictor(online, config)
            twin, twin_predictor = copy.deepcopy(online), copy.deepcopy(predictor)
            sequential = [forward_view(online, teacher, predictor, volumes, view, config,
                                       torch.device('cpu'), 'float32', .5) for view in views]
            expected = tuple(torch.stack(values).mean() for values in zip(*sequential))
            expected[0].backward()
            batches = list(compatible_batches(views, 2, lambda v: (len(v['context_indices']), len(v['target_indices']))))
            self.assertEqual([len(group) for group in batches], [2, 1])
            predictor_inputs = []
            twin_predictor.register_forward_pre_hook(lambda _, args: predictor_inputs.append(args[1].tolist()))
            parts = [forward_views(twin, teacher, twin_predictor, volumes, group, config,
                                   torch.device('cpu'), 'float32', .5) for group in batches]
            self.assertEqual(predictor_inputs[0], [[0, 2], [2, 3]])
            actual = tuple(sum(values[j] * len(group) / len(views) for group, values in zip(batches, parts))
                           for j in range(3))
            actual[0].backward()
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
            for a, b in zip(list(twin.parameters()) + list(twin_predictor.parameters()),
                            list(online.parameters()) + list(predictor.parameters())):
                torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6)
            self.assertTrue(any(n == 2 and indices.ndim == 2 for n, indices in twin.batches))
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_predictor_ignores_padding_and_backpropagates_through_context(self):
        torch.manual_seed(7)
        config = load_config(overrides=dict(predictor_dim=24, predictor_heads=4, predictor_depth=2))
        encoder = SimpleNamespace(grid=(1, 2, 3), stages=[1], depth=1, width=24)
        predictor = VolumePredictor(encoder, config)
        features = torch.randn(1, 3, 24, requires_grad=True)
        context = torch.tensor([[0, 1, 2]])
        target = torch.tensor([[3, 4, 5]])
        padding = torch.tensor([[False, False, True]])

        targets, contexts = predictor({1: features}, context, target, padding, padding)
        expected_targets, expected_contexts = predictor(
            {1: features[:, :2]}, context[0, :2], target[0, :2])
        torch.testing.assert_close(targets[1][:, :2], expected_targets[1])
        torch.testing.assert_close(contexts[1][:, :2], expected_contexts[1])

        targets[1][:, :2].square().mean().backward()
        self.assertGreater(features.grad[:, :2].abs().sum().item(), 0)
        torch.testing.assert_close(features.grad[:, 2], torch.zeros_like(features.grad[:, 2]))
        self.assertIsNotNone(predictor.mask_token.grad)

    def test_training_accumulates_batches_and_updates_for_partial_steps(self):
        def plan_with_partial_step(volumes, config, epoch):
            views, audit = window_plan(volumes, config, epoch)
            if epoch > 0:
                views = [views[index % len(views)] for index in range(513)]
            return views, audit

        with tempfile.TemporaryDirectory() as temp:
            config = fixture(Path(temp))
            encoder = BatchEncoder(config)
            with (contextlib.redirect_stdout(io.StringIO()),
                  patch('anomalyjepa.training.trainer.window_plan', side_effect=plan_with_partial_step)):
                run, _ = main(config, encoder)
            self.assertEqual([n for n, _ in encoder.batches[:9]], [64] * 8 + [1])
            summary = json.loads((run / 'training_summary.json').read_text())
            self.assertEqual(summary['slices_per_step'], 512)
            self.assertEqual(summary['successful_updates'], 2)
            with (run / 'training_steps.csv').open() as stream:
                steps = list(csv.DictReader(stream))
            self.assertEqual([int(step['windows']) for step in steps], [512, 1])
            self.assertEqual(json.loads((run / 'training_history.json').read_text())[0]['windows'], 513)

    def test_batched_memory_and_query_maps_match_with_partial_batches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fixture(root)
            train, query = collect_records(config)
            cache_volumes(train + query, config, root / 'pixels')
            encoder = BatchEncoder(config).eval().requires_grad_(False)
            outputs = []
            for size in (1, 2):
                cfg = dict(config, batch_size=size)
                encoder.batches.clear()
                bank_dir, eval_dir = root / f'bank_{size}', root / f'eval_{size}'
                banks, _ = build_memory(encoder, train, cfg, torch.device('cpu'), bank_dir)
                memory_batches = [n for n, _ in encoder.batches]
                encoder.batches.clear()
                metrics = evaluate_volumes(encoder, banks, query, cfg, torch.device('cpu'), eval_dir)
                if size == 2:
                    self.assertEqual(memory_batches, [2, 1])
                    self.assertEqual([n for n, _ in encoder.batches], [2, 1])
                outputs.append((banks, metrics))
            np.testing.assert_array_equal(np.load(root / 'bank_1/bank_index.npy'),
                                          np.load(root / 'bank_2/bank_index.npy'))
            for stage in encoder.stages:
                np.testing.assert_allclose(outputs[0][0][stage], outputs[1][0][stage], rtol=1e-5, atol=1e-6)
            self.assertEqual(outputs[0][1]['test']['image_auc'], outputs[1][1]['test']['image_auc'])
            self.assertAlmostEqual(outputs[0][1]['test']['pixel_auc'], outputs[1][1]['test']['pixel_auc'], places=5)
            for volume in query:
                if volume['slices'][0]['split'] != 'test':
                    continue
                for name in ('patch_distances.npy', 'scores.npy'):
                    np.testing.assert_allclose(np.load(root / 'eval_1' / volume['id'] / name),
                                               np.load(root / 'eval_2' / volume['id'] / name), rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(np.load(root / 'eval_1' / volume['id'] / 'nearest_indices.npy'),
                                              np.load(root / 'eval_2' / volume['id'] / 'nearest_indices.npy'))

    def test_video_batches_preserve_overlap_and_variable_foreground(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = dict(CONFIG, max_train_slices_per_volume=4, image_size=32, inference_stages='all',
                          inference_window_size=4, inference_window_stride=2,
                          require_cuda=False, progress=False, foreground_policy='nonzero', retain_volume_embeddings=True)
            rgb = np.random.default_rng(2).integers(1, 200, (8, 32, 32, 3), dtype=np.uint8)
            rgb[2:4, :16, :16] = 0
            path = root / 'volume.npy'
            np.save(path, rgb)
            counts = (rgb != 0).any(-1).reshape(8, 2, 16, 2, 16).sum((2, 4))
            volume = dict(id='video', slices=[{}] * len(rgb), cache_path=str(path), slice_patch_counts=counts)
            encoder = BatchEncoder(config).eval().requires_grad_(False)
            values = []
            for size in (1, 3):
                features, foreground = extract_volume(encoder, volume, dict(config, batch_size=size),
                                                      torch.device('cpu'), root / str(size))
                values.append(({s: np.array(x) for s, x in features.items()}, foreground))
                release_embeddings(features, root / str(size), config)
            np.testing.assert_array_equal(values[0][1], values[1][1])
            np.testing.assert_array_equal(np.load(root / '1/overlap_counts.npy'), np.load(root / '3/overlap_counts.npy'))
            for stage in encoder.stages:
                np.testing.assert_allclose(values[0][0][stage], values[1][0][stage], rtol=1e-5, atol=1e-6)
            self.assertTrue(any(n > 1 for n, _ in encoder.batches))
            self.assertEqual({indices.shape[-1] for _, indices in encoder.batches}, {7, 8})
            self.assertFalse(values[0][1][1, 0, 0])
            self.assertFalse(values[0][0][encoder.depth][1, 0, 0].any())


class NativeBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def check_encoder(self, encoder, pixels, indices):
        encoder.train()
        twin = copy.deepcopy(encoder)
        features = encoder(pixels, indices)
        expected = [twin(pixels[i:i+1], indices[i]) for i in range(len(pixels))]
        sequential = {s: torch.cat([value[s] for value in expected]) for s in features}
        for stage in features:
            torch.testing.assert_close(features[stage], sequential[stage], rtol=1e-4, atol=2e-6)
        sum(value.square().mean() for value in features.values()).backward()
        sum(value.square().mean() for value in sequential.values()).backward()
        for a, b in zip(encoder.parameters(), twin.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=2e-3, atol=2e-5)

    @unittest.skipUnless(os.environ.get('VJEPA_TEST_REPO'), 'Set VJEPA_TEST_REPO')
    def test_native_image_and_video_batches_with_per_example_indices(self):
        sys.path.insert(0, os.environ['VJEPA_TEST_REPO'])
        try:
            module = importlib.import_module('app.vjepa_2_1.models.vision_transformer')
            for branch in ('image', 'video'):
                with self.subTest(branch=branch):
                    config = dict(CONFIG, branch=branch, max_train_slices_per_volume=4,
                                  image_size=32, gradient_checkpointing=True)
                    backbone = module.VisionTransformer(
                        img_size=32, patch_size=16, num_frames=4, tubelet_size=2, embed_dim=48,
                        depth=12, num_heads=3, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)
                    encoder = NativeVideoEncoder(backbone, config)
                    self.assertEqual(encoder.backbone.use_activation_checkpointing, branch != 'image')
                    indices = torch.tensor([[0, 2, 3], [1, 2, 3]])
                    pixels = torch.randn(2, 3, 1 if branch == 'image' else 4, 32, 32)
                    self.check_encoder(encoder, pixels, indices)
                    if branch == 'video':
                        encoder.eval()
                        with torch.inference_mode():
                            for frames in (1, 3, 128):
                                clip = torch.randn(1, 3, frames, 32, 32)
                                tokens = torch.arange(((frames + 1) // 2) * 4)
                                result = encoder(clip, tokens)
                                self.assertEqual(result[encoder.depth].shape, (1, len(tokens), encoder.width))
        finally:
            sys.path.pop(0)

if __name__ == '__main__':
    unittest.main()
