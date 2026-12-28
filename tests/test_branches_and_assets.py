"""Image/video routing, current release layouts, and compact persistent exports."""
import contextlib
import copy
import csv
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from anomalyjepa.config import CONFIG, PROFILE, geometry, load_config
from anomalyjepa.data.adapters.images import collect_records as collect_images
from anomalyjepa.data.adapters.liver import collect_records as collect_liver
from anomalyjepa.data.manifest import collect_records, read_manifest
from anomalyjepa.data.preprocessing import cache_volumes
from anomalyjepa.data.windows import tubelet_layout, window_counts, window_pixels
from anomalyjepa.exports import REPORT_FILES, export_results
from anomalyjepa.models.encoders import NativeVideoEncoder, load_encoder
from anomalyjepa.runner import main
from anomalyjepa.setup_assets import DATASET_FOLDERS, dataset_config, select_branch


def release(root, dataset, names_by_group=None):
    """Mirror all six documented layouts; duplicate basenames across classes."""
    folder = root / DATASET_FOLDERS[dataset]
    for split in ('train', 'val', 'test'):
        for label in ([0] if split == 'train' else [0, 1]):
            group = folder / split / ('ungood' if label else 'good')
            images = group if split == 'train' else group / 'img'
            images.mkdir(parents=True)
            names = (names_by_group[split, label] if names_by_group is not None else
                     ['4105.png', '4106.png'] if split == 'train' else ['001_80.png'])
            for name in names:
                rgb = np.full((32, 32, 3), 80, np.uint8)
                mask = np.zeros((32, 32), np.uint8)
                if label:
                    rgb[8:24, 8:24] = 220
                    mask[8:24, 8:24] = 255
                Image.fromarray(rgb).save(images / name)
                if label and dataset in ('LiverCT', 'BrainMRI', 'RESC'):
                    (group / 'label').mkdir(exist_ok=True)
                    Image.fromarray(mask).save(group / 'label' / name)
    return folder


class BranchDataTests(unittest.TestCase):
    def test_video_window_overrides_use_dense_rope(self):
        config = load_config(overrides=dict(dataset_name='BrainMRI', dataset_adapter='images',
                                            max_train_slices_per_volume=32, image_size=240))
        self.assertEqual(config['video_rope'], 'dense')
        self.assertEqual(geometry(config), ((32, 240, 240), (2, 16, 16), (16, 15, 15), 16))
        self.assertEqual(geometry(load_config())[0], (64, 384, 384))

    def test_all_release_layouts_and_default_branches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for dataset in DATASET_FOLDERS:
                with self.subTest(dataset=dataset):
                    release(root, dataset)
                    branch = select_branch(dataset, 'auto')
                    self.assertEqual(branch, 'video' if dataset in ('LiverCT', 'BrainMRI') else 'image')
                    cfg = dataset_config(dataset, branch, root, None)
                    self.assertEqual(cfg['data_root'], cfg['train_data_root'])
                    config = load_config(overrides=cfg)
                    policies = dict(BrainMRI='nonzero', LiverCT='nonzero', OCT2017='oct_retina', RESC='oct_retina')
                    self.assertEqual(config['foreground_policy'], policies.get(dataset, 'all'))
                    self.assertEqual(config['batch_size'], 64 if branch == 'image' else 1)
                    if dataset != 'LiverCT':
                        train, evaluation = collect_images(config)
                        self.assertEqual((len(train), len(evaluation)), (2, 4))
                        self.assertEqual(len({v['id'] for v in train + evaluation}), 6)
                        self.assertTrue(all(len(v['slices']) == 1 for v in train + evaluation))
                        self.assertTrue(all(v['volume_id'] is None for v in train + evaluation))
                        if branch == 'image':
                            self.assertEqual(geometry(config)[0], (1, 240, 240))
                            self.assertEqual(geometry(config)[1], (1, 16, 16))
                        self.assertTrue(all(r['mask'] for v in evaluation for r in v['slices']
                                            if r['label'] and config['pixel_metrics']))

    def test_same_named_archive_wrappers_resolve_to_dataset_root(self):
        with tempfile.TemporaryDirectory() as temp:
            for dataset in ('RESC', 'OCT2017'):
                with self.subTest(dataset=dataset):
                    destination = Path(temp) / dataset
                    folder = release(destination, dataset)
                    for extraction_root in (destination, folder):
                        cfg = dataset_config(dataset, 'image', extraction_root, None)
                        self.assertEqual(cfg['data_root'], str(folder.resolve()))
                        self.assertEqual(cfg['train_data_root'], cfg['data_root'])
                    train, evaluation = collect_images(load_config(overrides=cfg))
                    self.assertEqual((len(train), len(evaluation)), (2, 4))

    def test_invalid_pairs_rejected(self):
        for dataset in DATASET_FOLDERS:
            self.assertEqual(select_branch(dataset, 'video'), 'video')
        with self.assertRaisesRegex(ValueError, 'Unknown dataset'):
            select_branch('unknown')
        with self.assertRaisesRegex(ValueError, 'liver adapter'):
            load_config(overrides=dict(dataset_name='RESC'))
        for backbone in ('dinov3_vitb16', 'vjepa2_vitl16', 'vjepa21_vits16', 'vjepa21_vitl16'):
            with self.subTest(backbone=backbone), self.assertRaisesRegex(ValueError, 'Only vjepa21_vitb16'):
                load_config(overrides=dict(backbone=backbone))
        with self.assertRaisesRegex(ValueError, 'video_rope must be dense'):
            load_config(overrides=dict(video_rope='gap_aware'))

    def test_gapped_slices_keep_contiguous_pairing(self):
        rows = [dict(slice_index=index) for index in (74, 75, 76, 77, 78, 86, 87, 88)]
        self.assertEqual(tubelet_layout(rows), dict(frame_to_slice=[0, 1, 2, 3, 4, 4, 5, 6, 7, 7],
            slice_to_tubelet=[0, 0, 1, 1, 2, 3, 3, 4]))
        rows = [dict(slice_index=index) for index in (74, 75, 77, 78, 79)]
        with tempfile.TemporaryDirectory() as temp, patch.dict(PROFILE, shape=(4, 32, 32)):
            cache = Path(temp) / 'crops.npy'
            np.save(cache, np.stack([np.full((32, 32, 3), value, np.uint8) for value in range(5)]))
            volume = dict(slices=rows, cache_path=cache, slice_patch_counts=np.ones((5, 2, 2)), **tubelet_layout(rows))
            config = load_config()
            pixels = window_pixels(volume, 2, config, 'cpu')
            torch.testing.assert_close(pixels[:, :, 2], pixels[:, :, 3])
            np.testing.assert_array_equal(window_counts(volume, 2, config), np.full(8, 2))

    def test_video_release_routes_splits_and_independent_images(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(PROFILE, shape=(8, 32, 32)):
            root = Path(temp)
            groups = {('train', 0): ['001_74.png', '001_76.png'], ('val', 0): ['002_74.png'],
                      ('val', 1): ['002_75.png'], ('test', 0): ['002_76.png'], ('test', 1): ['002_77.png']}
            for dataset in ('BrainMRI', 'RESC', 'OCT2017', 'ChestX', 'Pathology'):
                with self.subTest(dataset=dataset):
                    names = groups.copy() if dataset in ('BrainMRI', 'RESC') else None
                    if dataset == 'RESC':
                        names['train', 0] = ['4105.png', '4106.png']
                    release(root, dataset, names)
                    cfg = load_config(overrides=dataset_config(dataset, 'video', root, None))
                    cfg["progress"] = False
                    train, evaluation = collect_records(cfg)
                    cache_volumes(train + evaluation, cfg, root / (dataset + '-cache'))
                    if dataset == 'BrainMRI':
                        self.assertEqual(cfg['foreground_policy'], 'nonzero')
                        self.assertEqual(train[0]['frame_to_slice'], [0, 0, 1, 1])
                        self.assertEqual([[r['split'] for r in v['slices']] for v in evaluation],
                                         [['test', 'test'], ['valid', 'valid']])
                    else:
                        self.assertTrue(all(v['volume_id'] is None for v in train))
                        pixels = window_pixels(train[0], 0, cfg, 'cpu')
                        self.assertEqual(tuple(pixels.shape), (1, 3, 2, 32, 32))
                        torch.testing.assert_close(pixels[:, :, 0], pixels[:, :, 1])
                        self.assertEqual(len(evaluation), 4)
                        self.assertTrue(all(v['volume_id'] is None and v['frame_to_slice'] == [0, 0]
                                            for v in evaluation))

    def test_image_manifest_requires_no_order_or_patient_information(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = release(root, 'BrainMRI')
            cfg = load_config(overrides=dataset_config('BrainMRI', 'image', root, None))
            train, evaluation = collect_images(cfg)
            rows = [dict(sample_id=v['id'], **v['slices'][0]) for v in train + evaluation]
            for row in rows:
                row.pop('slice_index')
            path = root / 'manifest.json'
            path.write_text(json.dumps(dict(records=rows)))
            self.assertEqual(tuple(map(len, read_manifest(path, cfg))), (2, 4))
            for dataset in ('OCT2017', 'ChestX', 'Pathology'):
                with self.subTest(dataset=dataset):
                    video = dict(cfg, dataset_name=dataset, branch='video')
                    train, evaluation = read_manifest(path, video)
                    self.assertTrue(all(v['volume_id'] is None for v in train + evaluation))

    def test_missing_abnormal_masks_and_abnormal_training_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = release(root, 'RESC')
            cfg = load_config(overrides=dataset_config('RESC', 'image', root, None))
            self.assertEqual(cfg['crop_policy'], 'full')
            self.assertEqual(cfg['foreground_policy'], 'oct_retina')
            mask = folder / 'test/ungood/label/001_80.png'
            mask.unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'Missing abnormal mask'):
                collect_images(cfg)
            cfg['pixel_metrics'] = False
            collect_images(cfg)
            (folder / 'train/ungood').mkdir()
            shutil.copyfile(folder / 'train/good/4105.png', folder / 'train/ungood/a.png')
            with self.assertRaisesRegex(ValueError, 'normal training'):
                collect_images(cfg)

    def test_current_hist_diy_video_layout(self):
        # Reuse the established volume fixture, changing only release folder layout.
        from video_fixtures import video_fixture
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = video_fixture(root)
            hist = root / 'hist_DIY'
            (root / 'trainroot').rename(hist)
            for split in ('valid', 'test'):
                shutil.copytree(root / 'Liver_AD' / split, hist / split)
                for group in ('good', 'Ungood'):
                    (hist / split / group / 'anomaly_mask').rename(hist / split / group / 'label')
                (hist / split / 'Ungood').rename(hist / split / 'ungood')
            cfg.update(train_data_root=str(hist), data_root=str(hist))
            train, evaluation = collect_liver(load_config(overrides=cfg))
            self.assertEqual((len(train), len(evaluation)), (2, 2))
            self.assertEqual({v['id']: [r['slice_index'] for r in v['slices']] for v in evaluation},
                             {'evaluation_test_1': [98, 100, 101, 103], 'evaluation_valid_1': [99, 102]})
            self.assertTrue(all('/label/' in r['mask'] for v in evaluation for r in v['slices']))

    def test_export_whitelist_and_refresh(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'scratch/run1'
            run.mkdir(parents=True)
            (run / 'final.pt').write_bytes(b'weights')
            (run / 'metrics.json').write_text('{}')
            (run / 'bank.npy').write_bytes(b'do not export')
            cfg = dict(artifact_root=str(root / 'persistent'))
            dest = export_results(run, cfg)
            self.assertEqual({p.name for p in dest.iterdir()}, {'final.pt', 'metrics.json'})
            (run / 'metrics.json').write_text('{"complete": true}')
            export_results(run, cfg)
            self.assertEqual(json.loads((dest / 'metrics.json').read_text()), {'complete': True})
            self.assertEqual((dest / 'final.pt').read_bytes(), b'weights')


@unittest.skipUnless(os.environ.get('VJEPA_TEST_REPO'), 'Set VJEPA_TEST_REPO for official encoder checks')
class NativeBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        sys.path.insert(0, os.environ['VJEPA_TEST_REPO'])
        try:
            cls.module = importlib.import_module('app.vjepa_2_1.models.vision_transformer')
        finally:
            sys.path.pop(0)

    def model(self, config):
        backbone = self.module.VisionTransformer(img_size=config['image_size'], patch_size=16, num_frames=4,
                    tubelet_size=2, embed_dim=48, depth=12, num_heads=3, use_rope=True,
                    img_temporal_dim_size=1, interpolate_rope=True)
        return NativeVideoEncoder(backbone, config)

    def test_official_image_branch_selection_and_gradients(self):
        config = dict(CONFIG, branch='image', backbone='vjepa21_vitb16', image_size=32)
        with patch.dict(PROFILE, shape=(4, 32, 32)):
            encoder = self.model(config)
            images = torch.randn(1, 3, 1, 32, 32)
            indices = torch.tensor([0, 2, 3])
            features = encoder(images, indices)
            self.assertEqual(features[12].shape, (1, 3, 48))
            sum(v.square().mean() for v in features.values()).backward()
            params = dict(encoder.backbone.named_parameters())
            self.assertGreater(params['patch_embed_img.proj.weight'].grad.abs().sum().item(), 0)
            self.assertGreater(params['img_mod_embed'].grad.abs().sum().item(), 0)
            self.assertFalse(params['patch_embed.proj.weight'].requires_grad)
            self.assertIsNone(params['patch_embed.proj.weight'].grad)
            self.assertFalse(params['video_mod_embed'].requires_grad)
            with self.assertRaisesRegex(ValueError, 'expects'):
                encoder(torch.randn(1, 3, 2, 32, 32), indices)

    def test_padded_image_attention_matches_independent_forward_and_gradients(self):
        from anomalyjepa.data.batching import padded_indices
        config = dict(CONFIG, branch='image', backbone='vjepa21_vitb16', image_size=32)
        encoder = self.model(config).train()
        twin = copy.deepcopy(encoder)
        pixels = torch.randn(3, 3, 1, 32, 32)
        rows = [[0, 1, 3], [2], [1, 3]]
        indices, padding = padded_indices(rows, torch.device('cpu'))
        actual = encoder(pixels, indices, padding_mask=padding)
        sequential = [twin(pixels[i:i+1], torch.tensor(row)) for i, row in enumerate(rows)]
        terms, references = [], []
        for stage in encoder.stages:
            for i, row in enumerate(rows):
                value = actual[stage][i:i+1, :len(row)]
                expected = sequential[i][stage]
                torch.testing.assert_close(value, expected, rtol=1e-4, atol=2e-6)
                weights = torch.randn_like(value)
                terms.append((value * weights).mean())
                references.append((expected * weights).mean())
        torch.stack(terms).mean().backward()
        torch.stack(references).mean().backward()
        for a, b in zip(encoder.parameters(), twin.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=2e-3, atol=2e-5)
        self.assertFalse(encoder.backbone.use_activation_checkpointing)

    def test_padded_video_attention_uses_dense_rope(self):
        config = dict(CONFIG, branch='video', image_size=32)
        with patch.dict(PROFILE, shape=(4, 32, 32)):
            encoder = self.model(config).train()
            pixels = torch.randn(2, 3, 4, 32, 32)
            indices = torch.tensor([[0, 4, 6], [1, 4, 7]])
            padding = torch.tensor([[False, False, True], [False, False, False]])
            batched = encoder(pixels, indices, padding_mask=padding)
            for row, mask in enumerate(padding):
                dense = encoder(pixels[row:row+1], indices[row, ~mask])
                for stage in encoder.stages:
                    torch.testing.assert_close(batched[stage][row:row+1, ~mask], dense[stage])
            batched[12][~padding][:, 0].sum().backward()
            self.assertGreater(encoder.backbone.patch_embed.proj.weight.grad.abs().sum().item(), 0)
            self.assertIsNone(encoder.backbone.patch_embed_img.proj.weight.grad)

    def test_video_training_and_retrieval_for_gaps_and_singletons(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(PROFILE, shape=(8, 64, 64)):
            root = Path(temp)
            for dataset in ('BrainMRI', 'RESC', 'OCT2017'):
                with self.subTest(dataset=dataset):
                    names = {('train', 0): ['001_74.png', '001_76.png', '001_77.png', '001_82.png'],
                             ('val', 0): ['002_74.png'], ('val', 1): ['002_75.png'],
                             ('test', 0): ['002_78.png'], ('test', 1): ['002_80.png', '002_81.png']}
                    if dataset == 'RESC':
                        names['train', 0] = ['4105.png', '4106.png']
                    if dataset == 'BrainMRI':
                        names['train', 0].extend(['001_84.png', '001_86.png'])
                    release(root, dataset, names)
                    cfg = dataset_config(dataset, 'video', root, None)
                    cfg.update(output_root=str(root / 'scratch'), require_cuda=False, progress=False,
                               ssl_epochs=1, predictor_dim=24, predictor_depth=1,
                               predictor_heads=4, image_size=48, min_context_tokens=1,
                               min_target_tokens=1, batch_size=2, probe_windows=1,
                               eval_size=16,
                               nn_query_chunk_size=8, nn_memory_chunk_size=16)
                    if dataset == 'BrainMRI':
                        cfg.update(max_train_slices_per_volume=3, ssl_epochs=2)
                    model = self.model(load_config(overrides=cfg))
                    before = model.backbone.patch_embed.proj.weight.detach().clone()
                    with contextlib.redirect_stdout(io.StringIO()):
                        run, variants = main(cfg, model)
                    variant = f"online_epoch_{cfg['ssl_epochs']:03d}"
                    self.assertEqual(set(variants), {variant})
                    metrics = variants[variant]
                    self.assertEqual(metrics['protocol']['video_rope'], 'dense')
                    self.assertNotIn('valid', metrics)
                    self.assertEqual(metrics['test']['slices'], 3)
                    self.assertIsNotNone(metrics['test']['image_auc'])
                    final = torch.load(run / 'final.pt', weights_only=True)
                    self.assertFalse(torch.equal(before, final['online']['backbone.patch_embed.proj.weight']))
                    memory = json.loads((run / variant / 'memory/memory.json').read_text())
                    if dataset == 'BrainMRI':
                        protocol = json.loads((run / 'protocol.json').read_text())
                        self.assertEqual(protocol['shape'], [4, 48, 48])
                        offsets = []
                        for epoch in (1, 2):
                            with (run / f'mask_audit_epoch_{epoch:03d}.csv').open() as stream:
                                offsets.append({row['source_slice_offset'] for row in csv.DictReader(stream)})
                        self.assertEqual([len(values) for values in offsets], [1, 1])
                        self.assertTrue(offsets[0].isdisjoint(offsets[1]))
                        self.assertEqual(memory['vectors_per_stage'], 5 * 9)
                        self.assertEqual(len(memory['source_volumes'][0]['slices']), 6)
                    if dataset == 'RESC':
                        self.assertEqual(memory['vectors_per_stage'], 2 * 9)
                        evaluation = json.loads((run / 'evaluation_manifest.json').read_text())
                        self.assertEqual(len(evaluation), 3)
                        self.assertTrue(all(v['frame_to_slice'] == [0, 0] for v in evaluation))
                        self.assertIsNone(metrics['test']['volume_auc'])
                        self.assertIsNotNone(metrics['test']['pixel_auc'])
                    if dataset == 'OCT2017':
                        self.assertIsNone(metrics['test']['volume_auc'])
                        self.assertEqual(memory['vectors_per_stage'], 4 * 9)

    def test_image_checkpoint_strict_load_keeps_pretrained_tokenizer(self):
        with tempfile.TemporaryDirectory() as temp:
            config = dict(CONFIG, branch='image', backbone='vjepa21_vitb16', image_size=32,
                          vjepa_repo=os.environ['VJEPA_TEST_REPO'],
                          vjepa_weights=str(Path(temp) / 'weights.pt'))
            with patch.dict(PROFILE, shape=(4, 32, 32), width=48):
                original = self.model(config).backbone
                state = {'module.backbone.' + k: v for k, v in original.state_dict().items()}
                torch.save(dict(ema_encoder=state), config['vjepa_weights'])
                with patch.object(self.module, 'vit_base', return_value=self.model(config).backbone):
                    loaded = load_encoder(config)
                torch.testing.assert_close(loaded.backbone.patch_embed_img.proj.weight,
                                           original.patch_embed_img.proj.weight)
                self.assertTrue(loaded.backbone.patch_embed_img.proj.weight.requires_grad)
                self.assertEqual(loaded.info['branch'], 'image')

    def test_384_checkpoint_loads_at_240_with_full_image_forward_and_gradients(self):
        with tempfile.TemporaryDirectory() as temp:
            config = dict(CONFIG, branch='image', backbone='vjepa21_vitb16',
                          vjepa_repo=os.environ['VJEPA_TEST_REPO'], gradient_checkpointing=False,
                          vjepa_weights=str(Path(temp) / 'weights.pt'))
            original = self.model(dict(config, image_size=384)).backbone
            torch.save(dict(ema_encoder=original.state_dict()), config['vjepa_weights'])

            def small_backbone(**kwargs):
                return self.module.VisionTransformer(**kwargs, embed_dim=48, depth=12, num_heads=3)

            with patch.dict(PROFILE, width=48):
                with patch.object(self.module, 'vit_base', side_effect=small_backbone) as create:
                    encoder = load_encoder(config)
            self.assertEqual(create.call_args.kwargs['img_size'], 240)
            self.assertEqual(encoder.grid, (1, 15, 15))
            torch.testing.assert_close(encoder.backbone.patch_embed_img.proj.weight,
                                       original.patch_embed_img.proj.weight, rtol=0, atol=0)
            features = encoder(torch.randn(1, 3, 1, 240, 240), torch.arange(225))
            self.assertEqual(features[12].shape, (1, 225, 48))
            sum(v.square().mean() for v in features.values()).backward()
            self.assertGreater(encoder.backbone.patch_embed_img.proj.weight.grad.abs().sum().item(), 0)

    def test_full_image_training_evaluation_and_compact_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            release(root, 'BrainMRI')
            config = dataset_config('BrainMRI', 'image', root, str(root / 'persistent'))
            config.update(output_root=str(root / 'scratch'), require_cuda=False, progress=False,
                          ssl_epochs=1, predictor_dim=24, predictor_depth=1,
                          predictor_heads=4, image_size=32, min_context_tokens=1, min_target_tokens=1,
                          batch_size=2, probe_windows=1, eval_size=16, gradient_checkpointing=False,
                          nn_query_chunk_size=4, nn_memory_chunk_size=8)
            with patch.dict(PROFILE, shape=(4, 32, 32)):
                encoder = self.model(config)
                before = encoder.backbone.patch_embed_img.proj.weight.detach().clone()
                with contextlib.redirect_stdout(io.StringIO()):
                    run, metrics = main(config, encoder)
            final = torch.load(run / 'final.pt', weights_only=True)
            self.assertFalse(torch.equal(before, final['online']['backbone.patch_embed_img.proj.weight']))
            self.assertEqual(final['config']['branch'], 'image')
            for variant in metrics.values():
                self.assertEqual(variant['test']['slices'], 2)
                self.assertIsNotNone(variant['test']['pixel_auc'])
                self.assertIsNone(variant['test']['volume_auc'])
                self.assertIn('independent images', variant['protocol']['inference_context'])
            destination = root / 'persistent' / run.name
            self.assertEqual({p.name for p in destination.iterdir()},
                             {'final.pt', *[n for n in REPORT_FILES if (run / n).is_file()]})
            self.assertTrue((run / 'preprocessed').is_dir())
            self.assertFalse((destination / 'preprocessed').exists())
            summary = json.loads((destination / 'training_summary.json').read_text())
            self.assertEqual(summary['training_images'], 2)
            with patch.dict(PROFILE, shape=(4, 32, 32)):
                with patch('anomalyjepa.runner.evaluate_volumes', side_effect=RuntimeError('evaluation interrupted')):
                    with contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaisesRegex(RuntimeError, 'evaluation interrupted'):
                            main(config, self.model(config))
            self.assertEqual(len(list((root / 'persistent').glob('*/final.pt'))), 2)

    def test_image_classification_without_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            release(root, 'OCT2017')
            cfg = dataset_config('OCT2017', 'image', root, None)
            cfg.update(output_root=str(root / 'scratch'), require_cuda=False, progress=False,
                       ssl_epochs=1, predictor_dim=24, predictor_depth=1,
                       predictor_heads=4, image_size=32, min_context_tokens=1, min_target_tokens=1,
                       probe_windows=0, eval_size=16, gradient_checkpointing=False)
            with patch.dict(PROFILE, shape=(4, 32, 32)):
                with contextlib.redirect_stdout(io.StringIO()):
                    run, metrics = main(cfg, self.model(cfg))
            self.assertFalse(list(run.rglob('targets.npy')))
            for variant in metrics.values():
                self.assertIsNone(variant['test']['pixel_auc'])
                self.assertIsNotNone(variant['test']['image_auc'])


if __name__ == '__main__':
    unittest.main()
