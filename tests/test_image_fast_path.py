"""Image throughput paths retain the original features and exact retrieval."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from anomalyjepa.config import load_config
from anomalyjepa.data.manifest import collect_records
from anomalyjepa.data.preprocessing import cache_volumes
from anomalyjepa.evaluation.evaluate import evaluate_volumes, scored_volumes
from anomalyjepa.evaluation.restoration import restore_slice_map, slice_patch_scores
from anomalyjepa.inference.embeddings import _extract_group, extract_volumes, release_embeddings
from anomalyjepa.inference.memory import build_memory, image_bank_device
from anomalyjepa.inference.memory import nearest_cosine, nearest_image_cosine
from anomalyjepa.models.predictor import VolumePredictor
from anomalyjepa.training.trainer import forward_view, forward_views
from test_batching import BatchEncoder, fixture


class ImageFastPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_image_auc_uses_max_patch_distance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = dict(fixture(root), batch_size=2, inference_stages="last")
            train, query = collect_records(config, test_only=True)
            cache_volumes(train + query, config, root / "pixels")
            encoder = BatchEncoder(config)
            device = torch.device("cpu")

            def encode(model, volumes, *_):
                for volume in volumes:
                    row = volume["slices"][0]
                    features = torch.zeros(1, 2, 2, model.width)
                    features[..., 0] = 1
                    if row["label"]:
                        features[..., 1] = 1
                    elif row["split"] == "test":
                        features[0, 0, 0, 0] = -1
                    yield volume, {model.stages[-1]: features}, np.ones((1, 2, 2), dtype=bool)

            with (patch("anomalyjepa.inference.memory.extract_volumes", side_effect=encode),
                  patch("anomalyjepa.evaluation.evaluate.extract_volumes", side_effect=encode)):
                banks, _ = build_memory(encoder, train, config, device, root / "memory")
                metrics = evaluate_volumes(encoder, banks, query, config, device, root / "evaluation")
                self.assertEqual(metrics["test"]["image_auc"], 0.0)

    def test_image_disables_checkpointing(self):
        config = load_config(overrides=dict(branch='image', backbone='vjepa21_vitb16', batch_size=32,
                                            gradient_checkpointing=True))
        self.assertFalse(config['gradient_checkpointing'])
        self.assertEqual(config['precision'], 'auto')
        self.assertEqual(config['windows_per_step'], 32)
        video = load_config(overrides=dict(backbone='vjepa21_vitb16', batch_size=32))
        self.assertTrue(video['gradient_checkpointing'])
        self.assertEqual(video['windows_per_step'], 8)
        config = load_config(overrides=dict(config, windows_per_step=64))
        self.assertEqual(config['batch_size'], 32)
        self.assertEqual(config['windows_per_step'], 64)
        predictor = VolumePredictor(BatchEncoder(config), dict(config, gradient_checkpointing=True))
        self.assertFalse(predictor.checkpoint_blocks)
        with self.assertRaisesRegex(ValueError, 'image_memory_device'):
            load_config(overrides=dict(image_memory_device='disk'))

    def test_resident_features_match_disk_accumulation_with_variable_foreground(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fixture(root)
            config.update(batch_size=3, foreground_policy='nonzero')
            volumes, _ = collect_records(config)
            cache_volumes(volumes, config, root / 'pixels')
            volumes[1]['slice_patch_counts'][0, 0, :] = 0
            volumes[2]['slice_patch_counts'][:] = 0
            encoder = BatchEncoder(config).eval().requires_grad_(False)
            items = [(v, root / 'legacy' / v['id']) for v in volumes]
            expected = _extract_group(encoder, items, config, torch.device('cpu'))
            with patch('anomalyjepa.inference.embeddings.EmbeddingAccumulator', side_effect=AssertionError('Disk staging')):
                actual = list(extract_volumes(encoder, volumes, config, torch.device('cpu'), root / 'fast'))
            self.assertFalse((root / 'fast').exists())
            for (volume, features, keep), (before, expected_keep), (_, work) in zip(actual, expected, items):
                np.testing.assert_array_equal(keep, expected_keep)
                for stage in encoder.stages:
                    self.assertTrue(torch.is_tensor(features[stage]))
                    self.assertEqual(features[stage].device.type, 'cpu')
                    np.testing.assert_allclose(features[stage].numpy(), before[stage], rtol=1e-5, atol=1e-6)
                release_embeddings(before, work, config)

    def test_oct_foreground_controls_attention_memory_and_score_weighting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = load_config(overrides=dict(fixture(root), dataset_name="OCT2017", image_size=240,
                                                foreground_policy="oct_retina"))
            train, query = collect_records(config)
            rgb = np.full((240, 240, 3), 28, dtype=np.uint8)
            rgb[:12] = 255
            rgb[94:101] = 140
            rgb[129:138] = 210
            for volume in train + query:
                Image.fromarray(rgb).save(volume["slices"][0]["image"])
            cache_volumes(train + query, config, root / "pixels")
            counts = train[0]["slice_patch_counts"]
            kept = np.flatnonzero(counts)
            self.assertLess(len(kept), counts.size / 2)
            self.assertTrue(np.any((counts > 0) & (counts < 256)))
            self.assertGreater(counts[0, 7, 7], 0)  # Dark tissue between the two bright bands.
            np.testing.assert_array_equal(np.load(train[0]["cache_path"])[0], rgb)
            encoder = BatchEncoder(config).eval().requires_grad_(False)
            device = torch.device("cpu")
            banks, meta = build_memory(encoder, train, config, device, root / "memory")
            self.assertEqual(meta["vectors_per_stage"], len(train) * len(kept))
            for _, _, neighbors in scored_volumes(encoder, banks, query, config, device, root / "queries"):
                np.testing.assert_array_equal(neighbors[0] >= 0, counts > 0)
            for _, indices in encoder.batches:
                np.testing.assert_array_equal(indices.numpy(), kept)
            weighted = slice_patch_scores(np.ones_like(counts, dtype=np.float32), train[0], 0, (1, 16, 16))
            np.testing.assert_array_equal(weighted, counts[0] / 256)

    def test_image_attention_memory_and_queries_use_only_foreground(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = dict(fixture(root), image_size=64)
            train, query = collect_records(config)
            cache_volumes(train + query, config, root / "pixels")
            counts = np.zeros((1, 4, 4), dtype=np.int32)
            counts[0, 1, 1] = counts[0, 2, 2] = 256
            for volume in train + query:
                volume["slice_patch_counts"] = counts
            encoder = BatchEncoder(config).eval().requires_grad_(False)
            device = torch.device("cpu")
            banks, meta = build_memory(encoder, train, config, device, root / "memory")
            self.assertEqual(meta["vectors_per_stage"], len(train) * 2)
            for _, _, neighbors in scored_volumes(encoder, banks, query, config, device, root / "queries"):
                np.testing.assert_array_equal(neighbors[0] >= 0, counts > 0)
            for _, indices in encoder.batches:
                self.assertEqual(indices.tolist(), [5, 10])

    def test_selected_stages_share_full_bank_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = dict(fixture(root), batch_size=2)
            train, query = collect_records(config)
            cache_volumes(train + query, config, root / "pixels")
            encoder = BatchEncoder(config).eval().requires_grad_(False)
            encoder.stages = [3, 6, 9, 12]
            device = torch.device("cpu")
            complete, _ = build_memory(encoder, train, config, device, root / "full")
            cfg = load_config(overrides=dict(config, inference_stages=[9, 12]))
            banks, meta = build_memory(encoder, train, cfg, device, root / "selected")
            self.assertEqual(meta["vectors_per_stage"], 12)
            self.assertEqual(meta["stages"], [9, 12])
            full_indices = np.load(root / "full" / "bank_index.npy")
            indices = np.load(root / "selected" / "bank_index.npy")
            np.testing.assert_array_equal(indices, full_indices)
            for stage, bank in banks.items():
                torch.testing.assert_close(bank, complete[stage])
            for _, _, neighbors in scored_volumes(encoder, banks, query, cfg, device, root / "queries"):
                self.assertEqual(neighbors.shape[0], 2)
                self.assertTrue(np.all((neighbors >= 0) & (neighbors < len(indices))))

    def test_image_bank_uses_resident_tensors_and_retrieval_groups_queries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fixture(root)
            config.update(batch_size=3, nn_query_chunk_size=1, nn_memory_chunk_size=1)
            train, query = collect_records(config)
            cache_volumes(train + query, config, root / 'pixels')
            encoder = BatchEncoder(config).eval().requires_grad_(False)
            with patch('numpy.lib.format.open_memmap', side_effect=AssertionError('Disk bank')):
                with contextlib.redirect_stdout(io.StringIO()):
                    banks, metadata = build_memory(encoder, train, config, torch.device('cpu'), root / 'memory')
            self.assertTrue(all(torch.is_tensor(bank) for bank in banks.values()))
            self.assertEqual(metadata['storage_device'], 'cpu')
            self.assertFalse(list((root / 'memory').glob('bank_stage_*.npy')))
            self.assertFalse(list((root / 'memory').rglob('stage_*.npy')))
            with patch('anomalyjepa.evaluation.evaluate.nearest_image_cosine', wraps=nearest_image_cosine) as retrieve:
                metrics = evaluate_volumes(encoder, banks, query, config, torch.device('cpu'), root / 'evaluation')
            sizes = [call.args[0].shape[0] for call in retrieve.call_args_list]
            self.assertEqual(sizes, [12] * 4)
            self.assertEqual(metrics['test']['slices'], 3)

    def test_resident_exact_retrieval_matches_streaming_and_handles_workspace_blocks(self):
        generator = torch.Generator().manual_seed(23)
        bank = torch.nn.functional.normalize(torch.randn(13, 24, generator=generator), dim=-1)
        bank[0] = 0
        bank[0, 0] = 1
        bank[12] = bank[0]  # Ties keep the first memory index.
        queries = torch.cat((bank[:1], torch.randn(6, 24, generator=generator)))
        expected = nearest_cosine(queries.numpy(), bank.numpy(), torch.device('cpu'), 2, 3)
        for workspace in (104, 512 * 2**20):
            with patch('anomalyjepa.inference.memory.image_distance_workspace', return_value=workspace):
                actual = nearest_image_cosine(queries, bank, torch.device('cpu'))
            np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(actual[1], expected[1])
            self.assertEqual(actual[1][0], 0)

    def test_final_stage_only_image_banks_and_maps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fixture(root)
            config["batch_size"] = 3
            train, query = collect_records(config)
            cache_volumes(train + query, config, root / "pixels")
            query[0]["slice_patch_counts"][:] = 0
            encoder = BatchEncoder(config).eval().requires_grad_(False)
            device = torch.device("cpu")
            final_stage = encoder.stages[-1]
            banks, _ = build_memory(encoder, train, config, device, root / "all")
            expected = list(scored_volumes(encoder, banks, query, config, device, root / "reference"))
            cfg = dict(config, inference_stages="last")
            banks, metadata = build_memory(encoder, train, cfg, device, root / "last")
            self.assertEqual(metadata["stages"], [final_stage])
            self.assertEqual(list(banks), [final_stage])
            evaluate_volumes(encoder, banks, query, cfg, device, root / "evaluation")
            for volume, distances, indices in expected:
                if volume["slices"][0]["split"] != "test":
                    continue
                output = root / "evaluation" / volume["id"]
                np.testing.assert_allclose(np.load(output / "patch_distances.npy"), distances[-1:])
                np.testing.assert_array_equal(np.load(output / "nearest_indices.npy"), indices[-1:])
                expected_map = restore_slice_map(distances[-1, 0], volume["crop_box"], cfg,
                                                 source_shape=volume["source_shape"])
                np.testing.assert_allclose(np.load(output / "scores.npy")[0], expected_map)

    def test_gpu_bank_placement_accounts_for_capacity_and_explicit_override(self):
        gpu = torch.device('cuda:0')
        with patch('torch.cuda.mem_get_info', return_value=(1000, 2000)):
            self.assertEqual(image_bank_device(dict(image_memory_device='auto'), gpu, 500), gpu)
            self.assertEqual(image_bank_device(dict(image_memory_device='auto'), gpu, 900).type, 'cpu')
            self.assertEqual(image_bank_device(dict(image_memory_device='cuda'), gpu, 900), gpu)
            self.assertEqual(image_bank_device(dict(image_memory_device='cpu'), gpu, 100).type, 'cpu')
        with self.assertRaisesRegex(ValueError, 'CUDA device'):
            image_bank_device(dict(image_memory_device='cuda'), torch.device('cpu'), 100)

    def test_ragged_training_is_one_batch_with_equivalent_losses_and_gradients(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fixture(root)
            config['context_supervision'] = True
            train, _ = collect_records(config)
            cache_volumes(train, config, root / 'pixels')
            views = [dict(volume_index=i, start=0, foreground_indices=[0, 1, 2, 3],
                          context_indices=context, target_indices=[t for t in range(4) if t not in context])
                     for i, context in enumerate(([0, 2], [1], [3, 0]))]
            torch.manual_seed(19)
            online = BatchEncoder(config)
            teacher = copy.deepcopy(online).eval().requires_grad_(False)
            predictor = VolumePredictor(online, config)
            twin, twin_predictor = copy.deepcopy(online), copy.deepcopy(predictor)
            losses = [forward_view(online, teacher, predictor, train, view, config,
                                   torch.device('cpu'), 'float32', .5) for view in views]
            expected = tuple(torch.stack(values).mean() for values in zip(*losses))
            actual = forward_views(twin, teacher, twin_predictor, train, views, config,
                                   torch.device('cpu'), 'float32', .5)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
            actual[0].backward()
            expected[0].backward()
            for a, b in zip(list(twin.parameters()) + list(twin_predictor.parameters()),
                            list(online.parameters()) + list(predictor.parameters())):
                torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6)
            self.assertEqual([n for n, _ in twin.batches], [3])


if __name__ == '__main__':
    unittest.main()
