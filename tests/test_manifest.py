import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from anomalyjepa import api
from anomalyjepa.config import load_config
from anomalyjepa.data.manifest import read_manifest
from anomalyjepa.data.preprocessing import cache_volumes

from video_fixtures import TinyEncoder, video_fixture


class ManifestTests(unittest.TestCase):
    def test_manifest_validation_and_classification_only_run(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = video_fixture(root)
            train, evaluation = api.collect_records(config)
            records = []
            for volume in train + evaluation:
                for row in volume['slices']:
                    records.append(dict(row, sample_id=f"{volume['id']}_{row['slice_index']}",
                                        volume_id=volume['id'], mask=None))
            payload = dict(ordered_slices_verified=True, records=records)
            path = root / 'manifest.json'
            path.write_text(json.dumps(payload))
            config.update(dataset_adapter='manifest', manifest_path=str(path), pixel_metrics=False,
                          foreground_policy='all', crop_policy='full')
            config = load_config(overrides=config)
            self.assertEqual(len(read_manifest(path, config)[0]), 2)
            with contextlib.redirect_stdout(io.StringIO()):
                run, metrics = api.main(config, TinyEncoder(config))
            with (run / 'training_steps.csv').open() as stream:
                steps = list(csv.DictReader(stream))
            self.assertEqual([int(step['windows']) for step in steps], [2, 2])
            summary = json.loads((run / 'training_summary.json').read_text())
            self.assertEqual(summary['windows_per_step'], 128)
            self.assertEqual(summary['successful_updates'], len(steps))
            for result in metrics.values():
                self.assertIsNone(result['test']['pixel_auc'])
                self.assertEqual(result['protocol']['patch_score_weighting'], 'foreground_fraction')
                self.assertFalse(list(run.rglob('targets.npy')))
            for update in [dict(ordered_slices_verified=False),
                           dict(records=[dict(records[0], label=1)] + records[1:]),
                           dict(records=[records[0]] + records),
                           dict(records=[dict(records[0], split='test')] + records[1:])]:
                path.write_text(json.dumps(dict(payload, **update)))
                with self.assertRaises(ValueError):
                    read_manifest(path, config)
            gapped = [dict(records[0], slice_index=900)] + records[1:]
            path.write_text(json.dumps(dict(payload, records=gapped)))
            self.assertEqual(len(read_manifest(path, config)[0]), 2)

    def test_final_stage_only_video_run(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = load_config(overrides=dict(video_fixture(root), inference_only=True,
                                                retain_volume_embeddings=True))
            self.assertEqual(load_config()["inference_stages"], [9, 12])
            with self.assertRaisesRegex(ValueError, "inference_stages"):
                load_config(overrides=dict(inference_stages="first"))
            model = TinyEncoder(config)
            final_stage = model.stages[-1]
            with contextlib.redirect_stdout(io.StringIO()):
                all_run, _ = api.main(config, copy.deepcopy(model))
                last_run, _ = api.main(dict(config, inference_stages="last"), model)
            memory = last_run / "frozen/memory"
            self.assertEqual(json.loads((memory / "memory.json").read_text())["stages"], [final_stage])
            self.assertEqual([p.name for p in memory.glob("bank_stage_*.npy")], [f"bank_stage_{final_stage}.npy"])
            for file in (last_run / "frozen").rglob("stage_*.npy"):
                self.assertEqual(file.name, f"stage_{final_stage}.npy")
            _, query = api.collect_records(config, test_only=True)
            cache_volumes(query, config, root / "expected_crops")
            for volume in query:
                relative = Path("frozen/evaluation") / volume["id"]
                path = all_run / relative / "patch_distances.npy"
                output = last_run / relative
                distances = np.load(path)[-1:]
                np.testing.assert_array_equal(np.load(output / "patch_distances.npy"), distances)
                indices = np.load(path.with_name("nearest_indices.npy"))[-1:]
                np.testing.assert_array_equal(np.load(output / "nearest_indices.npy"), indices)
                maps = [api.restore_slice_map(distances[0, z] * (keep.astype(np.float32) / 256),
                                              volume["crop_box"], config, volume["source_shape"])
                        for z, keep in zip(volume["slice_to_tubelet"], volume["slice_patch_counts"])]
                np.testing.assert_array_equal(np.load(output / "scores.npy"), maps)
