"""Verify the single-run Kaggle launcher."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("kaggle_anomalyjepa", PROJECT / "kaggle_anomalyjepa.py")
LAUNCHER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCHER)


class KaggleLauncherTests(unittest.TestCase):
    def test_runs_one_config_and_prints_only_the_supplied_overrides(self):
        with TemporaryDirectory() as temp:
            scratch = Path(temp)
            run_dir = scratch / "run"
            run_dir.mkdir()
            assets = dict(dataset_name="LiverCT", backbone="vjepa21_vitb16", output_root=temp)
            overrides = {"inference_only": True}
            provenance = {"commit": "test"}
            with patch("anomalyjepa.runner.main", return_value=(run_dir, {})) as run, redirect_stdout(StringIO()) as output:
                result = LAUNCHER.run_experiment(assets, overrides, provenance)
            self.assertEqual(result, (run_dir, {}))
            run.assert_called_once()
            config = run.call_args.args[0]
            self.assertTrue(config["inference_only"])
            self.assertEqual(config["output_root"], temp)
            self.assertEqual(json.loads(output.getvalue().removeprefix("Overrides\n")), overrides)
            self.assertEqual(json.loads((run_dir / "github_source.json").read_text()), provenance)

    def test_launcher_rejects_removed_mask_strategy_setting(self):
        assets = dict(dataset_name="Pathology", dataset_adapter="images", backbone="vjepa21_vitb16", branch="image")
        with self.assertRaisesRegex(ValueError, "mask_strategy"):
            LAUNCHER.run_experiment(assets, {"mask_strategy": "bmad"}, {"commit": "test"})

    def test_launcher_rejects_removed_bmad_mask_mode_setting(self):
        with self.assertRaisesRegex(ValueError, "bmad_mask_mode"):
            LAUNCHER.run_experiment({}, {"bmad_mask_mode": "both"}, {"commit": "test"})
