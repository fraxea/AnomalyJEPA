import numpy as np
import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from anomalyjepa.config import load_config
from anomalyjepa.evaluation.evaluate import evaluate_patch_scores
from anomalyjepa.evaluation.metrics import binary_auc_exact, pixel_auroc_and_pro, pixel_region_weights, print_test_metrics


def test_pro_gives_small_and_large_regions_equal_weight():
    targets = np.zeros((2, 4, 8), dtype=np.uint8)
    targets[0, 0, 0] = 1
    targets[0, 2, 3:6] = 1
    scores = np.ones_like(targets, dtype=np.float32)
    scores[0, 0, 0] = 2
    scores[0, 2, 3:6] = 0
    weights = pixel_region_weights(targets)
    np.testing.assert_allclose(weights, [1, 1 / 3, 1 / 3, 1 / 3])
    assert pixel_auroc_and_pro(targets, scores, weights, chunk_size=7) == pytest.approx((0.25, 0.50))
    assert pixel_auroc_and_pro(targets, np.zeros_like(scores), weights) == pytest.approx((0.50, 0.15))


def test_pixel_metrics_match_an_explicit_threshold_sweep():
    # Diagonal neighbors share a region within a frame, and frames stay separate.
    targets = np.array([[[1, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, 1, 0]]], dtype=np.uint8)
    weights = pixel_region_weights(targets)
    np.testing.assert_allclose(weights, [.5, .5, 1])
    scores = np.random.default_rng(42).integers(0, 5, size=targets.shape)
    background = targets == 0
    fpr, pro = [0.], [0.]
    for level in sorted(np.unique(scores), reverse=True):
        prediction = scores >= level
        fpr.append(prediction[background].mean())
        pro.append(float(np.average(prediction[~background], weights=weights)))
    stop = np.searchsorted(fpr, .30, side="right")
    fpr, pro = np.asarray(fpr), np.asarray(pro)
    endpoint = np.interp(.30, fpr[stop - 1:stop + 1], pro[stop - 1:stop + 1])
    expected = np.sum(np.diff(np.r_[fpr[:stop], .30]) * (pro[:stop] + np.r_[pro[1:stop], endpoint])) / .60
    assert pixel_auroc_and_pro(targets, scores, weights, chunk_size=3) == pytest.approx(
        (binary_auc_exact(targets, scores), expected))


def test_standard_scoring_uses_max_patch_score_and_raw_restored_maps(tmp_path):
    config = load_config(overrides=dict(
        backbone="vjepa21_vitb16", image_size=160, eval_size=32, progress=False,
    ))
    mask = tmp_path / "lesion.png"
    pixels = np.zeros((32, 32), dtype=np.uint8)
    pixels[5:20, :15] = 255
    Image.fromarray(pixels).save(mask)
    counts = np.full((1, 10, 10), 256)
    counts[0, -1, -1] = 0
    volumes = [
        dict(id=str(label), crop_box=[0, 0, 32, 32], source_shape=(32, 32), slice_patch_counts=counts,
             slices=[dict(slice_index=0, split="test", image=str(label), label=label,
                          mask=str(mask) if label else None)])
        for label in (0, 1)
    ]
    distances = np.zeros((2, 1, 1, 10, 10), dtype=np.float32)
    distances[0, 0, 0, 0, 0] = 1.0
    distances[1, 0, 0, :3, :4] = 0.6
    distances[:, 0, 0, -1, -1] = 9.0
    scored = ((volume, scores, {}) for volume, scores in zip(volumes, distances))
    test = evaluate_patch_scores(scored, volumes, config, torch.device("cpu"), tmp_path, 2)["test"]
    assert test["image_auc"] == 0.0
    raw = np.load(tmp_path / "test" / "scores.npy")
    targets = np.load(tmp_path / "test" / "targets.npy")
    weights = pixel_region_weights(targets)
    assert (test["pixel_auc"], test["pixel_pro"]) == pytest.approx(pixel_auroc_and_pro(targets, raw, weights))


def test_evaluation_reports_only_foreground_weighted_metrics(tmp_path):
    config = load_config(overrides=dict(backbone="vjepa21_vitb16", image_size=32,
                                        eval_size=16, progress=False))
    mask = tmp_path / "lesion.png"
    Image.fromarray(np.full((32, 32), 255, dtype=np.uint8)).save(mask)
    volumes = [
        dict(id=str(label), crop_box=[0, 0, 32, 32], source_shape=[32, 32],
             slices=[dict(slice_index=0, split="test", image=str(label), label=label,
                          mask=str(mask) if label else None)],
             slice_patch_counts=np.full((1, 2, 2), count))
        for label, count in enumerate((256, 64))
    ]
    scored = ((volume, np.full((1, 1, 2, 2), label + 1, dtype=np.float32), {})
              for label, volume in enumerate(volumes))
    metrics = evaluate_patch_scores(scored, volumes, config, torch.device("cpu"), tmp_path, 2)
    assert set(metrics) == {"test", "protocol"}
    test = metrics["test"]
    assert test["image_auc"] == test["pixel_auc"] == test["volume_auc"] == 0.0
    assert metrics["protocol"]["patch_score_weighting"] == "foreground_fraction"
    np.testing.assert_allclose(np.load(tmp_path / "1" / "scores.npy"), .5, rtol=1e-6)


def test_pixel_auc_interpolates_zero_background_and_counts_the_full_test_frame(tmp_path, capsys):
    config = load_config(overrides=dict(backbone="vjepa21_vitb16", image_size=32, eval_size=4,
                                        progress=False))
    mask = tmp_path / "lesion.png"
    pixels = np.zeros((4, 4), dtype=np.uint8)
    pixels[0, 0] = 255
    Image.fromarray(pixels).save(mask)
    slices = [dict(slice_index=0, split="valid", label=1, image="valid", mask=None),
              dict(slice_index=1, split="test", label=1, image="test", mask=str(mask))]
    volume = dict(id="sample", crop_box=[0, 0, 4, 4], source_shape=[4, 4], slices=slices,
                  slice_patch_counts=np.array([[[256, 0], [0, 0]]] * 2))
    distances = np.array([[[[2, 40], [60, 99]]]], dtype=np.float32)
    metrics = evaluate_patch_scores(iter([(volume, distances, {})]), [volume], config, torch.device("cpu"),
                                    tmp_path / "evaluation", 2)
    test = metrics["test"]
    assert set(metrics) == {"test", "protocol"}
    assert (test["slices"], test["positive_pixels"], test["evaluated_pixels"], test["pixel_auc"]) == (1, 1, 16, 1.)
    expected = F.interpolate(torch.tensor([[[[2., 0.], [0., 0.]]]]), size=(4, 4),
                             mode="bilinear", align_corners=True)[0].numpy()
    np.testing.assert_array_equal(np.load(tmp_path / "evaluation/test/scores.npy"), expected)
    print_test_metrics("frozen", metrics)
    output = capsys.readouterr().out
    assert "Pixel PRO" in output and "Volume" not in output
    assert "100.00%" in output
    assert test["pixel_pro"] == pytest.approx(1.0)
