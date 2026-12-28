# AnomalyJEPA

AnomalyJEPA adapts V-JEPA 2.1 ViT-B/16 for medical anomaly detection on BMAD. It
learns from normal data using masked latent prediction with an EMA teacher and
scores anomalies by nearest-neighbor retrieval from a normal memory bank.

## Run on Kaggle

1. Enable Internet and a GPU. Make sure the environment has `gdown`, `timm`,
   `einops`, `requests`, `Pillow`, `numpy`, `scipy`, and `tqdm`.
2. Paste [`kaggle_anomalyjepa.py`](kaggle_anomalyjepa.py) into a code cell.
   Set `COMMIT` to a pushed commit SHA or `"latest"`. The launcher records
   the resolved SHA and downloads the selected dataset and pretrained weights.
3. Set `DATASET` and leave `BRANCH = "auto"` to use the default below.
   Set `BRANCH` to `"image"` or `"video"` to override it.

| Dataset | Default branch | Pixel metrics |
| --- | --- | --- |
| LiverCT | Video | Yes |
| BrainMRI | Video | Yes |
| RESC | Image | Yes |
| OCT2017 | Image | No |
| ChestX | Image | No |
| Pathology | Image | No |

### Reproduce the experiments

- Use the launcher defaults of `ssl_epochs=50` and
  `max_train_slices_per_volume=64`. In `OVERRIDES`, set
  `max_train_slices_per_volume=16` for BrainMRI and `ssl_epochs=20` for OCT2017.
- Set `OVERRIDES["inference_only"] = True` to evaluate the frozen pretrained
  encoder. The default trains and evaluates the final online encoder.
- Set `OVERRIDES["batch_size"]` to adjust the default of 64 images or one video
  window per forward pass. Inference uses encoder stages `[9, 12]` by default.

## Results

Runs export metrics, configuration, and source provenance to
`/kaggle/working/anomalyjepa/<run>/`. Training runs also export `final.pt`
and training reports. Evaluation reports image AUROC and, where masks are
available, pixel AUROC and PRO. Downloads and intermediate outputs use `/tmp`.

## Tests

From the repository root with Python 3.11 or newer:

```sh
python3.11 -m pip install -e . requests pytest
python3.11 -m pytest -q
```

Set `VJEPA_TEST_REPO` to a local official V-JEPA checkout to enable the optional
backbone tests.

## Acknowledgments

We thank the BMAD team for openly releasing the benchmark and the V-JEPA team
for sharing the model code and pretrained weights. We also thank Kaggle for
providing the computing resources used in our experiments.
[BMAD repository](https://github.com/DorisBao/BMAD) · [V-JEPA repository](https://github.com/facebookresearch/vjepa2)
