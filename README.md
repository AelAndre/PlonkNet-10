# PlonkNet-10 (GeoCNN-10)

Country-level geolocation of Street View images: given one street-level image, the model predicts in which of 10 countries it was taken, as in the game GeoGuessr.

| Model (test set) | Top-1 | Top-5 | Macro F1 | ECE |
| --- | --- | --- | --- | --- |
| Baseline (v00): frozen ResNet50 + linear head | 62.6% | 94.7% | 0.585 | 0.102 |
| **Final (v01)**: MLP head + fine-tuned layer4 + light augmentation + temperature scaling | **74.0%** | **97.4%** | **0.723** | **0.025** |
| Chance | 10% | 50% | ≈0.10 | — |

Macro F1 change from v00 to v01: +0.137 (95% CI [+0.113, +0.162]). Mean F1 of the easy group: 0.685 → 0.813; hard group: 0.485 → 0.632.

## Try it with your own image
1. Open `notebooks/06_PlonkNet_Prediction_v01.ipynb` in Google Colab: [open in Colab](https://colab.research.google.com/github/AelAndre/PlonkNet-10/blob/main/notebooks/06_PlonkNet_Prediction_v01.ipynb).
2. Get the trained weights: download `plonknet10_v01.pt` from the [Drive folder](https://drive.google.com/drive/folders/1cvJU1xJKnrCvmUxH2qyRhXois4tjetzW?usp=sharing), upload it to your own Google Drive and change `CHECKPOINT_PATH` in the setup cell to its location. `plonknet10_baseline_v1.pt` (`BASELINE_PATH`) is only needed for the demo that compares both models.
3. Run the cells in order: Setup, Load the model, and Preprocessing and prediction function.
4. In the section **Predict: upload your images**, run the cell and choose one or more images (a GeoGuessr screenshot or any street-level photo).

For each image, the notebook shows the image as the model sees it (center-cropped to the panoramic ratio used in training) and the 5 most likely countries, as a chart and as text in the console. A GPU is not needed: the default Colab CPU is enough.

Keep in mind that the model only knows the 10 countries below: an image from any other country will still be assigned to one of them. On 20 screenshots from another source (Random Street View), the final model got 8 right and the baseline 11; with only 20 images the difference is not significant (McNemar, p = 0.25), but it suggests that the final model is less robust to images that differ from the training screenshots.

The baseline can still be tried with `notebooks/03_PlonkNet_Prediction_v00.ipynb` and `plonknet10_baseline_v1.pt`.

## Countries
- **Easy group** (distinct clues according to the Plonk It guide): United States, Japan, Brazil, South Africa, Thailand
- **Hard group** (similar European countries): France, Spain, Poland, Italy, Germany

## Data
[GeoLocation – Geoguessr Images (50K)](https://www.kaggle.com/datasets/ubitquitin/geolocation-geoguessr-images-50k) (Kaggle). After the integrity checks, the selection of 10 countries, a cap of 2,000 images per country and near-duplicate removal: 13,527 images (9,661 train / 1,933 validation / 1,933 test). The processed images are not shared, because the license of the dataset is listed as "Unknown"; notebook 01 rebuilds them from the Kaggle dataset.

## Model
**Baseline (v00).** ResNet50 pretrained on ImageNet, frozen, with a new linear head of 10 outputs (20,490 trainable parameters out of 23.5 million). The input is 224 × 512 to keep the panoramic shape of the screenshots. Because the backbone is frozen, the 2,048 features of each image were computed once and cached, so the head trains in seconds, even without a GPU.

**Final model (v01).** Obtained with a single refinement chain on the validation set: each run changes one thing, and a change is kept only if the validation macro F1 rises by at least 0.005 (with a 95% paired bootstrap interval).
- Kept: 100 epochs for the head; an MLP head (2048 → 512 → 10, ReLU, dropout 0.3); fine-tuning of layer4 (AdamW, learning rate 1e-4, up to 8 epochs, BatchNorm frozen); light augmentation (crops of 80–100% and small brightness, contrast and saturation changes; no horizontal flips, no hue changes, no blur); temperature scaling (T = 1.94).
- Not kept: inverse-frequency class weights.

The test set was not used for any decision: it was evaluated once for the baseline and once for the final model.

## Notebooks (run in order, in Google Colab)
The number is the run order and the suffix is the model version (v00: baseline, v01: final).

| Notebook | What it does | Main outputs |
| --- | --- | --- |
| `notebooks/01_PlonkNet_DataPreparation_v00.ipynb` | Mini ETL, data diagnosis (duplicates, imbalance, resolutions, near-duplicates), country selection, split and export | `splits.csv`, `classes.json`, `plonknet10_256.zip` |
| `notebooks/02_PlonkNet_Training_v00.ipynb` | ResNet50 pretrained on ImageNet, frozen, with a new linear head; training on cached features; evaluation (per-country F1, confusion matrix, calibration) | `plonknet10_baseline_v1.pt`, metrics and figures |
| `notebooks/03_PlonkNet_Prediction_v00.ipynb` | Loads the baseline and predicts the top-5 countries of any image you upload; demo with 20 random Street View images | Predictions (console and chart), `demo_predictions_20.csv` |
| `notebooks/04_PlonkNet_StudySample_GradCAM_v00.ipynb` | Fixed sample of 100 test images, blind manual annotation of the main clue, Grad-CAM of the baseline (layer4) and share of the heat per region, including the game interface | `study_sample_v00.csv`, `gradcam_v00.csv`, figures |
| `notebooks/05_PlonkNet_Refinement_v01.ipynb` | Refinement chain (7 runs) on validation, single test evaluation of v00 vs. v01, and a 10-epoch sensitivity check | `plonknet10_v01.pt`, experiment log, figures |
| `notebooks/06_PlonkNet_Prediction_v01.ipynb` | Loads the final model and predicts the top-5 countries of any image you upload; demo of v00 vs. v01 on the same 20 images | Predictions (console and chart) |

The `outputs/` folder contains the small results of the baseline: class list, split, metrics per epoch, results, demo predictions and figures. The results of notebooks 04–06 are in the notebooks themselves and in the report.

## Report
- `report/PlonkNet10_report.pdf`: final report (IEEE conference format).
- `report/annotations_v00.xlsx`: manual annotations of the 100 images of the Grad-CAM study (notebook 04).

## Model weights
The weights and the cached features are too large for GitHub. They are available in this Drive folder: https://drive.google.com/drive/folders/1cvJU1xJKnrCvmUxH2qyRhXois4tjetzW?usp=sharing
- `plonknet10_baseline_v1.pt`: baseline (v00)
- `plonknet10_v01.pt`: final model (v01)

## Future work
- An external test set from another source (for example the Streetview by Country dataset, used only for evaluation), to measure how robust both models are to other image sources.
- Grad-CAM of the final model, included in the prediction notebook.
- A study with several human players on the same images (notebook 04 can export a blind set of 50 images).
- Masking the game interface, several seeds, a higher input resolution and other backbones.

## Stack
Python · PyTorch · torchvision · scikit-learn · pandas · Google Colab

## Author
Evan André Santana Pacheco — Tecnológico de Monterrey, Campus Querétaro
