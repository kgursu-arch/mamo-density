# mamo-density

Two separate projects on the public CBIS-DDSM mammography dataset. Each has its own "Task 1" and "Task 2".

| Project | Question | Reports |
|---|---|---|
| **(a) Breast density + Qwen** (earlier work, git tag `density-final`) | Low vs high breast density; does a vision-language model really use the image? | [Report (PDF)](report/report.pdf) |
| **(b) Mass classification** (benign vs malignant) | Task 1: image degradation and leaving uncertain cases for review. Task 2: MC Dropout, Bayesian layer, conformal prediction | [Task 1 report (PDF)](report/mass/task1/report.pdf) · [Task 2 report (PDF)](report/mass/task2/report.pdf) · [Task 2 stage 1 note (PDF)](report/mass/task2/stage1_note.pdf) · [make_moons notebook](notebooks/make_moons.ipynb) |

Setup is shared. To run project (b), go to [Mass classification project](#mass-classification-project-benign-vs-malignant-crops). Reports are in Turkish. Research code, not for clinical use.

**Dataset credit:** Sawyer-Lee, R., Gimenez, F., Hoogi, A., & Rubin, D. (2016). *Curated Breast Imaging Subset of Digital Database for Screening Mammography (CBIS-DDSM)*. The Cancer Imaging Archive. https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY (CC BY 3.0). The example images in this repository are cropped, resized or blurred versions of it.

## Density project

This project classifies breast density on CBIS-DDSM full mammograms (CC view) into two groups using the CSV `breast_density` field: lower (1–2) and higher (3–4). Task 1 trains an ImageNet ResNet-18 with a frozen backbone; only the classification head is trained. Task 2 runs a controlled test of whether Qwen3-VL-2B-Instruct (no fine-tuning) actually uses the image. The report is [`report/report.pdf`](report/report.pdf) (3 pages); all detailed notes are in [`docs/notes.md`](docs/notes.md).

### Results (held-out test set)

| Task | Model | n | Balanced acc. | Other |
|---|---|---|---|---|
| 1 | ResNet-18, head only | 170 | **0.847** [0.786, 0.897] | AUROC 0.916 [0.869, 0.953] |
| 1 | Majority class | 170 | 0.500 | AUROC 0.500 |
| 2 | ResNet-18 / Qwen3-VL-2B (strict) | 40 | 0.825 / 0.475 | VLM: 39/40 HIGHER |
| 2 | Qwen3-VL-2B gray control / order test | 40 / 20 | – | 0/40 definite answers; 0/20 correct pairs |

## Setup (Windows, NVIDIA RTX 50-series → CUDA 12.8 build)

```powershell
py -3.13 -m venv venv
venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python -m pip install pydicom pandas numpy scikit-learn matplotlib pillow transformers accelerate idc-index ipykernel nbconvert
venv\Scripts\python -m unittest discover -s tests -v
```

Exact pinned versions (`requirements-lock.txt`):

```powershell
venv\Scripts\python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

`report_to_pdf.py` also needs Google Chrome in `C:\Program Files\Google\Chrome\Application\`.

## Data

**Description CSVs (both projects):** download `mass_case_description_train_set.csv` and `mass_case_description_test_set.csv` from the TCIA CBIS-DDSM page (https://www.cancerimagingarchive.net/collection/cbis-ddsm/) and put them in `data/csv/` (create the folder; it is git-ignored).

**Full mammograms (density project only):** from the TCIA CBIS-DDSM collection page (https://www.cancerimagingarchive.net/collection/cbis-ddsm/), download the Mass-Training and Mass-Test full mammogram DICOMs with the NBIA manifests in `manifests/`; keep them outside the repo (~49 GB).

**Mass lesion crops (mass classification project only):** the grayscale CC mass crops (not the ROI masks) come from NCI Imaging Data Commons (IDC v25) through `idc-index`, no login needed. One command downloads the 784 crops (607 train + 177 test, ~240 MB), checks the pixels (no mask, not full-mammogram size) and writes `manifest.csv` next to the files and a copy to `outputs/crops_manifest.csv`:

```powershell
venv\Scripts\python src\download_crops.py --out C:\cbis-ddsm-raw\idc_mass_cc_crops
```

It needs `data/csv/` and `outputs/preprocess_log.csv` (in the repo; the full-mammogram sizes for the size check). Why the script does not just filter on `SeriesDescription`: see "Veri işleme kararı: IDC kırpımları" in [`docs/notes.md`](docs/notes.md).

## Run order, density project

`prepare_labels` → `preprocess` → `inspect_samples` → `train_cnn` → `eval_cnn` (test, once) → `select_vlm_eval` → `vlm_official_example` → `vlm_smoke` → `run_vlm` (test, once) → `analyze_task2` → `make_report_figs` → `report_to_pdf`. Each runs as `venv\Scripts\python src\<name>.py`; arguments and outputs are listed in `docs/notes.md`.

## Mass classification project (benign vs malignant crops)

All rules were locked before the test was opened: [`LOCKED_RULES.md`](LOCKED_RULES.md). Before starting: finish Setup and put the two CSVs in `data/csv/`. The crops must be in `C:\cbis-ddsm-raw\idc_mass_cc_crops`; for another folder, change `CROPS_DIR` in `src/mass/mass_common.py` too.

The repository holds the official results but not the model weights, and the scripts refuse to overwrite results. So in a fresh clone, first move the committed results aside (to compare with later):

```powershell
New-Item -ItemType Directory committed_results\task2 | Out-Null
Move-Item outputs\mass\training, outputs\mass\task1, outputs\mass\dev committed_results
Move-Item outputs\mass\task2\test, outputs\mass\task2\conformal_q.json, outputs\mass\task2\cal_scores.csv committed_results\task2
```

Then, in this order:

```powershell
venv\Scripts\python src\download_crops.py --out C:\cbis-ddsm-raw\idc_mass_cc_crops   # 784 crops, ~240 MB
venv\Scripts\python src\mass\mass_labels.py      # labels, patient-level split
venv\Scripts\python src\mass\mass_images.py      # 224x224 PNG cache
venv\Scripts\python src\mass\mass_features.py    # frozen ResNet-18 features, 5 conditions
venv\Scripts\python -m nbconvert --to notebook --execute --inplace notebooks\make_moons.ipynb
venv\Scripts\python src\mass\mass_train.py       # both heads; T and thresholds from val
venv\Scripts\python src\mass\mass_task1.py --split val                   # rehearsal, not a result
venv\Scripts\python src\mass\mass_task1.py --split test --confirm-test   # official test, once
venv\Scripts\python src\mass\mass_task1_figs.py  # report figures
venv\Scripts\python src\report_to_pdf.py report\mass\task1\report.md 8
venv\Scripts\python src\report_to_pdf.py report\mass\task2\stage1_note.md --compact
venv\Scripts\python src\mass\mass_task2_cal.py   # Task 2: conformal q from the 84 cal cases
venv\Scripts\python src\mass\mass_task2.py --split val                   # rehearsal, not a result
venv\Scripts\python src\mass\mass_task2.py --split test --confirm-test   # MC Dropout, Bayes, conformal; once
venv\Scripts\python src\mass\mass_task2_figs.py  # report example figure
venv\Scripts\python src\report_to_pdf.py report\mass\task2\report.md 8 --compact
venv\Scripts\python -m unittest discover -s tests
```

The evaluation scripts stop if the weights, the locked values or q differ from the locked versions (SHA-256). On other hardware or package versions, training can give slightly different weights; the scripts then stop on purpose. The committed results can still be checked without data or weights: the unit tests compare every number in both reports with the result files. In a fresh clone 5 of the 99 tests are skipped because they need the CSVs, features or weights. Task 2 reads the deterministic test predictions from the Task 1 output. PNGs, features and weights stay in `data/mass/` (git-ignored); results are in `outputs/mass/`.

## Folders

| Folder | Contents |
|---|---|
| `manifests/` | NBIA download manifests |
| `splits/` | `split.csv`, `vlm_eval_40.csv`, `pairs_20.csv`; `splits/mass/` for the mass project |
| `src/` | all code; `src/mass/` for the mass project |
| `notebooks/` | `make_moons.ipynb` |
| `tests/` | unit tests (label cleaning, split invariants, crop selection rule); `tests/mass/` for the mass project |
| `outputs/` | final metrics, predictions, test outputs; `crops_manifest.csv` (IDC crop download); `outputs/inspect/` visual checks; `outputs/dev/` smoke/dry runs (not results); `outputs/qc/` crop previews (git-ignored); `outputs/mass/` mass project results |
| `report/` | `report.md`, `report.pdf`, `figs/`; `report/mass/` for the mass project |
| `docs/` | `notes.md`: all detailed notes and decisions |
| `data/` | git-ignored CSV copies and PNG caches |

Protocol deviations: [`DEVIATIONS.md`](DEVIATIONS.md).
