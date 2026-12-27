# mamo-density

This repository classifies breast density on CBIS-DDSM full mammograms (CC view) into two groups using the CSV `breast_density` field: lower (1–2) and higher (3–4). Task 1 trains an ImageNet ResNet-18 with a frozen backbone; only the classification head is trained. Task 2 runs a controlled test of whether Qwen3-VL-2B-Instruct (no fine-tuning) actually uses the image. The report is [`report/report.pdf`](report/report.pdf) (3 pages); all detailed notes are in [`docs/notes.md`](docs/notes.md).

## Results (held-out test set)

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
venv\Scripts\python -m pip install pydicom pandas numpy scikit-learn matplotlib pillow transformers accelerate idc-index
venv\Scripts\python -m unittest discover -s tests -v
```

Exact pinned versions (`requirements-lock.txt`):

```powershell
venv\Scripts\python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

**Data:** from the TCIA CBIS-DDSM collection page (https://www.cancerimagingarchive.net/collection/cbis-ddsm/), download the Mass-Training and Mass-Test full mammogram DICOMs with the NBIA manifests in `manifests/`; keep them outside the repo (~49 GB). Put the Mass-Training and Mass-Test description CSVs (`mass_case_description_train_set.csv`, `mass_case_description_test_set.csv`) in `data/csv/`.

**Mass lesion crops (mass classification task):** the grayscale CC mass crops (not the ROI masks) come from NCI Imaging Data Commons (IDC v25) through `idc-index`, no login needed. One command downloads the 784 crops (607 train + 177 test, ~240 MB), checks the pixels (no mask, not full-mammogram size) and writes `manifest.csv` next to the files and a copy to `outputs/crops_manifest.csv`:

```powershell
venv\Scripts\python src\download_crops.py --out C:\cbis-ddsm-raw\idc_mass_cc_crops
```

It needs `data/csv/` and `outputs/preprocess_log.csv` (in the repo; the full-mammogram sizes for the size check). Why the script does not just filter on `SeriesDescription`: see "Veri işleme kararı: IDC kırpımları" in [`docs/notes.md`](docs/notes.md).

## Run order

`prepare_labels` → `preprocess` → `inspect_samples` → `train_cnn` → `eval_cnn` (test, once) → `select_vlm_eval` → `vlm_official_example` → `vlm_smoke` → `run_vlm` (test, once) → `analyze_task2` → `make_report_figs` → `report_to_pdf`. Each runs as `venv\Scripts\python src\<name>.py`; arguments and outputs are listed in `docs/notes.md`.

## Mass classification project (benign vs malignant crops)

All rules were locked before the test was opened: [`LOCKED_RULES.md`](LOCKED_RULES.md). Draft reports: [Task 1](report/mass/task1/report.md), [Task 2](report/mass/task2/report.md); concept note: [Task 2 stage 1](report/mass/task2/stage1_note.md). Needs the crops from the step above in `C:\cbis-ddsm-raw\idc_mass_cc_crops` and the CSVs in `data/csv/`. Run in this order:

```powershell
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

`mass_train.py`, `mass_task1.py`, `mass_task2_cal.py` and `mass_task2.py` refuse to overwrite the committed outputs. Task 2 reads the deterministic test predictions from the Task 1 output. PNGs, features and weights stay in `data/mass/` (git-ignored); results are in `outputs/mass/`.

## Folders

| Folder | Contents |
|---|---|
| `manifests/` | NBIA download manifests |
| `splits/` | `split.csv`, `vlm_eval_40.csv`, `pairs_20.csv` |
| `src/` | all code |
| `tests/` | unit tests (label cleaning, split invariants, crop selection rule) |
| `outputs/` | final metrics, predictions, test outputs; `crops_manifest.csv` (IDC crop download); `outputs/inspect/` visual checks; `outputs/dev/` smoke/dry runs (not results); `outputs/qc/` crop previews (git-ignored) |
| `report/` | `report.md`, `report.pdf`, `figs/` |
| `docs/` | `notes.md`: all detailed notes and decisions |
| `data/` | git-ignored CSV copies and PNG caches |

Protocol deviations: [`DEVIATIONS.md`](DEVIATIONS.md).
