# mamo-density

Binary breast-density classification on CBIS-DDSM (CC view):
- **Task 1:** ImageNet ResNet-18 with a frozen backbone; only the classification head is trained.
- **Task 2:** a controlled test of whether Qwen3-VL-2B-Instruct (no fine-tuning) actually uses the image. It uses a single-image prompt, a uniform-gray control and an image-order swap test.

Labels come from the CSV `breast_density` field: categories 1–2 → lower (0), 3–4 → higher (1).
The report is in [`report/report.md`](report/report.md). Data decisions are in [`outputs/data_notes.md`](outputs/data_notes.md), and protocol deviations in [`DEVIATIONS.md`](DEVIATIONS.md).

## Setup (Windows, NVIDIA GPU)

Tested on Windows 11, RTX 5070 (12 GB), driver 617.42, Python 3.13.0.

**PyTorch must be the CUDA 12.8 build (`cu128`).** Older builds fail on RTX 50-series GPUs with "no kernel image".

```powershell
py -3.13 -m venv venv
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python -m pip install pydicom pandas numpy scikit-learn matplotlib pillow transformers accelerate
```

Exact versions are in [`requirements-lock.txt`](requirements-lock.txt) (`pip freeze`): torch 2.11.0+cu128, torchvision 0.26.0+cu128, transformers 5.24.1, pydicom 3.0.2. To reproduce them exactly:

```powershell
venv\Scripts\python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

To check the GPU:

```powershell
venv\Scripts\python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

## Data (not in this repo)

1. Download the two NBIA manifests in [`manifests/`](manifests/) (Mass-Training and Mass-Test full mammogram images) with the NBIA Data Retriever.
   - Directory type: **Descriptive**
   - Target folder: e.g. `C:\cbis-ddsm-raw`, outside the repo
   - Size: ~49 GB, 1592 DICOMs (CC + MLO). MLO images are ignored by the code.
2. Put the description CSVs in `data/csv/`:
   - `mass_case_description_train_set.csv`
   - `mass_case_description_test_set.csv`

`data/` and `*.dcm` are git-ignored. DICOM files are never committed.

## Run order

| # | Command | Output |
|---|---|---|
| 1 | `venv\Scripts\python src\prepare_labels.py` | `splits/split.csv`, `outputs/split_counts.csv`, `outputs/data_flow.csv`, `outputs/exclusions.csv` |
| 2 | `venv\Scripts\python src\preprocess.py --raw C:\cbis-ddsm-raw` | `data/cache_224/`, `data/cache_512/`, `outputs/dicom_map.csv`, `outputs/preprocess_log.csv` (re-runnable; skips done images) |
| 3 | `venv\Scripts\python src\inspect_samples.py` | `outputs/inspect_10.png`, `outputs/inspect_10_512.png` |
| 3b | `venv\Scripts\python src\inspect_samples.py --n-per-class 20 --name inspect_text_40 --splits train,val` | `outputs/inspect_text_40.png`, `outputs/inspect_text_40_512.png` (film-text check, train+val only) |
| 4 | `venv\Scripts\python src\train_cnn.py` | `outputs/checkpoints/resnet18_best.pt` (git-ignored), `outputs/cnn_train_log.csv`, `outputs/cnn_config.json`, `outputs/cnn_val_predictions.csv`, `outputs/cnn_curves.png` |
| 5 | `venv\Scripts\python src\eval_cnn.py` | **Runs once on test.** `outputs/cnn_test_metrics.json` (with bootstrap 95% CIs and majority baseline), `outputs/cnn_test_predictions.csv`, confusion matrix, `outputs/errors/` |
| 6 | `venv\Scripts\python src\select_vlm_eval.py` | `splits/vlm_eval_40.csv`, `splits/pairs_20.csv` (from `split.csv` only; already committed) |
| 7 | `venv\Scripts\python src\vlm_official_example.py` | official model-card example (downloads ~4.3 GB model) |
| 8 | `venv\Scripts\python src\vlm_smoke.py` | `outputs/vlm_smoke/` (5 val images, 2 val pairs) |
| 9 | `venv\Scripts\python src\run_vlm.py` | **Runs once on test.** `outputs/vlm_test/single.jsonl`, `gray.jsonl`, `pairs.jsonl`, `run_meta.json` |
| 10 | `venv\Scripts\python src\analyze_task2.py` | `outputs/vlm_test/task2_results.json`, `task2_summary.md`, `task2_per_image.csv`, `task2_pairs.csv` |

### Tests

```powershell
venv\Scripts\python -m unittest discover -s tests -v
```

[`tests/test_prepare_labels.py`](tests/test_prepare_labels.py) feeds small fake CSV rows through the label-cleaning code and checks the outcome for each case:
- missing, invalid or conflicting density;
- an image ID that disagrees with the row's patient ID, train/test prefix, side or view;
- multi-lesion de-duplication and MLO filtering;
- the invariants of the committed `splits/split.csv`.

These tests use only the standard library (`unittest`), so nothing extra is installed.

Steps 5 and 9 refuse to overwrite existing test outputs. Re-running them needs `--force` and an entry in `DEVIATIONS.md`.

The frozen Task 2 settings (prompts with SHA-256, decoding, image size, parser, `PRIMARY_PARSE = "strict"`) are in [`src/vlm_config.py`](src/vlm_config.py).

## Repository layout

```
manifests/   NBIA download manifests
splits/      split.csv, vlm_eval_40.csv, pairs_20.csv
src/         all code (see run order)
outputs/     metrics, predictions, logs, figures (checkpoints git-ignored)
report/      report.md (<= 3 pages)
data/        (git-ignored) CSV copies and PNG caches
```

## Determinism

- **Seeds:** 42 everywhere (split, sampling, training, bootstrap).
- **CNN:** `cudnn.deterministic=True`, `num_workers=0`.
- **VLM:** greedy decoding (`do_sample=False`), model revision pinned to `89644892e4d85e24eaac8bacfd4f463576704203`.
