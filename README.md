# Diagnostic Lab Turnaround MLOps

A reproducible machine-learning project that predicts whether a laboratory sample is at risk of missing its promised turnaround deadline. The project demonstrates a complete local MLOps lifecycle: synthetic data generation, feature engineering, model comparison and selection, locked-test evaluation, batch prediction, and a REST API.

> **Important:** All bundled data is synthetic. This project is an educational MLOps demonstration, not a validated clinical or operational decision-making system.

## Contents

- [Project at a glance](#project-at-a-glance)
- [How the workflow works](#how-the-workflow-works)
- [Model and data design](#model-and-data-design)
- [Quick start](#quick-start)
- [Run tests and CI](#run-tests-and-ci)
- [Make batch predictions](#make-batch-predictions)
- [Run the REST API](#run-the-rest-api)
- [Inspect experiments](#inspect-experiments)
- [GitHub Actions token and secrets](#github-actions-token-and-secrets)
- [Project map](#project-map)

## Project at a glance

The classifier returns a binary prediction:

| Prediction | Meaning |
| --- | --- |
| `1` | Deadline at risk |
| `0` | On schedule |

It takes eight sample and laboratory-operation inputs:

| Input column | Meaning | Validation |
| --- | --- | --- |
| `pending_samples` | Number of pending samples | Finite number, at least 0 |
| `test_complexity` | Test complexity index | Finite number, greater than 0 |
| `analyzer_availability` | Analyzer availability, percent | Finite number from 0 to 100 |
| `staff_on_duty` | Number of staff on duty | Finite number, at least 0 |
| `reagent_stock` | Reagent stock, percent | Finite number from 0 to 100 |
| `promised_turnaround` | Promised turnaround, minutes | Finite number, greater than 0 |
| `recent_downtime` | Recent downtime, minutes | Finite number, at least 0 |
| `urgent_batch` | Whether the sample is in an urgent batch | `0` or `1` |

The shared feature pipeline normalizes inputs and derives additional signals such as samples per staff member and queue load during analyzer downtime. Serving validates the input constraints above; values outside the training ranges are not automatically rejected if they meet those constraints.

## How the workflow works

The end-to-end entry point is [`flows/training_flow.py`](flows/training_flow.py). Run it from the repository root with `python -m flows.training_flow`.

```text
Synthetic V1 + V2
        |
        v
Versioned train / validation / locked-test splits
        |
        v
Shared feature transforms -> feature store
        |
        v
Cross-validation + candidate training -> validation-based model selection
        |
        v
Frozen model + selection metadata
        |
        v
Locked-test evaluation -> reports, plots, and MLflow
        |
        +----> Batch CSV prediction
        +----> FastAPI /health and /predict
```

1. **Generate reproducible data.** [`src/generate_data.py`](src/generate_data.py) creates two deterministic synthetic datasets: V1 (800 rows) represents normal operation; V2 (400 rows) represents a seasonal surge. Each dataset is stratified into 60% train, 20% validation, and 20% test splits. A manifest records dataset metadata and checksums.
2. **Build features.** [`src/train.py`](src/train.py) calls the shared transforms in [`src/features.py`](src/features.py) to create the feature table and catalog. The same transformations are used when serving predictions.
3. **Compare and select models.** Training compares feature sets and candidate models using training cross-validation, then evaluates candidates on validation data. The selection rule is highest pooled validation macro F1, followed by macro recall and model simplicity. The locked test split is not read during this step.
4. **Freeze the selected pipeline.** The chosen model and baseline are saved under `models/`; the `FROZEN` marker prevents accidental replacement. Set `REFIT=1` only when you intentionally want to train and freeze a replacement.
5. **Evaluate once on the locked test set.** [`src/evaluate.py`](src/evaluate.py) measures the frozen model and baseline on the test data and writes metrics and plots. Test results are not used to select or refit the model.
6. **Track the run.** Training and evaluation log local experiments to MLflow. The flow writes a summary to `reports/workflow_result.json`.

### Generated data and files

| Dataset | Rows | Train | Validation | Locked test | Purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| V1 | 800 | 480 | 160 | 160 | Normal-operation synthetic distribution |
| V2 | 400 | 240 | 80 | 80 | Seasonal-surge distribution with increased queue pressure |

The generated target is `deadline_missed`. It is based on a synthetic risk score plus random noise, and is included to make this a reproducible ML demonstration—not as a source of clinical ground truth. The label equation and latent noise are excluded from model features. V2 intentionally shifts the data distribution to make evaluation across operating conditions visible.

Generated split files include [`data/splits/pooled_train.csv`](data/splits/pooled_train.csv), [`data/splits/pooled_val.csv`](data/splits/pooled_val.csv), and [`data/splits/pooled_test.csv`](data/splits/pooled_test.csv), along with separate V1 and V2 splits. The seeds, row counts, label rates, and SHA-256 checksums are recorded in [`data/manifest.json`](data/manifest.json).

### Features, models, and evaluation

[`src/features.py`](src/features.py) defines four comparable feature sets: `base`, `ratios`, `queue`, and `full`. They combine normalized raw inputs with optional derived features such as samples per staff member, downtime relative to promised turnaround, and queue load while analyzers are unavailable. The feature-store catalog is written to [`feature_store/feature_catalog.json`](feature_store/feature_catalog.json).

The training step compares a logistic-regression baseline against tuned logistic regression, random forest, and histogram gradient boosting candidates. Five-fold stratified cross-validation is used on training data; candidate thresholds are chosen from out-of-fold training predictions, and final candidate choices are assessed on validation data. The selected pipeline, baseline, feature set, threshold, and selection metadata are persisted under `models/`, including `models/selection.json` after training.

The locked-test evaluator records macro F1, macro precision/recall, accuracy, positive-class precision/recall, confusion matrices, and ROC AUC for each model, separately for V1, V2, and pooled test rows. It also reports a synthetic generator-reference score, explicitly marked as not deployed. Training comparisons and evaluation outputs include:

- `reports/feature_comparison.csv` and `reports/model_comparison.csv`
- `reports/test_metrics.json` and `reports/workflow_result.json`
- `reports/drift_train.csv` and `reports/training.log`
- `reports/figures/` charts for class balance, feature/model comparisons, distribution shift, architecture, confusion matrices, and ROC curves

These are generated when you run the flow; they may not all exist in a fresh checkout. See [`src/train.py`](src/train.py), [`src/evaluate.py`](src/evaluate.py), and [`src/plots.py`](src/plots.py) for the corresponding implementation.

The flow creates or updates these local outputs:

| Output | Contents |
| --- | --- |
| [`data/raw/`](data/raw/) | Generated V1 and V2 data |
| [`data/splits/`](data/splits/) | Versioned and pooled train, validation, and test splits |
| [`feature_store/`](feature_store/) | Transformed features and feature catalog |
| `models/` | Frozen model artifacts, selection metadata, and freeze marker |
| `reports/` | Training comparisons, evaluation metrics, workflow summary, and plots |
| `mlruns/` | Local MLflow tracking store |

If a frozen model already exists, training stops rather than silently overwriting it:

```bash
REFIT=1 python -m flows.training_flow
```

## Quick start

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and run the complete workflow:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m flows.training_flow
```

The first training run may take a few minutes. The flow generates its data and local outputs automatically. To reproduce it from a clean checkout, install dependencies and run the flow; no external dataset or token is needed.

## Run tests and CI

Run the test suite locally:

```bash
pytest -v
```

The GitHub Actions workflow is [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Its `test` job runs on `ubuntu-latest` and performs these steps:

1. Checks out the repository with `actions/checkout@v4`.
2. Sets up Python 3.11 with `actions/setup-python@v5` and pip caching.
3. Upgrades pip and installs [`requirements.txt`](requirements.txt).
4. Runs `pytest -v`, which exercises data generation, feature transformations, serving validation, API behavior, and the batch CLI.

The workflow runs automatically for pushes and pull requests targeting `main` or `master`. It also supports manual dispatch. To start it manually, open the repository’s [Actions page](https://github.com/suresurya/diagnostic-lab-turnaround-mlops/actions), choose **Diagnostic Lab MLOps CI**, and select **Run workflow**. View each run and its test output from that page. This CI job tests the code; it does not train a model or deploy the API. Model-dependent prediction tests skip when no frozen model artifact is present.

## Make batch predictions

Batch scoring needs a trained, frozen model. The input CSV must include `record_id` and all eight feature columns. [`examples/demo_samples.csv`](examples/demo_samples.csv) is a ready-to-run example:

```bash
python predict.py \
  --input examples/demo_samples.csv \
  --output reports/demo_predictions.csv
```

The output contains `record_id` and `prediction`. Missing columns or invalid records are reported as errors. The command-line implementation is [`predict.py`](predict.py), and input checks shared with the API are in [`src/validation.py`](src/validation.py).

## Run the REST API

Start the API after training:

```bash
uvicorn api.main:app --reload
```

Open the interactive API reference at <http://127.0.0.1:8000/docs>. Check model readiness:

```bash
curl http://127.0.0.1:8000/health
```

Submit a sample for prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "pending_samples": 168,
    "test_complexity": 9.2,
    "analyzer_availability": 45,
    "staff_on_duty": 3,
    "reagent_stock": 18,
    "promised_turnaround": 40,
    "recent_downtime": 75,
    "urgent_batch": 1
  }'
```

The API is implemented in [`api/main.py`](api/main.py). `/predict` returns a `prediction` (`0` or `1`) and a readable `result` label. Invalid inputs return HTTP `422`. `/health` loads the model and reports its frozen status and available selection metadata.

## Inspect experiments

Training and evaluation use a local MLflow tracking store. After running the workflow, start the UI:

```bash
mlflow ui --backend-store-uri ./mlruns
```

Then open <http://127.0.0.1:5000>.

## GitHub Actions token and secrets

**There is no personal GitHub Actions token to put in this README.** GitHub creates a short-lived `GITHUB_TOKEN` for each workflow run. The current CI only checks out the repository, installs dependencies, and runs tests; it does not need a manually supplied token or any repository secrets. The workflow explicitly limits its built-in token to read-only repository contents access.

The `contents: read` permission is declared at the job level in the workflow. `actions/checkout` uses the automatically provided token for repository access; the token is not a permanent value and is not something to copy into the repository.

If you later add a step that needs an external credential:

1. Add it in the repository’s **Settings → Secrets and variables → Actions → New repository secret**. Give it a descriptive name such as `SERVICE_TOKEN`.
2. Reference the secret through the step’s environment, never by writing the credential in the workflow, README, source code, or logs:

   ```yaml
   - name: Call the external service
     env:
       SERVICE_TOKEN: ${{ secrets.SERVICE_TOKEN }}
     run: python scripts/call_service.py
   ```

3. For GitHub API operations, grant the built-in `GITHUB_TOKEN` only the specific permissions needed by the job (for example, additional write permissions only when the workflow must create or update repository resources). Do not print secrets with `echo` or expose them in command-line arguments.

Repository secrets are generally unavailable to workflows triggered from forks for security reasons. The current CI does not rely on secrets, so forked pull requests can run the test workflow without a personal token.

## Project map

### Workflow, data, and model

| File or folder | Purpose |
| --- | --- |
| [`flows/training_flow.py`](flows/training_flow.py) | Prefect orchestration: prepare data, train/select, then evaluate locked test |
| [`src/config.py`](src/config.py) | Shared paths, column definitions, seeds, and dataset sizes |
| [`src/generate_data.py`](src/generate_data.py) | Deterministic synthetic data generation, splits, and manifest |
| [`src/data.py`](src/data.py) | Load versioned and pooled data splits |
| [`src/features.py`](src/features.py) | Input normalization and shared feature transformations |
| [`src/train.py`](src/train.py) | Feature/model comparison, selection, freezing, and MLflow logging |
| [`src/modeling.py`](src/modeling.py) | Custom model components used by the training pipeline |
| [`src/evaluate.py`](src/evaluate.py) | Frozen-model evaluation on locked test splits |
| [`src/plots.py`](src/plots.py) | Workflow and evaluation visualizations |
| [`src/utils.py`](src/utils.py) | JSON and shared utility functions |
| [`data/manifest.json`](data/manifest.json) | Generated dataset metadata and checksums |
| [`data/raw/lab_tat_v1.csv`](data/raw/lab_tat_v1.csv), [`data/raw/lab_tat_v2.csv`](data/raw/lab_tat_v2.csv) | Generated raw synthetic datasets |
| [`data/splits/`](data/splits/) | Per-version and pooled train, validation, and locked-test CSV files |
| [`feature_store/feature_catalog.json`](feature_store/feature_catalog.json) | Feature names and descriptions |
| [`feature_store/lab_tat_features.csv`](feature_store/lab_tat_features.csv) | Generated feature table |

### Prediction, testing, and automation

| File or folder | Purpose |
| --- | --- |
| [`predict.py`](predict.py) | Command-line CSV batch predictor |
| [`src/serving.py`](src/serving.py) | Load the frozen model for prediction |
| [`src/validation.py`](src/validation.py) | Shared request and CSV input validation |
| [`api/main.py`](api/main.py) | FastAPI health and prediction endpoints |
| [`scripts/demo_api.py`](scripts/demo_api.py) | API demonstration client |
| [`tests/test_data.py`](tests/test_data.py) | Data generation and split tests |
| [`tests/test_features.py`](tests/test_features.py) | Feature transformation tests |
| [`tests/test_api_and_validation.py`](tests/test_api_and_validation.py) | API, input validation, and CLI tests |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | GitHub Actions test workflow |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| [`pytest.ini`](pytest.ini) | Pytest configuration |

Training outputs such as model binaries and evaluation reports are generated locally and may not be present in a fresh checkout. Run the training flow to create them.
