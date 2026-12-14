# Home Credit Default Risk

## Project contents

The repository includes a data loader, a logistic-regression baseline, and a notebook for LightGBM tuning, probability calibration, SHAP explanations, and validation-slice analysis. The notebook computes its metrics when run; it does not rely on the previously reported hard-coded results.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Dataset access

`src/load_data.py` loads `application_train.csv` in this order:

1. Reads a supplied path or `HOME_CREDIT_TRAIN_CSV`.
2. Searches the current directory and `data/application_train.csv`.
3. Recursively searches `/kaggle/input`, if that directory exists.
4. Otherwise, downloads the `home-credit-default-risk` competition data through `kagglehub` and searches the downloaded directory.

The loader reads a local or already-mounted Kaggle dataset when available and otherwise uses `kagglehub.competition_download(...)`. Before running the notebook's data cell when downloading, run its Kaggle authentication cell. `kagglehub.login()` prompts for the API token in a password widget, validates it, and does not write the token into the notebook. In Colab, you can alternatively add a `KAGGLE_API_TOKEN` secret in the Colab Secrets panel and grant the notebook access to it. Never paste the token directly into notebook source or commit it to the repository.

## Checks

Run these from the repository root with the virtual environment activated:

```bash
python -m pip check
python -m compileall -q src
python -m unittest discover -s tests -v
```

To also verify dataset access and loading (this may download the competition data):

```bash
python -c "from src.load_data import load_home_credit_train; df = load_home_credit_train(); print(df.shape); print(df['TARGET'].value_counts(dropna=False))"
```

Open `notebooks/home_credit_modeling.ipynb` in VS Code or Jupyter and run its cells from top to bottom to execute the modeling workflow. The tuning and calibration stages can take several minutes on the full dataset.

## Repository contents

- `src/load_data.py` — loads the training CSV into a pandas DataFrame.
- `src/modeling.py` — fits and evaluates a real logistic-regression baseline.
- `notebooks/home_credit_modeling.ipynb` — LightGBM, calibration, explanations, and slice analysis.
- `tests/` — focused tests for data loading and baseline evaluation.
- `requirements.txt` — Python package dependencies.
- `README.md` — setup and validation instructions.
