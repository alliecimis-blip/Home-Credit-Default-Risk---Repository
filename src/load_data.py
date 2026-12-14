from pathlib import Path
import os
import kagglehub
import pandas as pd

KAGGLE_INPUT_DIR = Path("/kaggle/input")


def load_home_credit_train(filename: str = "application_train.csv") -> pd.DataFrame:
    supplied_path = Path(filename)
    explicit_candidates = []
    if supplied_path.is_absolute():
        explicit_candidates.append(supplied_path)
    else:
        repository_root = Path(__file__).resolve().parent.parent
        explicit_candidates.extend(
            [
                Path.cwd() / supplied_path,
                Path.cwd() / "data" / supplied_path.name,
                repository_root / supplied_path,
                repository_root / "data" / supplied_path.name,
            ]
        )

    environment_path = os.getenv("HOME_CREDIT_TRAIN_CSV")
    if environment_path:
        explicit_candidates.append(Path(environment_path))

    for candidate in explicit_candidates:
        if candidate.is_file():
            return pd.read_csv(candidate)

    local_matches = (
        sorted(KAGGLE_INPUT_DIR.rglob(filename))
        if KAGGLE_INPUT_DIR.exists()
        else []
    )
    if local_matches:
        return pd.read_csv(local_matches[0])

    try:
        dataset_dir = Path(
            kagglehub.competition_download("home-credit-default-risk")
        )
    except Exception as error:
        raise RuntimeError(
            "Home Credit data was not found locally and KaggleHub could not download it. "
            "Place application_train.csv in the repository data/ directory or set "
            "HOME_CREDIT_TRAIN_CSV to its absolute path."
        ) from error
    direct_path = dataset_dir / filename
    if direct_path.exists():
        return pd.read_csv(direct_path)

    downloaded_matches = sorted(dataset_dir.rglob(filename))
    if not downloaded_matches:
        raise FileNotFoundError(
            f"{filename} not found under {KAGGLE_INPUT_DIR} or {dataset_dir}"
        )
    return pd.read_csv(downloaded_matches[0])
