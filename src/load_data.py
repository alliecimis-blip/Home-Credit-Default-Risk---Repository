from pathlib import Path
import kagglehub
import pandas as pd


def load_home_credit_train() -> pd.DataFrame:
    local_path = Path("/kaggle/input/home-credit-default-risk/application_train.csv")
    if local_path.exists():
        return pd.read_csv(local_path)

    dataset_dir = Path(kagglehub.competition_download("home-credit-default-risk"))
    return pd.read_csv(dataset_dir / "application_train.csv")
