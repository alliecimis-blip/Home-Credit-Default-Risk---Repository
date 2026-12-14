import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import load_data


class LoadHomeCreditTrainTests(unittest.TestCase):
    def test_reads_csv_from_local_project_data_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            project_dir = Path(temp_dir)
            data_dir = project_dir / "data"
            data_dir.mkdir()
            csv_path = data_dir / "application_train.csv"
            pd.DataFrame({"TARGET": [0, 1]}).to_csv(csv_path, index=False)

            with patch.object(Path, "resolve", return_value=project_dir / "src/load_data.py"):
                with patch.object(load_data, "KAGGLE_INPUT_DIR", project_dir / "missing"):
                    with patch("pathlib.Path.cwd", return_value=project_dir):
                        result = load_data.load_home_credit_train()

        self.assertEqual(result["TARGET"].tolist(), [0, 1])

    def test_reads_csv_from_local_kaggle_input_tree(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_dir = Path(temp_dir)
            csv_path = input_dir / "home-credit-default-risk" / "application_train.csv"
            csv_path.parent.mkdir(parents=True)
            pd.DataFrame({"TARGET": [0, 1]}).to_csv(csv_path, index=False)

            with patch.object(load_data, "KAGGLE_INPUT_DIR", input_dir):
                with patch.object(load_data.kagglehub, "competition_download") as download:
                    result = load_data.load_home_credit_train()

        download.assert_not_called()
        self.assertEqual(result["TARGET"].tolist(), [0, 1])

    def test_reads_csv_from_downloaded_dataset_tree(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir)
            csv_path = dataset_dir / "nested" / "application_train.csv"
            csv_path.parent.mkdir()
            pd.DataFrame({"TARGET": [1]}).to_csv(csv_path, index=False)

            with patch.object(load_data, "KAGGLE_INPUT_DIR", dataset_dir / "missing"):
                with patch.object(
                    load_data.kagglehub,
                    "competition_download",
                    return_value=str(dataset_dir),
                ):
                    result = load_data.load_home_credit_train()

        self.assertEqual(result["TARGET"].tolist(), [1])

    def test_reads_csv_from_downloaded_dataset_direct_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir)
            csv_path = dataset_dir / "application_train.csv"
            pd.DataFrame({"TARGET": [1]}).to_csv(csv_path, index=False)

            with patch.object(load_data, "KAGGLE_INPUT_DIR", dataset_dir / "missing"):
                with patch.object(
                    load_data.kagglehub,
                    "competition_download",
                    return_value=str(dataset_dir),
                ):
                    result = load_data.load_home_credit_train()

        self.assertEqual(result["TARGET"].tolist(), [1])

    def test_raises_when_csv_is_missing_after_download(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir)
            with patch.object(load_data, "KAGGLE_INPUT_DIR", dataset_dir / "missing"):
                with patch.object(
                    load_data.kagglehub,
                    "competition_download",
                    return_value=str(dataset_dir),
                ):
                    with self.assertRaises(FileNotFoundError):
                        load_data.load_home_credit_train()

    def test_reports_actionable_error_when_kaggle_is_not_authenticated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir)
            with patch.object(load_data, "KAGGLE_INPUT_DIR", dataset_dir / "missing"):
                with patch.object(
                    load_data.kagglehub,
                    "competition_download",
                    side_effect=RuntimeError("User is not authenticated"),
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "Place application_train.csv"
                    ):
                        load_data.load_home_credit_train()


if __name__ == "__main__":
    unittest.main()
