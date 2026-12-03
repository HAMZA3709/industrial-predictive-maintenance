from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import (DataValidationError, FD001_COLUMNS,
                              infer_induction_trajectories, load_fd001,
                              load_induction)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_fd001_schema_and_integrity():
    df = load_fd001(RAW / "train_FD001.txt")
    assert list(df.columns) == FD001_COLUMNS
    assert df.shape == (20631, 26)
    assert df.engine_id.nunique() == 100
    assert not df.isna().any().any()


def test_fd001_rejects_wrong_format(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text("1 1 0.1 0.2\n1 2 0.1 0.2\n")
    with pytest.raises(DataValidationError):
        load_fd001(bad)


def test_fd001_missing_file():
    with pytest.raises(FileNotFoundError):
        load_fd001(RAW / "nope.txt")


def test_induction_columns_and_trajectories():
    df = load_induction(RAW / "induction_OTG_motor.csv")
    assert df.shape[0] == 11500
    assert df.trajectory_id.nunique() == 50
    assert set(df.groupby("trajectory_id").size()) == {230}
    assert df.step.max() == 229


def test_trajectory_inference_synthetic():
    rul = np.r_[np.linspace(5000, 0, 10), np.linspace(7000, 0, 10)]
    ids = infer_induction_trajectories(rul)
    assert ids.tolist() == [0] * 10 + [1] * 10


def test_induction_missing_column(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(p, index=False)
    with pytest.raises(DataValidationError):
        load_induction(p)
