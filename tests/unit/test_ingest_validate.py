import pytest

from cse383_pipeline.ingest import DatasetNotFoundError, load_dataset
from cse383_pipeline.validate import DataValidationError, raise_if_invalid, validate_columns

COLS = [f"X{i}" for i in range(1, 9)] + ["Y1", "Y2"]


def test_missing_dataset_gives_clear_error(tmp_path):
    with pytest.raises(DatasetNotFoundError, match="does not download"):
        load_dataset(path=tmp_path / "absent.csv")


def test_unsupported_format_rejected(tmp_path):
    f = tmp_path / "data.txt"
    f.write_text("x")
    with pytest.raises(ValueError, match="Unsupported"):
        load_dataset(path=f)


def test_columns_ok_with_extra_target_warning():
    report = validate_columns(COLS)
    assert report.ok
    assert any("Y2" in w for w in report.warnings)


def test_missing_columns_is_error():
    report = validate_columns(["X1", "Y1"])
    assert not report.ok
    with pytest.raises(DataValidationError):
        raise_if_invalid(report)


def test_dataframe_validation_detects_nulls_and_text():
    pd = pytest.importorskip("pandas")
    from cse383_pipeline.validate import validate_dataframe

    df = pd.DataFrame({c: [1.0, 2.0, 3.0] for c in COLS})
    assert validate_dataframe(df).ok
    df.loc[0, "X1"] = None
    df["X2"] = ["a", "b", "c"]
    report = validate_dataframe(df)
    assert not report.ok
    assert any("X1" in e for e in report.errors) and any("X2" in e for e in report.errors)
