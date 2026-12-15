"""
tests for detect_target_column in agents_tool.py.
It finds the target as the column in train.csv that is not in test.csv.
"""

import pandas as pd
import pytest

import agent_tools


def write_csv(folder, name, columns):
    """write a tiny csv with the given columns and 2 rows."""
    pd.DataFrame({c: [1, 2] for c in columns}).to_csv(folder / name, index=False)


@pytest.fixture
def data_folder(tmp_path, monkeypatch):
    """points agent_tools at an empty temp data folder."""
    monkeypatch.setattr(agent_tools, "DATA_FOLDER", str(tmp_path))
    return tmp_path


def test_detects_column_missing_from_test(data_folder):
    write_csv(data_folder, 'train.csv', ['id', 'f1', 'f2', 'target'])
    write_csv(data_folder, 'test.csv', ['id', 'f1', 'f2'])

    assert agent_tools.detect_target_column() == 'target'


def test_falls_back_to_sample_submission_without_test(data_folder):
    write_csv(data_folder, 'train.csv', ['id', 'f1', 'fraud'])
    write_csv(data_folder, 'sample_submission.csv', ['id','fraud'])

    assert agent_tools.detect_target_column() == 'fraud'


def test_sample_fallback_ignores_id_case_insentitively(data_folder):
    write_csv(data_folder, 'train.csv', ['Id', 'f1', 'fraud'])
    write_csv(data_folder, 'sample_submission.csv', ['Id','fraud'])

    assert agent_tools.detect_target_column() == 'fraud'


def test_falls_back_when_train_test_diffe_by_multiple_columns(data_folder):
    write_csv(data_folder, 'train.csv', ['id', 'f1', 'target', 'extra'])
    write_csv(data_folder, 'test.csv', ['id', 'f1'])
    write_csv(data_folder, 'sample_submission.csv', ['id', 'target'])

    assert agent_tools.detect_target_column() == 'target'


def test_raises_when_target_cannot_be_detected(data_folder):
    write_csv(data_folder, 'train.csv', ['id', 'f1', 'target', 'extra'])
    write_csv(data_folder, 'test.csv', ['id', 'f1'])

    with pytest.raises(ValueError):
        agent_tools.detect_target_column()
