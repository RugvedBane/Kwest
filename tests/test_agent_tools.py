"""
Tests for detect_target_column in agent_tools.py.
It finds the target as the column in train.csv that is not in test.csv.
"""

import json
import subprocess
import zipfile

import numpy as np
import pandas as pd
import pytest

import agent_tools


def write_csv(folder, name, columns):
    """Write a tiny csv with the given columns and 2 rows."""
    pd.DataFrame({c: [1, 2] for c in columns}).to_csv(folder / name, index=False)


@pytest.fixture
def data_folder(tmp_path, monkeypatch):
    """Points agent_tools at an empty temp data folder."""
    monkeypatch.setattr(agent_tools, "DATA_FOLDER", str(tmp_path))
    return tmp_path


def test_detects_column_missing_from_test(data_folder):
    """Checks that the target column is identified when it is missing from test.csv."""
    write_csv(data_folder, 'train.csv', ['id', 'f1', 'f2', 'target'])
    write_csv(data_folder, 'test.csv', ['id', 'f1', 'f2'])

    assert agent_tools.detect_target_column() == 'target'


def test_falls_back_to_sample_submission_without_test(data_folder):
    """Checks that the target column is identified when test.csv is missing."""
    write_csv(data_folder, 'train.csv', ['id', 'f1', 'fraud'])
    write_csv(data_folder, 'sample_submission.csv', ['id', 'fraud'])

    assert agent_tools.detect_target_column() == 'fraud'


def test_sample_fallback_ignores_id_case_insensitively(data_folder):
    """Checks that the target column is identified when naming is inconsistant."""
    write_csv(data_folder, 'train.csv', ['Id', 'f1', 'fraud'])
    write_csv(data_folder, 'sample_submission.csv', ['Id','fraud'])

    assert agent_tools.detect_target_column() == 'fraud'


def test_falls_back_when_train_test_differs_by_multiple_columns(data_folder):
    """Checks that the target column is identified when train.csv and test.csv differs by multiple columns."""
    write_csv(data_folder, 'train.csv', ['id', 'f1', 'target', 'extra'])
    write_csv(data_folder, 'test.csv', ['id', 'f1'])
    write_csv(data_folder, 'sample_submission.csv', ['id', 'target'])

    assert agent_tools.detect_target_column() == 'target'


def test_raises_when_target_cannot_be_detected(data_folder):
    """Checks that ValueError is raised when target cannot be detected."""
    write_csv(data_folder, 'train.csv', ['id', 'f1', 'target', 'extra'])
    write_csv(data_folder, 'test.csv', ['id', 'f1'])

    with pytest.raises(ValueError):
        agent_tools.detect_target_column()


"""
tests for _prepare_target and _score in the agent_tools.py.
_prepare_target decides the task type (and so the metric), _score compares models.
"""

def test_two_unique_values_is_binary():
    """Tests whether _prepare target function correctly classifies binary classification."""
    task, y, _Y, k, _classes = agent_tools._prepare_target(pd.Series([0, 1, 0, 1, 1]))

    assert task == 'binary'
    assert k == 2
    assert set(y) == {0, 1}


def test_bool_column_is_binary_not_regression():
    """Tests whether _prepare target function correctly identifies binary classification with target as boolean."""
    task, *_ = agent_tools._prepare_target(pd.Series([True, False, True, False]))

    assert task == 'binary'


def test_few_integer_values_is_multiclass():
    """Tests whether _prepare target function correctly identifies multiclass classification."""
    task, _y, Y, k, _classes = agent_tools._prepare_target(pd.Series([0, 1, 2, 0, 1, 2]))

    assert k == 3
    assert task == 'multiclass'
    assert Y.shape == (6, 3)


def test_string_labels_keep_class_names():
    """Tests whether _prepare target function preserves the class names."""
    task, _y, _Y, _k, classes = agent_tools._prepare_target(pd.Series(['cat', 'dog', 'bird', 'cat']))

    assert task == 'multiclass'
    assert sorted(classes) == ['bird', 'cat', 'dog']


def test_float_values_is_regression():
    """Tests whether  _prepare target function correctly identifies float values as regression task."""
    task, *_ = agent_tools._prepare_target(pd.Series([0.5, 1.2, 4.3, 2.2]))

    assert task == 'regression'


def test_many_unique_integers_is_regression():
    """Tests whether _prepare target function correctly identifies many unique integers as regression task."""
    task, *_ = agent_tools._prepare_target(pd.Series(range(70)))

    assert task == 'regression'


def test_explicit_task_overrides_auto_detection():
    """Tests whether explicit task overrides auto detection in _prepare target function."""
    task, *_ = agent_tools._prepare_target(pd.Series([0, 1, 2, 3, 4, 5]), task='regression')

    assert task == 'regression'


def test_regression_task_is_standardized():
    """Tests whether regression task is standardized in _prepare target function."""
    _task, _y, Y, _k, _classes = agent_tools._prepare_target(pd.Series([1.5, 2.5, 3.5, 4.5]))

    assert Y.shape == (4, 1)
    assert Y.mean() == pytest.approx(0, abs=1e-6)
    assert Y.std() == pytest.approx(1, abs=1e-6)


def test_score_binary_perfect_predictions_gives_auc_one():
    """Checks that perfect binary classification predictions produce an AUC score of 1.0."""
    y = np.array([0, 0, 1, 1])
    pred = np.array([[0.1], [0.2], [0.8], [0.9]])

    assert agent_tools._score("binary", y, pred, 2) == pytest.approx(1.0)


def test_score_regression_worse_predictions_score_lower():
    """Checks that accurate regression predictions receive a higher score than inaccurate predictions."""
    y = np.array([1.0, 2.0, 3.0])
    good = np.array([[1.0], [2.0], [3.0]])
    bad = np.array([[3.0], [2.0], [1.0]])

    assert agent_tools._score('regression', y, good, 1) > agent_tools._score('regression', y, bad, 1)


def test_score_multiclass_confident_correct_beats_unsure():
    """Checks that confident, correct multiclass predictions score higher than uncertain predictions."""
    y = np.array([0, 1, 2])
    confident = np.eye(3) * 0.85 + 0.05
    unsure = np.full((3, 3), 1 / 3)

    assert agent_tools._score('multiclass', y, confident, 3) > agent_tools._score('multiclass', y, unsure, 3)


"""
tests for get_kaggle_username in agent_tools.py.
"""

def test_env_var_takes_priority(tmp_path, monkeypatch):
    """Checks that environment variable takes priority over kaggle.json file."""
    (tmp_path / 'kaggle.json').write_text(json.dumps({'username': 'from_file'}))
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv('KAGGLE_USERNAME', 'from_env')

    assert agent_tools.get_kaggle_username() == 'from_env'


def test_reads_username_from_kaggle_json(tmp_path, monkeypatch):
    """Checks that kaggle username is retrieved from kaggle.json when environment variable is missing."""
    (tmp_path / 'kaggle.json').write_text(json.dumps({'username': 'from_file'}))
    monkeypatch.delenv('KAGGLE_USERNAME', raising=False)
    monkeypatch.setenv('KAGGLE_CONFIG_DIR', str(tmp_path))

    assert agent_tools.get_kaggle_username() == 'from_file'


def test_raises_when_no_credentials(tmp_path, monkeypatch):
    """Checks that RuntimeError is raised when there are no credentials."""
    monkeypatch.delenv('KAGGLE_USERNAME', raising=False)
    monkeypatch.setenv('KAGGLE_CONFIG_DIR', str(tmp_path))

    with pytest.raises(RuntimeError):
        agent_tools.get_kaggle_username()



"""
Tests for _fit_predict function in agent_tools.py.
"""


def test_fit_predict_regressor(monkeypatch):
    """Checks whether _fit_predict function correctly identifies regression task."""
    class MockRegressor:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.array([1.5, 2.5, 3.5])

    monkeypatch.setattr(agent_tools.lgb, "LGBMRegressor", MockRegressor)

    Xtr = pd.DataFrame({'feature': [1, 2, 3]})
    ytr = np.array([1.0, 2.0, 3.0])
    Xva = pd.DataFrame({'feature': [4, 5, 6]})

    pred = agent_tools._fit_predict('regression', Xtr, ytr, Xva)

    assert pred.shape == (3, 1)
    assert np.array_equal(pred[:, 0], [1.5, 2.5, 3.5])


def test_fit_predict_binary(monkeypatch):
    """Checks whether _fit_predict function correctly identifies binary classification task."""
    class MockClassifier:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.array([
                [0.9, 0.1],
                [0.2, 0.8],
                [0.7, 0.3]
            ])

    monkeypatch.setattr(agent_tools.lgb, "LGBMClassifier", MockClassifier)

    Xtr = pd.DataFrame({'feature': [1, 2, 3]})
    ytr = np.array([0, 1, 0])
    Xva = pd.DataFrame({'feature': [4, 5, 6]})

    pred = agent_tools._fit_predict('binary', Xtr, ytr, Xva)

    assert pred.shape == (3, 1)
    assert np.array_equal(pred[:, 0], [0.1, 0.8, 0.3])


def test_fit_predict_multiclass(monkeypatch):
    """Checks whether _fit_predict function correctly identifies multiclass classification task."""
    class MockClassifier:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.array([
                [0.8, 0.1, 0.1],
                [0.1, 0.7, 0.2],
                [0.2, 0.2, 0.6]
            ])

    monkeypatch.setattr(agent_tools.lgb, "LGBMClassifier", MockClassifier)

    Xtr = pd.DataFrame({"feature": [1, 2, 3]})
    ytr = np.array([0, 1, 0])
    Xva = pd.DataFrame({"feature": [4, 5, 6]})

    pred = agent_tools._fit_predict('multiclass', Xtr, ytr, Xva)

    assert pred.shape == (3, 3)
    assert np.array_equal(pred, np.array([
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
        [0.2, 0.2, 0.6]
    ]))


"""
Tests for _scan_candidate_features function in agent_tools.py.
"""

def test_digit_candidate_generates_expected_features():
    """Checks whether _digit_candidate function returns expected features."""
    x = pd.DataFrame({
        'price': [12.75, 20.00, 0.89]
    })

    candidates = agent_tools._digit_candidates(x, ['price'])

    assert len(candidates) == 5

    assert candidates[0][1].tolist() == [75, 0, 89]
    assert candidates[1][1].tolist() == [7, 0, 8]
    assert candidates[2][1].tolist() == [1.0, 2.0, 8.0]
    assert candidates[3][1].tolist() == [0, 1, 0]
    assert candidates[4][1].tolist() == [12, 20, 0]


def test_digit_candidates_skips_integer_part_with_one_unique_value():
    """Checks that integer parts with only one unique value are skipped when generating digit candidates."""
    x = pd.DataFrame({
        'price': [12.10, 12.50, 12.90]
    })

    candidates = agent_tools._digit_candidates(x, ['price'])

    assert len(candidates) == 4


def test_digit_candidate_skips_high_cardinality_integer_part():
    """Checks whether _digit_candidate function skips the high cardinality integer."""
    x = pd.DataFrame({
        'price': [float(i) for i in range(1, 102)]
    })

    candidates = agent_tools._digit_candidates(x, ["price"])

    assert len(candidates) == 4


def test_digit_candidates_handles_multiple_columns():
    """Checks whether _digit_candidate function handles multiple columns in input."""
    x = pd.DataFrame({
        'price': [12.75, 20.00],
        'discount': [5.50, 8.25]
    })

    candidates = agent_tools._digit_candidates(
        x, ["price", "discount"]
    )

    assert len(candidates) == 10


"""
Test for set_comp_slug function in agent_tools.py.
"""

def test_set_comp_slug_updates_global_variable():
    """Checks whether set_comp_slug correctly sets the competition-slug."""
    agent_tools.set_comp_slug('playground-series-s6e11')

    assert agent_tools.COMP_SLUG == 'playground-series-s6e11'


"""
Tests for get_current_solution function in agent_tools.py.
"""

def test_get_current_solution_reads_existing_file(tmp_path, monkeypatch):
    """Checks whether the get_current_solution function correctly reads from existing file."""
    monkeypatch.setattr(agent_tools, 'COMP_SLUG', 'test-comp')

    solution_dir = tmp_path / 'solutions' / 'test-comp'
    solution_dir.mkdir(parents=True)

    solution_file = solution_dir / 'solution.py'
    solution_file.write_text("print('hello Kwest')", encoding='utf-8')

    monkeypatch.setattr(agent_tools.os.path, "abspath", lambda _: str(tmp_path / "agent_tools.py"))
    result = agent_tools.get_current_solution.invoke({})

    assert result == "print('hello Kwest')"


def test_get_current_solution_handles_missing_file(tmp_path, monkeypatch):
    """Checks whether the get_current_solution function handles missing file without crashing."""
    monkeypatch.setattr(agent_tools, 'COMP_SLUG', 'test-comp')
    
    monkeypatch.setattr(agent_tools.os.path, "abspath", lambda _: str(tmp_path / "agent_tools.py"))

    result = agent_tools.get_current_solution.invoke({})

    assert result == 'No solution file exists for this competition yet.'


def test_get_current_solution_reads_correct_competition(tmp_path, monkeypatch):
    """Checks whether the get_current_solution function reads correct competition's solution file."""
    monkeypatch.setattr(agent_tools, 'COMP_SLUG', 'competition-b')

    comp_a = tmp_path / 'solutions' / 'competition-a'
    comp_b = tmp_path / 'solutions' / 'competition-b'

    comp_a.mkdir(parents=True)
    comp_b.mkdir(parents=True)

    (comp_a / "solution.py").write_text("solution A", encoding="utf-8")
    (comp_b / "solution.py").write_text("solution B", encoding="utf-8")

    monkeypatch.setattr(agent_tools.os.path, "abspath", lambda _: str(tmp_path / "agent_tools.py"))

    result = agent_tools.get_current_solution.invoke({})

    assert result == "solution B"


"""
Tests for submit_to_competition function in agent_tools.py.
"""

def test_submit_to_competition_missing_submission_file(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_tools, "COMP_SLUG", 'test-comp')
    monkeypatch.setattr(agent_tools, "__file__", str(tmp_path / "agent_tools.py"))

    result = agent_tools.submit_to_competition.invoke({
        'message' : 'Test submission'
    })

    assert 'submission.csv not found' in result


@pytest.fixture
def submission_files(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_tools, "COMP_SLUG", 'test-comp')
    monkeypatch.setattr(agent_tools, "__file__", str(tmp_path / "agent_tools.py"))

    output_folder = tmp_path / 'solutions' / 'test-comp' / 'output'
    output_folder.mkdir(parents=True)

    sample_folder = tmp_path / 'comp_data' / 'test-comp'
    sample_folder.mkdir(parents=True)

    submission_path = output_folder / 'submission.csv'
    sample_path = sample_folder / 'sample_submission.csv'

    return submission_path, sample_path


def test_submit_to_competition_missing_sample_file(submission_files):
    """Checks whether submit_to_competition function returns expected message for no sample_submission.csv found."""
    submission_path, _sample_path = submission_files

    pd.DataFrame({'id': [1], 'target': [0]}).to_csv(
        submission_path, index=False
    )

    result = agent_tools.submit_to_competition.invoke({
        'message': 'Test submission'
    })

    assert 'sample_submission.csv not found' in result


def test_submit_to_competiton_column_mismatch(submission_files):
    """Checks whether submit_to_competition function correctly identifies column mismatch."""
    submission_path, sample_path = submission_files

    pd.DataFrame({'id': [1], 'prediction': [0]}).to_csv(
        submission_path, index=False
    )

    pd.DataFrame({'id': [1], 'target': [0]}).to_csv(
        sample_path, index=False
    )

    result = agent_tools.submit_to_competition.invoke({
        'message': 'Test submission'
    })

    assert 'Column mismatch' in result


def test_submit_to_competitoon_row_count_mismatch(submission_files):
    """Checks whether submit_to_competition function correctly identifies row count mismatch."""
    submission_path, sample_path = submission_files

    pd.DataFrame({
        'id': [1], 
        'target': [0]
    }).to_csv(submission_path, index=False)
    
    pd.DataFrame({
        'id': [0, 1], 
        'target': [0, 1]
    }).to_csv(sample_path, index=False)

    result = agent_tools.submit_to_competition.invoke({
        'message': 'Test submission'
    })

    assert 'Row count mismatch' in result


def test_submit_to_competiton_kaggle_error(submission_files, monkeypatch):
    """Checks whether submit_to_competition function returns expected error message when kaggle submission failed."""
    from types import SimpleNamespace

    submission_path, sample_path = submission_files

    pd.DataFrame({
        "id": [1], 
        "target": [0]
    }).to_csv(submission_path, index=False)
    
    pd.DataFrame({
        "id": [1], 
        "target": [0]
    }).to_csv(sample_path, index=False)

    def mock_run(*args, **kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr='kaggle submission failed'
        )

    monkeypatch.setattr(agent_tools.subprocess, 'run', mock_run)

    result = agent_tools.submit_to_competition.invoke({
        "message": "Test submission"
    })

    assert "SUBMISSION FAILED" in result
    assert "kaggle submission failed" in result


def test_submit_to_competiton_sucess(submission_files, monkeypatch):
    """Checks whether submit_to_competition function returns expected error message when kaggle submission is sucessful."""
    from types import SimpleNamespace

    submission_path, sample_path = submission_files

    pd.DataFrame({"id": [1, 2], "target": [0, 1]}).to_csv(
        submission_path, index=False
    )
    pd.DataFrame({"id": [1, 1], "target": [0, 1]}).to_csv(
        sample_path, index=False
    )

    def mock_run(command, **kwargs):
        assert command[:4] == [
            "kaggle", "competitions", "submit", "-c"
        ]
        assert command[4] == 'test-comp'
        assert command[5] == '-f'
        assert command[6] == str(submission_path)
        assert command[7] == '-m'
        assert command[8] == 'Test submission'

        return SimpleNamespace(
            returncode=0,
            stdout = 'Submission uploaded sucessfully',
            stderr = ''
        )

    monkeypatch.setattr(agent_tools.subprocess, 'run', mock_run)

    result = agent_tools.submit_to_competition.invoke({
            "message": "Test submission"
    })

    assert 'SUBMISSION UPLOAD ACCEPTED' in result
    assert 'Competition: test-comp' in result
    assert 'Rows: 2' in result
    assert 'Submission uploaded sucessfully' in result


def test_submit_to_competition_missing_values(submission_files):
    """Checks whether the function rejects the submission file containing missing values."""

    submission_path, sample_path = submission_files

    pd.DataFrame({
        "id": [1, 2],
        "target": [0, 1]
    }).to_csv(sample_path, index=False)

    pd.DataFrame({
        "id": [1, 2],
        "target": [0, np.nan]
    }).to_csv(submission_path, index=False)

    result = agent_tools.submit_to_competition.invoke({
        "message": "Test submission"
    })

    assert result == "SUBMISSION FAILED: Missing values detected."


def test_submit_to_competition_empty_file(submission_files):
    """Checks whether the function rejects a zero-byte submission.csv file."""

    submission_path, sample_path = submission_files

    pd.DataFrame({
        "id": [1],
        "target": [0]
    }).to_csv(sample_path, index=False)

    submission_path.write_text("", encoding="utf-8")

    result = agent_tools.submit_to_competition.invoke({
        "message": "Test submission"
    })

    assert result == "SUBMISSION FAILED: submission.csv is empty."


def test_submit_to_competition_empty_dataframe(submission_files):
    """Checks whether the function rejects a submission with no prediction rows."""

    submission_path, sample_path = submission_files

    pd.DataFrame({
        "id": [],
        "target": []
    }).to_csv(sample_path, index=False)

    pd.DataFrame({
        "id": [],
        "target": []
    }).to_csv(submission_path, index=False)

    result = agent_tools.submit_to_competition.invoke({
        "message": "Test submission"
    })

    assert result == "SUBMISSION FAILED: No predictions found."


def test_submit_to_competition_timeout(submission_files, monkeypatch):
    """Checks whether the function handles kaggle submission timeouts."""

    submission_path, sample_path = submission_files

    pd.DataFrame({
        "id": [1],
        "target": [0]
    }).to_csv(sample_path, index=False)

    pd.DataFrame({
        "id": [1],
        "target": [1]
    }).to_csv(submission_path, index=False)

    def mock_run(command, **kwargs):
        raise agent_tools.subprocess.TimeoutExpired(command, 180)

    monkeypatch.setattr(agent_tools.subprocess, "run", mock_run)

    result = agent_tools.submit_to_competition.invoke({
        "message": "Test submission"
    })

    assert result.startswith('SUBMISSION STATUS UNKNOWN:')
    assert "Check Kaggle submissions before retrying." in result


def test_submit_to_competition_csv_read_failure(submission_files, monkeypatch):
    """Checks whether the function handles errors while reading CSV files."""

    submission_path, sample_path = submission_files

    submission_path.write_text("id,target\n1,0\n", encoding="utf-8")
    sample_path.write_text("id,target\n1,0\n", encoding="utf-8")

    def mock_read_csv(path):
        raise pd.errors.ParserError("Invalid CSV format")

    monkeypatch.setattr(agent_tools.pd, "read_csv", mock_read_csv)

    result = agent_tools.submit_to_competition.invoke({
        "message": "Test submission"
    })

    assert result.startswith("SUBMISSION FAILED: Unable to read CSV files.")
    assert "Invalid CSV format" in result


"""
Tests for inspect_competition_data function in agent_tools.py.
"""


def mock_competition_download(monkeypatch, returncode=0):
    """Mocks the kaggle competition data download."""

    def mock_run(command, **kwargs):
        return agent_tools.subprocess.CompletedProcess(
            args=command,
            returncode=returncode,
            stdout="",
            stderr="download failed" if returncode else ""
        )

    monkeypatch.setattr(agent_tools.subprocess, "run", mock_run)


@pytest.fixture
def competition_data_folder(tmp_path, monkeypatch):
    """Points inspect_competiton_data at a temporary competition folder."""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent_tools, "COMP_SLUG", "test-comp")

    data_folder = tmp_path / 'comp_data' / 'test-comp'
    data_folder.mkdir(parents=True)

    monkeypatch.setattr(agent_tools, "DATA_FOLDER", str(data_folder))

    return data_folder


def test_inspect_competition_data_download_failure(competition_data_folder, monkeypatch):
    """Checks whether inspect_competition_data handles kaggle download failure."""

    mock_competition_download(monkeypatch, returncode=1)

    result = agent_tools.inspect_competition_data.invoke({})

    assert "Download Failed" in result


def test_inspect_competition_data_no_csv_files(competition_data_folder, monkeypatch):
    """Checks whether inspect_competition_data function handles missing train.csv and test.csv files."""

    mock_competition_download(monkeypatch)

    result = agent_tools.inspect_competition_data.invoke({})

    assert result == 'No CSV files found in the competition data'


def test_inspect_competition_data_sucess(competition_data_folder, monkeypatch):
    """Checks whether inspect_competition_data function correctly profiles train.csv and test.csv."""

    train_df = pd.DataFrame({
        'feature': [10, 20, 30],
        'target': [0, 1, 0]
    })

    test_df = pd.DataFrame({
        'feature': [40, 50, 60]
    })

    train_df.to_csv(competition_data_folder / 'train.csv', index=False)
    test_df.to_csv(competition_data_folder / 'test.csv', index=False)

    mock_competition_download(monkeypatch)

    result = agent_tools.inspect_competition_data.invoke({})

    assert "train.csv" in result
    assert "test.csv" in result
    assert "Shape: (3, 2)" in result
    assert "Shape: (3, 1)" in result
    assert "Missing Values" in result
    assert "Basic Stats" in result
    assert "First 3 rows" in result


def test_inspect_competition_data_missing_test_csv(competition_data_folder, monkeypatch):
    """Checks whether inspect_competition_data function profiles train.csv when test.csv is missing."""

    train_df = pd.DataFrame({
        'feature': [10, 20, 30],
        'target': [0, 1, 0]
    })

    train_df.to_csv(competition_data_folder / 'train.csv', index=False)

    mock_competition_download(monkeypatch)

    result = agent_tools.inspect_competition_data.invoke({})

    assert "Shape: (3, 2)" in result
    assert "test.csv: not found" in result


def test_inspect_competition_data_unsafe_zip(competition_data_folder, monkeypatch):
    """Checks whether the function rejects ZIP files containing unsafe paths."""

    zip_path = competition_data_folder / "malicious.zip"

    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("../outside.txt", "malicious content")

    mock_competition_download(monkeypatch)

    with pytest.raises(ValueError, match="Unsafe ZIP file path detected"):
        agent_tools.inspect_competition_data.invoke({})

    assert not (competition_data_folder.parent / "outside.txt").exists()


"""
Tests for analyze_feature_importance function in agent_tools.py.
"""


def test_analyze_feature_importance_missing_train_file(data_folder):
    """Checks whether the function handles a missing train.csv file."""

    result = agent_tools.analyze_feature_importance.invoke({})

    assert result == 'train.csv not found locally — run inspect_competition_data first.'


def test_analyze_feature_importance_target_detection_failure(data_folder, monkeypatch):
    """Checks whether the function handles target-column detection failure."""

    write_csv(data_folder, "train.csv", ['id', 'feature', 'target'])

    def mock_detect_target_column():
        raise ValueError('could not detect target column')

    monkeypatch.setattr(agent_tools, "detect_target_column", mock_detect_target_column)

    result = agent_tools.analyze_feature_importance.invoke({})

    assert result == 'could not detect target column'


def test_analyze_feature_importance_target_not_in_train(data_folder, monkeypatch):
    """Checks whether the function handles a detected target missing from train.csv."""

    write_csv(data_folder, "train.csv", ['id', 'feature'])

    monkeypatch.setattr(agent_tools, 'detect_target_column', lambda: 'target')

    result = agent_tools.analyze_feature_importance.invoke({})

    assert "Detected target 'target' not in train.csv columns" in result


def test_analyze_feature_importance_single_class_target(data_folder, monkeypatch):
    """Checks whether the function handles a target containing only one class."""

    pd.DataFrame({
        'id': [10, 20, 30, 40],
        'target': [1, 1, 1, 1]
    }).to_csv(data_folder / 'train.csv', index=False)

    monkeypatch.setattr(agent_tools, 'detect_target_column', lambda: 'target')

    result = agent_tools.analyze_feature_importance.invoke({})

    assert result == 'Target has a single class; nothing to analyze.'


"""
Tests for run_on_kaggle function in agent_tools.py.
"""

@pytest.fixture
def kaggle_run_setup(tmp_path, monkeypatch):
    """Set up temporary files and paths for run_on_kaggle tests."""

    monkeypatch.setattr(agent_tools, "COMP_SLUG", 'test-comp')
    monkeypatch.setattr(agent_tools,  "__file__", str(tmp_path / "agent_tools.py"))
    monkeypatch.setattr(agent_tools, 'get_kaggle_username', lambda: 'test-user')

    folder = tmp_path / "solutions" / "test-comp"
    output_folder = folder / "output"
    output_folder.mkdir(parents=True)

    return {
        'folder': folder,
        'output_folder': output_folder,
        'code_path': folder / "solution.py",
        'metadata': folder / 'kernel-metadata.json'
    }


def mock_kaggle_run(monkeypatch, responses, callback=None):
    """Mock subprocess.run and return the commands that were executed."""
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        response = responses.pop(0)

        if callback:
            callback(command)

        if isinstance(response, Exception):
            raise response

        return subprocess.CompletedProcess(
            command,
            response[0],
            stdout=response[1],
            stderr=response[2]
        )

    monkeypatch.setattr(agent_tools.subprocess, 'run', fake_run)

    return calls


def test_run_on_kaggle_existing_kernel_running(monkeypatch, kaggle_run_setup):
    """Do not push a new kernel when existing one is running."""

    calls = mock_kaggle_run(monkeypatch, [(0, 'kernel has status RUNNING', "")],)

    result = agent_tools.run_on_kaggle.invoke({'code': "print('test')"})

    assert "still queued/running/cancelling" in result
    assert len(calls) == 1
    assert not kaggle_run_setup['code_path'].exists()


def test_run_on_kaggle_missing_existing_solution(monkeypatch, kaggle_run_setup):
    """Return an error when rerunning without an existing solution.py."""

    mock_kaggle_run(monkeypatch, [(0, "kernel has status COMPLETE", "")])

    result = agent_tools.run_on_kaggle.invoke({})

    assert result == 'No existing solution.py found to rerun — provide code.'
    assert not kaggle_run_setup['code_path'].exists()


def test_run_on_kaggle_push_failure(monkeypatch, kaggle_run_setup):
    """Return an error when the kaggle kernel push command fails."""

    mock_kaggle_run(
        monkeypatch,
        [
            (0, "Kernel has status COMPLETE", ""),
            (1, '', "push failed"),
        ],
    )

    result = agent_tools.run_on_kaggle.invoke({'code': "print('test')"})

    assert "KERNEL PUSH FAILED" in result
    assert 'push failed' in result
    assert kaggle_run_setup['code_path'].read_text() == "print('test')"


def test_run_on_kaggle_status_retrieval_failure(monkeypatch, kaggle_run_setup):
    """Return an error when kernel status cannot be retrieved."""

    mock_kaggle_run(
        monkeypatch,
        [
            (0, "Kernel has status COMPLETE", ""),
            (0, 'Kernel pushed successfully', ""),
            (2, '', 'Status unavailable'),
        ],
    )

    monkeypatch.setattr(agent_tools.time, 'sleep', lambda _: None)

    result = agent_tools.run_on_kaggle.invoke({'code': "print('test')"})

    assert 'Unable to retrieve Kaggle kernel status' in result
    assert 'Status unavailable' in result


def test_run_on_kaggle_stuck_in_queue(monkeypatch, kaggle_run_setup):
    """Return a warning when kernel never starts running."""

    mock_kaggle_run(
        monkeypatch,
        [
            (0, "Kernel has status COMPLETE", ""),
            (0, "kernel pushed successfully", ""),
        ] + [
            (0, 'Kernel has status QUEUED', ""),
        ] * 11,
    )

    times = iter([0, 0] + [151] * 11)
    monkeypatch.setattr(agent_tools.time, "time", lambda: next(times))
    monkeypatch.setattr(agent_tools.time, "sleep", lambda _: None)

    result = agent_tools.run_on_kaggle.invoke({'code': "print('test')"})

    assert 'KERNEL STUCK IN QUEUE' in result
    assert 'never started' in result


@pytest.mark.parametrize("status", ["ERROR", "CANCELLED"])
def test_run_on_kaggle_terminal_failure(monkeypatch, kaggle_run_setup, status):
    """Return the terminal status and logs without attempting submission."""

    mock_kaggle_run(
        monkeypatch,
        [
            (0, "kernel has status COMPLETE", ""),
            (0, "Kernel pushed", ""),
            (0, f"Kernel has status {status}", ""),
            (0, "Logs downloaded", ""),
        ]
    )

    monkeypatch.setattr(agent_tools.time, "sleep", lambda _: None)

    result = agent_tools.run_on_kaggle.invoke({'code': "print('test')"})

    assert f"KERNEL {status}" in result
    assert 'No submission will be attempted' in result


def test_run_on_kaggle_execution_timeout(monkeypatch, kaggle_run_setup):
    """Return a timeout message when no terminal status has reached."""

    mock_kaggle_run(
        monkeypatch,
        [
            (0, "Kernel has status COMPLETE", ""),
            (0, "Kernel pushed", ""),   
        ] + [
            (0, "Kernel has status RUNNING", "")
        ] * 3,
    )

    times = iter([0, 0, 10801])
    monkeypatch.setattr(agent_tools.time, "time", lambda: next(times, 10801))
    monkeypatch.setattr(agent_tools.time, "sleep", lambda _: None)

    result = agent_tools.run_on_kaggle.invoke({'code': "print('test')"})

    assert "KERNEL TIMEOUT" in result
    assert "Check Kaggle manually before retrying" in result


def test_run_on_kaggle_output_download_failure(monkeypatch, kaggle_run_setup):
    """Return an error when downloading kernel outputs fails."""

    mock_kaggle_run(
        monkeypatch,
        [
            (0, "Kernel has status COMPLETE", ""),
            (0, "Kernel pushed", ""),
            (0, "Kernel has status COMPLETE", ""),
            (1, "", "Output download failed"),
        ],
    )

    monkeypatch.setattr(agent_tools.time, "sleep", lambda _: None)

    result = agent_tools.run_on_kaggle.invoke({"code": "print('test')"})

    assert "KERNEL COMPLETED, BUT OUTPUT DOWNLOAD FAILED" in result
    assert "Output download failed" in result


def test_run_on_kaggle_no_output_files(monkeypatch, kaggle_run_setup):
    """Detects when kaggle completes but downloads no output files."""

    mock_kaggle_run(
        monkeypatch,
        [
            (0, "Kernel has status COMPLETE", ""),
            (0, "Kernel pushed", ""),
            (0, "Kernel has status COMPLETE", ""),
            (0, "Download successful", ""),
        ],
    )

    monkeypatch.setattr(agent_tools.time, "sleep", lambda _: None)

    result = agent_tools.run_on_kaggle.invoke({"code": "print('test')"})

    assert 'KERNEL COMPLETED, BUT NO OUTPUT FILES' in result
    assert agent_tools.LAST_OUTPUT_FOLDER == ""


@pytest.mark.parametrize(("use_gpu", "expected_gpu"), [(False, False), (True, True)],)
def test_run_on_kaggle_success(monkeypatch, kaggle_run_setup, use_gpu, expected_gpu):
    """Verify sucessful execution and CPU/GPU metadata."""

    def create_output_files(command):
        if 'output' in command:
            output_folder = kaggle_run_setup['output_folder']

            (output_folder / "submission.csv").write_text(
                "id,prediction\n1,0.5\n",
                encoding="utf-8",
            )

            (output_folder / "training.log").write_text(
                "Training completed",
                encoding="utf-8",
            )

    mock_kaggle_run(
        monkeypatch,
        [
            (0, "Kernel has status COMPLETE", ""),
            (0, "Kernel pushed", ""),
            (0, "Kernel has status COMPLETE", ""),
            (0, "Output downloaded", ""),
        ],
        callback=create_output_files,
    )

    monkeypatch.setattr(agent_tools.time, "sleep", lambda _: None)

    result = agent_tools.run_on_kaggle.invoke(
        {"code": "print('test')", "use_gpu": use_gpu}
    )

    metadata = json.loads(
        kaggle_run_setup["metadata"].read_text(encoding="utf-8")
    )

    assert metadata["enable_gpu"] is expected_gpu
    assert metadata["competition_sources"] == ["test-comp"]
    assert metadata["id"] == "test-user/Kwest-test-comp"

    assert "KERNEL STATUS: COMPLETE" in result
    assert "submission.csv FOUND" in result
    assert "training.log" in result
    assert "Training completed" in result

    assert agent_tools.LAST_OUTPUT_FOLDER == str(
        kaggle_run_setup["output_folder"]
    )

