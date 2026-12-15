""" 
this file tests whether the memory.py behavious as expected.
"""

import json

import memory


def test_save_experiment(tmp_path, monkeypatch):
    """tests whether the save_experiment function saves experiment correctly."""

    file_path = tmp_path / 'experiments.json'

    monkeypatch.setattr(memory, "EXPERIMENTS_FILE", str(file_path))

    memory.save_experiment(
        'playground-series-s6e11',
        'LightGBM baseline',
        0.947,
        'Initial experiment'
    )

    data = json.loads(file_path.read_text())

    assert len(data) == 1
    assert data[0]['comp_slug'] == 'playground-series-s6e11'
    assert data[0]['description'] == "LightGBM baseline"
    assert data[0]['score'] == 0.947
    assert data[0]['notes'] == 'Initial experiment'


def test_get_memory_context_filters_competition(tmp_path, monkeypatch):
    """tests whether the get_memory_context fucntion returns the correct competiton experiments."""

    file_path = tmp_path / 'experiments.json'

    experiments = [
        {
            'comp_slug': 'competition-a',
            'description': 'Experiment A',
            'score': 0.9,
            'notes': 'Test A'
        },
        {
            'comp_slug': 'competition-b',
            'description': 'Experiment B',
            'score': 0.8,
            'notes': 'Test B'
        }
    ]

    file_path.write_text(json.dumps(experiments))
    monkeypatch.setattr(memory, "EXPERIMENTS_FILE", str(file_path))

    result = memory.get_memory_context('competition-a')

    assert "Experiment A" in result
    assert "Experiment B" not in result


def test_get_memory_context_returns_last_five(tmp_path, monkeypatch):
    """tests whether the get_memory_context function returns the last 5 experiments"""

    file_path = tmp_path / 'experiments.json'

    experiments = [
        {
            'comp_slug': 'competition-a',
            'description': f'Experiment {i}',
            'score': 0.8,
            'notes': 'Test'
        }
        for i in range(7)
    ]

    file_path.write_text(json.dumps(experiments))
    monkeypatch.setattr(memory, 'EXPERIMENTS_FILE', str(file_path))

    result = memory.get_memory_context('competition-a')

    assert "Experiment 0" not in result
    assert "Experiment 1" not in result
    for i in range(2, 7):
        assert f"Experiment {i}" in result


def test_get_memory_context_handles_missing_file(tmp_path, monkeypatch):
    """tests whether the get_memory_context function handles the missing experiment file"""

    file_path = tmp_path / 'missing.json'

    monkeypatch.setattr(memory, 'EXPERIMENTS_FILE', str(file_path))

    result = memory.get_memory_context('competition-a')

    assert result == "No experiments logged yet."


def test_get_memory_context_handles_corrupted_json(tmp_path, monkeypatch):
    """tests whether the get_memory_context function handles corrupted json"""

    file_path = tmp_path / 'experiments.json'
    file_path.write_text("{invalid json")

    monkeypatch.setattr(memory, "EXPERIMENTS_FILE", str(file_path))

    result = memory.get_memory_context('competition-a')

    assert result == "No experiments logged yet."


def test_save_experiment_appends_and_keeps_history(tmp_path, monkeypatch):
    """tests whether saving twice keeps the first experiment (history is not overwritten)."""

    file_path = tmp_path / 'experiments.json'
    monkeypatch.setattr(memory, 'EXPERIMENTS_FILE', str(file_path))

    memory.save_experiment('comp-a', 'first', 0.9, 'n1')
    memory.save_experiment('comp-b', 'second', 0.8, 'n2')

    data = json.loads(file_path.read_text())
    assert [e['description'] for e in data] == ['first', 'second']


def test_get_memory_context_unknown_competition(tmp_path, monkeypatch):
    """tests whether an unknown competition returns the empty message even when the file has data."""

    file_path = tmp_path / 'experiments.json'

    file_path.write_text(json.dumps([
        {
         'comp_slug': 'competition-a', 
         'description': 'A', 
         'score': 0.9, 
         'notes': 'x'
         }
    ]))

    monkeypatch.setattr(memory, 'EXPERIMENTS_FILE', str(file_path))

    assert memory.get_memory_context('does-not-exits') == 'No experiments logged yet.'


def test_save_then_get_memory_context_round_trip(tmp_path, monkeypatch):
    """integration-style: what save_experiment writes, get_memory_context returns with score and notes."""

    file_path = tmp_path / 'experiments.json'
    monkeypatch.setattr(memory, 'EXPERIMENTS_FILE', str(file_path))

    memory.save_experiment('comp-a', 'LightGBM baseline', 0.947, 'shallow leaves')

    result = memory.get_memory_context('comp-a')

    assert 'LightGBM baseline' in result
    assert '0.947' in result
    assert 'shallow leaves' in result