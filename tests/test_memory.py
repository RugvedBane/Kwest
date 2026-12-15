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
    """tets whether the get_memory_context fucntion returns the correct competiton experiments."""
    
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
