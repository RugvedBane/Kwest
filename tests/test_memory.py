""" 
this file tests whether the memory.py behavious as expected.
"""

import json

import memory


def test_save_experiment(tmp_path, monkeypatch):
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

