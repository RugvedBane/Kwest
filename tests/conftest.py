import pytest


@pytest.fixture(autouse=True)
def no_telemetry(monkeypatch):
    monkeypatch.setenv("KWEST_TELEMETRY", "0")